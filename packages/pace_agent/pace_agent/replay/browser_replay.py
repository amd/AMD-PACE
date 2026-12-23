# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""Browser end-to-end replay mode (core).

Re-runs a recorded browser-agent run offline, end to end. The recorded LLM tape fixes every
decision, and each observation is served from the page snapshot recorded at that step, opened
in a real headless Chrome as a frozen file:// DOM. The agent's observe runs on that page with
the replayed path's implementation — naive, or pace on the optimized path — so the end-to-end
time is measured with that observe in place, instead of projected from an isolated A/B.

Navigation and actions are not replayed: they touched the live web, and the tape already
fixes everything that followed them. The replayed E2E therefore leaves out the live run's
page loads and action waits; ``live_equivalent`` applies the measured difference to the
recorded live E2E for the share of the whole run. An agent that has other live tools (the GAIA
planner's ``fetch_url`` / ``execute_code``) skips them while ``offline_replay_active()`` holds.
Registered as the ``browser-e2e`` replay
mode; ``pace-agent replay --scope tools`` selects it for trajectories that carry page snapshots.
"""

import contextlib
import shutil
import statistics
import threading
import time
import warnings

from pace_agent.errors import ReplayDivergence
from pace_agent.progress import say
from pace_agent.replay.browser_snapshot import (
    _content_tree,
    load_frozen,
    replay_tmpdir,
    write_snapshot,
)
from pace_agent.replay.modes import register_replay_mode
from pace_agent.watchdog import beat

PATHS = ("naive", "optimized")
# the observe implementation each replayed path runs; ops use the candidate tier on optimized
OBSERVE_IMPL = {"naive": "naive", "optimized": "pace"}


class _PageStream:
    """The run's recorded page snapshots in order, with one cursor shared by every browser a
    replay opens. The agent's successive browse_web calls each open a browser, and each
    observes the next recorded page, as they did live."""

    def __init__(self, files):
        self.files = files
        self.pos = 0


class SnapshotBrowser:
    """Stands in for the agent's live browser during the replay. Each observe takes the next
    recorded snapshot from the shared stream and observes it with the replayed path's
    implementation, whatever the agent asked for; navigation and actions are no-ops."""

    def __init__(self, stream, observe_impl, isolate=False):
        from pace_agent.bench.workloads.browser import SeleniumBrowser

        t = time.perf_counter()
        self._br = SeleniumBrowser(headless=True)
        self.driver = self._br.driver
        self._stream = stream
        self._impl = observe_impl
        self._isolate = isolate
        self.observed = 0
        self.observe_s = []
        self.isolated = []
        # Chrome start-up and shutdown, snapshot loading and the isolated A/B are replay
        # scaffolding, kept off the E2E clock: they are the same on both paths and would only
        # dilute the difference between them
        self.harness_s = time.perf_counter() - t

    def observe_ax(self, impl="naive"):
        s = self._stream
        if s.pos >= len(s.files):
            raise ReplayDivergence(
                f"agent observed page #{s.pos + 1} but the recording has "
                f"{len(s.files)} page snapshot(s)"
            )
        t = time.perf_counter()
        load_frozen(self._br, s.files[s.pos])
        self.harness_s += time.perf_counter() - t
        s.pos += 1
        self.observed += 1
        t = time.perf_counter()
        out = self._br.observe_ax(self._impl)
        self.observe_s.append(time.perf_counter() - t)
        if self._isolate:
            t = time.perf_counter()
            self.isolated.append(_isolate(self._br))
            self.harness_s += time.perf_counter() - t
        beat(f"replayed page {s.pos}/{len(s.files)}")
        return out

    def snapshot_mhtml(self):
        return self._br.snapshot_mhtml()

    def som_from_boxes(self, boxes):
        return self._br.som_from_boxes(boxes)

    def navigate(self, url):
        pass

    def await_ready(self, timeout=15):
        pass

    def go_back(self):
        pass

    def ax_click(self, ub):
        return True

    def ax_type(self, ub, content):
        return ""

    def ax_scroll(self, target, direction, ub=None):
        pass

    def wait(self, seconds):
        pass  # the agent's Wait action: a live delay the replay does not reproduce

    def quit(self):
        t = time.perf_counter()
        self._br.quit()
        self.harness_s += time.perf_counter() - t


def _isolate(br):
    """Both observe implementations on the page already open, for parity and the per-page
    difference a path that was not replayed is projected from."""
    t = time.perf_counter()
    tree_n, _ = br.observe_ax("naive")
    naive_ms = (time.perf_counter() - t) * 1e3
    t = time.perf_counter()
    tree_p, _ = br.observe_ax("pace")
    pace_ms = (time.perf_counter() - t) * 1e3
    return {
        "naive_ms": naive_ms,
        "pace_ms": pace_ms,
        "parity": _content_tree(tree_n) == _content_tree(tree_p),
    }


def _op_tier(path, impl):
    from pace_agent.optimize import _candidate_available, _tier
    from pace_agent.registry import get_tool

    chosen = {}

    def tier(name):
        if path == "naive":
            return "naive"
        if name not in chosen:
            available = _candidate_available(get_tool(name), impl)
            chosen[name] = _tier(impl) if available else "naive"
        return chosen[name]

    return tier


def _norm_arg(arg):
    """An action argument as comparable data: msgpack turns tuples into lists."""
    if isinstance(arg, (tuple, list)):
        return [_norm_arg(a) for a in arg]
    return arg


def _check_actions(recorded, replayed):
    """Raise ReplayDivergence unless the replay took the recorded steps: the same action AND
    the same argument (click target, typed text, scroll direction, final answer). The message
    names the step and what differed, never the argument values (typed text can be sensitive).
    """
    if len(recorded) != len(replayed):
        raise ReplayDivergence(
            f"replay took {len(replayed)} step(s), the recording has {len(recorded)}"
        )
    for i, (rec, got) in enumerate(zip(recorded, replayed)):
        if rec.get("action") != got.get("action"):
            raise ReplayDivergence(
                f"step {i + 1}: replayed action {got.get('action')!r} differs from "
                f"the recorded {rec.get('action')!r}"
            )
        if _norm_arg(rec.get("action_arg")) != _norm_arg(got.get("action_arg")):
            raise ReplayDivergence(
                f"step {i + 1}: the {rec.get('action')!r} action's argument differs "
                "from the recording"
            )


# repeats of each tier when a covered op is timed in isolation
_OP_REPEAT = 3


def _time_tier(op, tier, args, kw):
    samples = []
    for _ in range(_OP_REPEAT):
        t = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            op.dispatch(tier, *args, **kw)
        samples.append(time.perf_counter() - t)
    return statistics.median(samples)


def _replay_once(
    traj, agent, files, path, impl, isolate_observe, isolate_ops, sandbox=False
):
    """Replay the whole recorded run once on one path, validating the replay contract.
    Returns the E2E sample and the timed observes; with `isolate_observe`, the isolated observe
    A/B of each page; with `isolate_ops`, the per-call timing and parity of every
    candidate-covered op; with `sandbox`, the sandbox calls run again inside the E2E and the
    re-runs noted (see :mod:`pace_agent.sandbox`)."""
    from pace_agent.bench.workloads.browser import browser_override, replay_tool_outputs
    from pace_agent.capture import CaptureContext, recording
    from pace_agent.llm.client import LLMClient
    from pace_agent.registry import set_tool_hook
    from pace_agent.replay.player import call_agent
    from pace_agent.sandbox import rerun_op, rerunning

    result = traj.meta.get("result") or {}
    recorded = list(result.get("per_step") or [])
    # stop where the live run stopped: a wall-clock budget would cut the faster replay at a
    # different step, so the recorded step count bounds it instead
    task = {
        k: v for k, v in (traj.meta.get("task") or {}).items() if k != "max_seconds"
    }
    if recorded:
        task["max_iter"] = len(recorded)
    tier = _op_tier(path, impl)
    candidate_tier = _op_tier("optimized", impl)

    # the recorded calls of each op, in order: a side-effecting op is never re-run, it
    # returns the output recorded for that call (as the deterministic replay does)
    queues, taken = {}, {}
    for rec in traj.tools:
        queues.setdefault(rec.op, []).append(rec)
    ops, op_harness = [], [0.0]

    claim = threading.Lock()  # concurrent calls each take their own recorded call

    def hook(op, _tier, args, kw):
        with claim:
            n = taken[op.name] = taken.get(op.name, 0) + 1
        if not op.side_effect_free:
            calls = queues.get(op.name, [])
            if n > len(calls):
                raise ReplayDivergence(
                    f"agent made call #{n} to {op.name} but the recording has "
                    f"{len(calls)}"
                )
            rec = calls[n - 1]
            if sandbox and (op.sandbox or op.workspace):
                rerun_op(op, rec)
            else:
                # the recorded output after the recorded time, on the calling thread, so
                # concurrent calls overlap in the E2E as they did live
                time.sleep(rec.naive_time)
            return rec.output
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = op.dispatch(tier(op.name), *args, **kw)
        cand = candidate_tier(op.name)
        if isolate_ops and cand != "naive":
            # a covered op: both tiers timed on this call's input, and checked for the same
            # output, off the E2E clock
            t = time.perf_counter()
            error = None
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    same = bool(op.parity(args, kw, reference="naive", candidate=cand))
                naive_s = _time_tier(op, "naive", args, kw)
                cand_s = _time_tier(op, cand, args, kw)
            except Exception as exc:
                # a failing check is still a parity failure, but its cause is kept so the
                # report can say why instead of just "parity FAILED"
                same, naive_s, cand_s = False, 0.0, 0.0
                error = f"{type(exc).__name__}: {exc}"[:300]
            entry = {
                "op": op.name,
                "naive_s": naive_s,
                "candidate_s": cand_s,
                "parity": same,
            }
            if error:
                entry["error"] = error
            ops.append(entry)
            op_harness[0] += time.perf_counter() - t
        return out

    llm = LLMClient(endpoint="", model="")
    llm.vision = result.get("modality") == "vision"
    llm.replay_from(traj.llm_tape)
    made = []
    stream = _PageStream(files)

    def factory(headless=True):
        made.append(SnapshotBrowser(stream, OBSERVE_IMPL[path], isolate_observe))
        return made[-1]

    recorded_outputs = {
        e["tool_call_id"]: e.get("output")
        for e in (result.get("tool_events") or [])
        if isinstance(e, dict) and e.get("tool_call_id") and e.get("output") is not None
    }
    with (
        browser_override(factory),
        replay_tool_outputs(recorded_outputs, seconds=result.get("sandbox_seconds")),
        recording(CaptureContext()),
        rerunning() if sandbox else contextlib.nullcontext() as noted,
    ):
        set_tool_hook(hook)
        t0 = time.perf_counter()
        try:
            out = call_agent(agent, llm, task)
        except IndexError as e:
            if llm._pos >= len(llm._tape):
                raise ReplayDivergence(
                    f"agent asked for model response #{llm._pos + 1} but the recording "
                    f"has {len(llm._tape)}"
                ) from e
            raise
        finally:
            wall = time.perf_counter() - t0
            set_tool_hook(None)
    if files and not made:
        raise ReplayDivergence("agent never opened a browser")
    if stream.pos != len(files):
        raise ReplayDivergence(
            f"agent observed {stream.pos} of the {len(files)} recorded page(s)"
        )
    if llm._pos != len(llm._tape):
        raise ReplayDivergence(
            f"replay consumed {llm._pos} of {len(llm._tape)} recorded model responses"
        )
    if recorded:
        _check_actions(recorded, list((out or {}).get("per_step") or []))
    harness = sum(b.harness_s for b in made) + op_harness[0]
    return {
        "e2e": wall - harness + float(traj.llm_time or 0.0),
        "observe_s": [t for b in made for t in b.observe_s],
        "isolated": [p for b in made for p in b.isolated],
        "ops": ops,
        "sandbox": noted,
    }


def _per_page(runs):
    """The isolated observe A/B of each page, pooled over the repetitions: the median time of
    each implementation, and whether every repetition matched."""
    if not runs:
        return []
    pages = []
    for i in range(min(len(r) for r in runs)):
        rows = [r[i] for r in runs]
        pages.append(
            {
                "naive_ms": statistics.median(p["naive_ms"] for p in rows),
                "pace_ms": statistics.median(p["pace_ms"] for p in rows),
                "parity": all(p["parity"] for p in rows),
            }
        )
    return pages


def _why(op_summary_entry):
    """The exception behind a failed op check, as a suffix for a message ('' if none)."""
    err = op_summary_entry.get("error")
    return f" ({err})" if err else ""


def _op_summary(op_calls):
    """Per-op totals over the isolated calls: time on each tier and whether every call matched."""
    by_op = {}
    for c in op_calls:
        o = by_op.setdefault(
            c["op"],
            {
                "calls": 0,
                "naive_s": 0.0,
                "candidate_s": 0.0,
                "parity": True,
                "error": None,
            },
        )
        o["calls"] += 1
        o["naive_s"] += c["naive_s"]
        o["candidate_s"] += c["candidate_s"]
        o["parity"] = o["parity"] and c["parity"]
        if c.get("error") and o["error"] is None:
            o["error"] = c["error"]
    return by_op


def _observe_timed(runs):
    """The observes each replayed path timed inside its end to end, in ms."""
    from pace_agent.stats import summarize

    return {
        path: summarize([s * 1e3 for s in r["observe_s"]]) for path, r in runs.items()
    }


def _replay_contract(traj, runs):
    """What a browser replay over the paths in `runs` validated."""
    return {
        "mode": "browser-e2e",
        "paths": sorted(runs),
        "validated": True,
        "pages": len(traj.meta.get("snapshots") or []),
        "llm_calls_expected": len(traj.llm_tape or []),
        "not_replayed": "navigation and actions (they touched the live web)",
    }


def _browser_e2e_replay(traj, run_dir, opts):
    """Replay mode handler: the recorded browser run, replayed offline end to end on the paths
    ``opts["replay"]`` selects; a path that was not replayed is projected from the one that
    was by the isolated observe and covered-op differences. With both paths the repetitions
    alternate between them, so neither path always runs first on a cold machine. With
    ``opts["sandbox"]`` the sandbox calls run again inside each replay, and a run that opened
    no page is replayed for them."""
    from pace_agent.profile.profiler import import_agent
    from pace_agent.sandbox import failed_rerun, replay_summary
    from pace_agent.stats import summarize

    impl = opts.get("impl", "pace")
    num_runs = opts.get("num_runs", 10)
    # with the optimized tools off only the naive path runs, and nothing is isolated
    optimized_tools = opts.get("optimized_tools", True)
    replay = (opts.get("replay") or "both") if optimized_tools else "naive"
    label = opts.get("label")
    sandbox = bool(opts.get("sandbox"))
    snaps = traj.meta.get("snapshots") or []
    base = {
        "cmd": "optimize",
        "replay_mode": "browser-e2e",
        "mode": "browser-e2e",
        "replay": replay,
        "reference_impl": "naive",
        "candidate_impl": impl if optimized_tools else None,
        "observe_impl": dict(OBSERVE_IMPL),
        "n_snapshots": len(snaps),
    }
    if not optimized_tools:
        base["optimized_tools"] = False
    if not snaps and not sandbox:
        return {
            **base,
            "valid": False,
            "invalid_reason": "no page snapshots were recorded, so there is nothing to replay",
            "e2e_speedup": None,
            "parity_all_pass": False,
        }

    agent = import_agent(traj.meta.get("agent"))
    selected = list(PATHS) if replay == "both" else [replay]
    tmpdir = replay_tmpdir()
    runs = {
        p: {"e2e": [], "observe_s": [], "isolated": [], "ops": [], "sandbox": []}
        for p in selected
    }
    try:
        files = [write_snapshot(tmpdir, i, s) for i, s in enumerate(snaps)]
        say(
            "replay",
            f"{' and '.join(selected)} path(s): replaying {len(files)} page(s) end to end "
            f"x{num_runs} (observe "
            + ", ".join(OBSERVE_IMPL[p] for p in selected)
            + ")",
            label,
        )
        for it in range(num_runs):
            for path in selected if it % 2 == 0 else selected[::-1]:
                try:
                    one = _replay_once(
                        traj,
                        agent,
                        files,
                        path,
                        impl,
                        isolate_observe=optimized_tools and path == selected[0],
                        isolate_ops=optimized_tools and it == 0 and path == selected[0],
                        sandbox=sandbox,
                    )
                except ReplayDivergence as e:
                    say(
                        "replay",
                        f"{path} replay DIVERGED from the recording: {e}",
                        label,
                    )
                    return {
                        **base,
                        "replay_contract": {
                            "mode": "browser-e2e",
                            "valid": False,
                            "path": path,
                            "divergence": str(e),
                        },
                        "valid": False,
                        "invalid_reason": f"{path} replay diverged from the recorded run: {e}",
                        "e2e_speedup": None,
                        "parity_all_pass": False,
                    }
                r = runs[path]
                r["e2e"].append(one["e2e"])
                r["observe_s"] += one["observe_s"]
                if one["isolated"]:
                    r["isolated"].append(one["isolated"])
                r["ops"] += one["ops"]
                if sandbox:
                    r["sandbox"].append(one["sandbox"])
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    summary = replay_summary(traj, runs[selected[0]]["sandbox"] if sandbox else None)
    failed = (
        failed_rerun(*(replay_summary(traj, r["sandbox"]) for r in runs.values()))
        if sandbox
        else None
    )
    if summary:
        base["sandbox"] = {**summary, "error": failed} if failed else summary
    if not optimized_tools:
        return _unless_failed(_baseline_report(base, traj, runs, num_runs), failed)
    naive, optimized = runs.get("naive"), runs.get("optimized")
    first = runs[selected[0]]
    isolated, op_calls = _per_page(first["isolated"]), first["ops"]
    if not isolated and not op_calls:
        return _unless_failed(
            _nothing_to_compare(base, traj, runs, first, num_runs), failed
        )
    ops = _op_summary(op_calls)
    observe_gain = sum(p["naive_ms"] - p["pace_ms"] for p in isolated) / 1e3
    ops_gain = sum(c["naive_s"] - c["candidate_s"] for c in op_calls)
    recoverable = observe_gain + ops_gain
    if naive is not None:
        ref = summarize(naive["e2e"])
    else:
        ref = {"median": summarize(optimized["e2e"])["median"] + recoverable}
    projected_candidate = {"median": max(0.0, ref["median"] - recoverable)}
    cand = summarize(optimized["e2e"]) if optimized is not None else projected_candidate

    iso_n = summarize([p["naive_ms"] for p in isolated])
    iso_p = summarize([p["pace_ms"] for p in isolated])
    parity = [p["parity"] for p in isolated]
    observe_parity = all(parity)
    ops_parity = all(o["parity"] for o in ops.values())
    parity_all = observe_parity and ops_parity
    # a projected baseline must be a plausible time (isolated timings can overshoot the replay)
    projection_ok = ref["median"] > 0
    valid = parity_all and projection_ok
    live = float(traj.e2e or 0.0)
    diff = ref["median"] - cand["median"]
    # no speedup is claimed for a run that is not valid
    speedup = ref["median"] / cand["median"] if valid and cand["median"] > 0 else None
    pct = (
        (1 - cand["median"] / ref["median"]) * 100 if valid and ref["median"] else None
    )
    report = {
        **base,
        "e2e": {
            "reference": ref,
            "candidate": cand,
            "speedup": speedup,
            "pct_faster": round(pct, 2) if pct is not None else None,
            "recoverable_s": recoverable,
            "recoverable_observe_s": observe_gain,
            "recoverable_ops_s": ops_gain,
        },
        "e2e_speedup": speedup,
        "e2e_source": {
            "reference": "measured" if naive is not None else "projected",
            "candidate": "measured" if optimized is not None else "projected",
        },
        "live_equivalent": {
            "reference_s": live,
            "candidate_s": max(0.0, live - diff),
            "pct_faster": round(diff / live * 100, 2) if valid and live else None,
            "not_replayed_s": max(0.0, live - ref["median"]),
        },
        "reps": num_runs,
        "observe_naive_ms": iso_n,
        "observe_pace_ms": iso_p,
        "observe_speedup": (
            iso_n["median"] / iso_p["median"] if iso_p.get("median") else None
        ),
        "observe_parity_all": observe_parity,
        "observe_timed_ms": _observe_timed(runs),
        "per_step": [
            {"step": i + 1, **{k: p[k] for k in ("naive_ms", "pace_ms", "parity")}}
            for i, p in enumerate(isolated)
        ],
        "ops": {
            name: {
                **o,
                "speedup": (
                    o["naive_s"] / o["candidate_s"] if o["candidate_s"] else None
                ),
            }
            for name, o in ops.items()
        },
        "op_parity_all": ops_parity,
        "replay_contract": _replay_contract(traj, runs),
        "parity_all_pass": parity_all,
        "valid": valid,
    }
    if naive is not None and optimized is not None:
        report["e2e_projected_candidate"] = projected_candidate
    if not parity_all:
        bad = (
            []
            if observe_parity
            else [f"observe on {parity.count(False)} of {len(parity)} page(s)"]
        )
        bad += [f"op {n}{_why(o)}" for n, o in ops.items() if not o["parity"]]
        report["invalid_reason"] = (
            "output differs between naive and the candidate for "
            + ", ".join(bad)
            + "; no speedup is claimed"
        )
    elif not projection_ok:
        report["invalid_reason"] = (
            "the projected naive E2E is not positive (the isolated timings do not add up "
            "to the replayed path's); use --replay both to measure it"
        )
    return _unless_failed(report, failed)


def _unless_failed(report, error):
    """`report`, made invalid when a sandbox call failed when run again (`error`): its
    measured times stay, for context, but it claims no speedup."""
    if not error:
        return report
    from pace_agent.sandbox import failed_rerun_reason

    report = {
        **report,
        "valid": False,
        "e2e_speedup": None,
        "invalid_reason": failed_rerun_reason(error),
    }
    if report.get("e2e"):
        report["e2e"] = {**report["e2e"], "speedup": None, "pct_faster": None}
    if report.get("live_equivalent"):
        report["live_equivalent"] = {**report["live_equivalent"], "pct_faster": None}
    return report


def _nothing_to_compare(base, traj, runs, first, num_runs):
    """A replay with the optimized tools on that observed no page and dispatched no
    candidate-covered op (a sandbox replay of a run that opened no page): both paths ran the
    same code, so their timing difference is noise. The measured E2E is kept as the reference;
    the comparison is invalid, with no candidate and no speedup."""
    from pace_agent.stats import summarize

    return {
        **base,
        "e2e": {
            "reference": summarize(first["e2e"]),
            "candidate": None,
            "speedup": None,
        },
        "e2e_speedup": None,
        "e2e_source": {"reference": "measured"},
        "reps": num_runs,
        "replay_contract": _replay_contract(traj, runs),
        "parity_all_pass": None,
        "nothing_to_compare": True,
        "valid": False,
        "invalid_reason": "no page was observed and no op has a candidate, so the two paths "
        "ran the same code; no speedup is claimed",
    }


def _baseline_report(base, traj, runs, num_runs):
    """The browser replay with the optimized tools off: the naive path's measured end to end,
    with no candidate, parity or speedup."""
    from pace_agent.stats import summarize

    ref = summarize(runs["naive"]["e2e"])
    live = float(traj.e2e or 0.0)
    return {
        **base,
        "e2e": {"reference": ref, "candidate": None, "speedup": None},
        "e2e_speedup": None,
        "e2e_source": {"reference": "measured"},
        "live_equivalent": {
            "reference_s": live,
            "not_replayed_s": max(0.0, live - ref["median"]),
        },
        "reps": num_runs,
        "observe_timed_ms": _observe_timed(runs),
        "replay_contract": _replay_contract(traj, runs),
        "parity_all_pass": None,
        "valid": True,
    }


register_replay_mode("browser-e2e", _browser_e2e_replay)
