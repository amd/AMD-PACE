# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

import os
import warnings

from pace_agent.errors import ConfigError, ReplayDivergence
from pace_agent.llm.client import LLMClient
from pace_agent.profile.profiler import import_agent
from pace_agent.progress import say
from pace_agent.registry import get_tool
from pace_agent.replay import Player, Trajectory
from pace_agent.replay.modes import get_replay_mode, register_replay_mode
from pace_agent.sandbox import failed_rerun, failed_rerun_reason
from pace_agent.stats import summarize

# Which recorded paths the deterministic replay runs end to end. A path that is not replayed
# has its E2E projected from the one that was, using the isolated per-op re-timing.
REPLAY_PATHS = ("naive", "optimized", "both")


def _resolve_replay_mode(traj):
    """When a trajectory carries WebVoyager page snapshots, optimize replays ONLY those
    snapshots (the observe naive-vs-pace A/B) — not the incidental @pace_agent.op tool calls
    or LLM tape that may have been recorded alongside them during the live run."""
    if traj.meta.get("snapshots"):
        return "browser-snapshot"
    mode = traj.meta.get("replay_mode", "deterministic")
    # a browser agent's task that never opened a page (e.g. a GAIA task answered with code
    # alone) recorded model turns but nothing to A/B
    return "llm-only" if mode == "browser-snapshot" else mode


def _mode_for(traj, opts):
    """The replay mode this optimize run uses for `traj`: its recorded mode, except that an
    explicit ``replay`` path on a browser trajectory replays the whole run end to end
    (``browser-e2e``) instead of only the isolated observe A/B. So does a sandbox replay of
    any browser agent's run, pages or not: its sandbox calls run inside the agent."""
    mode = _resolve_replay_mode(traj)
    if mode == "browser-snapshot" and (opts.get("replay") or opts.get("sandbox")):
        return "browser-e2e"
    # a browser agent's run without pages is recorded as llm-only (older runs: an empty
    # browser-snapshot)
    if (
        mode == "llm-only"
        and opts.get("sandbox")
        and traj.meta.get("replay_mode") in ("browser-snapshot", "llm-only")
    ):
        return "browser-e2e"
    return mode


def optimize(
    run_dir,
    impl="pace",
    num_runs=10,
    replay=None,
    optimized_tools=True,
    agent=None,
    sandbox=False,
):
    """Replay a recorded run, timing the requested `impl` against the reference, dispatched
    by the trajectory's replay mode (no workload/example import). `replay` picks which paths
    are replayed end to end: the naive path, the optimized path (the candidate dispatched for
    every covered op, and the pace observe on browser runs), or both. Unset, a deterministic
    trajectory replays the naive path and a browser trajectory runs only the observe A/B.
    `optimized_tools=False` replays the original (naive) tools only: a baseline with no
    candidate, parity or speedup. `agent` replaces the recorded agent with this host's copy.
    `sandbox` runs the recorded sandbox calls again instead of keeping their recorded output
    and time (see :mod:`pace_agent.sandbox`).
    """
    import glob

    opts = {
        "impl": impl,
        "num_runs": num_runs,
        "replay": _tool_paths(replay, optimized_tools),
    }
    if not optimized_tools:
        opts["optimized_tools"] = False
    if agent:
        opts["agent"] = agent
    if sandbox:
        opts["sandbox"] = True
    dump = _dump_only(run_dir)
    if dump:
        from pace_agent.tracing.dump import dump_out_dir, trajectory_from_duckdb

        out_dir = dump_out_dir(run_dir)
        traj = _use_agent(trajectory_from_duckdb(dump), opts, run_dir)
        handler = get_replay_mode(_mode_for(traj, opts))
        say("replay", f"{dump}: {_plan_line(traj, opts)}")
        report = handler(traj, out_dir, opts)
        say("replay", _outcome_line(report))
        return _finish(out_dir, report)
    if not os.path.exists(os.path.join(run_dir, "trajectory.msgpack")):
        # flat bench layout: one trajectory_<impl>_<task>.msgpack per task, each dispatched by
        # its own recorded replay mode (still no workload/example import)
        flats = sorted(glob.glob(os.path.join(run_dir, "trajectory_*.msgpack")))
        if flats:
            from pace_agent.replay import codec

            say("replay", f"starting {len(flats)} recorded task(s) in {run_dir}")
            tasks = []
            for i, fp in enumerate(flats):
                with open(fp, "rb") as f:
                    t = _use_agent(codec.loads(f.read()), opts, run_dir)
                name = os.path.basename(fp)
                label = f"{i + 1}/{len(flats)}"
                say("replay", f"{name}: {_plan_line(t, opts)}", label)
                rep = get_replay_mode(_mode_for(t, opts))(
                    t, run_dir, {**opts, "label": name}
                )
                rep["trajectory"] = name
                say("replay", f"{name}: {_outcome_line(rep)}", label)
                tasks.append(rep)
            return _finish(
                run_dir, _multi_report(tasks, opts.get("optimized_tools", True))
            )

        # multi-task profile layout: query_<i>/ (one per task) -> aggregate. Enumerated by task
        # directory, not by trajectory: a failed task has none, and dropping it here would let the
        # survivors report a clean speedup for a broken run.
        qdirs = sorted(
            glob.glob(os.path.join(run_dir, "query_*")),
            key=lambda p: int(os.path.basename(p).rsplit("_", 1)[-1]),
        )
        if qdirs:
            return _optimize_multi(run_dir, qdirs, opts)

    _require_trajectory(run_dir)
    traj = _use_agent(Trajectory.load(run_dir), opts, run_dir)
    handler = get_replay_mode(_mode_for(traj, opts))
    say("replay", f"{run_dir}: {_plan_line(traj, opts)}")
    report = handler(traj, run_dir, opts)
    say("replay", _outcome_line(report))
    return _finish(run_dir, report)


def _tool_paths(replay, optimized_tools=True):
    """The tool paths a replay runs end to end, validated: `replay` as given, or the naive path
    alone when the optimized tools are off."""
    if replay is not None and replay not in REPLAY_PATHS:
        raise ConfigError(
            f"replay must be one of {', '.join(REPLAY_PATHS)}, got {replay!r}"
        )
    if optimized_tools:
        return replay
    if replay not in (None, "naive"):
        raise ConfigError(
            f"replay={replay!r} runs the optimized tools, which optimized_tools=False "
            "turns off; only the naive path can be replayed"
        )
    return "naive"


def resolve_optimized_tools(run_dir, impl="optimized", agent=None):
    """Whether `--optimized-tools auto` compares optimized tools on this run.

    False only for an op-replayed run whose recorded tool calls have no optimized version;
    everything else is left to the strict ``on``.
    """
    from pace_agent.trace import resolve_agent, task_dirs
    from pace_agent.tracing.dump import trajectory_from_duckdb

    try:
        dump = _dump_only(run_dir)
        trajs = (
            [trajectory_from_duckdb(dump)]
            if dump
            else (Trajectory.load(d) for d in task_dirs(run_dir))  # one at a time
        )
        ops = set()
        for traj in trajs:
            if _resolve_replay_mode(traj) != "deterministic":
                return True
            resolve_agent(traj, run_dir, agent)
            ops.update(call.op for call in traj.tools)
        return not ops or any(_candidate_available(get_tool(n), impl) for n in ops)
    except Exception:  # noqa: BLE001 - advisory; the replay reports an unreadable run
        return True


def _use_agent(traj, opts, run_dir):
    """Point the replay at this host's copy of the agent, in memory only: the ``agent`` in
    `opts`, else the recorded one, else the copy carried in the run. The replay mode
    imports (and source-checks) that copy instead of the recorded path."""
    from pace_agent.trace import agent_on_this_host

    found = opts.get("agent") or agent_on_this_host(traj, run_dir)
    if found:
        traj.meta["agent"] = found
    return traj


def _dump_only(run_dir):
    """The DuckDB trace dump to replay instead of a trajectory, or None.

    Taken when ``run_dir`` is the ``.duckdb`` file itself, or a run directory holding a dump
    but no trajectory. A run that has both still replays its trajectory.
    """
    from pace_agent.tracing.dump import find_dump

    dump = find_dump(run_dir)
    if not dump:
        return None
    if os.path.isfile(run_dir):
        return dump
    has_traj = any(
        os.path.exists(os.path.join(run_dir, name))
        for name in ("trajectory.msgpack", "trajectory.pkl")
    )
    return None if has_traj else dump


def _require_trajectory(run_dir):
    """Fail with a helpful message when result.json claims replay data but no trajectory exists."""
    mp = os.path.join(run_dir, "trajectory.msgpack")
    pkl = os.path.join(run_dir, "trajectory.pkl")
    if os.path.exists(mp) or os.path.exists(pkl):
        return
    respath = os.path.join(run_dir, "result.json")
    if os.path.exists(respath):
        import json

        with open(respath) as f:
            res = json.load(f)
        if res.get("replay_mode") == "browser-snapshot":
            n = res.get("n_snapshots", "?")
            raise FileNotFoundError(
                f"no trajectory (.msgpack or .pkl) in {run_dir} — result.json "
                f"records {n} browser snapshot(s) but trajectory.msgpack was never "
                f"written (re-run the GAIA/profile step to record it)"
            )
    raise FileNotFoundError(
        f"no trajectory (.msgpack or .pkl) and no otel_traces.duckdb dump in {run_dir}"
    )


def _finish(run_dir, report):
    """Persist the optimize artifact, refresh the rendered report, and say where both went."""
    from pace_agent.report.render import render

    path = write_optimize(run_dir, report)
    render(run_dir)
    say("replay", f"wrote {os.path.basename(path)} and report.md")
    return report


def _plan_line(traj, opts):
    """Which mode a task will be replayed under, over how much recorded work."""
    mode = _mode_for(traj, opts)
    browser = mode in ("browser-snapshot", "browser-e2e")
    n = len(traj.meta.get("snapshots") or []) if browser else len(traj.tools)
    unit = "snapshot" if browser else "recorded call"
    reps = opts.get("num_runs", 10)
    sandbox = ", sandbox run again" if opts.get("sandbox") else ""
    if opts.get("optimized_tools") is False:
        return f"{mode} replay of {n} {unit}(s) x{reps}, original tools only{sandbox}"
    paths = ""
    if mode in ("deterministic", "browser-e2e"):
        paths = f", paths={opts.get('replay') or 'naive'}"
    return (
        f"{mode} replay of {n} {unit}(s) x{reps}, candidate={opts.get('impl')}{paths}"
        f"{sandbox}"
    )


def _outcome_line(rep):
    """What a task's replay found, in the terms of its own replay mode."""
    if rep.get("error"):
        return f"failed: {rep['error']}"
    if rep.get("replay_mode") == "llm-only":
        return "no browser pages or tool ops recorded; nothing to optimize"
    if rep.get("optimized_tools") is False:
        if not rep.get("valid", True):
            return f"invalid: {rep.get('invalid_reason')}"
        ref = ((rep.get("e2e") or {}).get("reference") or {}).get("median")
        return f"E2E {_sec(ref)} with the original tools"
    if rep.get("replay_mode") == "browser-snapshot":
        return (
            f"observe {_x(rep.get('observe_speedup'))} over {rep.get('n_snapshots')} "
            f"snapshot(s), parity {_verdict(rep.get('observe_parity_all'))}"
        )
    if rep.get("replay_mode") == "browser-e2e":
        # name every check that failed, with its cause, so a FAILED verdict is never silent
        pages = rep.get("per_step") or []
        bad_pages = [str(p["step"]) for p in pages if not p.get("parity")]
        if bad_pages and not rep.get("observe_parity_all"):
            parity = (
                f"observe parity FAILED on {len(bad_pages)} of {len(pages)} page(s): "
                + ", ".join(bad_pages)
            )
        else:
            parity = f"observe parity {_verdict(rep.get('observe_parity_all'))}"
        bad_ops = [
            f"{n}{' (' + o['error'] + ')' if o.get('error') else ''}"
            for n, o in (rep.get("ops") or {}).items()
            if not o.get("parity")
        ]
        if bad_ops:
            parity += f", op parity FAILED: {', '.join(bad_ops)}"
        if not rep.get("e2e"):
            return f"E2E n/a ({rep.get('invalid_reason') or 'not valid'}); {parity}"
        src = rep.get("e2e_source") or {}
        line = (
            f"E2E {_x(rep.get('e2e_speedup'))} (naive {src.get('reference')}, "
            f"pace {src.get('candidate')}) over {rep.get('n_snapshots')} page(s), {parity}"
        )
        if rep.get("valid") is False:
            line += (
                "; no speedup claimed"
                if bad_pages or bad_ops or not rep.get("observe_parity_all")
                else f"; invalid: {rep.get('invalid_reason')}"
            )
        return line
    cov = rep.get("coverage") or {}
    return (
        f"E2E {_x(rep.get('e2e_speedup'))}, coverage {cov.get('candidate_calls', 0)}/"
        f"{cov.get('total_calls', 0)} call(s), valid {rep.get('valid')}"
    )


def _verdict(passed):
    return "ok" if passed else "FAILED"


def _x(speedup):
    return f"{speedup:.2f}x" if isinstance(speedup, (int, float)) else "n/a"


def _ms(seconds):
    return f"{seconds * 1e3:.3f}" if isinstance(seconds, (int, float)) else "n/a"


def _sec(seconds):
    return f"{seconds:.3f}s" if isinstance(seconds, (int, float)) else "n/a"


def write_optimize(run_dir, report):
    """Persist an optimize report as its own timestamped artifact, kept OUT of result.json so
    each optimize run is preserved and result.json stays the profile record."""
    import json
    import time

    path = os.path.join(run_dir, f"optimize_{time.strftime('%Y%m%d_%H%M%S')}.json")
    with open(path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    return path


def read_latest_optimize(run_dir):
    """The most recent optimize_<ts>.json in run_dir (None if never optimized)."""
    import glob
    import json

    files = sorted(glob.glob(os.path.join(run_dir, "optimize_*.json")))
    if not files:
        return None
    with open(files[-1]) as f:
        return json.load(f)


# The built-in candidate tier is named "optimized" on each op, but users (and the default
# `--impl`) name it "pace". Any other name is a provider's own tier.
_TIER_ALIASES = {"pace": "optimized"}


def _tier(impl):
    """The op tier an `impl` name dispatches to: the built-in "optimized" tier for "pace",
    unless a provider registered under that very name, which an explicit `--impl` selects
    (the same resolution as `bench --tiers`). Coverage, dispatch and provenance all go
    through here, so they agree."""
    from pace_agent.providers import provider_registered

    if impl in _TIER_ALIASES and not provider_registered(impl):
        return _TIER_ALIASES[impl]
    return impl


def _candidate_available(tool, impl):
    """Whether `impl` is a genuine (non-fallback) candidate for this op."""
    impl = _tier(impl)
    if impl == "naive":
        return True
    if impl == "optimized":
        info = tool.implementations().get("optimized")
        return bool(info and not info.is_fallback)
    from pace_agent.providers import get_provider_impl

    return get_provider_impl(impl, tool.name) is not None


def _deterministic_replay(traj, run_dir, opts):
    """Built-in op-replay. Replays the recorded run end to end on the paths `opts["replay"]`
    selects — the naive path, the optimized path (candidate on every covered op, naive on the
    rest), or both — validating the replay contract on each, and re-times ONLY the
    candidate-covered ops in isolation. A path that was not replayed has its E2E projected from
    the one that was: un-covered ops keep their naive time (Amdahl-correct). Never a phantom
    speedup — zero coverage or a divergent replay is reported as invalid."""
    if not traj.tools:
        # the run called no op (e.g. a TAU episode the model answered without a tool)
        return _llm_only_replay(traj, run_dir, opts)
    if opts.get("optimized_tools") is False:
        return _deterministic_baseline(traj, opts)
    impl = opts.get("impl", "pace")
    num_runs = opts.get("num_runs", 10)
    replay = opts.get("replay") or "naive"
    label = opts.get("label")
    sandbox = bool(opts.get("sandbox"))

    agent = import_agent(traj.meta.get("agent"))
    llm = LLMClient(endpoint="", model="")
    player = Player()

    ops = {o.op for o in traj.tools}
    available = {name: _candidate_available(get_tool(name), impl) for name in ops}
    covered = sorted(name for name in ops if available[name])
    say(
        "replay",
        f"candidate '{impl}' covers {len(covered)}/{len(ops)} op(s): "
        + (", ".join(covered) or "none"),
        label,
    )

    def optimized_tier(op_name):
        return _tier(impl) if available.get(op_name) else "naive"

    paths = {"naive": "naive", "optimized": optimized_tier}
    if replay != "both":
        paths = {replay: paths[replay]}
    runs = {}
    for path, tier in paths.items():
        say(
            "replay",
            f"{path} path: replaying {len(traj.tools)} recorded call(s) x{num_runs}"
            + (f" ({impl} on covered ops)" if path == "optimized" else ""),
            label,
        )
        # each full replay validates the contract + gives E2E samples and per-op times
        try:
            runs[path] = player.replay(
                traj, agent, llm, tier, num_runs, sandbox=sandbox
            )
        except ReplayDivergence as e:
            say("replay", f"{path} replay DIVERGED from the recording: {e}", label)
            return {
                "cmd": "optimize",
                "replay_mode": "deterministic",
                "replay": replay,
                "reference_impl": "naive",
                "candidate_impl": impl,
                "impl": impl,
                **_diverged(path, e),
                "e2e_speedup": None,
                "parity_all_pass": False,
            }
    naive, optimized = runs.get("naive"), runs.get("optimized")

    # re-time ONLY the covered ops; everything else keeps its recorded naive time
    calls_by_op = {}
    for o in traj.tools:
        calls_by_op.setdefault(o.op, []).append(o)
    per_tool, parity = {}, {}
    recoverable_total, covered_naive_time = 0.0, 0.0
    total_naive_time = sum(o.naive_time for o in traj.tools)
    for name, calls in calls_by_op.items():
        ref = summarize((naive or optimized)["per_tool"].get(name, []))
        if available.get(name):
            iso = player.isolate(traj, name, tier=_tier(impl), repeat=num_runs)
            ncalls = max(1, iso["n_calls"])
            if naive is None:
                ref = {"median": iso["naive_time"] / ncalls}
            per_tool[name] = {
                "reference": ref,
                "candidate": {"median": iso["candidate_time"] / ncalls},
                "is_candidate": True,
                "speedup": (
                    iso["naive_time"] / iso["candidate_time"]
                    if iso["candidate_time"]
                    else None
                ),
            }
            recoverable_total += iso["recoverable"]
            covered_naive_time += iso["naive_time"]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                parity_results = [
                    get_tool(name).parity(
                        call.args,
                        call.kw,
                        reference="naive",
                        candidate=_tier(impl),
                    )
                    for call in calls
                ]
                parity[name] = all(parity_results)
            say(
                "replay",
                f"retimed {name}: {len(calls)} call(s), naive {_ms(ref.get('median'))} -> "
                f"{impl} {_ms(per_tool[name]['candidate']['median'])} ms/call, "
                f"parity {_verdict(parity[name])}",
                label,
            )
        else:
            per_tool[name] = {
                "reference": ref,
                "candidate": ref,
                "is_candidate": False,
                "speedup": 1.0,
            }
            say(
                "replay",
                f"{name}: no '{impl}' candidate, keeping its recorded naive time",
                label,
            )

    candidate_calls = sum(1 for o in traj.tools if available.get(o.op))
    coverage_info = {
        "total_calls": len(traj.tools),
        "candidate_calls": candidate_calls,
        "covered_ops": sorted(n for n in ops if available[n]),
        "covered_time_fraction": (
            covered_naive_time / total_naive_time if total_naive_time else 0.0
        ),
    }

    # a path that was not replayed is projected from the one that was: only the covered ops
    # differ between the two paths, the rest keep naive time
    if naive is not None:
        en = summarize(naive["e2e"])
    else:
        en = {"median": summarize(optimized["e2e"])["median"] + recoverable_total}
    projected_candidate = {"median": max(0.0, en["median"] - recoverable_total)}
    candidate_e2e = (
        summarize(optimized["e2e"]) if optimized is not None else projected_candidate
    )
    cand_e2e_median = candidate_e2e["median"]
    replay_contract = _op_replay_contract(
        traj, (naive or optimized)["contract"], runs, opts
    )
    contract_valid = replay_contract["valid"]
    src_match = replay_contract["source_match"]

    parity_all_pass = bool(parity) and all(parity.values())
    # a projected baseline must be a plausible time: overlapping calls, or isolated timings that
    # differ from the full replay's, can push `optimized + recoverable` to zero or below
    projection_ok = en["median"] > 0
    sandbox_failed = failed_rerun(*(run.get("sandbox") for run in runs.values()))
    valid = (
        candidate_calls > 0
        and contract_valid
        and parity_all_pass
        and projection_ok
        and not sandbox_failed
    )
    speedup = (en["median"] / cand_e2e_median) if (cand_e2e_median and valid) else None
    from pace_agent.providers import provider_meta

    provenance = (
        {"source": "builtin", "version": None}
        if _tier(impl) in ("naive", "optimized")
        else provider_meta(impl)
    )
    e2e_source = {
        "reference": "measured" if naive is not None else "projected",
        "candidate": "measured" if optimized is not None else "projected",
    }
    report = {
        "cmd": "optimize",
        "replay_mode": "deterministic",
        "replay": replay,
        "e2e_source": e2e_source,
        "reference_impl": "naive",
        "candidate_impl": impl,
        "impl": impl,  # legacy alias (one release)
        "coverage": coverage_info,
        "provider": provenance,
        "replay_contract": replay_contract,
        "e2e": {"reference": en, "candidate": candidate_e2e, "speedup": speedup},
        "e2e_naive": en,  # legacy alias (one release)
        "e2e_pace": candidate_e2e,  # legacy alias (one release)
        "e2e_speedup": speedup,
        "per_tool": per_tool,
        "parity": parity,
        "parity_all_pass": parity_all_pass,
        "valid": valid,
    }
    if (naive or optimized).get("sandbox"):
        report["sandbox"] = dict((naive or optimized)["sandbox"])
        if sandbox_failed:
            report["sandbox"]["error"] = sandbox_failed
    if naive is not None and optimized is not None:
        # both paths measured: keep the Amdahl projection beside it, so the two can be compared
        report["e2e_projected_candidate"] = projected_candidate
    if not valid:
        if sandbox_failed:
            report["invalid_reason"] = failed_rerun_reason(sandbox_failed)
        elif not contract_valid:
            report["invalid_reason"] = (
                f"source drift under strict compat policy (source_match={src_match})"
            )
        elif candidate_calls == 0:
            report["invalid_reason"] = (
                f"zero candidate coverage for impl '{impl}' "
                f"(no op has a non-fallback '{impl}' implementation)"
            )
        elif parity_all_pass and not projection_ok:
            report["invalid_reason"] = (
                "the projected naive E2E is not positive (the isolated per-op timings "
                "do not add up to the replayed path's); use --replay both or "
                "--replay naive to measure it"
            )
        else:
            failed = sorted(name for name, passed in parity.items() if not passed)
            report["invalid_reason"] = (
                "candidate output parity failed for: " + ", ".join(failed)
            )
    return report


def _deterministic_baseline(traj, opts):
    """Op-replay with the optimized tools off: the recorded run replayed end to end on the
    original (naive) tools only. A baseline — no candidate is re-timed, so there is no parity
    and no speedup — validated against the replay contract like any other path."""
    num_runs = opts.get("num_runs", 10)
    label = opts.get("label")
    base = {
        "cmd": "optimize",
        "replay_mode": "deterministic",
        "replay": "naive",
        "optimized_tools": False,
        "reference_impl": "naive",
        "candidate_impl": None,
        "e2e_speedup": None,
        "parity": {},
        "parity_all_pass": None,
    }
    say(
        "replay",
        f"naive path: replaying {len(traj.tools)} recorded call(s) x{num_runs} "
        "(original tools only)",
        label,
    )
    agent = import_agent(traj.meta.get("agent"))
    try:
        run = Player().replay(
            traj,
            agent,
            LLMClient(endpoint="", model=""),
            "naive",
            num_runs,
            sandbox=bool(opts.get("sandbox")),
        )
    except ReplayDivergence as e:
        say("replay", f"naive replay DIVERGED from the recording: {e}", label)
        return {**base, **_diverged("naive", e)}
    contract = _op_replay_contract(traj, run["contract"], ["naive"], opts)
    report = {
        **base,
        "e2e_source": {"reference": "measured"},
        "e2e": {"reference": summarize(run["e2e"]), "candidate": None, "speedup": None},
        "per_tool": {
            name: {
                "reference": summarize(samples),
                "candidate": None,
                "is_candidate": False,
                "speedup": None,
            }
            for name, samples in run["per_tool"].items()
        },
        "replay_contract": contract,
        "valid": contract["valid"],
    }
    if run.get("sandbox"):
        report["sandbox"] = run["sandbox"]
    sandbox_failed = failed_rerun(run.get("sandbox"))
    if sandbox_failed:
        report["valid"] = False
        report["invalid_reason"] = failed_rerun_reason(sandbox_failed)
    elif not contract["valid"]:
        report["invalid_reason"] = (
            f"source drift under strict compat policy "
            f"(source_match={contract['source_match']})"
        )
    return report


def _diverged(path, error):
    """What an op-replay reports when its `path` diverged from the recording: an invalid
    contract naming the divergence."""
    return {
        "replay_contract": {
            "mode": "op-replay",
            "valid": False,
            "path": path,
            "divergence": str(error),
        },
        "valid": False,
        "invalid_reason": f"{path} replay diverged from the recorded trajectory: {error}",
    }


def _op_replay_contract(traj, contract, paths, opts):
    """The replay contract of an op-replay over `paths`: what the replay validated, plus the
    source and config identity (source drift invalidates it under strict compat)."""
    src_match, cfg_match = _source_match(traj), _config_match(traj)
    compat = opts.get("compat", "warn")
    ident = traj.meta.get("identity") or {}
    return {
        "mode": "op-replay",
        "paths": sorted(paths),
        "validated": contract["validated"],
        "tool_calls_expected": contract["tool_calls_expected"],
        "tool_calls_consumed": contract["tool_calls_consumed"],
        "llm_calls_expected": contract["llm_calls_expected"],
        "source_match": src_match,
        "config_match": cfg_match,
        "config_digest": ident.get("config_digest"),
        "seeds": ident.get("seeds"),
        "compat_policy": compat,
        "valid": not (src_match is False and compat == "strict"),
    }


def _source_match(traj):
    """Whether the agent source still matches what was recorded (None if not determinable)."""
    import hashlib
    import os

    rec = (traj.meta.get("identity") or {}).get("agent_source_digest")
    path = traj.meta.get("agent")
    if not rec or not path or not os.path.isfile(path):
        return None
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:16] == rec


def _config_match(traj):
    """Whether the recorded run-config fingerprint is intact — the config snapshot in the
    trajectory still hashes to the recorded digest (None if no config was recorded)."""
    import hashlib
    import json

    ident = traj.meta.get("identity") or {}
    rec, cfg = ident.get("config_digest"), ident.get("config")
    if not rec or cfg is None:
        return None
    return (
        hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16] == rec
    )


def _replay_one(args):
    """Picklable worker: replay ONE task trajectory and return its report (observe A/B + E2E)."""
    import os

    from pace_agent.replay import codec
    from pace_agent.watchdog import watch

    fp, opts = args[0], args[1]
    index, total = args[2:4] if len(args) > 3 else (None, None)
    run_dir = os.path.dirname(os.path.dirname(fp))  # fp is <run>/query_<i>/<trajectory>
    if fp.endswith(".duckdb"):
        from pace_agent.tracing.dump import trajectory_from_duckdb

        t = _use_agent(trajectory_from_duckdb(fp), opts, run_dir)
    else:
        with open(fp, "rb") as f:
            t = _use_agent(codec.loads(f.read()), opts, run_dir)
    task = os.path.basename(os.path.dirname(fp))
    label = f"{index + 1}/{total}" if index is not None else None
    mode = get_replay_mode(_mode_for(t, opts))
    say("replay", f"{task}: {_plan_line(t, opts)}", label)
    with watch(
        label=f"optimize {task}"
    ):  # a wedged replay must not hold a worker either
        rep = mode(t, os.path.dirname(fp), {**opts, "label": task})
    rep["task"] = task
    say("replay", f"{task}: {_outcome_line(rep)}", label)
    return rep


def _optimize_multi(run_dir, qdirs, opts):
    """Aggregate optimize over a multi-task profile run (one query_<i>/ per task): each task's
    observe A/B + E2E projection runs in its own worker (parallelism read from the run's persisted
    config.json, same as the profile run), then pooled into a workload summary. A task with no
    trajectory is carried in as an error, so the survivors cannot report a speedup for the run.
    """
    import os

    from pace_agent.parallel import run_parallel

    workers, cores = 1, 1
    cfgp = os.path.join(run_dir, "config.json")
    if os.path.exists(cfgp):
        from pace_agent.config import load_config

        c = load_config(cfgp, resolve_env=False)  # only parallelism is read; no LLM
        workers = getattr(c, "parallel", 1) or 1
        cores = getattr(c, "cores_per_worker", 1) or 1
    workers = min(workers, len(qdirs))  # what run_parallel will actually start
    total = len(qdirs)
    from pace_agent.tracing.dump import find_dump
    from pace_agent.replay.trajectory import has_trajectory

    rows, jobs = [None] * total, []
    for i, d in enumerate(qdirs):
        fp = None
        if has_trajectory(d):
            mp = os.path.join(d, "trajectory.msgpack")
            fp = mp if os.path.isfile(mp) else find_dump(d)
        if fp:
            jobs.append((i, (fp, opts, i, total)))
        else:
            rows[i] = _unreplayable(d, i, total)
    say(
        "replay",
        f"starting {len(jobs)} of {total} task(s): workers={workers} cores/worker={cores} "
        f"candidate={opts.get('impl')} reps={opts.get('num_runs')}",
    )
    replayed = run_parallel(
        _replay_one,
        [job for _, job in jobs],
        workers=workers,
        cores_per_worker=cores,
    )
    for (i, _), rep in zip(jobs, replayed):
        rows[i] = rep
    report = _multi_report(rows, opts.get("optimized_tools", True))
    agg = report.get("aggregate") or {}
    n_no_work = agg.get("n_no_browser", 0)
    n_scored = agg.get("n_scored", agg.get("n_tasks", 0) - n_no_work)
    if report.get("mode") == "baseline":
        outcome = (
            f"{n_scored}/{agg.get('n_tasks')} replayed, {agg.get('n_failed', 0)} error"
        )
    else:
        outcome = (
            f"{n_scored}/{agg.get('n_tasks')} scored, "
            f"{agg.get('n_parity_fail', agg.get('n_invalid', 0))} parity-fail, "
            f"{agg.get('n_failed', 0)} error"
        )
    say(
        "replay",
        f"finished: {outcome}"
        + (f", {n_no_work} nothing to optimize" if n_no_work else ""),
    )
    return _finish(run_dir, report)


def _unreplayable(task_dir, index, total):
    """An error row for a task with no trajectory, naming the reason its own result row recorded."""
    import json

    task = os.path.basename(task_dir)
    reason = "no trajectory was recorded"
    respath = os.path.join(task_dir, "result.json")
    if os.path.exists(respath):
        with open(respath) as f:
            recorded = json.load(f).get("error")
        if recorded:
            reason = f"the task failed during profile: {recorded}"
    say("replay", f"{task}: cannot be replayed — {reason}", f"{index + 1}/{total}")
    return {"task": task, "error": f"nothing to replay — {reason}"}


def _multi_report(tasks, optimized_tools=True):
    """The report of a multi-task replay: the tasks pooled by their replay mode, plus their
    sandbox calls pooled when any task has sandbox work."""
    from pace_agent.sandbox import pooled_summary

    report = _multi_report_by_mode(tasks, optimized_tools)
    sandbox = pooled_summary(t.get("sandbox") for t in tasks)
    if sandbox:
        report["sandbox"] = sandbox
    return report


def _multi_report_by_mode(tasks, optimized_tools):
    if not optimized_tools:
        return {
            "cmd": "optimize",
            "mode": "baseline",
            "optimized_tools": False,
            "aggregate": _aggregate_baseline(tasks),
            "tasks": tasks,
        }
    modes = {task.get("replay_mode") for task in tasks if not task.get("error")}
    if "browser-snapshot" in modes and modes <= {"browser-snapshot", "llm-only"}:
        # tasks that never opened a page have no observe work to A/B: they are reported, not
        # counted as failures, and the speedup covers the tasks that browsed
        no_browser = [t for t in tasks if t.get("replay_mode") == "llm-only"]
        agg = _aggregate_browser_snapshot(
            [t for t in tasks if t.get("replay_mode") != "llm-only"]
        )
        agg["n_tasks"] = len(tasks)
        agg["n_no_browser"] = len(no_browser)
        return {
            "cmd": "optimize",
            "mode": "browser-snapshot",
            "aggregate": agg,
            "tasks": tasks,
        }
    if "browser-e2e" in modes and modes <= {"browser-e2e", "llm-only"}:
        # as with the observe A/B: a task that never opened a page has no browser work to
        # replay (a sandbox replay still replays it, with nothing to compare), so it is
        # reported, not counted as a failure, and the totals cover the rest; one whose
        # sandbox call failed when run again still invalidates the workload
        no_browser = [
            t
            for t in tasks
            if t.get("replay_mode") == "llm-only"
            or (t.get("nothing_to_compare") and not failed_rerun(t.get("sandbox")))
        ]
        agg = _aggregate_browser_e2e([t for t in tasks if t not in no_browser])
        agg["n_tasks"] = len(tasks)
        agg["n_no_browser"] = len(no_browser)
        return {
            "cmd": "optimize",
            "mode": "browser-e2e",
            "aggregate": agg,
            "tasks": tasks,
        }
    failed = [task for task in tasks if task.get("error")]
    no_work = [task for task in tasks if task.get("replay_mode") == "llm-only"]
    invalid = [
        task
        for task in tasks
        if not task.get("error")
        and not task.get("valid", True)
        and task.get("replay_mode") != "llm-only"
    ]
    return {
        "cmd": "optimize",
        "mode": "multi",
        "aggregate": {
            "n_tasks": len(tasks),
            "n_failed": len(failed),
            "n_invalid": len(invalid),
            "n_no_browser": len(no_work),
            "valid": not failed and not invalid,
            "replay_modes": {
                mode: sum(task.get("replay_mode") == mode for task in tasks)
                for mode in sorted(modes)
            },
        },
        "tasks": tasks,
    }


def _aggregate_baseline(tasks):
    """Pool per-task replays with the optimized tools off into a workload summary: the
    original-tools E2E of every task that replayed cleanly. A task with nothing to replay is
    reported, not counted as a failure; a failed or diverged task invalidates it."""
    no_work = [t for t in tasks if t.get("replay_mode") == "llm-only"]
    rest = [t for t in tasks if t.get("replay_mode") != "llm-only"]
    ok = [
        t for t in rest if not t.get("error") and t.get("valid", True) and t.get("e2e")
    ]
    ok_ids = {id(t) for t in ok}
    failed = [t for t in rest if id(t) not in ok_ids]
    modes = sorted({t["replay_mode"] for t in tasks if t.get("replay_mode")})
    agg = {
        "n_tasks": len(tasks),
        "n_scored": len(ok),
        "n_failed": len(failed),
        "n_no_browser": len(no_work),
        "valid": not failed,
        "e2e": {
            "reference_total_s": round(
                sum(t["e2e"]["reference"]["median"] for t in ok), 4
            )
        },
        "replay_modes": {
            mode: sum(t.get("replay_mode") == mode for t in tasks) for mode in modes
        },
    }
    if failed:
        agg["invalid_reason"] = (
            f"{len(failed)} of {len(rest)} task(s) failed or diverged; the total covers "
            f"only the {len(ok)} that replayed"
        )
    return agg


def _aggregate_browser_snapshot(tasks):
    """Pool per-task observe A/B + E2E projections into a workload-level summary. ONLY tasks whose
    observe output matched (parity) contribute to the speedup; parity failures and worker errors
    are counted and invalidate the aggregate — a changed output must never claim a speedup.
    """
    import statistics

    scored = [t for t in tasks if t.get("n_snapshots") and t.get("e2e")]
    failed = [t for t in tasks if not (t.get("n_snapshots") and t.get("e2e"))]
    parity_fail = [t for t in scored if not t.get("observe_parity_all")]
    ok = [
        t for t in scored if t.get("observe_parity_all")
    ]  # parity passed -> speedup counts
    valid = not parity_fail and not failed

    def _med(xs):
        xs = [x for x in xs if x is not None]
        return round(statistics.median(xs), 3) if xs else None

    e_ref = sum(t["e2e"]["reference"]["median"] for t in ok)
    e_cand = sum(t["e2e"]["candidate"]["median"] for t in ok)
    bd = {
        "llm_model": 0.0,
        "observe_naive": 0.0,
        "observe_pace": 0.0,
        "other_browser": 0.0,
    }
    for t in ok:
        for k in bd:
            bd[k] += t["e2e"]["breakdown_s"].get(k, 0.0)
    agg = {
        "n_tasks": len(tasks),
        "n_scored": len(ok),
        "n_parity_fail": len(parity_fail),
        "n_failed": len(failed),
        "valid": valid,
        "total_snapshots": sum(t["n_snapshots"] for t in ok),
        "observe_naive_ms_median": _med(
            [(t.get("observe_naive_ms") or {}).get("median") for t in ok]
        ),
        "observe_pace_ms_median": _med(
            [(t.get("observe_pace_ms") or {}).get("median") for t in ok]
        ),
        "observe_speedup_median": _med([t.get("observe_speedup") for t in ok]),
        "e2e": {
            "reference_total_s": round(e_ref, 1),
            "candidate_total_s": round(e_cand, 1),
            "speedup": round(e_ref / e_cand, 3) if e_cand > 0 else None,
            "pct_faster": round((1 - e_cand / e_ref) * 100, 1) if e_ref else None,
            "breakdown_total_s": {k: round(v, 1) for k, v in bd.items()},
        },
    }
    if not valid:
        agg["invalid_reason"] = (
            f"{len(parity_fail)} parity failure(s) + {len(failed)} task error(s) of "
            f"{len(tasks)} browsing task(s); speedup covers only the {len(ok)} valid task(s)"
        )
    return agg


def _aggregate_browser_e2e(tasks):
    """Pool per-task end-to-end browser replays into a workload summary. As with the observe
    A/B, only tasks that replayed cleanly with matching observe output count toward the
    speedup; divergences, parity failures and errors are counted and invalidate the aggregate.
    """
    import statistics

    replayed = [t for t in tasks if t.get("e2e")]

    def matched(t):
        # observe and every covered op matched (older reports: observe only)
        return bool(t.get("parity_all_pass", t.get("observe_parity_all")))

    parity_fail = [t for t in replayed if not matched(t)]
    # replayed with matching output but still not valid (e.g. an implausible projection)
    ok = [t for t in replayed if matched(t) and t.get("valid", True)]
    failed = [t for t in tasks if t not in ok and t not in parity_fail]
    valid = not parity_fail and not failed

    def _total(key):
        return sum(t["e2e"][key]["median"] for t in ok)

    def _live(key):
        return sum(t["live_equivalent"][key] for t in ok)

    e_ref, e_cand = _total("reference"), _total("candidate")
    l_ref, l_cand = _live("reference_s"), _live("candidate_s")
    sources = {
        side: sorted({t["e2e_source"][side] for t in ok})
        for side in ("reference", "candidate")
    }
    speedups = [t.get("e2e_speedup") for t in ok if t.get("e2e_speedup")]
    agg = {
        "n_tasks": len(tasks),
        "n_scored": len(ok),
        "n_parity_fail": len(parity_fail),
        "n_failed": len(failed),
        "valid": valid,
        "total_snapshots": sum(t["n_snapshots"] for t in ok),
        "e2e_source": {side: "+".join(v) or None for side, v in sources.items()},
        "e2e": {
            "reference_total_s": round(e_ref, 2),
            "candidate_total_s": round(e_cand, 2),
            "speedup": round(e_ref / e_cand, 3) if e_cand > 0 else None,
            "pct_faster": round((1 - e_cand / e_ref) * 100, 2) if e_ref else None,
            "speedup_median": (
                round(statistics.median(speedups), 3) if speedups else None
            ),
        },
        "live_equivalent": {
            "reference_total_s": round(l_ref, 1),
            "candidate_total_s": round(l_cand, 1),
            "pct_faster": round((1 - l_cand / l_ref) * 100, 2) if l_ref else None,
        },
    }
    if not valid:
        # an invalid aggregate claims no speedup, anywhere: the totals above are the valid
        # subset's times, shown for context only
        agg["invalid_reason"] = (
            f"{len(parity_fail)} parity failure(s) + {len(failed)} divergent or failed "
            f"task(s) of {len(tasks)}; the times cover only the {len(ok)} valid task(s), "
            "so no speedup is claimed"
        )
        agg["e2e"].update(speedup=None, pct_faster=None, speedup_median=None)
        agg["live_equivalent"]["pct_faster"] = None
    return agg


def _llm_only_replay(traj, run_dir, opts):
    """Replay mode for trajectories that captured only LLM turns and no ``@pace_agent.op`` tool
    calls — e.g. the gaia planner path, where the browser/sandbox tools run out-of-process
    and are never recorded as ops. There are no CPU-bound ops whose implementation could be
    swapped, so optimization is a well-formed no-op: report zero coverage with a clear reason
    instead of crashing. (Trajectories that captured page snapshots use ``browser-snapshot``;
    those with recorded ops use ``deterministic``.)"""
    impl = opts.get("impl", "pace")
    n_llm = len(getattr(traj, "llm_tape", None) or [])
    # Mirror the deterministic handler's *divergence* report shape (no ``e2e`` key) so the
    # renderer skips the speedup section cleanly rather than dereferencing a null E2E.
    return {
        "cmd": "optimize",
        "replay_mode": "llm-only",
        "reference_impl": "naive",
        "candidate_impl": impl,
        "impl": impl,  # legacy alias (one release)
        "replay_contract": {"mode": "llm-only", "valid": True, "llm_calls": n_llm},
        "valid": False,
        "invalid_reason": (
            "llm-only trajectory: only model turns were recorded (no @pace_agent.op tool "
            "calls), so there are no CPU-bound ops to optimize"
        ),
        "e2e_speedup": None,
        "parity_all_pass": False,
    }


def _otel_dump_replay(traj, run_dir, opts):
    """Re-time the ops recorded in a DuckDB trace dump (``pace_ops``), without re-running
    the agent: each side-effect-free, candidate-covered op is isolated under naive vs the
    candidate impl. The E2E is projected from the recorded wall time, with other ops keeping
    their recorded time. Used for a dump that has ops but no page snapshots (those replay as
    ``browser-snapshot``).
    """
    if opts.get("optimized_tools") is False:
        return _otel_dump_baseline(traj, opts)
    impl = opts.get("impl", "pace")
    num_runs = opts.get("num_runs", 10)
    label = opts.get("label")
    player = Player()
    ops = {o.op for o in traj.tools}
    available = {}
    for name in ops:
        try:
            tool = get_tool(name)
            # Parity dispatches both implementations directly, so availability alone is
            # not enough to replay an op.
            available[name] = tool.side_effect_free and _candidate_available(tool, impl)
        except KeyError:  # an op this install does not register
            available[name] = False
    covered = sorted(name for name in ops if available[name])
    say(
        "replay",
        f"candidate '{impl}' covers {len(covered)}/{len(ops)} op(s): "
        + (", ".join(covered) or "none"),
        label,
    )
    calls_by_op = {}
    for o in traj.tools:
        calls_by_op.setdefault(o.op, []).append(o)
    per_tool, parity = {}, {}
    recoverable_total, covered_naive_time = 0.0, 0.0
    total_naive_time = sum(o.naive_time for o in traj.tools)
    for name, calls in calls_by_op.items():
        ref = summarize([c.naive_time for c in calls])
        if not available.get(name):
            per_tool[name] = {
                "reference": ref,
                "candidate": ref,
                "is_candidate": False,
                "speedup": 1.0,
            }
            say(
                "replay",
                f"{name}: no replayable '{impl}' candidate; keeping recorded time",
                label,
            )
            continue
        iso = player.isolate(traj, name, tier=_tier(impl), repeat=num_runs)
        ncalls = max(1, iso["n_calls"])
        ref = {"median": iso["naive_time"] / ncalls, "n": len(calls)}
        per_tool[name] = {
            "reference": ref,
            "candidate": {"median": iso["candidate_time"] / ncalls},
            "is_candidate": True,
            "speedup": (
                iso["naive_time"] / iso["candidate_time"]
                if iso["candidate_time"]
                else None
            ),
        }
        # the replay host's naive/candidate ratio scales the op's recorded time: its
        # absolute timings are not comparable with the capture host's wall time
        recorded = sum(c.naive_time for c in calls)
        if iso["naive_time"]:
            recoverable_total += recorded * (
                1 - iso["candidate_time"] / iso["naive_time"]
            )
        covered_naive_time += recorded
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            parity[name] = all(
                get_tool(name).parity(
                    call.args, call.kw, reference="naive", candidate=_tier(impl)
                )
                for call in calls
            )
        say(
            "replay",
            f"retimed {name}: {len(calls)} call(s), naive {_ms(ref.get('median'))} -> "
            f"{impl} {_ms(per_tool[name]['candidate']['median'])} ms/call, "
            f"parity {_verdict(parity[name])}",
            label,
        )

    candidate_calls = sum(1 for o in traj.tools if available.get(o.op))
    en = summarize([traj.e2e or total_naive_time])
    projected = en["median"] - recoverable_total
    candidate_e2e = {"median": max(0.0, projected)}
    parity_all_pass = bool(parity) and all(parity.values())
    possible = projected > 0
    valid = candidate_calls > 0 and parity_all_pass and possible
    speedup = (
        en["median"] / candidate_e2e["median"]
        if (candidate_e2e["median"] and valid)
        else None
    )
    from pace_agent.providers import provider_meta

    report = {
        "cmd": "optimize",
        "agent": (traj.meta or {}).get("agent"),
        "replay_mode": "otel-dump",
        "e2e_source": {"reference": "recorded", "candidate": "projected"},
        "reference_impl": "naive",
        "candidate_impl": impl,
        "impl": impl,  # legacy alias (one release)
        "coverage": {
            "total_calls": len(traj.tools),
            "candidate_calls": candidate_calls,
            "covered_ops": covered,
            "covered_time_fraction": (
                min(1.0, covered_naive_time / total_naive_time)
                if total_naive_time
                else 0.0
            ),
        },
        "provider": (
            {"source": "builtin", "version": None}
            if _tier(impl) in ("naive", "optimized")
            else provider_meta(impl)
        ),
        "replay_contract": {
            "mode": "otel-dump",
            "valid": True,
            "tool_calls_expected": len(traj.tools),
        },
        "e2e": {"reference": en, "candidate": candidate_e2e, "speedup": speedup},
        "e2e_naive": en,  # legacy alias (one release)
        "e2e_pace": candidate_e2e,  # legacy alias (one release)
        "e2e_speedup": speedup,
        "per_tool": per_tool,
        "parity": parity,
        "parity_all_pass": parity_all_pass,
        "valid": valid,
    }
    if not valid:
        if candidate_calls == 0:
            report["invalid_reason"] = (
                f"zero candidate coverage for impl '{impl}' "
                f"(no side-effect-free op has a non-fallback '{impl}' implementation)"
            )
        elif not parity_all_pass:
            failed = sorted(name for name, passed in parity.items() if not passed)
            report["invalid_reason"] = (
                "candidate output parity failed for: " + ", ".join(failed)
            )
        else:
            report["invalid_reason"] = (
                f"impossible projection: the recorded {en['median']:.3f}s E2E minus the "
                f"{recoverable_total:.3f}s projected op saving leaves no time"
            )
    return report


def _otel_dump_baseline(traj, opts):
    """The dump's ops re-timed on the original (naive) tools, without re-running the agent: the
    E2E is the recorded one with each op's recorded time swapped for its re-timed one. An op
    this install does not register, or one with side effects, keeps its recorded time.
    """
    num_runs = opts.get("num_runs", 10)
    label = opts.get("label")
    player = Player()
    calls_by_op = {}
    for o in traj.tools:
        calls_by_op.setdefault(o.op, []).append(o)
    per_tool, delta = {}, 0.0
    for name, calls in calls_by_op.items():
        recorded = sum(c.naive_time for c in calls)
        try:
            get_tool(name)
        except KeyError:
            per_tool[name] = {"reference": summarize([c.naive_time for c in calls])}
            say(
                "replay",
                f"{name}: not registered here, keeping its recorded time",
                label,
            )
            continue
        iso = player.isolate(traj, name, tier="naive", repeat=num_runs)
        per_call = iso["naive_time"] / max(1, iso["n_calls"])
        per_tool[name] = {"reference": {"median": per_call, "n": len(calls)}}
        delta += iso["naive_time"] - recorded
        say(
            "replay",
            f"retimed {name}: {len(calls)} call(s), recorded "
            f"{_ms(recorded / len(calls))} -> {_ms(per_call)} ms/call on the original tools",
            label,
        )
    recorded_e2e = traj.e2e or sum(o.naive_time for o in traj.tools)
    en = summarize([max(0.0, recorded_e2e + delta)])
    return {
        "cmd": "optimize",
        "agent": (traj.meta or {}).get("agent"),
        "replay_mode": "otel-dump",
        "replay": "naive",
        "optimized_tools": False,
        "e2e_source": {"reference": "projected"},
        "e2e_recorded": recorded_e2e,
        "reference_impl": "naive",
        "candidate_impl": None,
        "replay_contract": {
            "mode": "otel-dump",
            "valid": True,
            "tool_calls_expected": len(traj.tools),
        },
        "e2e": {"reference": en},
        "e2e_naive": en,  # legacy alias (one release)
        "e2e_speedup": None,
        "per_tool": per_tool,
        "parity": {},
        "parity_all_pass": None,
        "valid": True,
    }


register_replay_mode("deterministic", _deterministic_replay)
register_replay_mode("llm-only", _llm_only_replay)
register_replay_mode("otel-dump", _otel_dump_replay)
