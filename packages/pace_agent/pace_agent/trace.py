# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""Capture once, re-time anywhere.

``pace-agent profile --trace`` records a run exactly like ``profile`` and additionally keeps every
model request next to its recorded response. ``pace-agent replay --scope llm,tools`` takes that
trace to another platform and re-times both halves of the run there (``--scope llm``: the model
half alone), without letting the agent take a different path:

- the model half: every recorded request is sent unchanged and in recorded order to the
  platform's endpoint (the platform serves the same model, tokenizer and chat template), with
  the decode length pinned to the recorded output, and each call is timed (time to first token,
  decode rate, latency);
- the CPU half: the trajectory's own replay mode re-times the recorded CPU work on this host,
  exactly as ``optimize`` does (op-replay for tool agents, page-snapshot observe A/B for
  browser agents).

The agent's actions always come from the recording, so every platform runs the identical
workload; ``workload_digest`` fingerprints it so two replay reports can be checked for that.
"""

import glob
import hashlib
import importlib.util
import json
import os
import re
import shutil
import statistics
import time
from urllib.parse import urlparse

from pace_agent.config import SCHEMA_VERSION
from pace_agent.env import capture_env
from pace_agent.errors import TraceNotReplayable
from pace_agent.llm.client import LLMClient
from pace_agent.optimize import _resolve_replay_mode, _tool_paths
from pace_agent.profile.profiler import import_agent
from pace_agent.progress import say
from pace_agent.replay import Trajectory
from pace_agent.replay.modes import get_replay_mode
from pace_agent.report.render import render
from pace_agent.sandbox import pooled_summary, replay_summary
from pace_agent.stats import summarize

MANIFEST = "trace_manifest.json"
DECODE_POLICIES = ("fixed", "capped")
# `profile --trace` keeps a copy of a file-based agent's source here, inside the trace
AGENT_DIR = "agent"
# repetitions per page snapshot when `profile --trace` times observation on the capture host;
# the same as `replay`'s default --repeat, so both hosts are timed the same way
CAPTURE_OBSERVE_REPS = 10
# fewest generated tokens a call's own decode rate is measured from, to project it to the
# recorded output length when the platform generated a different number of tokens
MIN_DECODE_TOKENS = 8


def _digest(obj):
    blob = json.dumps(obj, sort_keys=True, default=str, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8", "replace")).hexdigest()[:16]


def _read_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _comparable(resp):
    """A response in the form two platforms are compared on: a completion's text; for a
    tool-calling turn its content plus each tool call's name and canonical arguments, in order.
    Call ids are server-assigned, so they are left out."""
    if isinstance(resp, dict):
        return {
            "content": resp.get("content") or "",
            "tool_calls": [
                {
                    "name": call.get("name"),
                    "arguments": _canonical_arguments(call.get("arguments")),
                }
                for call in resp.get("tool_calls") or []
            ],
        }
    return resp if isinstance(resp, str) else str(resp or "")


def _canonical_arguments(raw):
    """Tool-call arguments as sorted, compact JSON, so key order and whitespace are not a
    difference; arguments that are not JSON are compared as their stripped text."""
    if isinstance(raw, (dict, list)):
        obj = raw
    else:
        try:
            obj = json.loads(raw) if raw else {}
        except (TypeError, ValueError):
            return str(raw).strip()
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _platform_comparable(recorded, live):
    """The platform's response in the recorded response's form, or None when it cannot be
    compared: a tool-calling turn needs the tool calls the platform returned."""
    if isinstance(recorded, dict):
        calls = live.get("tool_calls")
        if calls is None:
            return None
        return _comparable({"content": live.get("text"), "tool_calls": calls})
    return live.get("text") or ""


def _agreement(platform, recorded):
    """How much of the recorded response the platform reproduced before its first difference
    (1.0 when identical), over a completion's text or a tool-calling turn's canonical form.
    """
    if platform is None:
        return None
    a, b = (
        x if isinstance(x, str) else json.dumps(x, sort_keys=True, ensure_ascii=False)
        for x in (platform, recorded)
    )
    return _common_prefix(a, b) / len(b) if b else None


def _match_counts(calls):
    return {
        "identical": sum(c["response_match"] is True for c in calls),
        "n": len(calls),
        "unavailable": sum(c["response_match"] is None for c in calls),
    }


def workload_digest(traj):
    """Fingerprint of what a replay runs: every request, every recorded response and the
    recorded CPU work, in order. A platform cannot change it, so equal digests in two replay
    reports mean the two platforms ran the identical workload."""
    return _digest(
        {
            "requests": [_digest(r.get("messages")) for r in traj.llm_requests],
            "responses": [_digest(r) for r in traj.llm_tape],
            "tools": [t.op for t in traj.tools],
            "snapshots": [_digest(s) for s in traj.meta.get("snapshots") or []],
        }
    )


def task_dirs(trace_dir):
    """The trajectory directories of a trace: the trace itself, or one ``query_<i>/`` per
    task (a task that failed during capture has no trajectory and is left out)."""
    from pace_agent.replay.trajectory import has_trajectory

    if has_trajectory(trace_dir):
        return [trace_dir]
    dirs = sorted(
        glob.glob(os.path.join(trace_dir, "query_*")),
        key=lambda p: int(os.path.basename(p).rsplit("_", 1)[-1]),
    )
    return [d for d in dirs if has_trajectory(d)]


def _task_name(trace_dir, task_dir):
    rel = os.path.relpath(task_dir, trace_dir)
    return "trace" if rel == "." else rel


def _is_file_agent(spec):
    """Whether an agent spec names a source file (as ``pace-agent profile`` resolves it,
    recorded by absolute path) rather than an importable module."""
    return spec.endswith(".py") or "/" in spec or "\\" in spec or os.path.isfile(spec)


def _carried_agent(trace_dir, spec):
    return os.path.join(trace_dir, AGENT_DIR, os.path.basename(spec))


def _carry_agent(trace_dir, spec):
    """Keep a copy of a file-based agent's source in the trace, so the trace still replays on
    a host without the capture's checkout. Returns ``{recorded path: copy, relative}``.
    """
    if not spec or not _is_file_agent(spec) or not os.path.isfile(spec):
        return {}
    copy = _carried_agent(trace_dir, spec)
    if not os.path.exists(copy):
        os.makedirs(os.path.dirname(copy), exist_ok=True)
        shutil.copy2(spec, copy)
    return {spec: os.path.relpath(copy, trace_dir)}


def _agent_on_this_host(spec):
    if not spec:
        return None
    if _is_file_agent(spec):
        return os.path.abspath(spec) if os.path.isfile(spec) else None
    from pace_agent.bench.registry import resolve

    spec = resolve(spec) or spec  # a benchmark recorded under an older module path
    try:
        return spec if importlib.util.find_spec(spec) is not None else None
    except (ImportError, ValueError):
        return None


def _needs_agent(traj):
    """Whether replaying the trajectory's CPU half re-imports its agent: op-replay does,
    browser-snapshot replay does not."""
    return _resolve_replay_mode(traj) == "deterministic"


def agent_on_this_host(traj, trace_dir, override=None):
    """The agent to import on this host, or None: ``override``, else the recorded module or
    file, else the copy of a file-based agent carried in the trace's ``agent/``. A dump file
    (``.duckdb``) stands for the directory it sits in."""
    spec = traj.meta.get("agent")
    candidates = [override] if override else [spec]
    if not override and spec and _is_file_agent(spec):
        root = os.path.dirname(trace_dir) if os.path.isfile(trace_dir) else trace_dir
        candidates.append(_carried_agent(root, spec))
    return next((a for a in map(_agent_on_this_host, candidates) if a), None)


def resolve_agent(traj, trace_dir, override=None):
    """The agent the CPU half re-imports on this host, imported once here to prove it loads.

    ``override`` (a module or a source file) wins; otherwise the recorded module or file, then
    the copy of a file-based agent that ``profile --trace`` keeps in the trace's ``agent/``.
    Raises TraceNotReplayable when none loads — ``replay`` calls this before it sends any
    model request, so a missing source cannot fail the replay after the model was timed.
    """
    spec = traj.meta.get("agent")
    found = agent_on_this_host(traj, trace_dir, override)
    if found is None:
        if override:
            raise TraceNotReplayable(
                f"--agent {override!r} is neither an importable module nor a file on this host"
            )
        raise TraceNotReplayable(
            f"the trace's CPU half re-imports its agent {spec!r}, which is not on this host"
            + (" and has no copy in the trace" if spec and _is_file_agent(spec) else "")
            + "; point at it with --agent <file or module>, or re-time the model half alone "
            "with --scope llm (--no-cpu on the deprecated trace-replay)"
        )
    try:
        import_agent(found)
    except Exception as e:  # noqa: BLE001
        raise TraceNotReplayable(
            f"the trace's agent {found!r} does not import on this host: "
            f"{type(e).__name__}: {e}"
        ) from e
    return found


def measure_capture_observation(trace_dir, reps=CAPTURE_OBSERVE_REPS):
    """Time the page observation of every browser-snapshot task in the trace on this host —
    the capture host, when ``profile --trace`` calls it — exactly as ``replay`` times it on a
    target host (frozen snapshots, naive and PACE, ``reps`` each). Returns ``{task: baseline}``
    for :func:`write_manifest`; a replay on another host substitutes its own observation cost
    for this one (see :func:`compose_e2e`)."""
    from pace_agent.replay.browser_snapshot import replay_observe  # imports selenium

    baselines = {}
    for d in task_dirs(trace_dir):
        traj = Trajectory.load(d)
        if _resolve_replay_mode(traj) != "browser-snapshot":
            continue
        name = _task_name(trace_dir, d)
        ab = replay_observe(traj.meta.get("snapshots") or [], reps=reps, label=name)
        baselines[name] = {
            "n_snapshots": ab.get("n_snapshots"),
            "reps": ab.get("reps"),
            "naive_ms_median": _median(ab.get("observe_naive_ms")),
            "pace_ms_median": _median(ab.get("observe_pace_ms")),
            "parity_all": ab.get("observe_parity_all"),
        }
    return baselines


def write_manifest(trace_dir, capture_observe=None):
    """Describe a generated trace — what it can replay and where it was captured — in
    ``trace_manifest.json``, so the directory explains itself once copied to another host.
    ``capture_observe`` (from :func:`measure_capture_observation`) is the capture host's page
    observation per browser task; when not given, the baselines already in the manifest stay.
    """
    previous = {
        t.get("task"): t.get("capture_observe")
        for t in (_read_json(os.path.join(trace_dir, MANIFEST)) or {}).get("tasks", [])
    }
    tasks, agent_copies = [], {}
    for d in task_dirs(trace_dir):
        traj = Trajectory.load(d)
        char = traj.meta.get("characterization") or {}
        agent_copies.update(_carry_agent(trace_dir, traj.meta.get("agent")))
        name = _task_name(trace_dir, d)
        tasks.append(
            {
                "task": name,
                "query": (traj.meta.get("task") or {}).get("query"),
                "agent": traj.meta.get("agent"),
                "replay_mode": _resolve_replay_mode(traj),
                "capture_observe": (capture_observe or {}).get(name)
                or previous.get(name),
                "llm_calls": len(traj.llm_tape),
                "llm_requests": len(traj.llm_requests),
                "tool_calls": len(traj.tools),
                "snapshots": len(traj.meta.get("snapshots") or []),
                "recorded_e2e_s": traj.e2e,
                "recorded_llm_s": traj.llm_time,
                "workload_digest": workload_digest(traj),
                "characterization": {
                    k: char[k]
                    for k in (
                        "n_runs",
                        "n_distinct_paths",
                        "modal_share",
                        "stability",
                        "verdict",
                        "selected_run",
                        "selected_path_digest",
                        "applied",
                    )
                    if k in char
                }
                or None,
            }
        )
    cfg = _read_json(os.path.join(trace_dir, "config.json")) or {}
    llm = cfg.get("llm") or cfg.get("llm_backend") or {}
    manifest = {
        "cmd": "trace-generate",
        "schema_version": SCHEMA_VERSION,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "n_tasks": len(tasks),
        # every recorded response has its request, so the model half can be re-timed
        "replayable": bool(tasks)
        and all(t["llm_requests"] == t["llm_calls"] for t in tasks),
        # what every `replay --scope llm` of this trace reports as its workload digest
        "workload_digest": trace_digest([t["workload_digest"] for t in tasks]),
        # file-based agents' sources carried in the trace: {recorded path: copy in the trace}
        "agent_copies": agent_copies,
        "capture": {
            "endpoint": llm.get("endpoint") or llm.get("base_url"),
            "model": llm.get("model"),
            "extra_body": llm.get("extra_body"),
            "env": _read_json(os.path.join(trace_dir, "env.json")),
        },
        "tasks": tasks,
    }
    with open(os.path.join(trace_dir, MANIFEST), "w") as f:
        json.dump(manifest, f, indent=2, default=str)
    return manifest


def _require_requests(task_dir, traj):
    if len(traj.llm_requests) != len(traj.llm_tape):
        raise TraceNotReplayable(
            f"{task_dir}: the trajectory carries {len(traj.llm_requests)} model request(s) for "
            f"{len(traj.llm_tape)} recorded response(s). A `profile` recording keeps only the "
            "responses; record the run with `pace-agent profile --trace` (formerly "
            "`trace-generate`) to re-time the model."
        )


def _require_routable(task_dir, traj, llm):
    """Reject a trace with calls routed to another endpoint (e.g. a local vision server)
    before any request is sent: the platform under test has no such endpoint, and sending
    those calls to its planner model would time a different workload."""
    targets = {r.get("target") for r in traj.llm_requests if r.get("target")}
    missing = sorted(t for t in targets if t not in getattr(llm, "_targets", {}))
    if missing:
        raise TraceNotReplayable(
            f"{task_dir}: the trajectory has model calls routed to {', '.join(missing)}, "
            "which this replay platform does not provide. Split-model traces cannot be "
            "re-timed on a single endpoint; record the run without the split routing."
        )


def _platform_label(llm):
    return urlparse(llm.endpoint or "").netloc or llm.model or "platform"


def _slug(label):
    return re.sub(r"[^A-Za-z0-9._-]+", "-", str(label)).strip("-") or "platform"


def _write_replay(trace_dir, label, report):
    """Write ``report`` to a new ``replay_<platform>_<timestamp>.json`` in ``trace_dir``.
    Two replays with the same label in the same second must not share a name: the first
    ``open("w")`` would otherwise overwrite the first file and drop its row from the report.
    ``O_EXCL`` creates the file or fails; a colliding name gets ``_1``, ``_2``, … until one
    is free.
    """
    stamp = time.strftime("%Y%m%d_%H%M%S")
    base = os.path.join(trace_dir, f"replay_{_slug(label)}_{stamp}")
    n = 0
    while True:
        path = f"{base}.json" if n == 0 else f"{base}_{n}.json"
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            n += 1
            continue
        with os.fdopen(fd, "w") as f:
            json.dump(report, f, indent=2, default=str)
        return path


def replay(
    trace_dir,
    cfg,
    platform=None,
    num_runs=10,
    impl="pace",
    decode="fixed",
    cpu=True,
    warmup=1,
    agent=None,
    tools_replay=None,
    optimized_tools=True,
    sandbox=False,
):
    """Re-time the trace in ``trace_dir`` on this platform — the model half against
    ``cfg.llm``, the CPU half on this host — and write ``replay_<platform>_<timestamp>.json``
    into the trace (``report.md`` is refreshed with a row per replayed platform). ``agent``
    points the CPU half at this host's copy of the trace's agent (see :func:`resolve_agent`).
    ``tools_replay`` picks the CPU half's replayed paths as ``optimize``'s ``replay`` does;
    ``optimized_tools=False`` re-times the original tools only. ``sandbox`` runs the recorded
    sandbox calls again in an op-replayed CPU half; a browser trace's keeps their recorded time.
    """
    if decode not in DECODE_POLICIES:
        raise ValueError(f"decode must be one of {DECODE_POLICIES}, got {decode!r}")
    tools_replay = _tool_paths(tools_replay, optimized_tools)
    dirs = task_dirs(trace_dir)
    if not dirs:
        raise TraceNotReplayable(
            f"no trajectory in {trace_dir} (record one with `pace-agent profile --trace`)"
        )
    trajs = [(d, Trajectory.load(d)) for d in dirs]
    for d, traj in trajs:
        _require_requests(d, traj)
    # before any model request: an op-replayed CPU half needs its agent on this host
    agents = {
        d: resolve_agent(traj, trace_dir, agent) if cpu and _needs_agent(traj) else None
        for d, traj in trajs
    }

    manifest = _read_json(os.path.join(trace_dir, MANIFEST)) or {}
    baselines = {
        t.get("task"): t.get("capture_observe") for t in manifest.get("tasks", [])
    }

    llm = LLMClient.from_config(cfg.llm)
    for d, traj in trajs:
        _require_routable(d, traj, llm)
    label = platform or _platform_label(llm)
    say(
        "replay",
        f"{len(trajs)} task(s) on '{label}': model {llm.model!r} at {llm.endpoint}, "
        f"decode {decode}, CPU half {'on' if cpu else 'off'}",
    )
    for _ in range(max(0, int(warmup))):
        # an unrelated prompt: a warmup must not seed the prefix cache with the first request
        llm.retime({"messages": [{"role": "user", "content": "Say OK."}]}, max_tokens=8)

    tasks, sandbox_entries = [], []
    for i, (d, traj) in enumerate(trajs):
        tlabel = f"{i + 1}/{len(trajs)}"
        model = retime_llm(traj, llm, decode=decode, label=tlabel)
        rep = (
            _cpu_replay(
                traj,
                d,
                impl,
                num_runs,
                tlabel,
                agents[d],
                replay=tools_replay,
                optimized_tools=optimized_tools,
                sandbox=sandbox,
            )
            if cpu
            else None
        )
        name = _task_name(trace_dir, d)
        tasks.append(
            {
                "task": name,
                "query": (traj.meta.get("task") or {}).get("query"),
                "agent": agents[d],
                "workload_digest": workload_digest(traj),
                "llm": model,
                "cpu": rep,
                "e2e": compose_e2e(traj, model, rep, baselines.get(name)),
            }
        )
        # a CPU half that did not run the sandbox again keeps its recorded time
        entry = (rep or {}).get("sandbox") or replay_summary(traj)
        if sandbox and entry and not entry.get("rerun"):
            entry = {**entry, "requested": True}
        sandbox_entries.append(entry)

    report = {
        "cmd": "trace-replay",
        "scope": _scope_label(cpu, optimized_tools, sandbox),
        "optimized_tools": bool(optimized_tools) if cpu else None,
        "platform": {
            "label": label,
            "endpoint": llm.endpoint,
            "model": llm.model,
            "extra_body": llm.extra_body,
            "decode": decode,
            "cpu_replayed": bool(cpu),
            "env": capture_env(),
        },
        "capture": manifest.get("capture"),
        "aggregate": _aggregate(tasks),
        "tasks": tasks,
    }
    pooled = pooled_summary(sandbox_entries)
    if pooled:
        report["sandbox"] = pooled
    path = _write_replay(trace_dir, label, report)
    if os.path.exists(os.path.join(trace_dir, "result.json")):
        render(trace_dir)
    report["path"] = path
    return report


def _scope_label(cpu, optimized_tools, sandbox):
    """What a trace replay re-timed, as ``replay --scope`` names it. A sandbox replay with the
    optimized tools off re-times the original tools only to run the sandbox, so it is
    ``llm,sandbox`` (the same replay as ``llm,tools,sandbox --optimized-tools off``)."""
    if not cpu:
        return "llm"
    if not sandbox:
        return "llm,tools"
    return "llm,tools,sandbox" if optimized_tools else "llm,sandbox"


def retime_llm(traj, llm, decode="fixed", label=None):
    """Send every recorded request of ``traj`` to ``llm`` in recorded order and time it.

    The recorded responses still drive the run; the platform's own responses are only compared
    with them (a different platform may legitimately produce a different token), never acted
    on. ``decode="fixed"`` asks the server for exactly the recorded output length, so both
    platforms generate the same number of tokens; ``"capped"`` only caps it. Each call's
    ``normalized_s`` is its time for the recorded output length (see :func:`_normalize`), or
    None when that cannot be measured — never the time of a shorter or unknown workload.
    """
    calls = []
    n = len(traj.llm_requests)
    for i, (req, recorded) in enumerate(zip(traj.llm_requests, traj.llm_tape)):
        rec_out = (req.get("usage") or {}).get("completion")
        cap = rec_out or (req.get("params") or {}).get("max_tokens")
        live = llm.retime(
            req,
            max_tokens=cap,
            min_tokens=_pinned_min(req, rec_out) if decode == "fixed" else None,
        )
        row = _call_row(i, req, recorded, live, rec_out)
        calls.append(row)
        p = row["platform"]
        out = p["completion_tokens"]
        say(
            "replay",
            f"model call {i + 1}/{n}: {row['prompt_tokens']} prompt tok, "
            f"TTFT {_s(p['ttft_s'])}, {'?' if out is None else out} out tok, "
            f"{_s(p['latency_s'])} (recorded {_s(row['recorded']['latency_s'])})"
            + {
                True: "",
                False: " · response differs from recording",
                None: " · response not comparable with recording",
            }[row["response_match"]]
            + (
                f" · NO normalized time: {row['normalization_note']}"
                if row["normalized_s"] is None
                else ""
            ),
            label,
        )
    return _llm_summary(calls, decode)


def _pinned_min(req, rec_out):
    """``min_tokens`` that reproduces the recorded output length. A recording that stopped on
    its own counted its stop token, so the stop token must still be allowed at that position;
    one that ran into ``max_tokens`` had no stop token to leave room for."""
    if not rec_out:
        return None
    limit = (req.get("params") or {}).get("max_tokens")
    return rec_out - 1 if limit is None or rec_out < limit else rec_out


def _common_prefix(a, b):
    return next(
        (i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b))
    )


def _s(x):
    return f"{x:.2f}s" if isinstance(x, (int, float)) else "n/a"


def _normalize(rec_out, out, ttft, tpot, latency):
    """The call's time for the recorded output length, as ``(kind, seconds, note)``:

    - ``exact`` — the server reported generating the recorded number of tokens: its latency;
    - ``projected`` — it generated a different number, but at least ``MIN_DECODE_TOKENS``, so
      its own decode rate is measured: time to first token plus that rate over the recorded
      length;
    - ``unavailable`` (seconds None) — too few tokens to measure a decode rate, or an output
      length the server or the recording did not report. A shorter or unknown workload is never
      passed off as the recorded one.
    """
    if rec_out is None:
        return "unavailable", None, "the recording has no output token count"
    if out is None:
        return "unavailable", None, "the server reported no output token count"
    if out == rec_out:
        return "exact", latency, None
    if tpot is None or out < MIN_DECODE_TOKENS:
        return (
            "unavailable",
            None,
            f"{out} of {rec_out} recorded output token(s) generated, too few to measure a "
            f"decode rate (needs {MIN_DECODE_TOKENS})",
        )
    return (
        "projected",
        ttft + tpot * (rec_out - 1),
        f"projected from {out} of {rec_out} recorded output tokens at this call's decode rate",
    )


def _call_row(i, req, recorded, live, rec_out):
    usage = live.get("usage") or {}
    rec_usage = req.get("usage") or {}
    prompt = usage.get("prompt") or rec_usage.get("prompt")
    # only a server-reported count measures the output length; a streamed chunk can carry
    # several tokens, so the chunk count is kept for reference but never used as one
    out = usage.get("completion")
    ttft, latency = live.get("ttft_s"), live["latency_s"]
    decode_s = latency - ttft if ttft is not None else None
    tpot = decode_s / (out - 1) if decode_s is not None and out and out > 1 else None
    kind, normalized, note = _normalize(rec_out, out, ttft, tpot, latency)
    rec_cmp, plat_cmp = _comparable(recorded), _platform_comparable(recorded, live)
    return {
        "call": i,
        "kind": req.get("kind"),
        "request_digest": _digest(req.get("messages")),
        "recorded_response_digest": _digest(rec_cmp),
        "platform_response_digest": None if plat_cmp is None else _digest(plat_cmp),
        # None when the platform's response cannot be compared with the recording
        "response_match": None if plat_cmp is None else plat_cmp == rec_cmp,
        "response_agreement": _agreement(plat_cmp, rec_cmp),
        "prompt_tokens": prompt,
        "recorded": {
            "latency_s": req.get("latency_s"),
            "completion_tokens": rec_out,
            "cached_tokens": rec_usage.get("cached"),
        },
        "platform": {
            "latency_s": latency,
            "ttft_s": ttft,
            "completion_tokens": out,
            "chunks": live.get("chunks"),
            "cached_tokens": usage.get("cached"),
            "tpot_s": tpot,
            # prompt tokens over time to first token: includes queueing and benefits from a
            # warm prefix cache, as the live run did
            "prefill_tok_s": prompt / ttft if prompt and ttft else None,
            "decode_tok_s": 1.0 / tpot if tpot else None,
        },
        "normalization": kind,
        "normalization_note": note,
        "normalized_s": normalized,
    }


def _llm_summary(calls, decode):
    def col(key):
        return [c["platform"][key] for c in calls if c["platform"][key] is not None]

    def tokens(side):
        vals = [c[side]["completion_tokens"] for c in calls]
        return sum(vals) if all(v is not None for v in vals) else None

    recorded_s = sum(c["recorded"]["latency_s"] or 0.0 for c in calls)
    unnormalized = [c for c in calls if c["normalized_s"] is None]
    # one call without a time for its recorded length leaves the task's model time unknown
    normalized_s = None if unnormalized else sum(c["normalized_s"] for c in calls)
    return {
        "n_calls": len(calls),
        "decode": decode,
        "recorded_s": recorded_s,
        "platform_s": sum(c["platform"]["latency_s"] for c in calls),
        "normalized_s": normalized_s,
        "valid": not unnormalized,
        "n_projected": sum(c["normalization"] == "projected" for c in calls),
        "unnormalized": [
            {"call": c["call"], "reason": c["normalization_note"]} for c in unnormalized
        ],
        "speedup_vs_recorded": recorded_s / normalized_s if normalized_s else None,
        "ttft_s": summarize(col("ttft_s")),
        "prefill_tok_s": summarize(col("prefill_tok_s")),
        "decode_tok_s": summarize(col("decode_tok_s")),
        "prompt_tokens_total": sum(c["prompt_tokens"] or 0 for c in calls),
        "completion_tokens": {
            "recorded": tokens("recorded"),
            "platform": tokens("platform"),
        },
        "n_token_mismatch": sum(
            1
            for c in calls
            if c["recorded"]["completion_tokens"]
            and c["platform"]["completion_tokens"] != c["recorded"]["completion_tokens"]
        ),
        "response_match": _match_counts(calls),
        "response_agreement_median": _median_or_none(
            [c["response_agreement"] for c in calls]
        ),
        "calls": calls,
    }


def _median_or_none(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def _cpu_replay(
    traj,
    task_dir,
    impl,
    num_runs,
    label,
    agent=None,
    replay=None,
    optimized_tools=True,
    sandbox=False,
):
    """The CPU half, through the trajectory's own replay mode (as ``optimize`` runs it);
    ``agent`` is where :func:`resolve_agent` found the agent on this host. ``replay``,
    ``optimized_tools`` and ``sandbox`` choose what is replayed, as for ``optimize``."""
    if agent is not None:
        # in memory only: the replay mode imports — and source-checks — this host's copy
        traj.meta["agent"] = agent
    mode = _resolve_replay_mode(traj)
    say(
        "replay",
        f"CPU half: {mode} replay x{num_runs} on this host"
        + ("" if optimized_tools else ", original tools only")
        + (", sandbox run again" if sandbox else ""),
        label,
    )
    opts = {"impl": impl, "num_runs": num_runs, "label": label}
    if replay is not None:
        opts["replay"] = replay
    if not optimized_tools:
        opts["optimized_tools"] = False
    if sandbox:
        opts["sandbox"] = True
        if mode in ("browser-snapshot", "llm-only"):
            # these replays do not run the agent, so its sandbox calls cannot run again
            say(
                "replay",
                f"sandbox: a {mode} CPU half keeps the recorded sandbox time; replay the "
                "run with --scope sandbox (no llm) to run the sandbox again",
                label,
            )
    rep = get_replay_mode(mode)(traj, task_dir, opts)
    rep.pop("cmd", None)
    return rep


def _median(x):
    return x.get("median") if isinstance(x, dict) else x


def _cpu_candidate_valid(rep):
    if rep.get("replay_mode") == "browser-snapshot":
        return bool(rep.get("observe_parity_all"))
    return bool(rep.get("valid"))


def compose_e2e(traj, model, cpu=None, capture_observe=None):
    """The run's end-to-end time on this platform: this platform's model time plus the run's
    non-model work, with the CPU part re-measured on this host where it was replayed
    (``reference_s`` under the reference tier, ``candidate_s`` under the candidate tier when
    that replay validated). ``basis`` says where each part was measured and which parts are
    capture estimates. A browser replay with the capture host's observation baseline
    (``capture_observe``) substitutes this host's observation cost for the captured one (see
    :func:`_browser_e2e`). Without a model time for the recorded output length, or when the CPU
    reference replay did not complete (a diverged op-replay), there is no end to end either:
    every time is None and ``valid`` is False. Candidate coverage or parity failures still
    leave a reference and do not invalidate it.
    """
    out = {
        "recorded_s": float(traj.e2e or 0.0),
        "recorded_llm_s": float(traj.llm_time or 0.0),
    }
    if model["normalized_s"] is None:
        return _invalid_e2e(out, _unnormalized_reason(model))
    llm_here = float(model["normalized_s"])
    if _cpu_reference_failed(cpu):
        return _invalid_e2e(out, _cpu_failed_reason(cpu), llm_s=llm_here)
    browser = bool(cpu) and cpu.get("replay_mode") == "browser-snapshot"
    if browser and capture_observe:
        ref, cand, breakdown, basis = _browser_e2e(traj, llm_here, cpu, capture_observe)
    else:
        ref, cand, breakdown, basis = _recorded_e2e(traj, llm_here, cpu, browser)
    out.update(
        llm_s=llm_here,
        reference_s=ref,
        candidate_s=cand,
        breakdown_s=breakdown,
        basis=basis,
        model_share=llm_here / ref if ref else None,
        speedup=ref / cand if cand else None,
        valid=True,
    )
    return out


def _cpu_reference_failed(cpu):
    """Whether the CPU half produced no reference end-to-end on this host.

    A diverged op-replay reports ``replay_contract.valid is False`` and omits ``e2e``; using
    the capture's ``traj.e2e`` as a stand-in would mark the replay valid. Candidate-only
    coverage or parity failures keep a valid contract and a reference, and are not this.
    """
    if cpu is None:
        return False
    if (cpu.get("replay_contract") or {}).get("valid") is False:
        return True
    # a sandbox call that failed when run again shortened the reference it timed
    if (cpu.get("sandbox") or {}).get("error"):
        return True
    return cpu.get("replay_mode") == "deterministic" and not (cpu.get("e2e") or {}).get(
        "reference"
    )


def _cpu_failed_reason(cpu):
    return (
        cpu.get("invalid_reason")
        or (cpu.get("replay_contract") or {}).get("divergence")
        or "CPU reference replay did not complete"
    )


def _invalid_e2e(out, reason, llm_s=None):
    out.update(
        llm_s=llm_s,
        reference_s=None,
        candidate_s=None,
        breakdown_s=None,
        model_share=None,
        speedup=None,
        valid=False,
        invalid_reason=reason,
    )
    return out


def _recorded_e2e(traj, llm_here, cpu, browser):
    """The end to end the CPU half replayed on this host (the recorded one when it was not
    replayed) with its model time swapped for this platform's, as ``(reference, candidate,
    breakdown, basis)``."""
    base = (cpu or {}).get("e2e") or {}
    delta = llm_here - float(traj.llm_time or 0.0)
    ref = _median(base.get("reference"))
    ref = max(0.0, (float(traj.e2e or 0.0) if ref is None else ref) + delta)
    cand = _median(base.get("candidate")) if cpu and _cpu_candidate_valid(cpu) else None
    cand = max(0.0, cand + delta) if cand is not None else None
    parts = base.get("breakdown_s") or {"non_model": max(0.0, ref - llm_here)}
    breakdown = {"llm_model": llm_here}
    breakdown.update((k, v) for k, v in parts.items() if k != "llm_model")
    if cpu is None:
        basis = {
            "llm_model": "this platform",
            "estimates": {
                "non_model": "recorded on the capture host (no CPU half replayed)"
            },
        }
    elif browser:
        basis = {
            "llm_model": "this platform",
            "observe": "capture host",
            "note": "the trace has no capture-host observation baseline, so the recorded "
            "non-model time, observation included, stays in the end to end",
        }
    else:
        rerun = ((cpu or {}).get("sandbox") or {}).get("rerun")
        basis = {
            "llm_model": "this platform",
            "cpu": "this host",
            "note": (
                "side-effecting ops keep their recorded time, except the sandbox calls, "
                "run again on this host"
                if rerun
                else "side-effecting ops are never re-executed and keep their recorded time"
            ),
        }
    return ref, cand, breakdown, basis


def _browser_e2e(traj, llm_here, rep, baseline):
    """A browser replay's end to end on this host, as ``(reference, candidate, breakdown,
    basis)``: this platform's model time, this host's page observation (naive, or the candidate
    tier) on the recorded snapshots, and the rest of the recorded non-model time — page loads,
    typing, scrolling, which cannot be replayed — estimated as the recorded non-model time minus
    the capture host's observation of the same snapshots, timed the same way
    (:func:`measure_capture_observation`)."""
    n = rep.get("n_snapshots") or 0
    here_naive = n * (_median(rep.get("observe_naive_ms")) or 0.0) / 1e3
    here_pace = n * (_median(rep.get("observe_pace_ms")) or 0.0) / 1e3
    captured = (baseline.get("n_snapshots") or 0) * (
        baseline.get("naive_ms_median") or 0.0
    )
    non_model = max(0.0, float(traj.e2e or 0.0) - float(traj.llm_time or 0.0))
    other = max(0.0, non_model - captured / 1e3)
    ref = llm_here + here_naive + other
    cand = llm_here + here_pace + other if _cpu_candidate_valid(rep) else None
    breakdown = {
        "llm_model": llm_here,
        "observe_naive": here_naive,
        "observe_pace": here_pace,
        "other_browser": other,
    }
    basis = {
        "llm_model": "this platform",
        "observe": "this host",
        "estimates": {
            "other_browser": "recorded on the capture host: its non-model time minus its "
            "page observation (live page loads, typing and scrolling cannot be replayed)"
        },
    }
    return ref, cand, breakdown, basis


def _unnormalized_reason(model):
    calls = "; ".join(
        f"call {u['call'] + 1}: {u['reason']}" for u in model["unnormalized"]
    )
    return (
        f"{len(model['unnormalized'])} of {model['n_calls']} model call(s) have no time for "
        f"the recorded output length ({calls})"
    )


def _aggregate(tasks):
    calls = [c for t in tasks for c in t["llm"]["calls"]]

    def pooled(key):
        vals = [c["platform"][key] for c in calls if c["platform"][key] is not None]
        return statistics.median(vals) if vals else None

    invalid = [t for t in tasks if not t["e2e"]["valid"]]
    llm_here = ref = cand = None
    if not invalid:
        llm_here = sum(t["llm"]["normalized_s"] for t in tasks)
        ref = sum(t["e2e"]["reference_s"] for t in tasks)
        cands = [t["e2e"]["candidate_s"] for t in tasks]
        cand = sum(cands) if cands and all(c is not None for c in cands) else None
    agg = {
        "n_tasks": len(tasks),
        "llm_calls": len(calls),
        "llm_recorded_s": sum(t["llm"]["recorded_s"] for t in tasks),
        "llm_platform_s": llm_here,
        "ttft_median_s": pooled("ttft_s"),
        "prefill_tok_s_median": pooled("prefill_tok_s"),
        "decode_tok_s_median": pooled("decode_tok_s"),
        "e2e_recorded_s": sum(t["e2e"]["recorded_s"] for t in tasks),
        "e2e_reference_s": ref,
        "e2e_candidate_s": cand,
        "model_share": llm_here / ref if llm_here is not None and ref else None,
        "response_match": _match_counts(calls),
        "response_agreement_median": _median_or_none(
            [c["response_agreement"] for c in calls]
        ),
        "workload_digest": trace_digest([t["workload_digest"] for t in tasks]),
        "valid": not invalid,
    }
    if invalid:
        agg["invalid_reason"] = "; ".join(
            f"{t['task']}: {t['e2e']['invalid_reason']}" for t in invalid
        )
    return agg


def trace_digest(task_digests):
    """The whole trace's fingerprint, over its tasks' ``workload_digest``s in order."""
    return _digest(list(task_digests))
