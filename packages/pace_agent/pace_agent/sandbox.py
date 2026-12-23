# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************
"""Sandbox calls: recording them, and running them again in a replay.

An executor here is anything with ``execute_sync(ExecutionRequest) -> ExecutionResult`` and
``async execute(ExecutionRequest)`` (:mod:`nsjail_agent`'s ``CodeExecutor`` and
``LocalExecutor``). ``recorded_executor`` returns a drop-in executor for the nsjail tool
adapters whose every execution is the sandbox op ``name``: the request and the result are
recorded as JSON, and a replay hands the agent the recorded result. ``nsjail_agent`` itself
does not depend on PACE Agent.

A replay normally keeps a sandbox call's recorded output and time. Inside ``rerunning()``
(``pace-agent replay --scope sandbox``) the recorded call runs again through ``rerun``,
which times it and notes whether it reproduced the recorded output; the agent is still handed
the recorded output, so the replay stays on the recorded path.
"""

import asyncio
import contextlib
import contextvars
import re
import time

from pace_agent.registry import SANDBOX, TOOLS, get_tool, op

_OPS = set()  # the sandbox op names recorded_executor registered
_ACTIVE = contextvars.ContextVar("pace_agent_sandbox_executor", default=None)
_RERUNS = None  # re-runs noted by the replay that runs the sandbox again


def recorded_executor(executor, name="sandbox_execute"):
    """Wrap ``executor`` so that each execution is recorded as the sandbox op ``name``.

    Wrap the executor the tool adapter calls; for a workspace agent that is its
    ``WorkspaceExecutor``, so the recorded requests run in the agent's workspace. Each
    wrapper runs on its own executor: wrappers sharing a name record into the same op, but
    one never redirects another.
    """
    if name not in TOOLS:
        _register(name)
    elif name not in _OPS:
        raise ValueError(f"op '{name}' is already registered; pass another name")
    return _RecordedExecutor(name, executor)


def _register(name):
    @op(name, sandbox=True)
    def _execute(request):
        from nsjail_agent.models import ExecutionRequest

        executor = _ACTIVE.get()
        if executor is None:
            raise RuntimeError(
                f"sandbox op '{name}' runs only through a recorded_executor wrapper"
            )
        result = executor.execute_sync(ExecutionRequest.model_validate(request))
        return result.model_dump(mode="json")

    _OPS.add(name)


class _RecordedExecutor:
    def __init__(self, name, executor):
        self.name = name
        self._executor = executor

    def execute_sync(self, request):
        from nsjail_agent.models import ExecutionResult

        # the op, and a replay running it again, execute on this wrapper's executor
        token = _ACTIVE.set(self._executor)
        try:
            out = get_tool(self.name).run("naive", request.model_dump(mode="json"))
        finally:
            _ACTIVE.reset(token)
        return ExecutionResult.model_validate(out)

    async def execute(self, request):
        return await asyncio.to_thread(self.execute_sync, request)


@contextlib.contextmanager
def rerunning():
    """Scope of a replay that runs the recorded sandbox calls again; yields the list each
    ``rerun`` appends to. Process-wide, like the browser replay's overrides: parallel
    replays run in separate processes, never threads."""
    global _RERUNS
    prev, _RERUNS = _RERUNS, []
    try:
        yield _RERUNS
    finally:
        _RERUNS = prev


def rerun_active():
    """True inside a replay that runs the recorded sandbox calls again."""
    return _RERUNS is not None


def rerun(name, call, recorded, normalize=None):
    """Run the sandbox call ``call()`` again for the replay: time it and note whether it
    reproduced the ``recorded`` output, compared after ``normalize`` (what the agent did to an
    output before recording it, e.g. truncation). Returns ``(output, seconds)``; a call that
    raises is noted as not reproduced, with its error, and returns no output."""
    error = None
    t = time.perf_counter()
    try:
        out = call()
    except Exception as exc:  # noqa: BLE001 - the replay reports it instead of failing
        out, error = None, f"{type(exc).__name__}: {exc}"[:300]
    seconds = time.perf_counter() - t
    if _RERUNS is not None:
        note = {"op": name, "seconds": seconds, "reproduced": False}
        if error:
            note["error"] = error
        else:
            note["reproduced"] = same_result(
                recorded, normalize(out) if normalize else out
            )
        _RERUNS.append(note)
    return out, seconds


def rerun_op(op, rec):
    """Run the recorded call ``rec`` of a sandbox or workspace op again; returns the seconds
    it took. A sandbox call is checked against its recorded output. A workspace call (a
    download the sandbox code reads) only refills the workspace: nothing to reproduce.
    """
    call = lambda: op.dispatch("naive", *rec.args, **rec.kw)  # noqa: E731
    if op.sandbox:
        return rerun(rec.op, call, rec.output)[1]
    t = time.perf_counter()
    call()
    return time.perf_counter() - t


# what an execution reports about its own timing, which differs on every run
_TIMING_KEYS = frozenset({"wall_time_ms", "cpu_time_ms", "metadata"})
_TIMING_TEXT = re.compile(r"((?:wall|cpu)_time(?:_ms)?\"?\s*[:=]\s*)[\d.]+(?:ms)?")
# what nsjail logs about one execution, which a failed call's output carries: per-run in its
# log lines ("[I][<time>][<pid>] ...") are the time, the pids and the workspace directory
_NSJAIL_LINE = re.compile(r"^\[[A-Z]\]\[\d{4}-\d\d-\d\dT[^\]]*\].*$", re.MULTILINE)
_NSJAIL_RUN = re.compile(
    r"(?<=^\[[A-Z]\]\[)[^\]]*\](?:\[\d+\])?|(?<=pid=)\d+|nsjail_ws_[A-Za-z0-9_]+"
)


def same_result(recorded, replayed):
    """Whether a sandbox call run again reproduced its recorded output: equal once the
    timings an execution reports (wall and CPU time, executor metadata) are dropped, and the
    time, pids and workspace directory in nsjail's log lines are masked."""
    return _untimed(recorded) == _untimed(replayed)


def _unrun(line):
    return _NSJAIL_RUN.sub("#", line.group(0))


def _untimed(value):
    if isinstance(value, dict):
        return {k: _untimed(v) for k, v in value.items() if k not in _TIMING_KEYS}
    if isinstance(value, (list, tuple)):
        return [_untimed(v) for v in value]
    if isinstance(value, str):
        return _NSJAIL_LINE.sub(_unrun, _TIMING_TEXT.sub(r"\1#", value))
    return value


def replay_summary(traj, reruns=None):
    """The ``sandbox`` entry of a replay report, or None for a run with no sandbox work.

    ``reruns`` holds the re-runs noted in each repetition of a replay that ran the sandbox
    again; None when the replay kept the recorded sandbox outputs and times. The recorded time
    covers the sandbox ops and the sandbox time an agent attributed itself (GAIA's tools).
    """
    from pace_agent.stats import summarize

    ops = [t for t in traj.tools if t.bucket == SANDBOX]
    shim = getattr(traj, "shim_buckets", None) or {}
    recorded_s = sum(t.naive_time for t in ops) + float(shim.get(SANDBOX, 0.0))
    if reruns is None:
        if not ops and not recorded_s:
            return None
        out = {"rerun": False, "recorded_s": recorded_s}
        if ops:
            out["calls"] = len(ops)
        return out
    noted = [c for rep in reruns for c in rep]
    out = {
        "rerun": True,
        "recorded_s": recorded_s,
        "calls": len(reruns[0]) if reruns else 0,
        "replayed_s": (
            summarize([sum(c["seconds"] for c in rep) for rep in reruns])
            if noted
            else None
        ),
        "reproduced": sum(1 for c in noted if c["reproduced"]),
        "compared": len(noted),
    }
    error = next((c["error"] for c in noted if c.get("error")), None)
    if error:
        out["error"] = error
    return out


def failed_rerun(*summaries):
    """The first error a sandbox call raised when run again, in any of these replay
    summaries (one per replayed path), or None. A replay with one has not done the work it
    times, so it is invalid."""
    return next((s["error"] for s in summaries if s and s.get("error")), None)


def failed_rerun_reason(error):
    """The ``invalid_reason`` of a replay in which a sandbox call failed when run again."""
    return (
        f"a sandbox call failed when run again ({error}), so the replay did not do the "
        "work it times; no result is claimed"
    )


def pooled_summary(summaries):
    """Several tasks' ``sandbox`` entries pooled into one, or None when none has any; its
    ``replayed_s`` median is the sum of the tasks' medians."""
    rows = [s for s in summaries if s]
    if not rows:
        return None
    out = {
        "rerun": any(s["rerun"] for s in rows),
        "recorded_s": sum(s["recorded_s"] for s in rows),
    }
    calls = [s.get("calls") for s in rows]
    if None not in calls:
        out["calls"] = sum(calls)
    if not out["rerun"] and any(s.get("requested") for s in rows):
        out["requested"] = True
    if out["rerun"]:
        here = [(s.get("replayed_s") or {}).get("median") for s in rows]
        here = [h for h in here if h is not None]
        out["replayed_s"] = {"median": sum(here)} if here else None
        out["reproduced"] = sum(s.get("reproduced", 0) for s in rows)
        out["compared"] = sum(s.get("compared", 0) for s in rows)
        error = next((s["error"] for s in rows if s.get("error")), None)
        if error:
            out["error"] = error
    return out


def describe(summary):
    """A replay's ``sandbox`` entry in one sentence, for the CLI and report.md."""
    s = summary
    what = (
        f"{s['calls']} sandbox call(s)"
        if s.get("calls") is not None
        else "sandbox work"
    )
    recorded = f"recorded {_seconds(s['recorded_s'])}"
    if not s.get("rerun"):
        if s.get("requested"):
            # an llm replay of a run it does not re-run the agent for (e.g. a browser trace)
            return (
                f"{what}: {recorded}, kept from the recording: this replay cannot run "
                "them again; replay the run with --scope sandbox (no llm) to run them"
            )
        return (
            f"{what}: {recorded}, kept from the recording "
            "(add sandbox to --scope to run it again)"
        )
    if not s.get("compared"):
        return "sandbox: the recording has no sandbox call to run again"
    here = (s.get("replayed_s") or {}).get("median") or 0.0
    line = (
        f"{what} run again: {recorded} -> {_seconds(here)} here; {s['reproduced']}/"
        f"{s['compared']} re-run(s) reproduced the recorded output"
    )
    if s.get("error"):
        line += f" (first error: {s['error']})"
    return line


def _seconds(s):
    return f"{s:.2f}s" if s >= 1 else f"{s * 1e3:.1f} ms"
