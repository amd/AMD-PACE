# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""How a benchmark's tool call is recorded and replayed, by the kind of tool it is.

An adapter names the kind of each tool in ``TOOLS`` (a tool it does not list is ``pure``)
and runs every call through :meth:`~pace_agent.bench.adapter.BaseAdapter.call_tool`. An op
declares the same kinds with ``@op(..., kind=...)``.

- ``pure``: runs wherever the agent runs, live and in every replay.
- ``network``: reaches the outside world; a replay serves the output recorded for the call.
- ``sandbox``: runs code in the sandbox, its time in the ``sandbox`` bucket; a replay serves
  the recorded output and keeps the recorded time, and ``--scope sandbox`` runs it again and
  checks that it reproduced.
- ``workspace``: a network call that fills the sandbox workspace (a download the code then
  reads); served from the recording, and run again with the sandbox under ``--scope sandbox``.
"""

from __future__ import annotations

import json
import os
import time

PURE, NETWORK, SANDBOX, WORKSPACE = "pure", "network", "sandbox", "workspace"
KINDS = (PURE, NETWORK, SANDBOX, WORKSPACE)


def check_kind(kind, where):
    if kind not in KINDS:
        raise TypeError(f"{where}: tool kind {kind!r} is not one of {', '.join(KINDS)}")
    return kind


def call_tool(
    name, arguments, call, *, kind=PURE, llm=None, tool_call_id=None, normalize=None
):
    """Run the tool call ``call()`` the way its ``kind`` says. Returns ``(output, note)``,
    ``note`` saying how a replay served the call ("" when it ran as live).

    A sandbox call run again is compared to its recorded output after ``normalize`` (what
    the agent did to an output before recording it, e.g. truncation); the agent still gets
    the recorded output, as it did live.
    """
    from pace_agent.bench.workloads.browser import (
        recorded_tool_output,
        recorded_tool_seconds,
    )
    from pace_agent.sandbox import rerun, rerun_active
    from pace_agent.tracing.session import traced_tool

    if kind in (SANDBOX, WORKSPACE) and rerun_active():
        recorded = recorded_tool_output(tool_call_id)
        if kind == SANDBOX:
            output, _ = rerun(name, lambda: _in_sandbox(call), recorded, normalize)
        else:
            output = call()
        if recorded is None:
            return output, "sandbox replay: run live, nothing recorded for this call"
        return recorded, "sandbox replay: run again, recorded output kept"
    if kind != PURE and _offline_replay():
        if kind == SANDBOX:
            time.sleep(recorded_tool_seconds(tool_call_id))
        recorded = recorded_tool_output(tool_call_id)
        if recorded is None:
            return _not_run(name), "replay: nothing recorded for this call, not run"
        return recorded, "replayed from the recording, not run"
    run = (lambda: _in_sandbox(call, tool_call_id)) if kind == SANDBOX else call
    return traced_tool(name, arguments, run, llm=llm, tool_call_id=tool_call_id), ""


def _in_sandbox(call, tool_call_id=None):
    """Run a sandbox call, its time attributed to the run's ``sandbox`` bucket and, for a
    live call, kept by tool call id for a replay that serves the recorded output."""
    from pace_agent import shims
    from pace_agent.capture import current_capture
    from pace_agent.registry import SANDBOX as BUCKET

    t0 = time.perf_counter()
    try:
        with shims.tagged(BUCKET):
            return call()
    finally:
        seconds = time.perf_counter() - t0
        ctx = current_capture()
        if ctx is not None:
            ctx.add_shim(BUCKET, seconds)
            if tool_call_id:
                ctx.sandbox_seconds[tool_call_id] = seconds


def _offline_replay():
    """Inside the offline browser replay, unless ``PACE_AGENT_REPLAY_LIVE_TOOLS=1`` asks for
    the network and sandbox tools to run live there too (the replayed E2E then includes their
    real time and is less repeatable)."""
    from pace_agent.bench.workloads.browser import offline_replay_active

    return offline_replay_active() and os.getenv("PACE_AGENT_REPLAY_LIVE_TOOLS") != "1"


def _not_run(name):
    return json.dumps(
        {
            "status": "replayed",
            "output": f"{name} was not executed: the run is replayed offline",
        }
    )
