# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""TAU-Bench airline as a ``pace-agent profile`` benchmark.

The bundled task file is the first 20 tasks of the upstream airline test split. The episode, the
customer model, and pass^k are the same as retail. ``PACE_AGENT_TAU_AIRLINE_DATA_DIR``
may point at ``flights.json``, ``reservations.json``, and ``users.json``.

Usage::

    pace-agent profile --benchmark tau_bench_airline \\
        --config packages/pace_agent/configs/tau_bench_airline.example.json
"""

from __future__ import annotations

import contextvars

from pace_agent.benchmarks.tau_bench_airline import (
    TERMINATE_TOOLS,
    TOOL_SCHEMAS,
    WIKI,
    apply_action,
    data_hash,
    gold_data_hash,
    load_data,
)
from pace_agent.bench.tau_run import TauDomainAdapter, TauSpec
from pace_agent.registry import op

_EPISODE = contextvars.ContextVar("tau_airline_db", default=None)


@op("tau_airline_tool", bucket="tau_airline")
def airline_tool(name, kwargs):
    """One airline tool call; an op, so profile records it and `replay --scope tools` re-runs it."""
    return apply_action(_EPISODE.get() or load_data(), name, kwargs)


class TauBenchAirlineAdapter(TauDomainAdapter):
    """TAU-Bench airline: tool-using customer service, graded on the database it leaves."""

    NAME = "tau_bench_airline"
    SPEC = TauSpec(
        prefix="tau_airline",
        package="pace_agent.benchmarks.tau_bench_airline",
        bundled="tau_airline_tasks_test.json",
        wiki=WIKI,
        schemas=TOOL_SCHEMAS,
        terminate=TERMINATE_TOOLS,
        load_data=load_data,
        gold=gold_data_hash,
        invoke=airline_tool,
        episode=_EPISODE,
        data_hash=data_hash,
    )
