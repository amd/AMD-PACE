# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""TAU-Bench retail as a ``pace-agent profile`` benchmark.

The bundled task file is the first 20 tasks of the upstream retail test split.
``PACE_AGENT_TAU_DATA_DIR`` may point at ``orders.json``, ``products.json``, and
``users.json``.

Usage::

    pace-agent profile --benchmark tau_bench_retail \\
        --config packages/pace_agent/configs/tau_bench_retail.example.json
"""

from __future__ import annotations

import contextvars

from pace_agent.benchmarks.tau_bench_retail import (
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

_EPISODE = contextvars.ContextVar("tau_retail_db", default=None)


@op("tau_retail_tool", bucket="tau_retail")
def retail_tool(name, kwargs):
    """One retail tool call; an op, so profile records it and `replay --scope tools` re-runs it."""
    return apply_action(_EPISODE.get() or load_data(), name, kwargs)


class TauBenchRetailAdapter(TauDomainAdapter):
    """TAU-Bench retail: tool-using customer service, graded on the database it leaves."""

    NAME = "tau_bench_retail"
    SPEC = TauSpec(
        prefix="tau_retail",
        package="pace_agent.benchmarks.tau_bench_retail",
        bundled="tau_retail_tasks_test.json",
        wiki=WIKI,
        schemas=TOOL_SCHEMAS,
        terminate=TERMINATE_TOOLS,
        load_data=load_data,
        gold=gold_data_hash,
        invoke=retail_tool,
        episode=_EPISODE,
        data_hash=data_hash,
    )
