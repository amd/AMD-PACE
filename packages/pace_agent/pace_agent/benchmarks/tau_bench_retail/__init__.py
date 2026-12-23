# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""TAU-Bench retail: the benchmark adapter (``adapter``) and its vendored environment.

Vendored from sierra-research/tau-bench (MIT) rather than fetched at runtime, so the grading
environment is fixed, reviewable, and reproducible. See the per-module attribution notices.
"""

from pace_agent.benchmarks.tau_bench_retail.env import (
    apply_action,
    data_hash,
    gold_data_hash,
    load_data,
)
from pace_agent.benchmarks.tau_bench_retail.policy import WIKI
from pace_agent.benchmarks.tau_bench_retail.tools import (
    ALL_TOOLS,
    TERMINATE_TOOLS,
    TOOL_SCHEMAS,
    TOOLS_MAP,
)

__all__ = [
    "ALL_TOOLS",
    "TERMINATE_TOOLS",
    "TOOL_SCHEMAS",
    "TOOLS_MAP",
    "WIKI",
    "apply_action",
    "data_hash",
    "gold_data_hash",
    "load_data",
]
