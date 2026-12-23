# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************
#
# Copyright (c) 2024 Sierra
#
# Hashing matches https://github.com/sierra-research/tau-bench (MIT). The full
# license is in packages/pace_agent/TAU-BENCH-LICENSE.

"""Retail environment: pinned order data plus the shared TAU-Bench hash."""

from __future__ import annotations

from typing import Any, Callable

from pace_agent.benchmarks.tau_bench_retail.tools import (
    TERMINATE_TOOLS,
    TOOLS_MAP,
    WRITE_TOOLS,
)
from pace_agent.bench.tau_state import PIN
from pace_agent.bench.tau_state import apply_action as _apply
from pace_agent.bench.tau_state import data_hash  # noqa: F401
from pace_agent.bench.tau_state import gold_data_hash as _gold
from pace_agent.bench.tau_state import load_tables

_BASE = f"https://raw.githubusercontent.com/sierra-research/tau-bench/{PIN}"
_DATA_FILES = {
    "orders": f"{_BASE}/tau_bench/envs/retail/data/orders.json",
    "products": f"{_BASE}/tau_bench/envs/retail/data/products.json",
    "users": f"{_BASE}/tau_bench/envs/retail/data/users.json",
}
_DATA_DIR_ENV = "PACE_AGENT_TAU_DATA_DIR"


def load_data() -> dict[str, Any]:
    """Load a FRESH retail database (re-read from disk each call so mutations never leak).

    ``PACE_AGENT_TAU_DATA_DIR`` points at a local copy of ``orders.json``, ``products.json``,
    and ``users.json`` for fully offline use; otherwise the files are cached under the PACE
    Agent cache dir, pinned to a TAU-Bench commit.
    """
    return load_tables(_DATA_FILES, _DATA_DIR_ENV)


def apply_action(data: dict[str, Any], name: str, kwargs: dict) -> str:
    """Dispatch one retail tool call against ``data`` (mutating it in place)."""
    return _apply(data, name, kwargs, TOOLS_MAP)


def gold_data_hash(
    actions: list[dict], load: Callable[[], dict] = load_data, *, strict: bool = True
) -> str:
    """Hash of the database after replaying the task's ground-truth actions.

    ``strict`` rejects a failed write (a custom task). The bundled split keeps the
    hash of whatever state the replay left, including a write that did not apply.
    """
    return _gold(actions, load, TOOLS_MAP, TERMINATE_TOOLS, WRITE_TOOLS, strict=strict)
