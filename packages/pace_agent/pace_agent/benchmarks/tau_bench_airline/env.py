# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""Airline environment: pinned flight data plus the shared TAU-Bench hash."""

from __future__ import annotations

from typing import Any, Callable

from pace_agent.benchmarks.tau_bench_airline.tools import (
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
    "flights": f"{_BASE}/tau_bench/envs/airline/data/flights.json",
    "reservations": f"{_BASE}/tau_bench/envs/airline/data/reservations.json",
    "users": f"{_BASE}/tau_bench/envs/airline/data/users.json",
}
_DATA_DIR_ENV = "PACE_AGENT_TAU_AIRLINE_DATA_DIR"


def load_data() -> dict[str, Any]:
    """Load a fresh airline database.

    ``PACE_AGENT_TAU_AIRLINE_DATA_DIR`` points at a local copy of ``flights.json``,
    ``reservations.json``, and ``users.json``. Otherwise the files are downloaded once
    and cached, pinned to the same TAU-Bench commit as retail.
    """
    return load_tables(_DATA_FILES, _DATA_DIR_ENV)


def apply_action(data: dict[str, Any], name: str, kwargs: dict) -> str:
    """Dispatch one airline tool call against ``data`` (mutating it in place)."""
    return _apply(data, name, kwargs, TOOLS_MAP)


def gold_data_hash(
    actions: list[dict], load: Callable[[], dict] = load_data, *, strict: bool = True
) -> str:
    """Hash of the database after replaying the task's ground-truth actions.

    ``strict`` rejects a failed write (a custom task). The bundled split keeps the
    hash of whatever state the replay left, including a write that did not apply.
    """
    return _gold(actions, load, TOOLS_MAP, TERMINATE_TOOLS, WRITE_TOOLS, strict=strict)
