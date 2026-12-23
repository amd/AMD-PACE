# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""OpenTelemetry tracing: dump LLM API calls and tool calls to DuckDB and/or OTLP."""

from pace_agent.tracing.dump import find_dump, trajectory_from_duckdb
from pace_agent.tracing.store import DuckDBTraceStore
from pace_agent.tracing.session import (
    TraceSession,
    add_otel_args,
    apply_otel_cli,
    current_session,
    resolve_duckdb_path,
    traced_tool,
    tracing_run,
)

__all__ = [
    "find_dump",
    "trajectory_from_duckdb",
    "DuckDBTraceStore",
    "TraceSession",
    "add_otel_args",
    "apply_otel_cli",
    "current_session",
    "resolve_duckdb_path",
    "traced_tool",
    "tracing_run",
]
