# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""``[otel] ...`` progress lines for the tracing path.

Printed only while a trace session is open, so a run shows where its traces went (and each
foreign span the exporter dumps). Silence with ``PACE_AGENT_OTEL_TRACE_LOG=0``.
"""

from __future__ import annotations

import os

from pace_agent.progress import say


def enabled() -> bool:
    """Whether trace progress logging is on (default on; off when the env var is ``0``)."""
    return os.getenv("PACE_AGENT_OTEL_TRACE_LOG", "1") != "0"


def _tracing_active() -> bool:
    """True only while a trace session is open (i.e. OpenTelemetry tracing is enabled for this run).

    Keeps these lines quiet when tracing is off, even though agents are still built and tools
    still run: there's nothing being dumped to log.
    """
    try:
        from pace_agent.tracing.session import current_session

        return current_session() is not None
    except Exception:  # pragma: no cover - tracing module unavailable
        return False


def token_sizes(prompt, completion) -> str:
    """``context=N response=M`` for one LLM turn; ``?`` when a count was not reported."""

    def n(v):
        if v is None:
            return "?"
        try:
            return str(int(v))
        except (TypeError, ValueError):
            return "?"

    return f"context={n(prompt)} response={n(completion)}"


def duration_text(seconds) -> str:
    """``850ms`` / ``12.34s`` / ``2m05.1s`` for a tool or LLM span duration."""
    s = max(0.0, float(seconds or 0.0))
    if s < 1:
        return f"{s * 1e3:.0f}ms"
    if s < 60:
        return f"{s:.2f}s"
    m, rest = divmod(s, 60)
    return f"{int(m)}m{rest:04.1f}s"


def trace_log(msg: str) -> None:
    """Emit one ``[otel] ...`` progress line.

    Silent when the env gate is off (``PACE_AGENT_OTEL_TRACE_LOG=0``) or when no trace
    session is active (tracing disabled for the run).
    """
    if enabled() and _tracing_active():
        say("otel", msg)
