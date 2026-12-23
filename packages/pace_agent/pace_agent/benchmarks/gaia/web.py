# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""GAIA's ``browse_web`` tool, served by PACE Agent's in-process LangGraph WebVoyager."""

from __future__ import annotations

import json
import os

_TRANSIENT_BROWSER_SIGNS = (
    "invalidsessionid",
    "session deleted",
    "invalid session id",
    "disconnected",
    "chrome not reachable",
    "err_connection",
    "err_timed_out",
    "err_name_not_resolved",
    "err_internet_disconnected",
    "connection_timed_out",
    "renderer",
)


def _is_transient_browser_error(exc: BaseException) -> bool:
    """True for Selenium/Chrome crashes that a fresh browser session can recover from
    (session lost, renderer gone, transient network) — as opposed to a gateway/LLM 400,
    which retrying would only repeat."""
    blob = f"{type(exc).__name__} {exc}".lower()
    return any(sign in blob for sign in _TRANSIENT_BROWSER_SIGNS)


class InProcessWebVoyager:
    """Serve ``browse_web`` with :mod:`pace_agent.benchmarks.webvoyager` in this process,
    instead of shelling out to an external ``WebVoyager/run.py``.

    ``state`` is the GAIA run this tool serves: ``state["llm"]`` is the ``LLMClient`` it
    drives, ``state["replay_web_iterations"]`` the step count a replayed call took live, and
    the page snapshots of every call are appended to ``state["snapshots"]``. Only
    ``config.max_iterations`` is honored (headless, text-only browser).
    """

    def __init__(self, config: object, state: dict) -> None:
        self.config = config
        self.state = state

    def call(self, goal: str, start_url: str = "https://duckduckgo.com/") -> str:
        from pace_agent.bench.workloads.browser import offline_replay_active
        from pace_agent.benchmarks.webvoyager.adapter import WebVoyagerAdapter

        llm = self.state.get("llm")
        if llm is None:
            return json.dumps(
                {
                    "status": "error",
                    "answer": None,
                    "error": "PACE Agent LLM client not initialized for WebVoyager",
                }
            )
        task = {
            "query": goal,
            "start_url": start_url or "https://duckduckgo.com/",
            "max_iter": int(getattr(self.config, "max_iterations", 15) or 15),
            "capture_snapshots": True,
        }
        ctx_obs = os.getenv("PACE_AGENT_WEBVOYAGER_MAX_CTX_OBS")
        if ctx_obs:
            task["max_context_obs"] = int(ctx_obs)
        try:
            max_seconds = float(os.getenv("PACE_AGENT_WEBVOYAGER_MAX_SECONDS", "180"))
        except ValueError:
            max_seconds = 180.0
        replaying = offline_replay_active()
        recorded_iters = self.state.get("replay_web_iterations") if replaying else None
        if recorded_iters:
            # an offline replay stops where the live call stopped: by its recorded step count
            task["max_iter"] = int(recorded_iters)
        if max_seconds > 0 and not replaying:
            # not in a replay: its naive page observes are slow, so a wall-clock budget would
            # cut it at a different step than the live call stopped at
            task["max_seconds"] = max_seconds
        out = None
        for attempt in range(2):
            try:
                out = WebVoyagerAdapter().run(llm, task)
                break
            except Exception as exc:  # noqa: BLE001 - must not crash the task
                if attempt == 0 and _is_transient_browser_error(exc):
                    continue
                return json.dumps(
                    {
                        "status": "error",
                        "answer": None,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
        self.state.setdefault("snapshots", []).extend(out.get("snapshots") or [])
        return json.dumps(
            {
                "status": "success" if out.get("reached_answer") else "failed",
                "answer": out.get("answer"),
                "final_output": out.get("final_output"),
                "iterations": out.get("iterations"),
                "timed_out": out.get("timed_out", False),
                "impl": "pace-agent-webvoyager",
            },
            ensure_ascii=False,
        )
