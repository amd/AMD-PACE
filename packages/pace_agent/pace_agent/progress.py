# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""Progress lines for the long-running commands.

Lines are flushed because they are read live, and they carry a label so that parallel workers
writing into the same terminal stay legible.
"""

import contextlib
import contextvars

# Who is making the current model call. The planner's own turns run under the default; each tool
# call re-labels it for its duration, so model work done *inside* a tool (WebVoyager, the
# vision/audio adapters) is attributed to that sub-agent instead of the planner.
_component = contextvars.ContextVar("pace_agent_llm_component", default="planner")

# Planner tool name -> the sub-agent that actually serves it (what a reader recognizes in a log).
_COMPONENT_AGENTS = {
    "browse_web": "webvoyager",
    "execute_code": "nsjail",
    "analyze_video": "vision(video)",
    "analyze_audio": "whisper(audio)",
    "analyze_image": "vision(image)",
    "fetch_url": "fetch",
    "provision": "provision",
}


def say(cmd, msg, label=None):
    print(f"[{cmd} {label}] {msg}" if label else f"[{cmd}] {msg}", flush=True)


def component_label(name):
    """Readable owner of a model call: ``planner``, ``webvoyager``, ``vision(video)``…"""
    raw = (name or "").strip()
    if not raw:
        return "planner"
    key = raw.lower()
    if key.startswith("tool:"):
        key = key.split(":", 1)[1].strip()
    return _COMPONENT_AGENTS.get(key, key or "planner")


def current_component():
    """The sub-agent whose model call is running right now (``planner`` outside any tool)."""
    return _component.get()


@contextlib.contextmanager
def component(name):
    """Attribute every model call made inside this block to the tool/sub-agent ``name``.

    Nested calls inherit it, so an LLM turn driven from within ``browse_web`` is billed to
    WebVoyager rather than to the planner that invoked the tool.
    """
    token = _component.set(component_label(name))
    try:
        yield
    finally:
        _component.reset(token)
