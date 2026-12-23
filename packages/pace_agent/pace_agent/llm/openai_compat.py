# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""OpenAI SDK-shaped facade over a PACE Agent ``LLMClient``.

Gaia-planner (and its vision/audio adapters) call ``client.chat.completions.create``.
Wrapping the profile ``LLMClient`` that way keeps planner turns on the same tape
as WebVoyager.
"""

from __future__ import annotations

from types import SimpleNamespace


def as_openai_client(llm, target=None):
    """Return an object with ``chat.completions.create`` backed by ``llm.chat``.

    Each call's ``model`` is honored, so adapters that pick their own (vision, audio)
    reach it; ``target`` sends every call to an endpoint registered with
    ``llm.add_target``. Either way the call lands on ``llm``'s tape.
    """

    def create(*, messages, model=None, tools=None, tool_choice="auto", **_ignored):
        route = {}
        if model and model != getattr(llm, "model", None):
            route["model"] = model
        if target:
            route["target"] = target
        msg = llm.chat(
            messages,
            tools=tools,
            tool_choice=tool_choice if tools else "none",
            **route,
        )
        if not isinstance(msg, dict):
            msg = {"content": msg, "tool_calls": []}
        raw_calls = msg.get("tool_calls") or []
        tool_calls = [
            SimpleNamespace(
                id=c.get("id"),
                function=SimpleNamespace(
                    name=c.get("name"),
                    arguments=c.get("arguments") or "{}",
                ),
            )
            for c in raw_calls
            if isinstance(c, dict)
        ]
        message = SimpleNamespace(
            content=msg.get("content"),
            tool_calls=tool_calls or None,
        )
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    return SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
