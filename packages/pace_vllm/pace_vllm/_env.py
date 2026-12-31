# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""Shared environment-variable helpers for pace-vllm."""

from __future__ import annotations

import os

_TRUE = ("1", "true", "on", "yes")
_FALSE = ("", "0", "false", "off", "no")


def env_flag(name: str, default: bool = False) -> bool:
    """Resolve a boolean-like environment variable.

    Accepts ``1`` / ``true`` / ``on`` / ``yes`` (case-insensitive) as true and
    ``0`` / ``false`` / ``off`` / ``no`` / empty as false; anything else raises,
    per env-var hygiene. When the variable is *unset*, returns ``default`` so a
    caller can opt a specific path in while leaving the env var as an explicit
    override.
    """
    raw = os.environ.get(name)
    if raw is None:
        return default
    normalized = raw.strip().lower()
    if normalized in _FALSE:
        return False
    if normalized in _TRUE:
        return True
    raise ValueError(
        f"pace-vllm: invalid {name}={raw!r}; expected a boolean-like value "
        "(1/0, true/false, on/off, yes/no)."
    )
