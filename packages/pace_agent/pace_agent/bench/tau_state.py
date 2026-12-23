# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************
#
# Copyright (c) 2024 Sierra
#
# Hashing and reward vendored from https://github.com/sierra-research/tau-bench
# (MIT). The full license is in packages/pace_agent/TAU-BENCH-LICENSE.

"""Shared TAU-Bench state: pinned data files, hashing, tool dispatch, gold replay."""

from __future__ import annotations

import json
import os
import urllib.request
from hashlib import sha256
from pathlib import Path
from typing import Any, Callable

from pace_agent.errors import ConfigError

PIN = "59a200c6d575d595120f1cb70fea53cef0632f6b"
_RESPOND = "respond"


def _cache_dir() -> Path:
    base = (
        os.environ.get("PACE_AGENT_CACHE")
        or os.environ.get("XDG_CACHE_HOME")
        or str(Path.home() / ".cache")
    )
    path = Path(base) / "pace_agent" / "tau_bench" / PIN[:12]
    path.mkdir(parents=True, exist_ok=True)
    return path


def _cache_file(name: str, url: str) -> Path:
    """Cache path for one pinned data file.

    Retail and airline both ship ``users.json``. The path keeps the ``envs/<domain>``
    suffix so those files do not overwrite each other.
    """
    marker = "/envs/"
    idx = url.find(marker)
    rel = url[idx + len(marker) :] if idx >= 0 else f"{name}.json"
    path = _cache_dir() / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _data_file(name: str, url: str, env_var: str) -> Path:
    override = os.environ.get(env_var)
    if override:
        local = Path(override).expanduser() / f"{name}.json"
        if not local.is_file():
            raise FileNotFoundError(f"{env_var}={override} has no {name}.json")
        return local
    local = _cache_file(name, url)
    if local.exists() and local.stat().st_size > 10:
        return local
    with urllib.request.urlopen(
        url, timeout=30
    ) as r:  # noqa: S310 - pinned https GitHub host
        local.write_bytes(r.read())
    return local


def load_tables(files: dict[str, str], env_var: str) -> dict[str, Any]:
    """A fresh database. Re-read from disk so an earlier episode cannot leak into this one."""
    return {
        name: json.loads(_data_file(name, url, env_var).read_text())
        for name, url in files.items()
    }


def _to_hashable(item: Any) -> Any:
    if isinstance(item, dict):
        return tuple((key, _to_hashable(value)) for key, value in sorted(item.items()))
    if isinstance(item, list):
        return tuple(_to_hashable(element) for element in item)
    if isinstance(item, set):
        return tuple(sorted(_to_hashable(element) for element in item))
    return item


def data_hash(data: dict[str, Any]) -> str:
    """Order-stable hash of the whole database (dicts sorted, lists order-sensitive)."""
    return sha256(str(_to_hashable(data)).encode("utf-8")).hexdigest()


def apply_action(data: dict[str, Any], name: str, kwargs: dict, tools_map: dict) -> str:
    """Dispatch one tool call against ``data`` (mutating it in place).

    A tool that raises becomes an ``Error:`` observation rather than aborting, matching
    upstream ``Env.step``.
    """
    tool = tools_map.get(name)
    if tool is None:
        return f"Error: unknown tool {name}"
    try:
        return tool.invoke(data=data, **kwargs)
    except (
        Exception
    ) as e:  # noqa: BLE001 - a malformed tool call is an error result, not a crash
        return f"Error: {e}"


def gold_data_hash(
    actions: list[dict],
    load: Callable[[], dict],
    tools_map: dict,
    terminate: frozenset,
    writes: frozenset,
    *,
    strict: bool = True,
) -> str:
    """Hash after replaying ground-truth actions on a fresh database.

    An unknown tool name is a configuration error: it would otherwise leave the
    database unchanged and let a do-nothing agent match. A failed read is kept,
    because the upstream splits include reads that error. A failed write is a
    configuration error for a custom task (``strict``). A bundled trace hashes
    the database that remains after the failed write, matching upstream.
    """
    data = load()
    for action in actions:
        name = action.get("name", "")
        if name == _RESPOND or name in terminate:
            continue
        if name not in tools_map:
            raise ConfigError(
                f"Invalid TAU-Bench ground-truth action {name!r}: unknown tool"
            )
        output = apply_action(data, name, action.get("kwargs", {}), tools_map)
        if (
            strict
            and name in writes
            and isinstance(output, str)
            and output.startswith("Error:")
        ):
            raise ConfigError(
                f"Invalid TAU-Bench ground-truth action {name!r}: {output}"
            )
    return data_hash(data)


def outputs_satisfied(outputs, responses) -> bool:
    """Every required output is a case-insensitive substring of some agent reply.

    Commas are stripped from the reply, matching upstream TAU-Bench. Only replies the
    agent sent to the customer count, not tool observations.
    """
    for output in outputs or []:
        needle = str(output).lower()
        if not any(needle in resp.lower().replace(",", "") for resp in responses):
            return False
    return True
