# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""The contract a benchmark suite implements for ``pace-agent profile`` and ``replay``.

One benchmark is one package ``pace_agent/benchmarks/<name>/``: an ``adapter`` module with
one :class:`BaseAdapter` subclass, next to the benchmark's own environment. A new benchmark
is one package::

    from pace_agent.bench.adapter import BaseAdapter

    class MyBench(BaseAdapter):
        NAME = "my_bench"                     # == the package name
        SCORING = {"gold_key": "gold"}
        SETTINGS = {"task_file": str}         # what the config's "benchmark" block may set

        def expand_tasks(self, cfg):
            return load_rows(self.settings(cfg)["task_file"])

        def run(self, llm, task):
            ...                               # tool work as @op functions, so a replay re-runs them
            return {"answer": ..., "reached_answer": True}

A benchmark whose run drives a live browser or sandbox sets ``REPLAY_SAFE = False`` and names
the kind of each tool it dispatches itself in ``TOOLS = {"fetch": "network"}``, running each
call through :meth:`BaseAdapter.call_tool`.

Nothing else needs to change: the module is imported only when its benchmark is
selected, discovered by package name, and instantiated through the registry.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TypedDict

# what any benchmark block may set: the run's worker count (see config.load_config)
_CORE_SETTINGS = {"workers": int, "parallel": int}


class TaskResult(TypedDict, total=False):
    """What :meth:`BaseAdapter.run` returns. Every key is optional; these are the ones the
    profiler, the scorer and the replays read."""

    answer: object  # graded against the task's gold answer
    reached_answer: bool  # the task finished, rather than running out of turns or time
    outputs_ok: bool  # hash-graded suites: every required reply was given
    iterations: int  # steps taken, for the report
    per_step: list  # one readable record per step; trace.json
    per_node: dict  # node timings
    snapshots: list  # page HTML (MHTML) of the run, re-observed by the browser replay
    tool_events: (
        list  # [{tool_call_id, output, ...}], served back by the browser replay
    )
    modality: str  # "vision" when the model was shown screenshots


class BaseAdapter(ABC):
    """Base class for a benchmark adapter.

    Subclasses set ``NAME`` (equal to the package name) and implement :meth:`run`. The
    class attributes below carry suite defaults; override them when they differ:

    - ``KIND``: the ``--list`` label (``benchmark`` for a published suite).
    - ``REPLAY_SAFE``: ``False`` when a run cannot be re-timed from a pickled tape (a live
      browser or sandbox). A replay-safe run that calls tools records them as ops, or
      ``replay --scope tools`` has nothing to re-run; the profile warns when it records none.
    - ``SCORING``: ``{"gold_key": "<field>"}`` applied when the run config sets none.
    - ``SETTINGS``: ``{key: type or (types,)}`` the config's ``benchmark`` block may set,
      checked by :meth:`settings`.
    - ``TOOLS``: ``{tool name: kind}`` (:mod:`pace_agent.bench.tool_kinds`), how
      :meth:`call_tool` records and replays each tool. Only for ``REPLAY_SAFE = False``
      adapters: a replay-safe run is replayed by running the agent again, which serves ops
      only, so a registry load rejects non-pure kinds there; make those tools ops instead.
    """

    NAME: str = ""
    KIND: str = "benchmark"
    REPLAY_SAFE: bool = True
    SCORING: dict | None = None
    SETTINGS: dict = {}
    TOOLS: dict = {}

    @abstractmethod
    def run(self, llm, task=None) -> TaskResult:
        """Run one task with ``llm`` and return its :class:`TaskResult`."""

    def expand_tasks(self, cfg):
        """The task rows for a config that lists no ``tasks``, or None for none."""
        return None

    def apply_suite_settings(self, cfg, tasks):
        """The config's explicit ``tasks`` under the suite's settings."""
        return list(tasks)

    def settings(self, cfg):
        """The config's ``benchmark`` block, checked against ``SETTINGS``."""
        from pace_agent.errors import ConfigError

        block = getattr(cfg, "benchmark", None) or {}
        if not isinstance(block, dict):
            raise ConfigError(f"benchmark must be an object, got {block!r}")
        schema = {**_CORE_SETTINGS, **self.SETTINGS}
        unknown = sorted(set(block) - set(schema))
        if unknown:
            raise ConfigError(
                f"benchmark.{unknown[0]} is not a {self.NAME} setting "
                f"(known: {', '.join(sorted(schema))})"
            )
        for key, value in block.items():
            types = schema[key] if isinstance(schema[key], tuple) else (schema[key],)
            if value is not None and not isinstance(value, types):
                names = " or ".join(t.__name__ for t in types)
                raise ConfigError(f"benchmark.{key} must be {names}, got {value!r}")
        return dict(block)

    def call_tool(self, name, arguments, call, **kwargs):
        """Run one tool call as its kind in ``TOOLS`` says; returns ``(output, note)``. See
        :func:`pace_agent.bench.tool_kinds.call_tool` for ``kwargs``."""
        from pace_agent.bench.tool_kinds import PURE, call_tool

        return call_tool(
            name, arguments, call, kind=self.TOOLS.get(name, PURE), **kwargs
        )
