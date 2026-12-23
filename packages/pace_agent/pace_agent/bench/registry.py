# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""Find benchmark adapters: the packages in ``pace_agent.benchmarks``, and the modules that
installed distributions declare in the ``pace_agent.benchmarks`` entry-point group.

A bundled benchmark is the package ``pace_agent/benchmarks/<name>/``, holding its adapter
(``adapter.py``: one :class:`~pace_agent.bench.adapter.BaseAdapter` subclass) and its
environment; a single module ``<name>.py`` works too. Out of tree, a distribution declares
``<name> = "<module>"`` under ``[project.entry-points."pace_agent.benchmarks"]``. The module
is imported only when its benchmark is selected; it is then instantiated and validated
through :func:`load` / :func:`adapter_from_module`.
"""

from __future__ import annotations

import importlib
import pkgutil
from importlib.metadata import entry_points

from pace_agent.bench.adapter import BaseAdapter

_PACKAGE = ENTRY_POINT_GROUP = "pace_agent.benchmarks"
# where adapters lived before; traces recorded then still name them
_LEGACY_PREFIXES = ("pace_agent.examples.benchmarks.", "pace_agent.examples.")

# name -> adapter module path. None until the first scan. Names only: importing an adapter
# here would run while argparse is built, so one broken adapter would break every command.
_PATHS: dict[str, str] | None = None


def adapter_class(module):
    """The single ``BaseAdapter`` subclass defined in ``module``, or ``None``.

    Only a class defined in ``module`` counts; a ``BaseAdapter`` merely imported into it
    does not. Raises ``TypeError`` when a module defines more than one adapter.
    """
    classes = [
        obj
        for obj in vars(module).values()
        if isinstance(obj, type)
        and issubclass(obj, BaseAdapter)
        and obj is not BaseAdapter
        and obj.__module__ == module.__name__
    ]
    if not classes:
        return None
    if len(classes) > 1:
        names = ", ".join(sorted(c.__name__ for c in classes))
        raise TypeError(
            f"{module.__name__} defines more than one adapter ({names}); "
            "a benchmark module must define exactly one"
        )
    return classes[0]


def adapter_from_module(module):
    """An instance of the module's adapter, or ``None`` when it defines none.

    Checks the core contract (a non-empty ``NAME``, a callable ``run``, known ``TOOLS``
    kinds, and no non-pure ``TOOLS`` on a ``REPLAY_SAFE`` adapter). The name match is a :func:`load`-time check, since a module imported from an
    arbitrary path (a custom agent file) has no benchmark name to match.
    """
    cls = adapter_class(module)
    if cls is None:
        return None
    adapter = cls()
    name = getattr(adapter, "NAME", None)
    run = getattr(adapter, "run", None)
    if not isinstance(name, str) or not name or not callable(run):
        raise TypeError(f"{module.__name__} adapter must set NAME and run(llm, task)")
    from pace_agent.bench.tool_kinds import PURE, check_kind

    for tool, kind in adapter.TOOLS.items():
        check_kind(kind, f"{module.__name__} TOOLS[{tool!r}]")
    effects = sorted(tool for tool, kind in adapter.TOOLS.items() if kind != PURE)
    if adapter.REPLAY_SAFE and effects:
        # a replay-safe run is replayed by running the agent again, which serves only ops
        raise TypeError(
            f"{module.__name__} is REPLAY_SAFE but declares non-pure TOOLS {effects}: a replay "
            "would run those calls again. Make them ops (@op(..., kind=...)), which a replay "
            "serves from the recording, or set REPLAY_SAFE = False"
        )
    return adapter


def discover():
    """Benchmark names, without importing their modules. Returns ``{name: module path}``;
    a bundled benchmark wins over an entry point of the same name."""
    global _PATHS
    if _PATHS is None:
        package = importlib.import_module(_PACKAGE)
        found = {}
        for info in pkgutil.iter_modules(package.__path__):
            if not info.name.startswith("_"):
                path = f"{_PACKAGE}.{info.name}"
                found[info.name] = f"{path}.adapter" if info.ispkg else path
        for ep in entry_points(group=ENTRY_POINT_GROUP):
            found.setdefault(ep.name, ep.module)
        _PATHS = found
    return dict(_PATHS)


def load(name):
    """Import one benchmark and return its adapter instance. ``None`` when ``name`` is unknown.

    Raises ``TypeError`` when the module defines no adapter, or when the adapter's ``NAME``
    does not match the benchmark name.
    """
    path = discover().get(name)
    if path is None:
        return None
    adapter = adapter_from_module(importlib.import_module(path))
    if adapter is None:
        raise TypeError(f"{path} defines no BaseAdapter subclass")
    if adapter.NAME != name:
        raise TypeError(
            f"{path} NAME is {adapter.NAME!r}; it must match the benchmark name {name!r}"
        )
    return adapter


def name_of(spec):
    """The benchmark ``spec`` names, or None: a short name, its adapter module or package,
    or the ``pace_agent.examples[.benchmarks].<name>`` path an older trace recorded. This
    does not import the adapter."""
    if not isinstance(spec, str) or not spec:
        return None
    found = discover()
    if spec in found:
        return spec
    for name, path in found.items():
        if spec in (path, path.removesuffix(".adapter")):
            return name
    for prefix in _LEGACY_PREFIXES:
        if spec.startswith(prefix) and spec[len(prefix) :] in found:
            return spec[len(prefix) :]
    return None


def resolve(spec):
    """The adapter module path for anything :func:`name_of` accepts, else None."""
    name = name_of(spec)
    return discover()[name] if name else None
