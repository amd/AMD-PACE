# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""One package in this folder is one benchmark for ``pace-agent profile --benchmark`` and ``replay``.

``<name>/adapter.py`` defines one :class:`~pace_agent.bench.adapter.BaseAdapter` subclass
with ``NAME = "<name>"``; the rest of the package is the benchmark's own environment. The
adapter declares its config settings (``SETTINGS``, read with ``settings(cfg)`` from the
config's ``benchmark`` block), its tool kinds (``TOOLS``, run with ``call_tool``) and its
grading (``SCORING``). The package is imported only when that benchmark is selected. No
other file needs to change. A benchmark outside this tree registers through the
``pace_agent.benchmarks`` entry-point group (see :mod:`pace_agent.bench.registry`).
"""
