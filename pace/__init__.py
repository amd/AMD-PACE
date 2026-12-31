# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# ******************************************************************************

"""PACE - Platform Aware Compute Engine.

Importing `pace` loads the bundled `libpace_cpp.so` via
`torch.ops.load_library`, which fires the `TORCH_LIBRARY_FRAGMENT` static
initializers and populates `torch.ops.pace.*` + `torch.classes.pace.*`, unless
another package (`pace_vllm`, which ships its own copy) already did so -- see
the guard below. The library ships no CPython extension module; the wheel is
consequently `py3-none-<plat>` and works on any CPython 3.x within the
supported range declared in pyproject.toml.
"""

from pathlib import Path

from .version import __version__, __version_tuple__

try:
    import torch
except ModuleNotFoundError:
    raise ModuleNotFoundError("Torch not found, install torch. Refer to README.md.")


def _pace_ops_already_registered() -> bool:
    """True if some copy of libpace_cpp.so has already been loaded into this
    process and populated `torch.classes.pace.*`.

    `SlabPool` is the sentinel rather than an individual op because it is the
    central pace abstraction and far less likely to be renamed. This mirrors
    `pace_vllm._pace_ops_already_registered()` on purpose: both packages must
    agree on the sentinel for the guard below to work in either import order.
    """
    try:
        torch.classes.pace.SlabPool  # noqa: B018
        return True
    except (AttributeError, RuntimeError):
        return False


# Load libpace_cpp.so at most once per process.
#
# dlopen() refcounts by *path*, not by content, so it is no protection here:
# `pace_vllm` deliberately bundles its own byte-identical copy of the library
# at `pace_vllm/lib/libpace_cpp.so` so it can run without `amd-pace` installed
# (see packages/pace_vllm/README.md). Two paths mean two distinct mappings, so
# the TORCH_LIBRARY_FRAGMENT initializers run a second time and torch's
# dispatcher rejects the duplicate def() -- as a C++ abort (std::terminate),
# not a catchable Python exception. Hence the explicit guard: whichever
# package loads first wins, and since the copies are byte-identical it does
# not matter which one that is.
#
# Only the native load is guarded. The `_register_fake` import below stays
# unconditional so `pace`'s module surface does not depend on import order;
# re-registering a fake replaces the previous one (verified on torch 2.13 and
# 2.14) and pace_vllm's `_fakes_snapshot` is a build-time copy of that same
# file, so the second pass is a no-op in practice.
def _pace_native_load_lock():
    """Lock shared with pace_vllm for the check-and-dlopen of libpace_cpp.so.

    Python's import lock is per module, so the two packages can pass the
    SlabPool sentinel at the same time. The second ``load_library`` aborts
    the process. Each process has its own dispatcher, so a process-local
    lock is enough; ``setdefault`` publishes one lock to both importers.
    """
    import sys
    import threading
    import types

    mod = sys.modules.get("_pace_native_load")
    if mod is None:
        mod = types.ModuleType("_pace_native_load")
        mod.lock = threading.Lock()
        mod = sys.modules.setdefault("_pace_native_load", mod)
    return mod.lock


_LIB_PATH = Path(__file__).resolve().parent / "lib" / "libpace_cpp.so"
with _pace_native_load_lock():
    if not _pace_ops_already_registered():
        torch.ops.load_library(str(_LIB_PATH))

from . import core
from . import utils
from . import llm
from . import ops
from ._register_fake import *  # noqa: F401,F403

__all__ = ["__version__", "__version_tuple__", "core", "utils", "llm", "ops"]
