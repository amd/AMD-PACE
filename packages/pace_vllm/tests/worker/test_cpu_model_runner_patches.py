# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# ******************************************************************************

"""Tests for PaceModelRunner's `shutdown`: it stubs the accelerator-only calls
vLLM's runner shutdown makes so EngineCore teardown does not mask real init
failures on a CPU-only host.
"""

from __future__ import annotations

import unittest
from unittest.mock import patch

import torch

import pace_vllm

# In an unbuilt checkout _fakes_snapshot doesn't exist yet, so direct
# _load_pace_native() raises ImportError. A missing bundled .so makes
# torch.ops.load_library raise OSError. Catch both, and only retry after a
# manual load when the library file is actually present. The cleanup tests
# below do not need the native ops.
try:
    pace_vllm._load_pace_native()
except (ImportError, OSError):
    import pathlib

    _lib = pathlib.Path(pace_vllm.__file__).parent / "lib" / "libpace_cpp.so"
    if _lib.is_file():
        torch.ops.load_library(str(_lib))
        pace_vllm._load_pace_native()

from vllm.v1.worker.cpu.model_runner import CPUModelRunner  # noqa: E402

from pace_vllm.v1.worker.cpu_model_runner import PaceModelRunner  # noqa: E402


class TestShutdownAcceleratorGuard(unittest.TestCase):
    """`shutdown` must neutralize the accelerator calls for the inherited
    shutdown and restore them afterwards (even on error). `CPUModelRunner`
    inherits the real `shutdown` from `GPUModelRunner`, so patching it here
    stands in for vLLM's own accelerator-touching teardown."""

    def _runner(self) -> PaceModelRunner:
        # __new__ skips the full VllmConfig init chain; the guard only touches
        # torch.accelerator + super(), not instance state.
        return PaceModelRunner.__new__(PaceModelRunner)

    def test_accelerator_calls_are_noops_during_super_then_restored(self) -> None:
        seen: dict[str, object] = {}

        def fake_super(self) -> None:
            # vLLM's real shutdown calls these; capture what they resolve to
            # *inside* the inherited shutdown.
            seen["sync_during"] = torch.accelerator.synchronize
            seen["empty_during"] = torch.accelerator.empty_cache
            seen["sync_ret"] = torch.accelerator.synchronize()
            seen["empty_ret"] = torch.accelerator.empty_cache()
            seen["ran"] = True

        orig_sync = torch.accelerator.synchronize
        orig_empty = torch.accelerator.empty_cache

        with patch.object(CPUModelRunner, "shutdown", fake_super):
            self._runner().shutdown()

        self.assertTrue(seen.get("ran"))
        # Neutralized during the inherited shutdown ...
        self.assertIsNot(seen["sync_during"], orig_sync)
        self.assertIsNot(seen["empty_during"], orig_empty)
        self.assertIsNone(seen["sync_ret"])
        self.assertIsNone(seen["empty_ret"])
        # ... and restored to the originals afterwards.
        self.assertIs(torch.accelerator.synchronize, orig_sync)
        self.assertIs(torch.accelerator.empty_cache, orig_empty)

    def test_restores_and_propagates_when_super_raises(self) -> None:
        # A genuine shutdown error must NOT be swallowed (so it surfaces if it's
        # the real failure), and the stubs must still be restored.
        def boom(self) -> None:
            raise ValueError("genuine shutdown failure")

        orig_sync = torch.accelerator.synchronize
        orig_empty = torch.accelerator.empty_cache

        with patch.object(CPUModelRunner, "shutdown", boom):
            with self.assertRaises(ValueError):
                self._runner().shutdown()

        self.assertIs(torch.accelerator.synchronize, orig_sync)
        self.assertIs(torch.accelerator.empty_cache, orig_empty)

    def test_does_not_raise_when_super_uses_real_accelerator_calls(self) -> None:
        # The regression we actually care about: a super() that issues the
        # real CPU-incompatible accelerator calls must complete without raising.
        def realistic_super(self) -> None:
            torch.accelerator.synchronize()
            torch.accelerator.empty_cache()

        with patch.object(CPUModelRunner, "shutdown", realistic_super):
            try:
                self._runner().shutdown()
            except RuntimeError as exc:  # pragma: no cover - guard failure
                self.fail(
                    "guard did not neutralize accelerator calls on CPU: " f"{exc}"
                )


if __name__ == "__main__":
    unittest.main()
