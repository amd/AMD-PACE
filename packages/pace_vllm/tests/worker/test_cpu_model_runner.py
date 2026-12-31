# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

from __future__ import annotations

import inspect
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch  # noqa: F401
from vllm.v1.worker.cpu.model_runner import CPUModelRunner
from vllm.v1.worker.gpu import model_runner as gpu_model_runner

from pace_vllm.v1.connector import PaceSlabMetadata
from pace_vllm.v1.kv_cache import PaceKVCache
from pace_vllm.v1.worker import cpu_model_runner as pace_runner
from pace_vllm.v1.worker.cpu_model_runner import PaceModelRunner


class _FakeCache:
    def __init__(self, events: list[str]) -> None:
        self.events = events
        self.sequence_ids = {"resumed": 1, "finished": 2, "reused": 3}
        self.next_sequence_id = 4

    def create_sequence(self, request_id: str, max_seq_len: int) -> int:
        self.events.append(f"create:{request_id}")
        if request_id not in self.sequence_ids:
            self.sequence_ids[request_id] = self.next_sequence_id
            self.next_sequence_id += 1
        return self.sequence_ids[request_id]

    def get_sequence_id(self, request_id: str) -> int | None:
        return self.sequence_ids.get(request_id)

    def reset_sequence(self, request_id: str) -> None:
        self.events.append(f"reset:{request_id}")

    def remove_sequence(self, request_id: str) -> None:
        self.events.append(f"remove:{request_id}")
        self.sequence_ids.pop(request_id, None)


class _FakeConnector:
    def __init__(self, events: list[str]) -> None:
        self.events = events

    def apply_worker_retains(self, metadata: PaceSlabMetadata) -> None:
        self.events.append("retain")

    def apply_worker_releases(self, metadata: PaceSlabMetadata) -> None:
        self.events.append("release")

    def apply_worker_assignments(self, metadata: PaceSlabMetadata) -> None:
        self.events.append("assign")


def _runner(events: list[str]) -> PaceModelRunner:
    runner = PaceModelRunner.__new__(PaceModelRunner)
    runner.pace_kv_cache = _FakeCache(events)
    runner._pace_connector = _FakeConnector(events)
    runner.model_config = SimpleNamespace(max_model_len=128)
    return runner


def _decoder_kv_cache_config():
    """A real KVCacheConfig with one causal decoder group, so
    `_has_slab_serviceable_groups` reports a slab-serviceable config without
    the native library (these are plain vLLM dataclasses)."""
    from vllm.v1.kv_cache_interface import (
        FullAttentionSpec,
        KVCacheConfig,
        KVCacheGroupSpec,
    )

    spec = FullAttentionSpec(
        block_size=16,
        num_kv_heads=8,
        head_size=128,
        dtype=torch.bfloat16,
        sliding_window=None,
        attention_chunk_size=None,
    )
    group = KVCacheGroupSpec(layer_names=["dec.0"], kv_cache_spec=spec)
    return KVCacheConfig(num_blocks=0, kv_cache_tensors=[], kv_cache_groups=[group])


class TestPaceModelRunnerPrefixLifecycle(unittest.TestCase):
    def test_resumed_assignment_is_applied_after_reset(self) -> None:
        events: list[str] = []
        runner = _runner(events)
        scheduler_output = SimpleNamespace(
            scheduled_new_reqs=[],
            finished_req_ids=set(),
            preempted_req_ids={"resumed"},
            kv_connector_metadata=PaceSlabMetadata(
                prefix_assignments={"resumed": ([10], 16)}
            ),
        )

        with (
            patch.object(CPUModelRunner, "finish_requests"),
            patch.object(CPUModelRunner, "add_requests"),
        ):
            PaceModelRunner.finish_requests(runner, scheduler_output)
            PaceModelRunner.add_requests(runner, scheduler_output)

        self.assertEqual(
            events,
            ["retain", "reset:resumed", "release", "assign"],
        )

    def test_sequences_release_recreate_and_assign_in_safe_order(self) -> None:
        events: list[str] = []
        runner = _runner(events)
        scheduler_output = SimpleNamespace(
            scheduled_new_reqs=[SimpleNamespace(req_id="reused")],
            finished_req_ids={"reused"},
            preempted_req_ids=set(),
            kv_connector_metadata=PaceSlabMetadata(
                prefix_assignments={"reused": ([10], 16)},
                evicted_cache_ids=[20],
            ),
        )

        with (
            patch.object(CPUModelRunner, "finish_requests"),
            patch.object(CPUModelRunner, "add_requests"),
        ):
            PaceModelRunner.finish_requests(runner, scheduler_output)
            PaceModelRunner.add_requests(runner, scheduler_output)

        self.assertEqual(
            events,
            [
                "retain",
                "remove:reused",
                "release",
                "create:reused",
                "assign",
            ],
        )

    def test_retain_happens_before_finished_sequence_removal(self) -> None:
        events: list[str] = []
        runner = _runner(events)
        scheduler_output = SimpleNamespace(
            scheduled_new_reqs=[],
            finished_req_ids={"finished"},
            preempted_req_ids=set(),
            kv_connector_metadata=PaceSlabMetadata(
                retain_plans={"finished": [(0, 10)]}
            ),
        )

        with (
            patch.object(CPUModelRunner, "finish_requests"),
            patch.object(CPUModelRunner, "add_requests"),
        ):
            PaceModelRunner.finish_requests(runner, scheduler_output)
            PaceModelRunner.add_requests(runner, scheduler_output)

        self.assertEqual(
            events,
            ["retain", "remove:finished", "release", "assign"],
        )


class TestPaceModelRunnerKVInitialization(unittest.TestCase):
    def test_installs_empty_kv_zeroer_for_slab_placeholders(self) -> None:
        runner = PaceModelRunner.__new__(PaceModelRunner)
        runner.device = torch.device("cpu")
        runner.kv_cache_config = SimpleNamespace(num_blocks=8)

        runner._init_kv_zero_meta()

        self.assertIsNotNone(runner.kv_block_zeroer)
        self.assertIsNone(runner.kv_block_zeroer._meta)
        runner.kv_block_zeroer.zero_block_ids([0])

    def test_rejects_extensible_kv_cache(self) -> None:
        with self.assertRaisesRegex(NotImplementedError, "extensible"):
            PaceModelRunner.initialize_kv_cache(
                PaceModelRunner.__new__(PaceModelRunner),
                MagicMock(),
                extensible=True,
            )

    @unittest.skipUnless(
        "kv_cache_allocation_context"
        in inspect.signature(CPUModelRunner.initialize_kv_cache).parameters,
        "allocation context unavailable",
    )
    def test_forwards_allocation_context(self) -> None:
        runner = PaceModelRunner.__new__(PaceModelRunner)
        runner.vllm_config = SimpleNamespace(kv_transfer_config=None)
        config = _decoder_kv_cache_config()
        runner.kv_cache_config = config
        cache = MagicMock(layer_names=[])
        allocation_context = MagicMock()

        with (
            patch.object(CPUModelRunner, "initialize_kv_cache") as mock_super,
            patch.object(
                PaceKVCache,
                "from_kv_cache_config",
                return_value=cache,
            ) as factory,
            patch("pace_vllm.v1.worker.cpu_model_runner.set_current_kv_cache"),
            patch(
                "pace_vllm.v1.worker.cpu_model_runner.get_shared_kv_cache_layers",
                return_value={},
            ),
        ):
            runner.initialize_kv_cache(
                config,
                kv_cache_allocation_context=allocation_context,
            )

        mock_super.assert_called_once_with(
            config,
            False,
            kv_cache_allocation_context=allocation_context,
            extensible=False,
        )
        factory.assert_called_once()

    def test_profiling_flag_is_forwarded_without_connector_registration(self) -> None:
        runner = PaceModelRunner.__new__(PaceModelRunner)
        runner.vllm_config = SimpleNamespace(
            kv_transfer_config=SimpleNamespace(kv_connector="PaceSlabConnector")
        )
        runner._pace_connector = None
        kv_cache_config = _decoder_kv_cache_config()

        with (
            patch.object(CPUModelRunner, "initialize_kv_cache") as super_init,
            patch.object(
                PaceKVCache,
                "from_kv_cache_config",
            ) as pace_factory,
        ):
            PaceModelRunner.initialize_kv_cache(
                runner,
                kv_cache_config,
                is_profiling=True,
            )

        super_init.assert_called_once_with(
            kv_cache_config,
            True,
            kv_cache_allocation_context=None,
            extensible=False,
        )
        pace_factory.assert_not_called()
        self.assertIsNone(runner._pace_connector)


class TestActiveRequestTracking(unittest.TestCase):
    def test_prepare_inputs_records_ordered_request_ids(self) -> None:
        runner = PaceModelRunner.__new__(PaceModelRunner)
        runner._pace_active_req_ids = None
        input_batch = SimpleNamespace(req_ids=["b", "a", "padding"], num_reqs=2)

        with patch.object(CPUModelRunner, "prepare_inputs", return_value=input_batch):
            result = runner.prepare_inputs("scheduler", "state", "desc", 0)

        self.assertIs(result, input_batch)
        self.assertEqual(runner._pace_active_req_ids, ("b", "a"))

    def test_execute_model_scopes_real_batch_marker(self) -> None:
        runner = PaceModelRunner.__new__(PaceModelRunner)
        runner._pace_active_req_ids = ("stale",)
        runner._pace_real_batch_active = False
        runner._pace_sample_req_ids = ("stale",)
        input_batch = SimpleNamespace(req_ids=["b", "a"], num_reqs=2)

        def fake_execute(_self, _scheduler_output, *args, **kwargs):
            self.assertTrue(runner._pace_real_batch_active)
            self.assertIsNone(runner._pace_active_req_ids)
            self.assertIsNone(runner._pace_sample_req_ids)
            runner.execute_model_state = SimpleNamespace(input_batch=input_batch)
            return "ok"

        with patch.object(CPUModelRunner, "execute_model", new=fake_execute):
            result = runner.execute_model("scheduler")

        self.assertEqual(result, "ok")
        self.assertFalse(runner._pace_real_batch_active)
        self.assertIsNone(runner._pace_active_req_ids)
        self.assertEqual(runner._pace_sample_req_ids, ("b", "a"))

    def test_sample_tokens_restores_and_clears_request_tracking(self) -> None:
        runner = PaceModelRunner.__new__(PaceModelRunner)
        runner._pace_active_req_ids = None
        runner._pace_real_batch_active = False
        runner._pace_sample_req_ids = ("b", "a")

        def fake_sample(_self, *args, **kwargs):
            self.assertTrue(runner._pace_real_batch_active)
            self.assertEqual(runner._pace_active_req_ids, ("b", "a"))
            self.assertIsNone(runner._pace_sample_req_ids)
            return "sampled"

        with patch.object(CPUModelRunner, "sample_tokens", new=fake_sample):
            result = runner.sample_tokens(None)

        self.assertEqual(result, "sampled")
        self.assertFalse(runner._pace_real_batch_active)
        self.assertIsNone(runner._pace_active_req_ids)
        self.assertIsNone(runner._pace_sample_req_ids)


class TestScopedKVInitializer(unittest.TestCase):
    def test_runner_resolves_the_patch_target(self) -> None:
        self.assertIs(
            CPUModelRunner.initialize_kv_cache.__globals__["init_kv_cache"],
            gpu_model_runner.init_kv_cache,
        )

    def test_restores_native_initializer_after_exception(self) -> None:
        native = gpu_model_runner.init_kv_cache
        with (
            patch.object(
                CPUModelRunner,
                "initialize_kv_cache",
                side_effect=RuntimeError("boom"),
            ),
            self.assertRaisesRegex(RuntimeError, "boom"),
        ):
            PaceModelRunner.initialize_kv_cache(
                PaceModelRunner.__new__(PaceModelRunner),
                _decoder_kv_cache_config(),
            )
        self.assertIs(gpu_model_runner.init_kv_cache, native)

    def test_dispatches_only_the_active_thread_to_pace(self) -> None:
        native = MagicMock(return_value="native")
        pace = MagicMock(return_value="pace")
        other_result = []

        with patch.object(gpu_model_runner, "init_kv_cache", native):
            with (
                patch.object(pace_runner, "_pace_init_kv_cache", pace),
                pace_runner._install_pace_kv_initializer(),
            ):
                self.assertEqual(gpu_model_runner.init_kv_cache(), "pace")
                thread = threading.Thread(
                    target=lambda: other_result.append(gpu_model_runner.init_kv_cache())
                )
                thread.start()
                thread.join()

            self.assertIs(gpu_model_runner.init_kv_cache, native)
        self.assertEqual(other_result, ["native"])


if __name__ == "__main__":
    unittest.main()
