# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

import argparse
import json
import os
import signal
import subprocess
import tempfile
import time
import unittest
from multiprocessing.connection import Listener
from pathlib import Path
from unittest import mock

import torch

from arguments import parse_multi_instance_config, verify_args
from datastructs import (
    BenchmarkArgs,
    CompletedBatch,
    GenerationArgs,
    GeneratorOutput,
    ModelArgs,
    MultiInstanceArgs,
    TokenArgs,
)
from benchmark_llm_multi_instance import (
    _accept_worker,
    _shutdown_workers,
    _terminate_process,
    _wait_until_ready,
)
from metrics import aggregate_instance_results
from numa import InstanceBinding, format_cpu_spec, resolve_bindings, worker_env


class TestMultiInstanceConfig(unittest.TestCase):
    def test_null_keeps_single_instance_mode(self):
        self.assertIsNone(parse_multi_instance_config(None))

    def test_instances_cannot_exceed_cores(self):
        with self.assertRaisesRegex(AssertionError, "cannot exceed total_cores"):
            parse_multi_instance_config({"total_cores": 2, "num_instances": 3})

    def test_required_values_are_parsed(self):
        parsed = parse_multi_instance_config(
            {
                "total_cores": 8,
                "num_instances": 2,
                "numa_corebind": "0-3;4-7",
                "numa_membind": "0",
            }
        )
        self.assertEqual(parsed.num_instances, 2)
        self.assertEqual(parsed.numa_corebind, "0-3;4-7")

    def test_missing_required_values_are_rejected(self):
        with self.assertRaisesRegex(AssertionError, "missing required fields"):
            parse_multi_instance_config({"total_cores": 8})


class TestBindings(unittest.TestCase):
    def _auto_bindings(self, allowed, total_cores, num_instances):
        with (
            mock.patch("numa._numa_node_for_cpu", return_value="0"),
            mock.patch("numa.os.sched_getaffinity", return_value=set(allowed)),
        ):
            return resolve_bindings(
                MultiInstanceArgs(
                    total_cores=total_cores,
                    num_instances=num_instances,
                )
            )

    def test_automatic_binding_uses_all_requested_cores(self):
        bindings = self._auto_bindings(range(8), total_cores=5, num_instances=2)
        self.assertEqual([binding.physcpubind for binding in bindings], ["0-2", "3-4"])
        self.assertEqual([binding.num_threads for binding in bindings], [3, 2])

    def test_automatic_binding_follows_allowed_cpus(self):
        bindings = self._auto_bindings(range(32, 64), total_cores=4, num_instances=2)
        self.assertEqual(
            [binding.physcpubind for binding in bindings], ["32-33", "34-35"]
        )

    def test_automatic_binding_handles_noncontiguous_cpus(self):
        allowed = [2, 3, 4, 8, 9, 10]
        bindings = self._auto_bindings(allowed, total_cores=6, num_instances=4)
        self.assertEqual(
            [binding.physcpubind for binding in bindings],
            ["2-3", "4,8", "9", "10"],
        )
        self.assertEqual([binding.num_threads for binding in bindings], [2, 2, 1, 1])

    def test_automatic_binding_rejects_more_cores_than_allowed(self):
        with self.assertRaisesRegex(AssertionError, "allowed to use"):
            self._auto_bindings([2, 3, 4, 5], total_cores=8, num_instances=2)

    def test_format_cpu_spec(self):
        self.assertEqual(format_cpu_spec([5]), "5")
        self.assertEqual(format_cpu_spec([0, 1, 2, 5, 7, 8]), "0-2,5,7-8")

    def test_manual_core_bindings_cannot_overlap(self):
        with self.assertRaisesRegex(AssertionError, "overlap"):
            resolve_bindings(
                MultiInstanceArgs(
                    total_cores=8,
                    num_instances=2,
                    numa_corebind="0-4;4-7",
                    numa_membind="0",
                )
            )


class TestWorkerEnv(unittest.TestCase):
    def test_worker_env_overrides_inherited_vllm_bind(self):
        binding = InstanceBinding(physcpubind="4-7", membind="0", num_threads=4)
        with mock.patch.dict(
            os.environ, {"VLLM_CPU_OMP_THREADS_BIND": "0-63"}, clear=False
        ):
            env = worker_env(binding, b"k" * 16)
        self.assertEqual(env["VLLM_CPU_OMP_THREADS_BIND"], "4-7")
        self.assertEqual(env["OMP_NUM_THREADS"], "4")


class TestAggregation(unittest.TestCase):
    def test_aggregate_counts_items_once_and_uses_common_wall_time(self):
        generation_args = GenerationArgs(
            input_tokens=10,
            output_tokens=5,
            batch_size=2,
            kv_cache_type="DYNAMIC",
            do_sample=False,
            manual_seed=0,
        )
        args = BenchmarkArgs(
            frameworks=["hf"],
            model_args=ModelArgs("test-model", torch.float32),
            generation_args=generation_args,
            use_real_data=False,
            num_runs=1,
            warmup_runs=1,
            verbose=False,
            output_dir="",
            token_args=TokenArgs(),
            system_metrics=False,
            multi_instance=MultiInstanceArgs(total_cores=4, num_instances=2),
        )
        completed = [
            CompletedBatch(
                instance_id=0,
                batch_id=0,
                output=GeneratorOutput(
                    total_time=1.0,
                    input_tokens=10,
                    total_tokens=15,
                    ttft=None,
                ),
                start_ns=100,
                end_ns=200,
            ),
            CompletedBatch(
                instance_id=1,
                batch_id=1,
                output=GeneratorOutput(
                    total_time=1.5,
                    input_tokens=10,
                    total_tokens=15,
                    ttft=None,
                ),
                start_ns=120,
                end_ns=220,
            ),
        ]
        result = aggregate_instance_results("hf", args, completed)
        self.assertEqual(result.num_runs, 1)
        self.assertEqual(result.metrics.total_tokens, 60)
        self.assertEqual(result.metrics.total_gen_tokens, 20)
        self.assertAlmostEqual(result.metrics.wall_time, 120 / 1e9)
        self.assertAlmostEqual(
            result.metrics.total_tps,
            result.metrics.total_tokens / result.metrics.wall_time,
        )
        self.assertEqual([item.num_batches for item in result.instance_metrics], [1, 1])
        json.dumps(result.to_dict())

        with self.assertRaisesRegex(AssertionError, "Expected 2 completed batches"):
            aggregate_instance_results("hf", args, completed[:1])


class TestWorkerRegistration(unittest.TestCase):
    def test_accept_raises_when_unconnected_worker_exits(self):
        exited = mock.Mock(poll=mock.Mock(return_value=3))
        running = mock.Mock(poll=mock.Mock(return_value=None))
        with tempfile.TemporaryDirectory() as temp_dir:
            listener = Listener(
                os.path.join(temp_dir, "control.sock"),
                family="AF_UNIX",
                authkey=b"k" * 32,
            )
            try:
                with mock.patch(
                    "benchmark_llm_multi_instance._WORKER_POLL_SECONDS", 0.05
                ):
                    with self.assertRaisesRegex(
                        RuntimeError,
                        "Instance 1 exited with code 3 during connect",
                    ):
                        _accept_worker(
                            listener,
                            {0: running, 1: exited},
                            connections={},
                        )
            finally:
                listener.close()

    def test_accept_ignores_exit_of_already_connected_worker(self):
        connected_then_exited = mock.Mock(poll=mock.Mock(return_value=9))
        missing = mock.Mock(poll=mock.Mock(return_value=5))
        with tempfile.TemporaryDirectory() as temp_dir:
            listener = Listener(
                os.path.join(temp_dir, "control.sock"),
                family="AF_UNIX",
                authkey=b"k" * 32,
            )
            try:
                with mock.patch(
                    "benchmark_llm_multi_instance._WORKER_POLL_SECONDS", 0.05
                ):
                    with self.assertRaisesRegex(
                        RuntimeError,
                        "Instance 1 exited with code 5 during connect",
                    ):
                        _accept_worker(
                            listener,
                            {0: connected_then_exited, 1: missing},
                            connections={0: object()},
                        )
            finally:
                listener.close()

    def test_wait_until_ready_raises_when_worker_exits_without_eof(self):
        exited = mock.Mock(poll=mock.Mock(return_value=7))
        running = mock.Mock(poll=mock.Mock(return_value=None))
        with (
            mock.patch("benchmark_llm_multi_instance._WORKER_POLL_SECONDS", 0.05),
            mock.patch("benchmark_llm_multi_instance.wait", return_value=[]),
        ):
            with self.assertRaisesRegex(
                RuntimeError, "Instance 1 exited with code 7 during timed run"
            ):
                _wait_until_ready(
                    [object()],
                    {0: running, 1: exited},
                    pending=[0, 1],
                    phase="timed run",
                )


def _is_running(pid):
    try:
        with open(f"/proc/{pid}/stat") as stat:
            return stat.read().rsplit(")", 1)[1].split()[0] != "Z"
    except FileNotFoundError:
        return False


class TestWorkerCleanup(unittest.TestCase):
    def _assert_stopped(self, pid):
        deadline = time.monotonic() + 2
        while _is_running(pid) and time.monotonic() < deadline:
            time.sleep(0.02)
        self.assertFalse(_is_running(pid))

    def _leader_with_child(self, child_script):
        leader = subprocess.Popen(
            ["bash", "-c", f"{child_script} & echo $!"],
            stdout=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        self.addCleanup(leader.stdout.close)
        child = int(leader.stdout.readline())
        self.addCleanup(lambda: _is_running(child) and os.kill(child, signal.SIGKILL))
        leader.wait()
        self.assertTrue(_is_running(child))
        return leader, child

    def test_children_of_an_exited_worker_are_terminated(self):
        leader, child = self._leader_with_child("sleep 300 >/dev/null")
        with mock.patch("benchmark_llm_multi_instance._TERMINATE_GRACE_SECONDS", 3.0):
            _terminate_process(leader)
        self._assert_stopped(child)

    def test_children_ignoring_sigterm_are_killed(self):
        leader, child = self._leader_with_child(
            "(trap '' TERM; exec sleep 300) >/dev/null"
        )
        with mock.patch("benchmark_llm_multi_instance._TERMINATE_GRACE_SECONDS", 0.5):
            _terminate_process(leader)
        self._assert_stopped(child)

    def test_shutdown_cleans_up_children_of_a_cleanly_exited_worker(self):
        leader, child = self._leader_with_child("sleep 300 >/dev/null")
        connection = mock.Mock()
        with mock.patch("benchmark_llm_multi_instance._TERMINATE_GRACE_SECONDS", 3.0):
            _shutdown_workers({0: connection}, {0: leader})
        connection.send.assert_called_once_with(("shutdown",))
        self._assert_stopped(child)


class TestSystemMetricsRejected(unittest.TestCase):
    def test_system_metrics_not_supported_with_multi_instance(self):
        sample = Path(__file__).with_name("benchmark_multi_instance_config.json")
        config = json.loads(sample.read_text())
        config["system_metrics"] = True
        config["output_dir"] = ""
        with tempfile.TemporaryDirectory() as temp_dir:
            path = os.path.join(temp_dir, "config.json")
            with open(path, "w") as f:
                json.dump(config, f)
            with self.assertRaisesRegex(
                AssertionError, "system_metrics is not supported"
            ):
                verify_args(argparse.Namespace(config=path))


if __name__ == "__main__":
    unittest.main()
