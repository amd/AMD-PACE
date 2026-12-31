# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

import os
import random
import shutil
import signal
import subprocess
import tempfile
import time
from multiprocessing import current_process
from multiprocessing.connection import Connection, Listener, wait
from typing import Dict, Iterable, List

import torch

from data import create_data_generator, load_benchmark_tokenizer
from datastructs import (
    BenchmarkArgs,
    BenchmarkResults,
    CompletedBatch,
)
from metrics import aggregate_instance_results
from numa import resolve_bindings, worker_command, worker_env
from utils import PACE_LLM_ASSERT, PACE_LLM_INFO

# Wake interval only: no run/load deadline. Alive workers may wait forever.
_WORKER_POLL_SECONDS = 1.0
_TERMINATE_GRACE_SECONDS = 10.0


def _group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    return True


def _terminate_process(proc: subprocess.Popen) -> None:
    # Each worker leads its own process group (start_new_session), so signalling
    # the group also reaches children the framework spawned, even after the
    # worker itself has exited.
    pgid = proc.pid
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        proc.wait()
        return
    deadline = time.monotonic() + _TERMINATE_GRACE_SECONDS
    while time.monotonic() < deadline:
        if proc.poll() is not None and not _group_alive(pgid):
            return
        time.sleep(0.1)
    try:
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait()


def _shutdown_workers(
    connections: Dict[int, Connection], processes: Dict[int, subprocess.Popen]
) -> None:
    for connection in connections.values():
        try:
            connection.send(("shutdown",))
        except (BrokenPipeError, EOFError, OSError):
            pass
    for instance_id, process in processes.items():
        if instance_id in connections:
            try:
                process.wait(timeout=_TERMINATE_GRACE_SECONDS)
            except subprocess.TimeoutExpired:
                pass
        _terminate_process(process)
    for connection in connections.values():
        connection.close()


def _receive(connection: Connection, instance_id: int):
    try:
        message = connection.recv()
    except EOFError as error:
        raise RuntimeError(f"Instance {instance_id} exited unexpectedly.") from error
    if message[0] == "error":
        _, phase, details = message
        raise RuntimeError(f"Instance {instance_id} failed during {phase}:\n{details}")
    return message


def _wait_until_ready(
    objects: List,
    processes: Dict[int, subprocess.Popen],
    pending: Iterable[int],
    *,
    phase: str,
) -> List:
    # Short timeout only so we can poll worker exits. A forked child can keep the
    # control socket open after the worker dies, so wait() alone may never EOF.
    while True:
        ready = wait(objects, timeout=_WORKER_POLL_SECONDS)
        if ready:
            return ready
        for instance_id in pending:
            exit_code = processes[instance_id].poll()
            if exit_code is not None:
                raise RuntimeError(
                    f"Instance {instance_id} exited with code {exit_code} "
                    f"during {phase}."
                )


def _accept_worker(
    listener: Listener,
    processes: Dict[int, subprocess.Popen],
    connections: Dict[int, Connection],
) -> Connection:
    _wait_until_ready(
        [listener._listener._socket],
        processes,
        [instance_id for instance_id in processes if instance_id not in connections],
        phase="connect",
    )
    return listener.accept()


def benchmark_multi_instance(framework: str, args: BenchmarkArgs) -> BenchmarkResults:
    config = args.multi_instance
    PACE_LLM_ASSERT(config is not None, "multi_instance configuration is required.")
    PACE_LLM_ASSERT(
        shutil.which("numactl") is not None,
        "'numactl' is required for multi-instance benchmarks.",
    )
    bindings = resolve_bindings(config)
    authkey = bytes(current_process().authkey)
    processes: Dict[int, subprocess.Popen] = {}
    connections: Dict[int, Connection] = {}

    with tempfile.TemporaryDirectory(prefix="pace-benchmark-") as temp_dir:
        control_socket = os.path.join(temp_dir, "control.sock")
        listener = Listener(control_socket, family="AF_UNIX", authkey=authkey)
        try:
            for instance_id, binding in enumerate(bindings):
                env = worker_env(binding, authkey)
                command = worker_command(
                    binding, framework, instance_id, control_socket
                )
                PACE_LLM_INFO(
                    f"[{framework}][instance {instance_id}] "
                    f"physcpubind={binding.physcpubind}, "
                    f"membind={binding.membind}, "
                    f"OMP_NUM_THREADS={binding.num_threads}"
                )
                processes[instance_id] = subprocess.Popen(
                    command, env=env, start_new_session=True
                )

            for _ in range(config.num_instances):
                connection = _accept_worker(listener, processes, connections)
                message = connection.recv()
                PACE_LLM_ASSERT(
                    message[0] == "hello", f"Unexpected worker message: {message[0]}"
                )
                instance_id = message[1]
                PACE_LLM_ASSERT(
                    instance_id not in connections,
                    f"Duplicate instance ID {instance_id}.",
                )
                connections[instance_id] = connection

            init_message = (
                "init",
                args.model_args,
                args.generation_args,
                args.token_args,
                args.warmup_runs,
            )
            for connection in connections.values():
                connection.send(init_message)

            pending_ready = set(connections)
            while pending_ready:
                ready_connections = _wait_until_ready(
                    [connections[instance_id] for instance_id in pending_ready],
                    processes,
                    pending_ready,
                    phase="load",
                )
                for connection in ready_connections:
                    instance_id = next(
                        key for key, value in connections.items() if value == connection
                    )
                    message = _receive(connection, instance_id)
                    PACE_LLM_ASSERT(
                        message[0] == "ready",
                        f"Unexpected worker message: {message[0]}",
                    )
                    pending_ready.remove(instance_id)

            random.seed(args.generation_args.manual_seed)
            torch.manual_seed(args.generation_args.manual_seed)
            tokenizer = load_benchmark_tokenizer(args.model_args)
            data_generator = create_data_generator(
                tokenizer,
                args.generation_args,
                max_iter=args.num_runs * config.num_instances,
                use_real_data=(
                    args.use_real_data or args.model_args.spec_config is not None
                ),
                deterministic=args.model_args.spec_config is not None,
            )
            next_batch_id = 0
            sent: Dict[int, int] = {instance_id: 0 for instance_id in connections}
            busy: Dict[Connection, int] = {}
            completed = []

            for instance_id in sorted(connections):
                connections[instance_id].send(
                    ("run", next_batch_id, next(data_generator))
                )
                busy[connections[instance_id]] = instance_id
                sent[instance_id] += 1
                next_batch_id += 1

            while busy:
                for connection in _wait_until_ready(
                    list(busy),
                    processes,
                    busy.values(),
                    phase="timed run",
                ):
                    instance_id = busy[connection]
                    message = _receive(connection, instance_id)
                    PACE_LLM_ASSERT(
                        message[0] == "done",
                        f"Unexpected worker message: {message[0]}",
                    )
                    _, batch_id, output, start_ns, end_ns = message
                    completed.append(
                        CompletedBatch(
                            instance_id=instance_id,
                            batch_id=batch_id,
                            output=output,
                            start_ns=start_ns,
                            end_ns=end_ns,
                        )
                    )
                    if sent[instance_id] < args.num_runs:
                        connection.send(("run", next_batch_id, next(data_generator)))
                        sent[instance_id] += 1
                        next_batch_id += 1
                    else:
                        del busy[connection]

            result = aggregate_instance_results(framework, args, completed)
            if args.verbose:
                PACE_LLM_INFO(f"Benchmark results: {result}")
            return result
        finally:
            _shutdown_workers(connections, processes)
            listener.close()
