# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

import argparse
import gc
import os
import random
import time
import traceback
from dataclasses import replace
from multiprocessing import current_process
from multiprocessing.connection import Client

import torch

from data import create_data_generator, load_benchmark_tokenizer
from frameworks import create_framework
from utils import PACE_LLM_ASSERT


def run_worker(framework: str, instance_id: int, control_socket: str) -> None:
    authkey = bytes.fromhex(os.environ["PACE_BENCH_AUTHKEY"])
    current_process().authkey = authkey
    connection = Client(control_socket, family="AF_UNIX", authkey=authkey)
    connection.send(("hello", instance_id, os.getpid()))
    model = None
    try:
        message = connection.recv()
        PACE_LLM_ASSERT(message[0] == "init", "Worker expected init message.")
        _, model_args, generation_args, token_args, warmup_runs = message
        try:
            random.seed(generation_args.manual_seed + instance_id)
            torch.manual_seed(generation_args.manual_seed + instance_id)
            tokenizer = load_benchmark_tokenizer(model_args)
            model = create_framework(framework, model_args, generation_args, token_args)
            warmup_args = replace(
                generation_args,
                input_tokens=(
                    generation_args.input_tokens
                    if generation_args.input_tokens is not None
                    else 128
                ),
            )
            warmup_generator = create_data_generator(
                tokenizer,
                warmup_args,
                max_iter=1,
                use_real_data=False,
                deterministic=False,
            )
            warmup_inputs = next(warmup_generator)
            for _ in range(warmup_runs):
                model.generate(warmup_inputs)
            connection.send(("ready",))
        except Exception:
            connection.send(
                ("error", "initialization or warmup", traceback.format_exc())
            )
            return

        while True:
            try:
                message = connection.recv()
            except EOFError:
                return
            if message[0] == "shutdown":
                return
            PACE_LLM_ASSERT(message[0] == "run", "Worker expected run message.")
            _, batch_id, inputs = message
            try:
                start_ns = time.perf_counter_ns()
                output = model.generate(inputs)
                end_ns = time.perf_counter_ns()
                connection.send(("done", batch_id, output, start_ns, end_ns))
            except Exception:
                connection.send(("error", "timed generation", traceback.format_exc()))
                return
    finally:
        if model is not None:
            del model
        gc.collect()
        connection.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--framework", required=True)
    parser.add_argument("--instance-id", type=int, required=True)
    parser.add_argument("--control-socket", required=True)
    args = parser.parse_args()
    run_worker(args.framework, args.instance_id, args.control_socket)


if __name__ == "__main__":
    main()
