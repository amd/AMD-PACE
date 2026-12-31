# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************


import os
import gc
import time
from datetime import datetime
from typing import Optional

from tqdm import tqdm

from arguments import get_args
from datastructs import (
    ModelArgs,
    GenerationArgs,
    TokenArgs,
    BenchmarkArgs,
    BenchmarkResults,
    BenchmarkResultsList,
    GeneratorOutput,
    GeneratorOutputAggregator,
    Metrics,
)
from metrics import SystemMonitor, calculate_metrics
from data import create_data_generator, load_benchmark_tokenizer
from frameworks import create_framework
from utils import PACE_LLM_INFO, PACE_LLM_ASSERT


def benchmark(
    framework: str,
    model_args: ModelArgs,
    generation_args: GenerationArgs,
    token_args: TokenArgs,
    use_real_data: bool = False,
    num_runs: Optional[int] = 10,
    warmup_runs: Optional[int] = 2,
    verbose: bool = False,
    system_metrics: bool = False,
):
    PACE_LLM_INFO(
        f"Running benchmark for model: {model_args.model_name} using {framework} framework"
    )
    if model_args.spec_config is not None:
        PACE_LLM_ASSERT(
            generation_args.input_tokens is None,
            "input_tokens must not be set for speculative decoding benchmarks.",
        )

    tokenizer = load_benchmark_tokenizer(model_args)
    data_gen = create_data_generator(
        tokenizer,
        generation_args,
        max_iter=warmup_runs + num_runs,
        use_real_data=use_real_data or model_args.spec_config is not None,
        deterministic=model_args.spec_config is not None,
    )

    # Start system monitor as soon as possible
    # to get the most accurate metrics
    if system_metrics:
        system_monitor = SystemMonitor()
        system_monitor.start()

    model = create_framework(framework, model_args, generation_args, token_args)

    # Warm-up runs
    PACE_LLM_INFO("Performing warm-up runs...")
    for _ in tqdm(range(warmup_runs), desc="Warming up"):
        model.generate(next(data_gen))
    PACE_LLM_INFO("Warm-up complete.")

    generator_outputs = GeneratorOutputAggregator(token_args)
    PACE_LLM_INFO("Starting timed runs...")
    for i in tqdm(range(num_runs), desc="Benchmarking"):
        inputs = next(data_gen)
        generation_output: GeneratorOutput = model.generate(inputs)
        generator_outputs.append(generation_output)
    PACE_LLM_INFO("Timed runs complete.")

    if system_metrics:
        system_monitor.stop()

    # Calculate metrics
    metrics: Metrics = calculate_metrics(
        batch_size=generation_args.batch_size,
        generator_outputs=generator_outputs,
        num_runs=num_runs,
    )

    benchmark_results = BenchmarkResults(
        framework=framework,
        model_args=model_args,
        generation_args=generation_args,
        num_runs=num_runs,
        warmup_runs=warmup_runs,
        metrics=metrics,
        system_metrics=system_monitor.get_history() if system_metrics else None,
    )

    if verbose:
        PACE_LLM_INFO(f"Benchmark results: {benchmark_results}")

    del model
    gc.collect()

    time.sleep(5)  # To allow garbage collection to complete
    return benchmark_results


def main():

    args: BenchmarkArgs = get_args()

    # Add more when needed
    benchmark_results_list = BenchmarkResultsList()
    for framework in args.frameworks:
        if args.multi_instance is None:
            benchmark_results = benchmark(
                framework,
                args.model_args,
                args.generation_args,
                args.token_args,
                args.use_real_data,
                args.num_runs,
                args.warmup_runs,
                args.verbose,
                args.system_metrics,
            )
        else:
            from benchmark_llm_multi_instance import benchmark_multi_instance

            benchmark_results = benchmark_multi_instance(framework, args)
        benchmark_results_list.append(benchmark_results)

    if args.output_dir:
        frameworks_tag = "-".join(args.frameworks)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        multi_instance_tag = (
            f"_mi{args.multi_instance.num_instances}"
            if args.multi_instance is not None
            else ""
        )
        output_file_prefix = os.path.join(
            args.output_dir,
            f"{frameworks_tag}_{args.model_args.model_name.replace('/', '--')}"
            f"_{args.model_args.dtype}_bs{args.generation_args.batch_size}"
            f"_it{'real' if args.generation_args.input_tokens is None else args.generation_args.input_tokens}"
            f"_nt{args.generation_args.output_tokens}"
            f"{multi_instance_tag}"
            f"_{timestamp}",
        )
        output_file = f"{output_file_prefix}_results.json"
        benchmark_results_list.dump(output_file)
        PACE_LLM_INFO(f"Results saved to: {output_file}")


if __name__ == "__main__":
    main()
