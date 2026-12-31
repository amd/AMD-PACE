# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

import argparse
import os
import json
from importlib.util import find_spec
from typing import List, Optional

import torch

from utils import PACE_LLM_ASSERT
from datastructs import (
    ModelArgs,
    GenerationArgs,
    TokenArgs,
    BenchmarkArgs,
    MultiInstanceArgs,
)

# Local rather than pace.utils.dtype: HF, vLLM and ZenTorch runs must not need
# PACE installed. "auto" stays a string: PACE resolves it per model, and HF and
# vLLM accept it.
DTYPES = {
    "bf16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
    "fp16": torch.float16,
    "float16": torch.float16,
    "fp32": torch.float32,
    "float32": torch.float32,
    "float": torch.float32,
    "auto": "auto",
}


def check_if_lib_available(packages: List[str]):
    """
    Check if the given packages are installed.

    Args:
        packages (List[str]): List of package names to check.

    Raises:
        AssertionError: If any of the packages are not installed.
    """
    for package in packages:
        PACE_LLM_ASSERT(
            find_spec(package),
            f"The library {package} is not installed, and is required for this benchmark.",
        )


def verify_input_config(spec_config: Optional[dict], generation_args: dict):
    has_input_tokens = "input_tokens" in generation_args
    input_tokens = generation_args.get("input_tokens")
    if spec_config is not None:
        PACE_LLM_ASSERT(
            input_tokens is None,
            "input_tokens must be omitted or null when spec_config is provided.",
        )
        return

    PACE_LLM_ASSERT(
        has_input_tokens and isinstance(input_tokens, int) and input_tokens >= 1,
        "input_tokens must be a positive integer.",
    )


def verify_and_convert_operators(operators: dict) -> dict:
    """
    Verify and convert the operators to the required format.

    Args:
        operators (dict): Dictionary of operators to verify and convert.

    Returns:
        dict: Verified and converted operators.
    """
    from pace.llm.ops import LLMOperatorType, LLMBackendType
    from pace.llm.attention import AttentionBackendType

    verified_operators = {}
    for key, value in operators.items():
        key, value = key.lower(), value.lower()
        PACE_LLM_ASSERT(
            key in [op.value for op in LLMOperatorType],
            f"Unsupported operator type: {key}, only {list([value.value for value in LLMOperatorType])} are supported.",
        )
        op_key = LLMOperatorType(key)
        if op_key == LLMOperatorType.Attention:
            PACE_LLM_ASSERT(
                value.upper() in AttentionBackendType.__members__,
                f"Unsupported attention backend: {value}, "
                f"only {list(AttentionBackendType.__members__)} are supported.",
            )
            verified_operators[op_key] = AttentionBackendType[value.upper()]
        else:
            PACE_LLM_ASSERT(
                value.upper() in LLMBackendType.__members__,
                f"Unsupported backend type: {value}, "
                f"only {list(LLMBackendType.__members__)} are supported.",
            )
            verified_operators[op_key] = LLMBackendType[value.upper()]
    return verified_operators


def parse_multi_instance_config(value: Optional[dict]) -> Optional[MultiInstanceArgs]:
    if value is None:
        return None
    PACE_LLM_ASSERT(
        isinstance(value, dict), "multi_instance must be an object or null."
    )
    required = {"total_cores", "num_instances"}
    missing = required - value.keys()
    PACE_LLM_ASSERT(
        not missing,
        f"multi_instance is missing required fields: {sorted(missing)}",
    )
    for field_name in required:
        PACE_LLM_ASSERT(
            isinstance(value[field_name], int)
            and not isinstance(value[field_name], bool),
            f"multi_instance.{field_name} must be an integer.",
        )
    for field_name in ("numa_corebind", "numa_membind"):
        PACE_LLM_ASSERT(
            value.get(field_name) is None or isinstance(value[field_name], str),
            f"multi_instance.{field_name} must be a string or null.",
        )
    args = MultiInstanceArgs(
        total_cores=value["total_cores"],
        num_instances=value["num_instances"],
        numa_corebind=value.get("numa_corebind"),
        numa_membind=value.get("numa_membind"),
    )
    PACE_LLM_ASSERT(args.total_cores >= 1, "total_cores must be positive.")
    PACE_LLM_ASSERT(args.num_instances >= 1, "num_instances must be positive.")
    PACE_LLM_ASSERT(
        args.num_instances <= args.total_cores,
        "num_instances cannot exceed total_cores.",
    )
    return args


def verify_args(args) -> dict:

    PACE_LLM_ASSERT(
        os.path.exists(args.config),
        f"Config file does not exist: {args.config}, please provide a valid path.",
    )

    config = {}
    with open(args.config, "r") as f:
        config_args = json.load(f)
        for key, value in config_args.items():
            config[key] = value

    frameworks = config.get("frameworks")
    if not isinstance(frameworks, list):
        config["frameworks"] = [frameworks]

    for framework in config["frameworks"]:
        if framework == "hf":
            check_if_lib_available(["transformers"])
        elif framework == "vllm":
            check_if_lib_available(["vllm"])
        elif framework == "pace":
            check_if_lib_available(["pace"])
        elif framework == "vllm_zentorch":
            check_if_lib_available(["vllm", "zentorch"])
        elif framework == "zentorch":
            check_if_lib_available(["zentorch"])
        else:
            PACE_LLM_ASSERT(
                False,
                f"Unsupported framework: {framework}, only 'hf', 'vllm', 'vllm_zentorch', 'zentorch' and 'pace' are supported.",
            )

    dtype = str(config["model_args"]["dtype"]).lower()
    PACE_LLM_ASSERT(
        dtype in DTYPES,
        f"Unsupported dtype: {config['model_args']['dtype']}, expected one of {list(DTYPES)}.",
    )
    config["model_args"]["dtype"] = DTYPES[dtype]

    # Only check if pace is one of the frameworks
    if "llm_operators" in config["model_args"] and "pace" in config["frameworks"]:
        PACE_LLM_ASSERT(
            isinstance(config["model_args"]["llm_operators"], dict),
            "llm_operators must be a dictionary.",
        )
        config["model_args"]["llm_operators"] = verify_and_convert_operators(
            config["model_args"]["llm_operators"]
        )

    spec_config = config["model_args"].get("spec_config")
    if spec_config is not None:
        PACE_LLM_ASSERT(
            "model_name" in spec_config,
            "spec_config must contain 'model_name'.",
        )
        PACE_LLM_ASSERT(
            "num_speculated_tokens" in spec_config,
            "spec_config must contain 'num_speculated_tokens'.",
        )

    verify_input_config(spec_config, config["generation_args"])
    PACE_LLM_ASSERT(
        config["generation_args"]["output_tokens"] >= 1,
        "output_tokens must be a positive integer.",
    )
    PACE_LLM_ASSERT(
        config["generation_args"]["batch_size"] >= 1,
        "batch_size must be a positive integer.",
    )
    PACE_LLM_ASSERT(
        isinstance(config["generation_args"]["manual_seed"], int)
        and config["generation_args"]["manual_seed"] >= 0,
        "manual_seed must be a non-negative integer if provided.",
    )

    PACE_LLM_ASSERT(
        config["generation_args"]["kv_cache_type"]
        in ["BMC", "DYNAMIC", "SLAB_POOL", "PAGED"],
        "kv_cache_type must be 'BMC', 'DYNAMIC', 'SLAB_POOL', or 'PAGED'.",
    )

    PACE_LLM_ASSERT(config["num_runs"] >= 1, "num_runs must be a positive integer.")
    multi_instance = parse_multi_instance_config(config.get("multi_instance"))
    config["multi_instance"] = multi_instance
    PACE_LLM_ASSERT(
        multi_instance is None or not config["system_metrics"],
        "system_metrics is not supported with multi_instance.",
    )
    PACE_LLM_ASSERT(
        config["warmup_runs"] >= 0, "warm_up_runs must be a non-negative integer."
    )
    # Check if the path to the file is valid
    if config["output_dir"]:
        PACE_LLM_ASSERT(
            os.path.exists(os.path.dirname(config["output_dir"])),
            f"Invalid path to the output file: {config['output_dir']}",
        )
        os.makedirs(config["output_dir"], exist_ok=True)

    # Either verbose or output_dir should be True
    PACE_LLM_ASSERT(
        config["verbose"] or config["output_dir"],
        f"Either verbose or output_dir should be True, but got verbose={config['verbose']} and output_dir={config['output_dir']}",
    )

    return config


def get_args() -> BenchmarkArgs:

    description = """
        This script benchmarks the offline generation performance
        of LLM models, for the given framework and model.
    """

    epilog = """
        Example usage:
        python benchmark_llm_throughput.py
            --config ./benchmark_config.json
    """

    parser = argparse.ArgumentParser(
        description=description,
        epilog=epilog,
    )

    # Example config file:
    # {
    #     "frameworks": [
    #         "hf",
    #         "pace"
    #     ],                                        // List of frameworks to benchmark
    #     "model_args": {
    #         "model_name": "meta-llama/Llama-3.1-8B", // Name of the model to benchmark
    #         "dtype": "bf16",                      // Data type for model inputs and outputs
    #         "llm_operators": {                    // PACE specific operator configurations
    #             "Norm": "NATIVE",
    #             "QKVProjection": "TPP",
    #             "Attention" : "SLAB",
    #             "OutProjection": "TPP",
    #             "MLP": "TPP",
    #             "LMHead": "NATIVE"
    #         },
    #         "spec_config": null,                  // Set for speculative decoding
    #     },
    #     "use_real_data": true,                    // Whether to use real data for benchmarking
    #     "generation_args": {
    #         "input_tokens": 128,                  // Fixed length: pad or truncate
    #         "output_tokens": 128,                 // Number of output tokens
    #         "batch_size": 1,                      // Batch size for benchmarking
    #         "kv_cache_type": "BMC",               // Type of KV cache to use (BMC or DYNAMIC)
    #         "do_sample": false,                   // Whether to use sampling for generation
    #         "manual_seed": 0                      // Seed for random number generation
    #     },
    #     "warmup_runs": 2,                         // Number of warmup runs before actual benchmarking
    #     "num_runs": 5,                            // Number of runs to perform for benchmarking
    #     "verbose": true,                          // Whether to print detailed logs of output
    #     "output_dir": "./benchmark_results",      // Directory to save the benchmarking results
    #     "token_metrics": {
    #         "time_to_first_token": true,          // Whether to collect time to first token metrics
    #         "time_per_tokens": false              // Whether to collect time per token metrics
    #     },
    #     "system_metrics": false                   // Whether to collect system-level metrics
    # }

    parser.add_argument(
        "--config",
        "-c",
        type=str,
        default=None,
        help="Path to the config file.",
        required=True,
    )

    args = parser.parse_args()
    config = verify_args(args)

    model_args = ModelArgs(
        model_name=config["model_args"]["model_name"],
        dtype=config["model_args"]["dtype"],
        llm_operators=config["model_args"].get("llm_operators", {}),
        spec_config=config["model_args"].get("spec_config", None),
    )
    generation_args = GenerationArgs(
        input_tokens=config["generation_args"].get("input_tokens"),
        output_tokens=config["generation_args"]["output_tokens"],
        batch_size=config["generation_args"]["batch_size"],
        kv_cache_type=config["generation_args"]["kv_cache_type"],
        do_sample=config["generation_args"]["do_sample"],
        manual_seed=config["generation_args"]["manual_seed"],
    )

    token_args = TokenArgs(
        time_to_first_token=config["token_metrics"]["time_to_first_token"],
        time_per_tokens=config["token_metrics"]["time_per_tokens"],
    )

    benchmark_args = BenchmarkArgs(
        frameworks=config["frameworks"],
        model_args=model_args,
        use_real_data=config["use_real_data"],
        generation_args=generation_args,
        num_runs=config["num_runs"],
        warmup_runs=config["warmup_runs"],
        verbose=config["verbose"],
        output_dir=config["output_dir"],
        token_args=token_args,
        system_metrics=config["system_metrics"],
        multi_instance=config["multi_instance"],
    )

    return benchmark_args
