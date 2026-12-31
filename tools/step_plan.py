# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

import argparse

import torch
from transformers import AutoConfig

from pace.llm.attention.specs import resolve_text_config
from pace.llm.step import StepGenerationBackendConfig, plan_split
from pace.llm.step.attention import masked_prefill, use_grouped_attention
from pace.llm.step.budget import GIB, available_vram_bytes, device_workspace_bytes
from pace.llm.step.loading import count_parameters, meta_model, unchunk_if_unset
from pace.llm.step.prefix import interchangeable_length
from pace.llm.step.tree import round_queries
from pace.utils.device import gpu_available
from pace.utils.dtype import TorchDtypeResolver, runtime_dtype


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Report the FFN channel split STeP would choose for a VRAM budget, without loading weights. The split is solved exactly as the runtime solves it, so a deployment can be sized before anything is loaded."
    )
    parser.add_argument("model", help="HF hub id or local checkpoint directory")
    parser.add_argument("--vram-budget-gb", type=float, required=True)
    parser.add_argument("--max-seq-length", type=int, default=4096)
    parser.add_argument(
        "--dtype",
        default="bfloat16",
        help="bfloat16, float16, float32 or auto (runs in bfloat16)",
    )
    parser.add_argument(
        "--residual-backend", default="auto", choices=("auto", "pace", "torch")
    )
    parser.add_argument(
        "--speculation",
        default="auto",
        choices=("on", "off", "auto"),
        help="off reserves one KV cache; drafting reserves a second",
    )
    parser.add_argument(
        "--draft-kv-window",
        type=int,
        default=None,
        help="cap on the draft's cache, which then reserves no more than this",
    )
    parser.add_argument("--draft-kv-sink", type=int, default=256)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    step_config = StepGenerationBackendConfig(
        vram_budget_gb=args.vram_budget_gb,
        max_seq_length=args.max_seq_length,
        residual_backend=args.residual_backend,
        speculation=args.speculation,
        draft_kv_window=args.draft_kv_window,
        draft_kv_sink=args.draft_kv_sink,
    )
    dtype = runtime_dtype(TorchDtypeResolver.resolve(args.dtype))
    step_config.check_residual_backend(dtype)
    model_config = AutoConfig.from_pretrained(args.model)
    # The runtime's load_model() does this too. Without it the tool plans for a config the runtime never runs.
    unchunk_if_unset(model_config)
    # The runtime decides this on the loaded model. A meta model gives the same answer without loading weights.
    grouped = use_grouped_attention(meta_model(model_config))
    queries = (
        round_queries(
            step_config.tree_width, step_config.tree_depth, step_config.tree_mode
        )
        if step_config.speculation != "off"
        else [1]
    )
    on_gpu = gpu_available()
    requested = int(step_config.vram_budget_gb * GIB)
    budget = requested
    if on_gpu:
        budget = min(requested, available_vram_bytes(torch.cuda.current_device()))
    plan = plan_split(
        model_config,
        budget,
        step_config.max_seq_length,
        dtype,
        step_config.speculation,
        align=step_config.uses_pace_kernels(dtype),
        parameter_count=count_parameters(model_config),
        workspace=(
            device_workspace_bytes(torch.device("cuda"), dtype) if on_gpu else 0
        ),
        draft_kv_window=step_config.draft_kv_window,
        masked_prefill=masked_prefill(model_config, grouped, dtype),
        whole_prefill_beyond=interchangeable_length(model_config),
        decode_queries=queries if grouped else (),
    )
    memory, split = plan.memory, plan.split

    print(f"model      {args.model}")
    capped = (
        f", capped from {args.vram_budget_gb:.1f} GiB at what this GPU can give with 1 GiB kept free"
        if budget < requested
        else ""
    )
    print(f"budget     {budget / GIB:.1f} GiB{capped}")
    print(f"resident   {memory.describe(split.ratio)}")
    if not on_gpu:
        print(
            "no GPU     workspace not measured and budget not capped, so the runtime's split may be smaller"
        )
    print(
        f"fixed cost {memory.fixed / GIB:.2f} GiB, full model {memory.total / GIB:.2f} GiB"
    )
    print(f"split      {split.describe()}")
    print(f"residual aligned for the fast CPU kernel: {split.packable}")
    limit = getattr(resolve_text_config(model_config), "max_position_embeddings", None)
    beyond = (
        f", past the model's limit of {limit}"
        if limit and plan.longest_sequence > limit
        else ""
    )
    print(
        f"context    up to {plan.longest_sequence} tokens, with every FFN channel on the CPU{beyond}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
