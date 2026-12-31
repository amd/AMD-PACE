# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

import torch
from transformers import AutoConfig, PretrainedConfig, PreTrainedTokenizerBase

from pace.llm.attention.specs import resolve_text_config
from pace.llm.step.budget import ffn_layout
from pace.llm.step.loading import meta_model
from pace.llm.step.tree import AttentionWindows
from pace.llm.utils import quantization_method
from pace.utils.logging import PACE_LLM_ASSERT

# Their hidden states grow past 65504, the largest float16 value, so in float16 they become infinite and the logits NaN.
_NOT_IN_FLOAT16 = ("gemma2", "gemma3", "gemma3_text")


def check_dtype(config: PretrainedConfig, dtype: torch.dtype) -> None:
    """
    Refuse a dtype the model's own activations overflow.

    Args:
        config: The checkpoint's HF config.
        dtype: Runtime dtype.
    """
    if dtype != torch.float16:
        return
    types = {config.model_type, resolve_text_config(config).model_type}
    overflowing = min(types.intersection(_NOT_IN_FLOAT16), default=None)
    PACE_LLM_ASSERT(
        overflowing is None,
        f"{overflowing} overflows float16, which makes its logits NaN; use bfloat16 or float32",
    )


def check_supported(config: PretrainedConfig) -> None:
    """
    Refuse, with the reason, a model STeP cannot split.

    STeP drafts with the FFN channels it holds on the GPU and verifies a tree of drafts in one pass. That needs a decoder-only model with dense FFNs whose weights split by channel, and layers whose attention a mask can express.

    Args:
        config: The checkpoint's HF config.
    """
    PACE_LLM_ASSERT(
        not getattr(config, "is_encoder_decoder", False),
        "this is an encoder-decoder model; STeP runs decoder-only models",
    )
    method = quantization_method(config)
    PACE_LLM_ASSERT(
        not method or "fp8" in method,
        f"this checkpoint is quantized with {method}, whose packed weights cannot be split by channel; use the unquantized original",
    )
    text_config = resolve_text_config(config)
    recurrent = sorted(
        {
            kind
            for kind in getattr(text_config, "block_types", None) or []
            if kind != "attention"
        }
    )
    PACE_LLM_ASSERT(
        not recurrent,
        f"this model has {', '.join(recurrent)} layers, whose state cannot follow the branches of a tree of drafts",
    )
    PACE_LLM_ASSERT(
        not any(getattr(text_config, "activation_sparsity_pattern", None) or []),
        "this model keeps only the FFN channels above a threshold taken over all of them, so its channels cannot be split between the GPU and the CPU",
    )
    AttentionWindows.of(config)
    try:
        ffn_layout(config)
    except ValueError as error:
        PACE_LLM_ASSERT(
            False,
            f"transformers cannot build {config.model_type} as a text generator: {error}",
        )


def check_tokenizer(
    tokenizer: PreTrainedTokenizerBase, config: PretrainedConfig
) -> None:
    """
    Refuse a tokenizer with more tokens than the model embeds, since its higher ids would index past the embedding and fault the GPU.

    transformers converts Mistral's tekken.json into such a tokenizer when mistral-common is not installed.

    Args:
        tokenizer: The tokenizer prompts will go through.
        config: The checkpoint's HF config.
    """
    rows = meta_model(config).get_input_embeddings().num_embeddings
    PACE_LLM_ASSERT(
        len(tokenizer) <= rows,
        f"the tokenizer has {len(tokenizer)} tokens and the model embeds {rows}, so its higher ids would index past the embedding. A checkpoint that ships Mistral's tekken.json needs mistral-common to tokenize.",
    )


def supported_config(model_name_or_path: str) -> PretrainedConfig:
    """
    Read a checkpoint's config and refuse the model if STeP cannot split it, before any weights are fetched.

    Args:
        model_name_or_path: HF hub id or local directory.

    Returns:
        PretrainedConfig: The config.
    """
    try:
        config = AutoConfig.from_pretrained(model_name_or_path, trust_remote_code=False)
    except ValueError as error:
        PACE_LLM_ASSERT(
            "trust_remote_code" not in str(error),
            f"{model_name_or_path} loads through code of its own, which STeP does not run",
        )
        raise
    check_supported(config)
    return config
