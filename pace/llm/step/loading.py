# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

import copy
from contextlib import contextmanager

import torch
import torch.nn as nn
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoModelForMultimodalLM,
)
from transformers.integrations.finegrained_fp8 import Fp8Dequantize

from pace.llm.attention.specs import resolve_text_config
from pace.llm.utils import dequantization_config, drop_quantization_config
from pace.utils.logging import PACE_LLM_ASSERT, PACE_LLM_INFO

_ACTIVATION_KEYS = ("hidden_act", "hidden_activation", "activation_function")


def is_multimodal(config) -> bool:
    """
    Whether a config wraps a language model alongside a vision or audio tower.

    Args:
        config: An HF config.

    Returns:
        bool: True for a multimodal wrapper.
    """
    return hasattr(config, "vision_config") or hasattr(config, "audio_config")


def activation_of(config) -> str:
    """
    Read the FFN activation name from a text config.

    Llama, Mistral and Qwen name this field `hidden_act`; Gemma names it `hidden_activation`, OPT and XGLM `activation_function`.

    Args:
        config: A text config, as returned by `resolve_text_config`.

    Returns:
        str: The activation name.
    """
    found = next(
        (
            name
            for key in _ACTIVATION_KEYS
            if (name := getattr(config, key, None)) is not None
        ),
        None,
    )
    PACE_LLM_ASSERT(
        found is not None,
        f"config names no FFN activation under any of {_ACTIVATION_KEYS}",
    )
    return found


def model_class(config):
    """
    The auto class a checkpoint loads through.

    Multimodal checkpoints are not registered under `AutoModelForCausalLM`, so image-text ones load through `AutoModelForImageTextToText` and audio-text ones, such as Voxtral and Qwen2-Audio, through `AutoModelForMultimodalLM`.

    Args:
        config: An HF config.

    Returns:
        The transformers auto class.
    """
    if hasattr(config, "vision_config"):
        return AutoModelForImageTextToText
    if is_multimodal(config):
        return AutoModelForMultimodalLM
    return AutoModelForCausalLM


def unchunk_if_unset(config) -> None:
    """
    Give chunked-attention layers with no chunk size one chunk spanning the whole context.

    Llama 4 marks its RoPE layers chunked, and Llama Guard 4 sets no chunk size, which transformers cannot run. One chunk as long as the context attends as full attention does.

    Args:
        config: An HF config, changed in place.
    """
    text_config = resolve_text_config(config)
    layer_types = getattr(text_config, "layer_types", None) or []
    if (
        "chunked_attention" in layer_types
        and getattr(text_config, "attention_chunk_size", None) is None
    ):
        text_config.attention_chunk_size = text_config.max_position_embeddings
        PACE_LLM_INFO(
            "chunked-attention layers with no attention_chunk_size: one chunk spans the whole context"
        )


def meta_model(config) -> nn.Module:
    """
    Build the model a checkpoint loads into on the meta device, so no weights are allocated.

    It is built through the class `load_model` loads it with, and without its quantization record, so it has what the runtime loads: a vision tower and tied embeddings included, FP8 weights at their dequantized size.

    Args:
        config: The checkpoint's HF config. It is not modified.

    Returns:
        nn.Module: The model, its parameters on the meta device.
    """
    config = copy.deepcopy(config)
    drop_quantization_config(config, resolve_text_config(config))
    with torch.device("meta"):
        return model_class(config).from_config(config)


def count_parameters(config) -> int:
    """
    Count a checkpoint's parameters from its config, without allocating any weights.

    Args:
        config: The checkpoint's HF config. It is not modified.

    Returns:
        int: Parameter count of `meta_model(config)`.
    """
    return sum(parameter.numel() for parameter in meta_model(config).parameters())


def load_model(model_name_or_path: str, dtype: torch.dtype):
    """
    Load a checkpoint's language model on the host, dequantizing and unwrapping as needed.

    Multimodal checkpoints keep their vision tower, unused. FP8 checkpoints are dequantized by transformers as they load, through the `quantization_config` from `dequantization_config`, since quantized weights cannot be channel-split. transformers' record of that conversion is dropped, so the model saves with dense weights.

    Args:
        model_name_or_path: HF hub id or local directory.
        dtype: Load dtype.

    Returns:
        The loaded model.
    """
    config = AutoConfig.from_pretrained(model_name_or_path)
    unchunk_if_unset(config)
    settings = {"config": config, "dtype": dtype, "low_cpu_mem_usage": True}

    quantization = dequantization_config(config, dtype)
    if quantization is not None:
        settings["quantization_config"] = quantization

    if is_multimodal(config):
        PACE_LLM_INFO(
            "multimodal checkpoint: splitting the text decoder only, the vision or audio tower is unmodified"
        )
    model = model_class(config).from_pretrained(model_name_or_path, **settings)

    if quantization is not None:
        drop_quantization_config(model.config, resolve_text_config(model.config))
        _drop_fp8_conversion(model)
    return model


def _drop_fp8_conversion(model: nn.Module) -> None:
    """
    Drop the FP8 dequantization transformers recorded at load.

    `save_pretrained` reverses every recorded conversion, which would quantize the dense weights back to FP8.

    Args:
        model: Model loaded from an FP8 checkpoint with dequantization on.
    """
    kept = []
    for conversion in getattr(model, "_weight_conversions", None) or []:
        operations = getattr(conversion, "operations", [])
        if any(isinstance(operation, Fp8Dequantize) for operation in operations):
            PACE_LLM_ASSERT(
                len(operations) == 1,
                "this checkpoint's FP8 weights are also merged or split as they load, which STeP cannot save back",
            )
            continue
        kept.append(conversion)
    model._weight_conversions = kept
    model.hf_quantizer = None


def move_to_device(module: nn.Module, device: torch.device) -> nn.Module:
    """
    Move a module to a GPU, copying each host parameter through a clone.

    A copy to the GPU straight from a memory-mapped checkpoint can leave a private host copy of every page until the file is unmapped. Cloning first holds one extra tensor at a time. Buffers are small and move through `module.to`.

    Args:
        module: Module whose parameters may be views of a memory-mapped checkpoint.
        device: Destination device.

    Returns:
        The module, on `device`.
    """
    if device.type != "cpu":
        for parameter in module.parameters():
            if parameter.device.type == "cpu":
                parameter.data = parameter.data.clone().to(device)
    return module.to(device)


@contextmanager
def on_device(module: nn.Module, device: torch.device):
    """
    Run a module on a GPU for the duration of the block, then give it back its host weights.

    The original host parameters are put back rather than copied back from the device, so memory-mapped weights stay mapped and are never duplicated on the host. Changes made to them on the device are discarded. Buffers come back through `module.to`.

    Args:
        module: Module whose parameters are on the host.
        device: Device to run it on.

    Yields:
        The module, on `device`.
    """
    host = [(parameter, parameter.data) for parameter in module.parameters()]
    try:
        yield move_to_device(module, device)
    finally:
        for parameter, data in host:
            parameter.data = data
        module.to("cpu")
