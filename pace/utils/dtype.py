# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

from typing import Union

import torch

# Model dtype that runs in bfloat16 and lets the model keep weights in a compact
# format it supports (see BaseModel.auto_weight_format).
AUTO_DTYPE = "auto"


class TorchDtypeResolver:
    """
    Utility class to resolve string representations of data types to corresponding
    PyTorch dtype objects.

    This class provides a mapping from common string names (such as "bf16", "fp16", "float32")
    to their respective `torch.dtype` objects. It is useful for converting user or configuration
    input into the correct PyTorch dtype for model initialization or tensor operations.
    "auto" resolves to the string "auto", which model loading accepts as a dtype.

    Usage:
        dtype = TorchDtypeResolver.resolve("bf16")  # returns torch.bfloat16

    Raises:
        ValueError: If the provided string does not correspond to a supported dtype.
    """

    _dtype_map = {
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp16": torch.float16,
        "float16": torch.float16,
        "fp32": torch.float32,
        "float32": torch.float32,
        "float": torch.float32,
        AUTO_DTYPE: AUTO_DTYPE,
    }

    @classmethod
    def resolve(cls, dtype_str: str) -> Union[torch.dtype, str]:
        key = dtype_str.lower()
        if key not in cls._dtype_map:
            raise ValueError(f"Unsupported dtype string: {dtype_str}")
        return cls._dtype_map[key]


def is_auto_dtype(dtype) -> bool:
    return isinstance(dtype, str) and dtype.lower() == AUTO_DTYPE


def runtime_dtype(dtype: Union[torch.dtype, str]) -> torch.dtype:
    """
    Activation and KV cache dtype for a model dtype argument.

    Args:
        dtype: A torch.dtype, or "auto", which runs in bfloat16.

    Returns:
        torch.dtype: The dtype itself, or torch.bfloat16 for "auto".
    """
    if is_auto_dtype(dtype):
        return torch.bfloat16
    if not isinstance(dtype, torch.dtype):
        raise ValueError(
            f"dtype must be a torch.dtype or '{AUTO_DTYPE}', got {dtype!r}"
        )
    return dtype
