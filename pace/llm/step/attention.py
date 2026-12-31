# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""
Attention for STeP's draft and verify forwards over a long cache.

These forwards attend from a few tokens to the whole context. SDPA's fused kernels parallelize over blocks of queries, so with few queries most of the GPU sits idle, and with a mask they need the keys and values repeated for every query head. `grouped_attention` does two batched matrix products per KV head instead. It is used only for long contexts; short ones stay on SDPA. On very long contexts it processes a few KV heads, or a few queries, at a time to bound the size of the float32 scores.

A prefill that follows cached positions is causal from the bottom right. transformers would build a mask of queries by keys for it and repeat the keys and values for every head, which costs gigabytes per layer at long context. Here no mask is built, and SDPA applies the causality itself over grouped heads. SDPA's flash kernel does that in half precision only, so a float32 model keeps the mask.

The attention function and its passes come first, then the mask function and their registration with transformers. The last two functions are what the memory planner needs from this module: whether a prefill builds masks, and how much memory a grouped forward takes.
"""

from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from torch.nn.attention.bias import causal_lower_right
from transformers import AttentionInterface, PretrainedConfig, PreTrainedModel
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.masking_utils import (
    AttentionMaskInterface,
    causal_mask_function,
    sdpa_mask,
)

from pace.llm.attention.specs import compute_layer_kv_specs, resolve_text_config
from pace.llm.step.tree import AttentionWindows

NAME = "step_sdpa"
# Below this many cached positions the fused kernels are as fast or faster.
_LONG_CONTEXT = 2048
_FEW_QUERIES = 64
# Limit on the float32 scores and keys of one pass, which holds about twice this at its peak. To stay under it, passes split over KV heads first, then over queries.
_PASS_BYTES = 512 * 1024**2
# The dtypes in which a causal forward after cached positions runs without a mask. In float32 with grouped heads, SDPA has no fused kernel for it and would build the mask and the scores of every head at once.
_MASKLESS_DTYPES = (torch.float16, torch.bfloat16)


def _passes(
    batch: int, kv_heads: int, groups: int, queries: int, positions: int, head_dim: int
) -> Tuple[int, int]:
    """How many KV heads and queries to process per pass so that a pass stays under `_PASS_BYTES`. The minimum is one query of one head."""
    per_query = 4 * batch * groups * positions
    keys = 4 * batch * positions * head_dim
    per_head = queries * per_query + keys
    if kv_heads * per_head <= _PASS_BYTES:
        return kv_heads, queries
    if per_head <= _PASS_BYTES:
        return _PASS_BYTES // per_head, queries
    return 1, max(1, (_PASS_BYTES - keys) // per_query)


def _attend(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    scale: float,
) -> torch.Tensor:
    """One pass: the given query heads against their KV heads, with float32 scores. Returns [batch, heads, queries, head_dim]."""
    batch, heads, queries, head_dim = query.shape
    kv_heads, positions = key.shape[1], key.shape[2]
    groups = heads // kv_heads
    grouped = query.reshape(batch, kv_heads, groups * queries, head_dim).float()
    # Scale in place, and free the scores before the cast below, so at most two float32 score buffers exist at a time.
    scores = torch.matmul(grouped, key.float().transpose(-1, -2)).mul_(scale)
    scores = scores.view(batch, kv_heads, groups, queries, positions)
    if attention_mask is not None:
        mask = (
            attention_mask.unsqueeze(1)
            if attention_mask.shape[1] == 1
            else attention_mask.expand(batch, heads, queries, positions).reshape(
                batch, kv_heads, groups, queries, positions
            )
        )
        if mask.dtype == torch.bool:
            scores.masked_fill_(~mask, float("-inf"))
        else:
            scores.add_(mask.float())
    weights = scores.softmax(dim=-1)
    del scores
    weights = weights.to(value.dtype).view(batch, kv_heads, groups * queries, positions)
    output = torch.matmul(weights, value).view(batch, heads, queries, head_dim)
    if attention_mask is not None:
        # A fully masked row outputs zeros, like SDPA on the GPU.
        unseen = (
            ~attention_mask.any(dim=-1)
            if attention_mask.dtype == torch.bool
            else (attention_mask <= torch.finfo(attention_mask.dtype).min).all(dim=-1)
        )
        output = output.masked_fill(unseen.unsqueeze(-1), 0.0)
    return output


def _mask_for(
    attention_mask: Optional[torch.Tensor], heads: slice, queries: slice
) -> Optional[torch.Tensor]:
    """Slice a mask down to the `heads` and `queries` of one pass. Dimensions of size 1 are left to broadcast."""
    if attention_mask is None:
        return None
    if attention_mask.shape[1] != 1:
        attention_mask = attention_mask[:, heads]
    if attention_mask.shape[2] != 1:
        attention_mask = attention_mask[:, :, queries]
    return attention_mask


def grouped_attention(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask,
    dropout: float = 0.0,
    scaling=None,
    **kwargs,
):
    """
    Drop-in replacement for transformers' SDPA attention function. A forward with few queries over a long cache is computed per KV head with float32 scores; any other forward goes to SDPA.

    Args:
        module: The attention module.
        query: [batch, heads, queries, head_dim].
        key: [batch, kv_heads, positions, head_dim].
        value: [batch, kv_heads, positions, head_dim].
        attention_mask: A boolean mask of positions to attend, an additive one, or None.
        dropout: Attention dropout, which only SDPA applies.
        scaling: Score scale, defaulting to the head dimension's inverse square root.

    Returns:
        tuple: ([batch, queries, heads, head_dim], None).
    """
    batch, heads, queries, head_dim = query.shape
    positions = key.shape[2]
    if attention_mask is None and 1 < queries < positions:
        # `causal_mask_unless_bottom_right` left the mask out, which it does only in half precision, where SDPA's flash kernel applies the causality.
        output = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=causal_lower_right(queries, positions),
            dropout_p=dropout,
            scale=scaling,
            enable_gqa=True,
        )
        return output.transpose(1, 2).contiguous(), None
    # SDPA ignores a softcap, so a model that passes one stays on SDPA to keep its results unchanged.
    # Without a mask, SDPA applies causality itself, which this path does not.
    if (
        queries > _FEW_QUERIES
        or positions < _LONG_CONTEXT
        or dropout
        or kwargs.get("softcap") is not None
        or (attention_mask is None and queries > 1)
    ):
        return sdpa_attention_forward(
            module,
            query,
            key,
            value,
            attention_mask,
            dropout=dropout,
            scaling=scaling,
            **kwargs,
        )
    kv_heads = key.shape[1]
    groups = heads // kv_heads
    scale = head_dim**-0.5 if scaling is None else scaling
    kv_step, query_step = _passes(batch, kv_heads, groups, queries, positions, head_dim)
    if kv_step >= kv_heads and query_step >= queries:
        output = _attend(query, key, value, attention_mask, scale)
    else:
        output = torch.empty_like(query)
        for first in range(0, kv_heads, kv_step):
            kv = slice(first, first + kv_step)
            head = slice(first * groups, (first + kv_step) * groups)
            for start in range(0, queries, query_step):
                rows = slice(start, start + query_step)
                output[:, head, rows] = _attend(
                    query[:, head, rows],
                    key[:, kv],
                    value[:, kv],
                    _mask_for(attention_mask, head, rows),
                    scale,
                )
    return output.transpose(1, 2).contiguous(), None


def causal_mask_unless_bottom_right(
    batch_size: int,
    q_length: int,
    kv_length: int,
    q_offset: int = 0,
    kv_offset: int = 0,
    mask_function=causal_mask_function,
    attention_mask=None,
    local_size=None,
    allow_is_causal_skip: bool = True,
    **kwargs,
):
    """
    Build the mask `sdpa_mask` would, except for a plain causal forward in half precision whose queries follow cached positions. That case returns None, and `grouped_attention` computes it as causal from the bottom right.

    Float32 forwards, windowed, chunked and padded masks, and models with softcapped attention, always get the full mask.
    """
    if (
        mask_function is causal_mask_function
        and local_size is None
        and allow_is_causal_skip
        and kv_offset == 0
        and 1 < q_length < kv_length
        and int(q_offset) == kv_length - q_length
        and (attention_mask is None or bool(attention_mask.all()))
        and getattr(kwargs.get("config"), "attn_logit_softcapping", None) is None
        and kwargs.get("dtype") in _MASKLESS_DTYPES
    ):
        return None
    return sdpa_mask(
        batch_size=batch_size,
        q_length=q_length,
        kv_length=kv_length,
        q_offset=q_offset,
        kv_offset=kv_offset,
        mask_function=mask_function,
        attention_mask=attention_mask,
        local_size=local_size,
        allow_is_causal_skip=allow_is_causal_skip,
        **kwargs,
    )


AttentionInterface.register(NAME, grouped_attention)
AttentionMaskInterface.register(NAME, causal_mask_unless_bottom_right)


def use_grouped_attention(model: PreTrainedModel) -> bool:
    """
    Route the text decoder's attention through `grouped_attention` if it runs on SDPA.

    Args:
        model: The loaded model.

    Returns:
        bool: Whether the decoder now uses it.
    """
    text_config = resolve_text_config(model.config)
    if text_config._attn_implementation != "sdpa":
        return False
    text_config._attn_implementation = NAME
    return True


def masked_prefill(config: PretrainedConfig, grouped: bool, dtype: torch.dtype) -> bool:
    """
    Whether a prefill forward that follows cached positions builds an attention mask. Without grouped attention, or in float32, it always does. Otherwise only models with windowed, chunked or softcapped layers do.

    Args:
        config: Checkpoint config, multimodal or not.
        grouped: Whether the decoder uses `grouped_attention`.
        dtype: Runtime dtype.

    Returns:
        bool: True if a mask is built.
    """
    return (
        not grouped
        or dtype not in _MASKLESS_DTYPES
        or AttentionWindows.of(config).narrows
        or getattr(resolve_text_config(config), "attn_logit_softcapping", None)
        is not None
    )


def grouped_attention_bytes(
    config: PretrainedConfig, queries: int, positions: int
) -> int:
    """
    Peak bytes `grouped_attention` allocates for `queries` tokens attending over `positions`, at the layer where that is largest. Returns 0 for a forward that goes to SDPA instead.

    The result grows with both arguments, so it is also an upper bound for a forward with fewer queries or fewer positions. It follows the passes `_passes` splits a forward into, so the two have to change together.

    Args:
        config: Checkpoint config, multimodal or not.
        queries: Tokens in the forward.
        positions: Positions they attend over.

    Returns:
        int: Bytes.
    """
    if not 0 < queries <= _FEW_QUERIES or positions < _LONG_CONTEXT:
        return 0
    heads = resolve_text_config(config).num_attention_heads
    peak = 0
    for spec in compute_layer_kv_specs(config):
        groups = heads // spec.num_kv_heads
        whole = 4 * spec.num_kv_heads * positions * (groups * queries + spec.head_dim)
        # A pass stays under `_PASS_BYTES` unless a single query of a single head already exceeds it.
        one_query = 4 * positions * (groups + spec.head_dim)
        output = 4 * heads * queries * spec.head_dim
        peak = max(peak, 2 * (min(whole, max(_PASS_BYTES, one_query)) + output))
    return peak
