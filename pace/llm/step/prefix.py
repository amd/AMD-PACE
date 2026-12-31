# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""
Prefix reuse between STeP's requests.

STeP serves one request at a time, so the finished request's KV caches are kept, and the next request takes them over, cropped to the prefix its prompt shares with them. Only one request's caches are held, so the memory plan does not change.
"""

import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from transformers import DynamicCache, PretrainedConfig

from pace.llm.attention.specs import resolve_text_config


@dataclass
class _Kept:
    tokens: List[int]
    verify_cache: DynamicCache
    draft_cache: Optional[DynamicCache]
    draft_tokens: int
    draft_entries: int
    draft_sink: int
    split: Tuple[int, ...]

    def draft_after(self, shared: int) -> Tuple[int, int]:
        """(positions consumed, entries held) once the draft cache is cut back to the first `shared` positions."""
        seen, entries = self.draft_tokens, self.draft_entries
        if entries == seen:
            kept = min(shared, seen)
            return kept, kept
        run_start = seen - (entries - self.draft_sink)
        if shared >= seen:
            return seen, entries
        if shared > run_start:
            return shared, self.draft_sink + shared - run_start
        kept = min(self.draft_sink, shared)
        return kept, kept


def interchangeable_length(config: PretrainedConfig) -> Optional[int]:
    """
    The longest sequence whose keys and values do not depend on how long it is.

    With "dynamic" or "longrope" scaling, transformers recomputes the rotary frequencies from the longest position of each forward once that passes the original context, so a cache filled by shorter forwards differs from what a longer prefill computes.

    Args:
        config: The checkpoint's HF config.

    Returns:
        Optional[int]: That length, or None if keys and values never depend on it.
    """
    text_config = resolve_text_config(config)
    parameters = getattr(text_config, "rope_parameters", None) or {}
    # Models that mix attention types keep one set per layer type.
    per_layer_type = [value for value in parameters.values() if isinstance(value, dict)]
    limits = []
    for rope in [parameters] + per_layer_type:
        kind = rope.get("rope_type") or "default"
        if kind == "longrope":
            limits.append(rope["original_max_position_embeddings"])
        elif "dynamic" in kind:
            limits.append(text_config.max_position_embeddings)
    # transformers resets grown dynamic frequencies only for forwards shorter than the limit, so one at it may still use them.
    return min(limits) - 1 if limits else None


def _cropped(cache: DynamicCache, length: int) -> DynamicCache:
    if cache.get_seq_length() <= length:
        return cache
    # Cropping leaves views of the whole cache, which would hold its memory until the next append.
    cache.crop(length)
    for layer in cache.layers:
        if getattr(layer, "keys", None) is not None:
            layer.keys = layer.keys.clone()
            layer.values = layer.values.clone()
    return cache


def _shared_length(first: Sequence[int], second: Sequence[int]) -> int:
    length = 0
    for a, b in zip(first, second):
        if a != b:
            break
        length += 1
    return length


class PrefixCache:
    """
    The finished request's caches, for a request whose prompt shares their prefix.

    On by default; `PACE_PREFIX_CACHE=0` turns it off, as for PACE's pooled caches. Statistics follow theirs, counting prompt tokens queried and found.
    """

    def __init__(
        self, enabled: Optional[bool] = None, max_positions: Optional[int] = None
    ):
        """
        Args:
            enabled: Whether to keep caches between requests. None reads `PACE_PREFIX_CACHE`.
            max_positions: Longest sequence over which caches are interchangeable, from `interchangeable_length`. A request whose forwards may have gone past it is not kept, and a longer prompt reuses nothing. None for no limit.
        """
        self.enabled = (
            os.getenv("PACE_PREFIX_CACHE", "1") == "1" if enabled is None else enabled
        )
        self.max_positions = max_positions
        self._kept: Optional[_Kept] = None
        self.query_tokens = 0
        self.hit_tokens = 0
        self.inserts = 0
        self.evictions = 0

    @property
    def cached_tokens(self) -> int:
        """Tokens whose keys and values are held for the next request."""
        return len(self._kept.tokens) if self._kept is not None else 0

    def keep(
        self,
        tokens: List[int],
        verify_cache: DynamicCache,
        draft_cache: Optional[DynamicCache],
        draft_tokens: int,
        split: Tuple[int, ...],
        positions: int,
        draft_entries: Optional[int] = None,
        draft_sink: int = 0,
    ) -> None:
        """
        Hold a finished request's caches for the next one.

        Args:
            tokens: The committed tokens the verify cache holds, in order.
            verify_cache: The full model's cache.
            draft_cache: The draft's cache, or None.
            draft_tokens: Positions the draft cache has consumed.
            split: GPU channels per block when the draft cache was filled; the draft changes with them.
            positions: Longest sequence any forward of the request may have run, draft trees included.
            draft_entries: Entries the draft cache holds, fewer than `draft_tokens` once windowed. None when it holds every position.
            draft_sink: Leading entries a windowed draft cache retains.
        """
        self.clear()
        if not self.enabled or (
            self.max_positions is not None and positions > self.max_positions
        ):
            return
        self._kept = _Kept(
            tokens,
            verify_cache,
            draft_cache,
            draft_tokens,
            draft_tokens if draft_entries is None else draft_entries,
            draft_sink,
            split,
        )
        self.inserts += 1

    def take(
        self, prompt: Sequence[int], split: Tuple[int, ...]
    ) -> Tuple[Optional[DynamicCache], int, Optional[DynamicCache], int, int]:
        """
        Hand the kept caches to a new request, cropped to the prefix it shares with them, or free them.

        At least the prompt's last token is left to prefill, since its logits give the first new token.

        Args:
            prompt: The new request's prompt tokens.
            split: GPU channels per block now.

        Returns:
            tuple: (verify cache or None, tokens it holds, draft cache or None, positions it has consumed, entries it holds).
        """
        if not self.enabled:
            return None, 0, None, 0, 0
        # Counted before looking, so a prompt that finds nothing kept is a miss, as the pooled caches count it.
        self.query_tokens += len(prompt)
        kept, self._kept = self._kept, None
        if kept is None:
            return None, 0, None, 0, 0
        shared = min(_shared_length(kept.tokens, prompt), len(prompt) - 1)
        if self.max_positions is not None and len(prompt) > self.max_positions:
            shared = 0
        if shared <= 0:
            self.evictions += 1
            return None, 0, None, 0, 0
        verify_cache = _cropped(kept.verify_cache, shared)
        self.hit_tokens += shared
        draft_seen, draft_entries = kept.draft_after(shared)
        if kept.draft_cache is None or kept.split != split or draft_entries <= 0:
            return verify_cache, shared, None, 0, 0
        return (
            verify_cache,
            shared,
            _cropped(kept.draft_cache, draft_entries),
            draft_seen,
            draft_entries,
        )

    def clear(self) -> None:
        """Free the kept caches."""
        if self._kept is not None:
            self._kept = None
            self.evictions += 1

    def get_stats(self) -> Dict[str, Dict[str, object]]:
        """
        Returns:
            dict: Prefix statistics under `prefix_cache`, as PACE's pooled caches report them.
        """
        hit_rate = self.hit_tokens / self.query_tokens if self.query_tokens else 0.0
        return {
            "prefix_cache": {
                "prefix_cache_enabled": self.enabled,
                "prefix_cache_queries": self.query_tokens,
                "prefix_cache_hits": self.hit_tokens,
                "prefix_cache_hit_rate": round(hit_rate, 4),
                "prefix_cache_cached_tokens": self.cached_tokens,
                "prefix_cache_total_inserts": self.inserts,
                "prefix_cache_total_evictions": self.evictions,
            }
        }
