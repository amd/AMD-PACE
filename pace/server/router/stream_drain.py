# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""Shared token-queue drain for chat, completions, and responses streaming."""

import asyncio
from typing import Any, AsyncGenerator, Callable, Dict, List, Optional, Tuple

from pace.server.router.serving_helpers import as_token_ids
from pace.server.router.tokenizer_utils import decode_token_ids, drop_eos_tokens
from pace.utils.logging import PACE_INFO

active_streams: Dict[str, asyncio.Queue] = {}

_scheduler_ref = None


def set_scheduler(scheduler):
    global _scheduler_ref
    _scheduler_ref = scheduler


def handle_stream_cancel(request_id: str, req: Optional[object]) -> None:
    PACE_INFO(
        f"Stream for request {request_id} removed ({getattr(req, 'finish_reason', '')})"
    )
    if _scheduler_ref is None:
        return
    if hasattr(_scheduler_ref, "cancelled_requests_per_worker") and req:
        worker_idx = getattr(req, "assigned_engine_index", 0)
        _scheduler_ref.cancelled_requests_per_worker[worker_idx].add(request_id)
    else:
        _scheduler_ref.cancelled_requests.add(request_id)


_handle_stream_cancel = handle_stream_cancel


def split_on_stop(text: str, stop_strings: Optional[List[str]]):
    """Return ``(emit, hold, stopped)`` for stop-aware streaming buffers."""
    if not stop_strings:
        return text, "", False
    hits = [p for p in (text.find(s) for s in stop_strings) if p != -1]
    if hits:
        return text[: min(hits)], "", True
    hold = max(len(s) for s in stop_strings) - 1
    if hold <= 0:
        return text, "", False
    return text[:-hold], text[-hold:], False


_split_on_stop = split_on_stop


async def iter_decoded_text(
    queue: asyncio.Queue,
    *,
    stop_strings: Optional[List[str]] = None,
    skip_special_tokens: bool = True,
    tokenizer=None,
    on_tokens: Optional[Callable[[int], None]] = None,
) -> AsyncGenerator[Tuple[str, Any], None]:
    """Drain *queue* into stop-aware text deltas.

    Yields ``("text", emit)``, then ``("error", message)`` or ``("end", stopped_early)``.
    """
    buffer = ""
    while True:
        token_data = await queue.get()
        if token_data is None:
            if buffer:
                yield ("text", buffer)
            yield ("end", False)
            return
        if token_data == "ERROR":
            yield ("error", "An error occurred during processing")
            return
        tids = as_token_ids(token_data)
        if on_tokens is not None:
            on_tokens(len(tids))
        buffer += decode_token_ids(
            drop_eos_tokens(tids, tokenizer),
            skip_special_tokens=skip_special_tokens,
            tokenizer=tokenizer,
        )
        emit, buffer, stopped = split_on_stop(buffer, stop_strings)
        if emit:
            yield ("text", emit)
        if stopped:
            yield ("end", True)
            return
