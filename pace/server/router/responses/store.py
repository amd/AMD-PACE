# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""In-memory store for ``/v1/responses`` create / retrieve / cancel.

Kept only when the request sets ``store=true`` (default is false). Entries
are process-lifetime; there is no TTL or size bound.
"""

import asyncio
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from pace.server.router.responses.protocol import ResponsesResponse
from pace.server.router.utils import Request


@dataclass
class StoredResponse:
    response: Optional[ResponsesResponse] = None
    messages: List[Dict[str, Any]] = field(default_factory=list)


_store: Dict[str, StoredResponse] = {}
_inflight: Dict[str, Request] = {}
_store_lock: Optional[asyncio.Lock] = None


def get_lock() -> asyncio.Lock:
    global _store_lock
    if _store_lock is None:
        _store_lock = asyncio.Lock()
    return _store_lock


def reset_store() -> None:
    _store.clear()
    _inflight.clear()


def get(response_id: str) -> Optional[StoredResponse]:
    return _store.get(response_id)


def delete(response_id: str) -> None:
    _store.pop(response_id, None)


def put_messages(response_id: str, messages: List[Dict[str, Any]]) -> None:
    entry = _store.get(response_id)
    if entry is None:
        _store[response_id] = StoredResponse(messages=messages)
    else:
        entry.messages = messages


def put_response(
    response: ResponsesResponse,
    messages: Optional[List[Dict[str, Any]]] = None,
) -> None:
    entry = _store.get(response.id)
    if (
        entry is not None
        and entry.response is not None
        and entry.response.status == "cancelled"
        and response.status != "cancelled"
    ):
        # Cancel wins over a late completed/failed write from the stream.
        if messages is not None:
            entry.messages = messages
        return
    if entry is None:
        _store[response.id] = StoredResponse(
            response=response, messages=list(messages or [])
        )
        return
    entry.response = response
    if messages is not None:
        entry.messages = messages


def set_inflight(response_id: str, req: Request) -> None:
    _inflight[response_id] = req


def pop_inflight(response_id: str) -> Optional[Request]:
    return _inflight.pop(response_id, None)


def get_inflight(response_id: str) -> Optional[Request]:
    return _inflight.get(response_id)
