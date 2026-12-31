# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""Responses stream generator over shared ``stream_drain``."""

import asyncio
import time
from typing import Any, AsyncGenerator, Dict, List

from pace.server.router.serving_helpers import runtime
from pace.server.router.responses.protocol import (
    ResponseUsage,
    ResponsesRequest,
    ResponsesResponse,
)
from pace.server.router.responses.store import (
    delete,
    get,
    get_lock,
    pop_inflight,
    put_response,
)
from pace.server.router.responses.streaming_events import (
    _StreamItems,
    _sse_error,
    responses_sse,
)
from pace.server.router.stream_drain import (
    active_streams,
    handle_stream_cancel,
    iter_decoded_text,
)
from pace.server.router.tokenizer_utils import (
    check_stop_strings,
    truncate_at_stop_string,
)
from pace.server.router.utils import Request, RequestStatus
from pace.utils.logging import PACE_WARNING


async def responses_stream_generator(
    request: ResponsesRequest,
    req: Request,
    messages: List[Dict[str, Any]],
    tool_parser=None,
) -> AsyncGenerator[str, None]:
    created_at = int(time.time())
    seq = 0

    def next_seq() -> int:
        nonlocal seq
        n = seq
        seq += 1
        return n

    initial = ResponsesResponse.from_request(
        request, created_at=created_at, output=[], status="in_progress"
    )
    async with get_lock():
        put_response(initial)

    yield responses_sse("response.created", next_seq(), response=initial)
    yield responses_sse("response.in_progress", next_seq(), response=initial)

    items = _StreamItems(next_seq, lazy=tool_parser is not None)
    if tool_parser is None:
        for line in items.open_message():
            yield line

    queue = active_streams.get(req.request_id)
    accumulated = ""
    completion_tokens = 0
    finish_reason = "stop"

    def on_tokens(n: int) -> None:
        nonlocal completion_tokens
        completion_tokens += n

    def handle_text(text: str) -> List[str]:
        nonlocal accumulated
        if tool_parser is None:
            accumulated += text
            return items.text_delta(text)
        previous, accumulated = accumulated, accumulated + text
        delta = tool_parser.extract_tool_calls_streaming(
            previous_text=previous,
            current_text=accumulated,
            delta_text=text,
            previous_token_ids=[],
            current_token_ids=[],
            delta_token_ids=[],
            request=request,
        )
        if delta is None:
            return []
        lines: List[str] = []
        if delta.content:
            lines.extend(items.text_delta(delta.content))
        for call in delta.tool_calls:
            fn = call.function
            if fn is None:
                continue
            if fn.name:
                lines.extend(items.open_call(call.index, fn.name))
            if fn.arguments:
                lines.extend(items.call_arguments_delta(call.index, fn.arguments))
        return lines

    def finish_tool_parser() -> List[str]:
        if tool_parser is None:
            return []
        flush = tool_parser.finish_streaming()
        if flush is None or not flush.content:
            return []
        return items.text_delta(flush.content)

    async def store_terminal(
        status: str,
        *,
        output=None,
        error=None,
        usage=None,
        incomplete_details=None,
        msgs=None,
    ) -> ResponsesResponse:
        response = ResponsesResponse.from_request(
            request,
            created_at=created_at,
            output=list(output or []),
            status=status,
            usage=usage,
            incomplete_details=incomplete_details,
        )
        if error is not None:
            response.error = error
        if request.store:
            async with get_lock():
                put_response(response, msgs)
        return response

    try:
        if queue is None:
            await store_terminal(
                "failed", error={"message": "Stream not found"}, msgs=messages
            )
            yield _sse_error("Stream not found")
            return
        async for kind, payload in iter_decoded_text(
            queue,
            stop_strings=req.stop_strings,
            skip_special_tokens=request.skip_special_tokens,
            tokenizer=runtime.tokenizer,
            on_tokens=on_tokens,
        ):
            if kind == "error":
                await store_terminal(
                    "failed", error={"message": payload}, msgs=messages
                )
                yield _sse_error(payload)
                return
            if kind == "text":
                for line in handle_text(payload):
                    yield line
                continue
            for line in finish_tool_parser():
                yield line
            if payload:
                req.status = RequestStatus.COMPLETED
                handle_stream_cancel(req.request_id, req)
                finish_reason = "stop"
            else:
                joined = "".join(items.text_parts)
                if not check_stop_strings(joined, req.stop_strings):
                    finish_reason = getattr(req, "finish_reason", finish_reason)
                else:
                    finish_reason = "stop"
    except asyncio.CancelledError:
        handle_stream_cancel(req.request_id, req)
        raise
    except Exception as e:
        PACE_WARNING(f"Error in responses stream for {request.request_id}: {e}")
        await store_terminal("failed", error={"message": str(e)}, msgs=messages)
        yield _sse_error(str(e))
        return
    finally:
        active_streams.pop(req.request_id, None)
        pop_inflight(request.request_id)
        if not request.store:
            async with get_lock():
                delete(request.request_id)

    text = truncate_at_stop_string("".join(items.text_parts), req.stop_strings)
    status = "incomplete" if finish_reason == "length" else "completed"
    done_lines, output = items.close(text)
    for line in done_lines:
        yield line
    final = await store_terminal(
        status,
        output=output,
        usage=ResponseUsage.from_token_counts(
            req.req_stats.input_length, completion_tokens
        ),
        incomplete_details=(
            {"reason": "max_output_tokens"} if status == "incomplete" else None
        ),
        msgs=messages,
    )
    if request.store:
        async with get_lock():
            entry = get(request.request_id)
            if entry is not None and entry.response is not None:
                final = entry.response
    yield responses_sse("response.completed", next_seq(), response=final)
