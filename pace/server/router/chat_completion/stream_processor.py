# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""OpenAI chat.completion.chunk SSE formatter."""

import asyncio
import json
import time
from typing import AsyncGenerator, List, Optional

from pace.server.router.chat_completion.protocol import (
    ChatCompletionResponseStreamChoice,
    ChatCompletionStreamResponse,
    DeltaMessage,
)
from pace.server.router.stream_drain import (
    active_streams,
    handle_stream_cancel,
    iter_decoded_text,
)
from pace.server.router.utils import RequestStatus
from pace.utils.logging import PACE_ERROR


async def chat_stream_generator(
    request_id: str,
    model: str,
    chat_id: str,
    req: Optional[object] = None,
    completion_counter: Optional[List[int]] = None,
    skip_special_tokens: bool = True,
    tool_parser: Optional[object] = None,
    tool_request: Optional[object] = None,
) -> AsyncGenerator[str, None]:
    queue: Optional[asyncio.Queue] = active_streams.get(request_id)
    created = int(time.time())

    if not queue:
        yield f"data: {json.dumps({'error': 'Stream not found'})}\n\n"
        return

    stop_strings = getattr(req, "stop_strings", None) if req else None
    max_tokens = req.max_tokens if req else None
    accumulated = ""
    saw_tool_call = False

    def _chat_chunk(delta: DeltaMessage, finish_reason: Optional[str] = None) -> str:
        chunk = ChatCompletionStreamResponse(
            id=chat_id,
            created=created,
            model=model,
            choices=[
                ChatCompletionResponseStreamChoice(
                    index=0, delta=delta, finish_reason=finish_reason
                )
            ],
        )
        return f"data: {chunk.model_dump_json(exclude_none=True)}\n\n"

    def _text_delta(text: str) -> Optional[str]:
        nonlocal accumulated, saw_tool_call
        if tool_parser is None:
            accumulated += text
            return _chat_chunk(DeltaMessage(content=text))
        previous = accumulated
        accumulated += text
        delta = tool_parser.extract_tool_calls_streaming(
            previous_text=previous,
            current_text=accumulated,
            delta_text=text,
            previous_token_ids=[],
            current_token_ids=[],
            delta_token_ids=[],
            request=tool_request,
        )
        if delta is None or not (delta.content or delta.tool_calls):
            return None
        if delta.tool_calls:
            saw_tool_call = True
        return _chat_chunk(delta)

    def _finish_tool_parser() -> Optional[str]:
        nonlocal saw_tool_call
        if tool_parser is None:
            return None
        flush = tool_parser.finish_streaming()
        if flush is None:
            return None
        if flush.tool_calls:
            saw_tool_call = True
        if flush.content:
            return _chat_chunk(DeltaMessage(content=flush.content))
        return None

    def _count_tokens(n: int) -> None:
        if completion_counter is not None:
            completion_counter[0] += n

    try:
        if max_tokens == 0:
            if req:
                req.status = RequestStatus.COMPLETED
            handle_stream_cancel(request_id, req)
            for choice in (
                ChatCompletionResponseStreamChoice(
                    index=0, delta=DeltaMessage(role="assistant", content="")
                ),
                ChatCompletionResponseStreamChoice(
                    index=0, delta=DeltaMessage(), finish_reason="stop"
                ),
            ):
                chunk = ChatCompletionStreamResponse(
                    id=chat_id, created=created, model=model, choices=[choice]
                )
                yield f"data: {chunk.model_dump_json(exclude_none=True)}\n\n"
            return

        role_sent = False
        async for kind, payload in iter_decoded_text(
            queue,
            stop_strings=stop_strings,
            skip_special_tokens=skip_special_tokens,
            on_tokens=_count_tokens,
        ):
            if not role_sent:
                yield _chat_chunk(DeltaMessage(role="assistant", content=""))
                role_sent = True
            if kind == "text":
                sse = _text_delta(payload)
                if sse:
                    yield sse
            elif kind == "error":
                yield f"data: {json.dumps({'error': payload})}\n\n"
                return
            else:
                flush_sse = _finish_tool_parser()
                if flush_sse:
                    yield flush_sse
                if payload:
                    if req:
                        req.status = RequestStatus.COMPLETED
                    handle_stream_cancel(request_id, req)
                    finish = "tool_calls" if saw_tool_call else "stop"
                else:
                    finish = getattr(req, "finish_reason", "stop") if req else "stop"
                    if saw_tool_call:
                        finish = "tool_calls"
                yield _chat_chunk(DeltaMessage(), finish_reason=finish)
                return
    except asyncio.CancelledError:
        handle_stream_cancel(request_id, req)
    except Exception as e:
        PACE_ERROR(f"Error in chat stream generator for {request_id}: {str(e)}")
        yield f"data: {json.dumps({'error': str(e)})}\n\n"
    finally:
        active_streams.pop(request_id, None)
