# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""Serving logic for OpenAI ``/v1/responses``."""

import asyncio
import time
from typing import Any, Dict, List, Tuple

from fastapi.responses import JSONResponse, StreamingResponse

from pace.server.router.serving_helpers import (
    extract_tool_calls,
    finish_generation,
    generation_not_available,
    has_decode_engine,
    make_request,
    make_tool_parser,
    messages_for_template,
    model_not_found,
    openai_error,
    render_chat_or_error,
    runtime,
)
from pace.server.router.responses.protocol import (
    ResponseUsage,
    ResponsesRequest,
    ResponsesResponse,
)
from pace.server.router.responses.store import (
    get as store_get,
    get_inflight,
    get_lock,
    put_messages,
    put_response,
    reset_store,
)
from pace.server.router.responses.streaming import responses_stream_generator
from pace.server.router.responses.utils import (
    build_function_call_items,
    build_output_message,
    construct_input_messages,
    should_continue_final_message,
)
from pace.server.router.stream_drain import active_streams, handle_stream_cancel
from pace.server.router.utils import Request, RequestStatus
from pace.utils.logging import PACE_INFO, PACE_WARNING

__all__ = [
    "create_responses",
    "retrieve_responses",
    "cancel_responses",
    "reset_store",
    "build_output_items",
]


def _status_for_finish(finish_reason: str) -> str:
    return "incomplete" if finish_reason == "length" else "completed"


def build_output_items(
    text: str, request: ResponsesRequest, tool_parser
) -> Tuple[List[Any], bool]:
    extracted = extract_tool_calls(text, request, tool_parser)
    if not extracted.tools_called:
        return [build_output_message(extracted.content or text)], False
    items: List[Any] = []
    if extracted.content:
        items.append(build_output_message(extracted.content))
    items.extend(build_function_call_items(extracted.tool_calls))
    return items, True


_build_output_items = build_output_items


async def create_responses(request: ResponsesRequest):
    if not has_decode_engine():
        return generation_not_available()
    args = runtime.args
    if args.model.lower() != request.model.lower():
        return model_not_found(request.model, args.model)

    prev_response = None
    prev_msg = None
    if request.previous_response_id:
        async with get_lock():
            entry = store_get(request.previous_response_id)
        if entry is None or entry.response is None:
            return openai_error(
                404,
                f"Response with id '{request.previous_response_id}' not found.",
                param="previous_response_id",
                code="response_not_found",
            )
        prev_response = entry.response
        prev_msg = entry.messages

    try:
        messages = construct_input_messages(
            request_instructions=request.instructions,
            request_input=request.input,
            prev_msg=prev_msg,
            prev_response_output=prev_response.output if prev_response else None,
        )
    except ValueError as e:
        return openai_error(400, str(e), param="input", code="invalid_value")

    tool_parser = make_tool_parser(
        runtime.tool_parser_cls, runtime.tokenizer, request.tools, request.tool_choice
    )
    if tool_parser is not None:
        request = tool_parser.adjust_request(request)

    prompt_token_ids, err = render_chat_or_error(
        messages_for_template(messages),
        add_generation_prompt=not should_continue_final_message(request.input),
        chat_template_kwargs=request.chat_template_kwargs,
        tokenizer=runtime.tokenizer,
        tools=request.tool_schemas,
        model=request.model,
        param="input",
    )
    if err is not None:
        return err

    req = make_request(
        prompt=prompt_token_ids,
        engine_gen_config=request.to_engine_config(),
        group_id=request.request_id,
        input_length=len(prompt_token_ids),
        max_tokens=request.effective_max_tokens(),
        stop=request.stop,
    )

    PACE_INFO(
        f"Received responses request {request.request_id} "
        f"(stream={request.stream}, store={request.store})"
    )

    if request.store:
        async with get_lock():
            put_messages(request.request_id, messages)

    if request.stream:
        return await _handle_streaming(request, req, messages, tool_parser)
    return await _handle_non_streaming(request, req, messages, tool_parser)


async def _handle_non_streaming(
    request: ResponsesRequest,
    req: Request,
    messages: List[Dict[str, Any]],
    tool_parser=None,
) -> JSONResponse:
    await runtime.scheduler.submit_request(req)
    try:
        text, finish_reason, token_ids = await finish_generation(
            req,
            skip_special_tokens=request.skip_special_tokens,
            tokenizer=runtime.tokenizer,
        )
    except RuntimeError as e:
        PACE_WARNING(f"Responses request {request.request_id} failed: {e}")
        return openai_error(500, str(e), err_type="server_error", code="server_error")

    output, _ = build_output_items(text, request, tool_parser)
    status = _status_for_finish(finish_reason)
    incomplete = {"reason": "max_output_tokens"} if status == "incomplete" else None
    response = ResponsesResponse.from_request(
        request,
        created_at=int(time.time()),
        output=output,
        status=status,
        usage=ResponseUsage.from_token_counts(
            req.req_stats.input_length, len(token_ids)
        ),
        incomplete_details=incomplete,
    )
    if request.store:
        async with get_lock():
            put_response(response, messages)
    return JSONResponse(response.model_dump())


async def _handle_streaming(
    request: ResponsesRequest,
    req: Request,
    messages: List[Dict[str, Any]],
    tool_parser=None,
) -> StreamingResponse:
    from pace.server.router.responses.store import set_inflight

    initial = ResponsesResponse.from_request(
        request,
        created_at=int(time.time()),
        output=[],
        status="queued",
    )
    active_streams[req.request_id] = req.token_queue
    async with get_lock():
        # Persist before submit so cancel works while queued, including store=false.
        put_response(initial, messages)
        set_inflight(request.request_id, req)
    await runtime.scheduler.submit_request(req)
    return StreamingResponse(
        responses_stream_generator(request, req, messages, tool_parser),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Request-ID": request.request_id,
        },
    )


async def retrieve_responses(response_id: str) -> JSONResponse:
    async with get_lock():
        entry = store_get(response_id)
    if entry is None or entry.response is None:
        return openai_error(
            404,
            f"Response with id '{response_id}' not found.",
            param="response_id",
            code="response_not_found",
        )
    return JSONResponse(entry.response.model_dump())


async def cancel_responses(response_id: str) -> JSONResponse:
    async with get_lock():
        entry = store_get(response_id)
        response = entry.response if entry is not None else None
        inflight = get_inflight(response_id)
        if response is None and inflight is None:
            return openai_error(
                404,
                f"Response with id '{response_id}' not found.",
                param="response_id",
                code="response_not_found",
            )
        if response is not None and response.status not in ("queued", "in_progress"):
            return openai_error(
                400,
                "Cannot cancel a synchronous response.",
                param="response_id",
                code="invalid_value",
            )
        if response is not None:
            response.status = "cancelled"
            put_response(response)

    if inflight is not None:
        inflight.status = RequestStatus.COMPLETED
        handle_stream_cancel(inflight.request_id, inflight)
        # Unblock any stream waiting on the token queue.
        try:
            inflight.token_queue.put_nowait(None)
        except asyncio.QueueFull:
            pass

    if response is None:
        return openai_error(
            404,
            f"Response with id '{response_id}' not found.",
            param="response_id",
            code="response_not_found",
        )
    return JSONResponse(response.model_dump())
