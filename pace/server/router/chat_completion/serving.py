# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""Serving logic for OpenAI ``/v1/chat/completions``."""

import time
import uuid
from typing import Optional, Tuple

from fastapi.responses import JSONResponse, StreamingResponse

from pace.server.router.chat_completion.stream_processor import chat_stream_generator
from pace.server.router.completion.streaming import merge_stream_generators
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
from pace.server.router.chat_completion.protocol import (
    CHAT_ID_PREFIX,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionResponseChoice,
    ChatCompletionStreamResponse,
    ChatMessage,
)
from pace.server.router.protocol import UsageInfo
from pace.server.router.stream_drain import active_streams
from pace.utils.logging import PACE_INFO, PACE_WARNING


def build_assistant_message(
    text: str, request: ChatCompletionRequest, tool_parser
) -> Tuple[ChatMessage, Optional[str]]:
    extracted = extract_tool_calls(text, request, tool_parser)
    if not extracted.tools_called:
        return ChatMessage(role="assistant", content=extracted.content or text), None
    return (
        ChatMessage(
            role="assistant",
            content=extracted.content,
            tool_calls=extracted.tool_calls,
        ),
        "tool_calls",
    )


async def create_chat_completion(request: ChatCompletionRequest):
    if not has_decode_engine():
        return generation_not_available()
    args = runtime.args
    tokenizer = runtime.tokenizer
    if args.model.lower() != request.model.lower():
        return model_not_found(request.model, args.model)

    tool_parser = make_tool_parser(
        runtime.tool_parser_cls, tokenizer, request.tools, request.tool_choice
    )
    if tool_parser is not None:
        request = tool_parser.adjust_request(request)

    messages = messages_for_template(
        [m.model_dump(exclude_none=True) for m in request.messages]
    )
    prompt_token_ids, err = render_chat_or_error(
        messages,
        add_generation_prompt=request.add_generation_prompt,
        chat_template_kwargs=request.chat_template_kwargs,
        tokenizer=tokenizer,
        tools=request.tool_schemas,
        model=request.model,
        param="messages",
    )
    if err is not None:
        return err

    group_id = str(uuid.uuid4())
    # Chat serving does not request engine logprobs.
    engine_gen_config = request.to_engine_config()
    if engine_gen_config:
        engine_gen_config.pop("return_logprobs", None)
        engine_gen_config.pop("logprobs_n", None)
        engine_gen_config.pop("return_input_logprobs", None)
    req = make_request(
        prompt=prompt_token_ids,
        engine_gen_config=engine_gen_config or None,
        group_id=group_id,
        input_length=len(prompt_token_ids),
        max_tokens=request.max_tokens,
        stop=request.stop,
    )

    PACE_INFO(
        f"Received chat request {req.request_id} "
        f"(stream={request.stream}, messages={len(request.messages)})"
    )
    chat_id = f"{CHAT_ID_PREFIX}{group_id}"

    if request.stream:
        active_streams[req.request_id] = req.token_queue
        await runtime.scheduler.submit_request(req)
        completion_counter = [0]
        prompt_tokens = req.req_stats.input_length
        generator = chat_stream_generator(
            req.request_id,
            request.model,
            chat_id,
            req,
            completion_counter=completion_counter,
            skip_special_tokens=request.skip_special_tokens,
            tool_parser=tool_parser,
            tool_request=request,
        )

        def final_usage_fn():
            if not request.include_usage:
                return None
            chunk = ChatCompletionStreamResponse(
                id=chat_id,
                created=int(time.time()),
                model=request.model,
                choices=[],
                usage=UsageInfo(
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_counter[0],
                    total_tokens=prompt_tokens + completion_counter[0],
                ),
            )
            return f"data: {chunk.model_dump_json(exclude_none=True)}\n\n"

        return StreamingResponse(
            merge_stream_generators([generator], final_usage_fn=final_usage_fn),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Request-ID": req.request_id,
            },
        )

    await runtime.scheduler.submit_request(req)
    try:
        text, finish_reason, token_ids = await finish_generation(
            req, skip_special_tokens=request.skip_special_tokens, tokenizer=tokenizer
        )
    except RuntimeError as e:
        PACE_WARNING(f"Chat request {req.request_id} failed: {e}")
        return openai_error(500, str(e), err_type="server_error", code="server_error")

    message, tool_finish = build_assistant_message(text, request, tool_parser)
    response = ChatCompletionResponse(
        id=chat_id,
        model=request.model,
        choices=[
            ChatCompletionResponseChoice(
                index=0,
                message=message,
                finish_reason=tool_finish or finish_reason,
            )
        ],
        usage=UsageInfo(
            prompt_tokens=req.req_stats.input_length,
            completion_tokens=len(token_ids),
            total_tokens=req.req_stats.input_length + len(token_ids),
        ),
    )
    return JSONResponse(response.model_dump())
