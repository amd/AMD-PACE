# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""Serving logic for OpenAI ``/v1/completions``."""

import asyncio
import time
import uuid
from typing import List, Optional, Tuple

from fastapi.responses import JSONResponse, StreamingResponse

from pace.server.router.completion.streaming import (
    merge_stream_generators,
    stream_generator,
)
from pace.server.router.serving_helpers import (
    generation_not_available,
    has_decode_engine,
    model_not_found,
    openai_error,
    runtime,
)
from pace.server.router.completion.protocol import (
    COMPLETION_ID_PREFIX,
    CompletionRequest,
    CompletionResponse,
    CompletionResponseChoice,
    CompletionStreamResponse,
)
from pace.server.router.protocol import UsageInfo
from pace.server.router.stream_drain import active_streams
from pace.server.router.tokenizer_utils import (
    check_stop_strings,
    decode_logprobs_step,
    decode_token_ids,
    normalize_prompts,
    truncate_at_stop_string,
)
from pace.server.router.utils import Request
from pace.utils.logging import PACE_INFO, PACE_WARNING


async def create_completion(request: CompletionRequest):
    if not has_decode_engine():
        return generation_not_available()
    if runtime.args.model.lower() != request.model.lower():
        return model_not_found(request.model, runtime.args.model)

    prompt_token_lists = normalize_prompts(request.prompt, runtime.tokenizer)
    if request.mlperf_mode and len(prompt_token_lists) > 1:
        return openai_error(
            400,
            "mlperf_mode only supports single-prompt requests.",
            param="prompt",
            code="invalid_value",
        )

    engine_gen_config = request.to_engine_config()
    group_id = str(uuid.uuid4())
    sub_requests: List[Tuple[int, Request]] = []
    for idx, token_ids in enumerate(prompt_token_lists):
        sub_req = Request(
            prompt=token_ids,
            token_queue=asyncio.Queue(),
            engine_gen_config=engine_gen_config,
            max_tokens=request.max_tokens,
            stop=request.stop,
            mlperf_mode=request.mlperf_mode,
            echo=bool(request.echo),
            suffix=request.suffix,
            prompt_index=idx,
            group_id=group_id,
        )
        sub_req.req_stats.input_length = len(token_ids)
        sub_requests.append((idx, sub_req))

    PACE_INFO(
        f"Received request group {group_id} with {len(prompt_token_lists)} prompt(s), "
        f"stream={request.stream}, mlperf_mode={request.mlperf_mode}"
    )
    if request.stream:
        return await _handle_streaming(sub_requests, request, group_id)
    return await _handle_non_streaming(sub_requests, request, group_id)


async def _handle_streaming(
    sub_requests: List[Tuple[int, Request]],
    openai_req: CompletionRequest,
    group_id: str,
):
    completion_id = f"{COMPLETION_ID_PREFIX}{group_id}"
    if openai_req.mlperf_mode:
        _, req = sub_requests[0]
        PACE_INFO(f"Processing MLPerf streaming request {req.request_id}")
        active_streams[req.request_id] = req.token_queue
        await runtime.scheduler.submit_request(req)
        return StreamingResponse(
            stream_generator(
                request_id=req.request_id,
                model=openai_req.model,
                completion_id=completion_id,
                index=0,
                mlperf_mode=True,
                req=req,
                skip_special_tokens=openai_req.skip_special_tokens,
            ),
            media_type="text/plain",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Request-ID": req.request_id,
            },
        )

    completion_counter = [0]
    prompt_tokens = sum(req.req_stats.input_length for _, req in sub_requests)
    generators = []
    for idx, req in sub_requests:
        PACE_INFO(f"Processing streaming sub-request {req.request_id} (index={idx})")
        active_streams[req.request_id] = req.token_queue
        await runtime.scheduler.submit_request(req)
        generators.append(
            stream_generator(
                request_id=req.request_id,
                model=openai_req.model,
                completion_id=completion_id,
                index=idx,
                mlperf_mode=False,
                req=req,
                completion_counter=completion_counter,
                skip_special_tokens=openai_req.skip_special_tokens,
            )
        )

    def final_usage_fn():
        if not openai_req.include_usage:
            return None
        chunk = CompletionStreamResponse(
            id=completion_id,
            created=int(time.time()),
            model=openai_req.model,
            choices=[],
            usage=UsageInfo(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_counter[0],
                total_tokens=prompt_tokens + completion_counter[0],
            ),
        )
        return f"data: {chunk.model_dump_json(exclude_none=True)}\n\n"

    return StreamingResponse(
        merge_stream_generators(generators, final_usage_fn=final_usage_fn),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Request-ID": group_id,
        },
    )


def _assemble_logprobs(logprobs_parts: List[dict]) -> object:
    if not logprobs_parts:
        return None
    tokens: List[str] = []
    token_logprobs: List = []
    top_logprobs: List = []
    for part in logprobs_parts:
        t, tlp, top = decode_logprobs_step(part, tokenizer=runtime.tokenizer)
        tokens.extend(t)
        token_logprobs.extend(tlp)
        top_logprobs.extend(top)
    if not tokens:
        return None
    text_offset: List[int] = []
    offset = 0
    for tok_str in tokens:
        text_offset.append(offset)
        offset += len(tok_str)
    return {
        "tokens": tokens,
        "token_logprobs": token_logprobs,
        "top_logprobs": top_logprobs,
        "text_offset": text_offset,
    }


async def _collect_tokens(
    req: Request,
) -> Tuple[List[int], List[dict], Optional[dict]]:
    token_ids: List[int] = []
    sample_logprobs_parts: List[dict] = []
    prompt_logprobs: Optional[dict] = None
    while True:
        item = await req.token_queue.get()
        if item is None:
            break
        if item == "ERROR":
            raise RuntimeError(f"Engine error processing request {req.request_id}")
        if isinstance(item, dict):
            token_ids.extend(item.get("token_ids", []))
            lp = item.get("logprobs")
            if lp is not None:
                sample_logprobs_parts.append(lp)
            plp = item.get("prompt_logprobs")
            if plp is not None and prompt_logprobs is None:
                prompt_logprobs = plp
        elif isinstance(item, list):
            token_ids.extend(item)
        elif isinstance(item, int):
            token_ids.append(item)
    return token_ids, sample_logprobs_parts, prompt_logprobs


async def _handle_non_streaming(
    sub_requests: List[Tuple[int, Request]],
    openai_req: CompletionRequest,
    group_id: str,
):
    for _, req in sub_requests:
        await runtime.scheduler.submit_request(req)

    try:
        results = await asyncio.gather(
            *[asyncio.create_task(_collect_tokens(req)) for _, req in sub_requests]
        )
    except RuntimeError as e:
        PACE_WARNING(f"Request group {group_id} failed: {e}")
        return openai_error(500, str(e), err_type="server_error", code="server_error")

    choices = []
    total_prompt_tokens = 0
    total_completion_tokens = 0
    tok = runtime.tokenizer

    for (idx, req), (token_ids, sample_logprobs_parts, prompt_logprobs) in zip(
        sub_requests, results
    ):
        finish_reason = req.finish_reason
        if openai_req.max_tokens == 0:
            token_ids = []

        if req.mlperf_mode:
            completion_text = " ".join(str(tid) for tid in token_ids)
        else:
            completion_text = decode_token_ids(
                token_ids, openai_req.skip_special_tokens, tok
            )
            if check_stop_strings(completion_text, req.stop_strings):
                finish_reason = "stop"
            completion_text = truncate_at_stop_string(completion_text, req.stop_strings)

        if req.echo:
            prompt_text = decode_token_ids(req.prompt, tokenizer=tok)
            completion_text = prompt_text + completion_text
        if req.suffix:
            completion_text = completion_text + req.suffix

        logprobs_ordered_parts: List[dict] = []
        if req.echo and prompt_logprobs is not None:
            logprobs_ordered_parts.append(prompt_logprobs)
        if openai_req.max_tokens != 0:
            logprobs_ordered_parts.extend(sample_logprobs_parts)

        choices.append(
            CompletionResponseChoice(
                index=idx,
                text=completion_text,
                logprobs=_assemble_logprobs(logprobs_ordered_parts),
                finish_reason=finish_reason,
            )
        )
        total_prompt_tokens += req.req_stats.input_length
        total_completion_tokens += len(token_ids)

    response = CompletionResponse(
        id=f"{COMPLETION_ID_PREFIX}{group_id}",
        model=openai_req.model,
        choices=choices,
        usage=UsageInfo(
            prompt_tokens=total_prompt_tokens,
            completion_tokens=total_completion_tokens,
            total_tokens=total_prompt_tokens + total_completion_tokens,
        ),
    )
    return JSONResponse(response.model_dump())
