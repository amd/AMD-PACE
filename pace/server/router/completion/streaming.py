# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""OpenAI text_completion SSE / MLPerf streaming and stream multiplexing."""

import asyncio
import json
import time
from typing import AsyncGenerator, Callable, List, Optional

from pace.server.router.completion.protocol import (
    CompletionResponseStreamChoice,
    CompletionStreamResponse,
)
from pace.server.router.stream_drain import (
    active_streams,
    handle_stream_cancel,
    split_on_stop,
)
from pace.server.router.tokenizer_utils import decode_logprobs_step, decode_token_ids
from pace.server.router.utils import RequestStatus
from pace.utils.logging import PACE_DEBUG, PACE_ERROR


async def stream_generator(
    request_id: str,
    model: str,
    completion_id: str,
    index: int = 0,
    mlperf_mode: bool = False,
    req: Optional[object] = None,
    completion_counter: Optional[List[int]] = None,
    skip_special_tokens: bool = True,
) -> AsyncGenerator[str, None]:
    queue: Optional[asyncio.Queue] = active_streams.get(request_id)
    created = int(time.time())

    if not queue:
        if mlperf_mode:
            yield "ERROR\n"
        else:
            yield f"data: {json.dumps({'error': 'Stream not found'})}\n\n"
        return
    buffer = ""
    stop_strings = getattr(req, "stop_strings", None) if req else None
    max_tokens = req.max_tokens if req else None
    emitted_len = 0
    try:
        if not mlperf_mode and max_tokens == 0:
            if req:
                req.status = RequestStatus.COMPLETED
            handle_stream_cancel(request_id, req)
            finish = getattr(req, "finish_reason", "stop") if req else "stop"
            chunk = CompletionStreamResponse(
                id=completion_id,
                created=created,
                model=model,
                choices=[
                    CompletionResponseStreamChoice(
                        index=index, text="", finish_reason=finish
                    )
                ],
            )
            yield f"data: {chunk.model_dump_json(exclude_none=True)}\n\n"
            return
        while True:
            token_data = await queue.get()
            PACE_DEBUG(f"Received token data for {request_id}: {token_data}")

            if token_data is None:
                if mlperf_mode:
                    yield "[DONE]\n"
                else:
                    finish = getattr(req, "finish_reason", "stop") if req else "stop"
                    if buffer:
                        chunk = CompletionStreamResponse(
                            id=completion_id,
                            created=created,
                            model=model,
                            choices=[
                                CompletionResponseStreamChoice(index=index, text=buffer)
                            ],
                        )
                        yield f"data: {chunk.model_dump_json(exclude_none=True)}\n\n"
                    chunk = CompletionStreamResponse(
                        id=completion_id,
                        created=created,
                        model=model,
                        choices=[
                            CompletionResponseStreamChoice(
                                index=index, text="", finish_reason=finish
                            )
                        ],
                    )
                    yield f"data: {chunk.model_dump_json(exclude_none=True)}\n\n"
                break

            if token_data == "ERROR":
                if mlperf_mode:
                    yield "ERROR\n"
                else:
                    yield f"data: {json.dumps({'error': 'An error occurred during processing'})}\n\n"
                break

            if isinstance(token_data, dict):
                tids = token_data.get("token_ids", [])
                step_logprobs = token_data.get("logprobs")
            else:
                tids = token_data
                step_logprobs = None

            if completion_counter is not None:
                completion_counter[0] += len(tids)

            if mlperf_mode:
                yield " ".join(str(tid) for tid in tids) + "\n"
            else:
                buffer += decode_token_ids(
                    tids, skip_special_tokens=skip_special_tokens
                )
                emit, buffer, stopped = split_on_stop(buffer, stop_strings)

                step_lp_out = None
                if step_logprobs is not None:
                    tokens, token_logprobs, top_logprobs = decode_logprobs_step(
                        step_logprobs
                    )
                    offsets = []
                    running = emitted_len
                    for tok_str in tokens:
                        offsets.append(running)
                        running += len(tok_str)
                    step_lp_out = {
                        "tokens": tokens,
                        "token_logprobs": token_logprobs,
                        "top_logprobs": top_logprobs,
                        "text_offset": offsets,
                    }

                if emit or step_lp_out is not None:
                    chunk = CompletionStreamResponse(
                        id=completion_id,
                        created=created,
                        model=model,
                        choices=[
                            CompletionResponseStreamChoice(
                                index=index, text=emit, logprobs=step_lp_out
                            )
                        ],
                    )
                    yield f"data: {chunk.model_dump_json(exclude_none=True)}\n\n"

                emitted_len += len(emit)

                if stopped:
                    if req:
                        req.status = RequestStatus.COMPLETED
                    handle_stream_cancel(request_id, req)
                    chunk = CompletionStreamResponse(
                        id=completion_id,
                        created=created,
                        model=model,
                        choices=[
                            CompletionResponseStreamChoice(
                                index=index, text="", finish_reason="stop"
                            )
                        ],
                    )
                    yield f"data: {chunk.model_dump_json(exclude_none=True)}\n\n"
                    break
    except asyncio.CancelledError:
        handle_stream_cancel(request_id, req)
    except Exception as e:
        PACE_ERROR(f"Error in stream generator for {request_id}: {str(e)}")
        if mlperf_mode:
            yield "ERROR\n"
        else:
            yield f"data: {json.dumps({'error': str(e)})}\n\n"
    finally:
        active_streams.pop(request_id, None)


async def merge_stream_generators(
    generators: List[AsyncGenerator[str, None]],
    final_usage_fn: Optional[Callable[[], Optional[str]]] = None,
) -> AsyncGenerator[str, None]:
    if len(generators) == 1:
        async for chunk in generators[0]:
            yield chunk
        if final_usage_fn is not None:
            usage_chunk = final_usage_fn()
            if usage_chunk is not None:
                yield usage_chunk
        yield "data: [DONE]\n\n"
        return

    loop = asyncio.get_running_loop()
    pending = {loop.create_task(_anext_or_none(gen)): gen for gen in generators}

    try:
        while pending:
            done, _ = await asyncio.wait(
                pending.keys(), return_when=asyncio.FIRST_COMPLETED
            )
            for task in done:
                gen = pending.pop(task)
                result = task.result()
                if result is None:
                    continue
                yield result
                pending[loop.create_task(_anext_or_none(gen))] = gen
    except asyncio.CancelledError:
        for task in pending:
            task.cancel()
        raise

    if final_usage_fn is not None:
        usage_chunk = final_usage_fn()
        if usage_chunk is not None:
            yield usage_chunk
    yield "data: [DONE]\n\n"


async def _anext_or_none(gen: AsyncGenerator) -> Optional[str]:
    try:
        return await gen.__anext__()
    except StopAsyncIteration:
        return None
