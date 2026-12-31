# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""Helpers shared by completions, chat, and responses serving."""

import asyncio
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import jinja2
from fastapi.responses import JSONResponse

from pace.server.router.protocol import ExtractedToolCallInformation
from pace.server.router.tokenizer_utils import (
    NoChatTemplateError,
    check_stop_strings,
    decode_token_ids,
    drop_eos_tokens,
    render_chat_prompt,
    truncate_at_stop_string,
)
from pace.server.router.utils import Request
from pace.utils.logging import PACE_WARNING

runtime = SimpleNamespace(
    scheduler=None,
    args=None,
    tokenizer=None,
    tool_parser_cls=None,
)


def set_runtime(scheduler, args, tokenizer=None, tool_parser_cls=None) -> None:
    runtime.scheduler = scheduler
    runtime.args = args
    runtime.tokenizer = tokenizer
    runtime.tool_parser_cls = tool_parser_cls


def openai_error(
    status_code: int,
    message: str,
    *,
    err_type: str = "invalid_request_error",
    param: Optional[str] = None,
    code: Optional[str] = None,
) -> JSONResponse:
    error: dict = {"message": message, "type": err_type}
    if param is not None:
        error["param"] = param
    if code is not None:
        error["code"] = code
    return JSONResponse(status_code=status_code, content={"error": error})


def model_not_found(request_model: str, configured_model: str) -> JSONResponse:
    PACE_WARNING(
        f"Requested model {request_model} differs from configured model {configured_model}"
    )
    return openai_error(
        404,
        f"The model `{request_model}` does not exist or is not available.",
        param="model",
        code="model_not_found",
    )


def has_decode_engine() -> bool:
    """Whether this deployment has at least one text-generation engine."""
    scheduler = runtime.scheduler
    return scheduler is not None and getattr(scheduler, "num_engines", 0) > 0


def generation_not_available() -> JSONResponse:
    """Reject generation on an encoder-only deployment with a 400, not a 500."""
    return openai_error(
        400,
        (
            "This server has no text-generation engine; it serves only "
            "encoder models. Use the embedding or classification "
            "endpoints instead."
        ),
        param="model",
        code="generation_not_available",
    )


def as_token_ids(item: Any) -> List[int]:
    if isinstance(item, dict):
        return list(item.get("token_ids") or [])
    if isinstance(item, list):
        return list(item)
    if isinstance(item, int):
        return [item]
    return []


async def collect_token_ids(req: Request) -> List[int]:
    token_ids: List[int] = []
    while True:
        item = await req.token_queue.get()
        if item is None:
            break
        if item == "ERROR":
            raise RuntimeError(f"Engine error processing request {req.request_id}")
        token_ids.extend(as_token_ids(item))
    return token_ids


def make_tool_parser(tool_parser_cls, tokenizer, tools, tool_choice):
    """Fresh parser per request (streaming parsers keep emit state)."""
    if tool_parser_cls is None or not tools or tool_choice == "none":
        return None
    return tool_parser_cls(tokenizer, tools=tools)


def make_request(
    *,
    prompt: List[int],
    engine_gen_config: Optional[Dict[str, Any]],
    group_id: str,
    input_length: Optional[int] = None,
    max_tokens: Optional[int] = None,
    stop: Optional[Any] = None,
    mlperf_mode: bool = False,
    echo: bool = False,
    suffix: Optional[str] = None,
    prompt_index: int = 0,
) -> Request:
    req = Request(
        prompt=prompt,
        token_queue=asyncio.Queue(),
        engine_gen_config=engine_gen_config,
        max_tokens=max_tokens,
        stop=stop,
        mlperf_mode=mlperf_mode,
        echo=echo,
        suffix=suffix,
        prompt_index=prompt_index,
        group_id=group_id,
    )
    if input_length is not None:
        req.req_stats.input_length = input_length
    else:
        req.req_stats.input_length = len(prompt)
    return req


def messages_for_template(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rendered: List[Dict[str, Any]] = []
    for message in messages:
        calls = message.get("tool_calls")
        if calls:
            message = {
                **message,
                "tool_calls": [
                    c.model_dump() if hasattr(c, "model_dump") else c for c in calls
                ],
            }
        rendered.append(message)
    return rendered


def render_chat_or_error(
    messages: List[Dict[str, Any]],
    *,
    add_generation_prompt: bool,
    chat_template_kwargs,
    tokenizer,
    tools,
    model: str,
    param: str,
):
    try:
        return (
            render_chat_prompt(
                messages,
                add_generation_prompt=add_generation_prompt,
                chat_template_kwargs=chat_template_kwargs,
                tokenizer=tokenizer,
                tools=tools,
            ),
            None,
        )
    except NoChatTemplateError as e:
        return None, openai_error(400, str(e), param=param, code="no_chat_template")
    except (ValueError, TypeError, jinja2.TemplateError) as e:
        PACE_WARNING(f"Chat template rendering failed for {model}: {e}")
        return None, openai_error(
            400,
            f"Failed to render chat template: {e}",
            param=param,
            code="template_render_error",
        )


async def finish_generation(
    req: Request,
    *,
    skip_special_tokens: bool,
    tokenizer,
) -> Tuple[str, str, List[int]]:
    token_ids = await collect_token_ids(req)
    text = decode_token_ids(
        drop_eos_tokens(token_ids, tokenizer),
        skip_special_tokens,
        tokenizer,
    )
    finish_reason = (
        "stop" if check_stop_strings(text, req.stop_strings) else req.finish_reason
    )
    text = truncate_at_stop_string(text, req.stop_strings)
    return text, finish_reason, token_ids


def extract_tool_calls(text: str, request, tool_parser) -> ExtractedToolCallInformation:
    if tool_parser is None:
        return ExtractedToolCallInformation(
            tools_called=False, tool_calls=[], content=text
        )
    if getattr(request, "tool_choice", "auto") not in ("auto", None):
        PACE_WARNING(
            f"tool_choice={request.tool_choice!r} is not enforced; PACE has no "
            "constrained decoding, so the request is treated as 'auto'."
        )
    return tool_parser.extract_tool_calls(text, request)
