# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""OpenAI-compatible API route registration for the PACE router."""

from typing import Optional

from fastapi import APIRouter

from pace.server.router.admin.api_router import attach_router as attach_admin
from pace.server.router.chat_completion.api_router import (
    attach_router as attach_chat_completion,
)
from pace.server.router.classify.api_router import attach_router as attach_classify
from pace.server.router.completion.api_router import attach_router as attach_completion
from pace.server.router.embeddings.api_router import attach_router as attach_embeddings
from pace.server.router.serving_helpers import set_runtime
from pace.server.router.responses.api_router import attach_router as attach_responses
from pace.server.router.stream_drain import set_scheduler
from pace.server.router.tokenizer_utils import init_tokenizer
from pace.server.router.tool_parsers import resolve_tool_parser
from pace.utils.logging import PACE_WARNING

router = APIRouter()


def _model_architecture(args) -> Optional[str]:
    try:
        from transformers import AutoConfig

        architectures = AutoConfig.from_pretrained(args.model).architectures
        return architectures[0] if architectures else None
    except Exception as e:
        PACE_WARNING(f"Could not read model architecture for tool parser default: {e}")
        return None


def set_dependencies(scheduler, args, tokenizer=None):
    if tokenizer is not None:
        init_tokenizer(tokenizer)

    tool_parser_cls = None
    if getattr(args, "enable_auto_tool_choice", False):
        tool_parser_cls = resolve_tool_parser(
            tool_call_parser=getattr(args, "tool_call_parser", None),
            architecture=_model_architecture(args),
        )

    set_runtime(scheduler, args, tokenizer, tool_parser_cls)
    set_scheduler(scheduler)


def get_tool_parser_cls():
    from pace.server.router.serving_helpers import runtime

    return runtime.tool_parser_cls


def register_api_routers(parent: APIRouter = router) -> None:
    attach_completion(parent)
    attach_chat_completion(parent)
    attach_responses(parent)
    attach_embeddings(parent)
    attach_classify(parent)
    attach_admin(parent)


register_api_routers(router)
