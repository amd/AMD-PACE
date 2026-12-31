# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""FastAPI routes for ``/v1/chat/completions``."""

from fastapi import APIRouter

from pace.server.router.chat_completion import serving
from pace.server.router.chat_completion.protocol import ChatCompletionRequest

router = APIRouter()


@router.post("/v1/chat/completions")
async def create_chat_completion(request: ChatCompletionRequest):
    return await serving.create_chat_completion(request)


def attach_router(parent: APIRouter) -> None:
    parent.include_router(router)
