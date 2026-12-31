# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""FastAPI routes for ``/v1/completions``."""

from fastapi import APIRouter

from pace.server.router.completion import serving
from pace.server.router.completion.protocol import CompletionRequest

router = APIRouter()


@router.post("/v1/completions")
async def create_completion(request: CompletionRequest):
    return await serving.create_completion(request)


def attach_router(parent: APIRouter) -> None:
    parent.include_router(router)
