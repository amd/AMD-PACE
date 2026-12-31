# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""FastAPI routes for ``/v1/embeddings``."""

from fastapi import APIRouter

from pace.server.router.embeddings import serving
from pace.server.router.embeddings.protocol import EmbeddingRequest

router = APIRouter()


@router.post("/v1/embeddings")
async def create_embedding(request: EmbeddingRequest):
    return await serving.create_embedding(request)


def attach_router(parent: APIRouter) -> None:
    parent.include_router(router)
