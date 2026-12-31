# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""FastAPI routes for ``/v1/responses``."""

from fastapi import APIRouter

from pace.server.router.responses import serving
from pace.server.router.responses.protocol import ResponsesRequest

router = APIRouter()


@router.post("/v1/responses")
async def create_responses(request: ResponsesRequest):
    return await serving.create_responses(request)


@router.get("/v1/responses/{response_id}")
async def retrieve_responses(response_id: str):
    return await serving.retrieve_responses(response_id)


@router.post("/v1/responses/{response_id}/cancel")
async def cancel_responses(response_id: str):
    return await serving.cancel_responses(response_id)


def attach_router(parent: APIRouter) -> None:
    parent.include_router(router)
