# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""FastAPI route for pace-server's vLLM-SR ``/classify`` contract."""

from fastapi import APIRouter

from pace.server.router.classify import serving
from pace.server.router.classify.protocol import SrClassifyRequest

router = APIRouter()


@router.post("/classify")
async def create_sr_classification(request: SrClassifyRequest):
    return await serving.create_sr_classification(request)


def attach_router(parent: APIRouter) -> None:
    parent.include_router(router)
