# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""Admin / status FastAPI routes."""

from fastapi import APIRouter

from pace.server.router.admin import serving

router = APIRouter()


@router.get("/v1/health")
async def health_check():
    return await serving.health_check()


@router.get("/v1/status/{request_id}")
async def get_request_status(request_id: str):
    return await serving.get_request_status(request_id)


@router.get("/v1/queue/status")
async def get_queue_status():
    return await serving.get_queue_status()


@router.get("/v1/server_metrics")
async def get_server_wide_metrics():
    return await serving.get_server_wide_metrics()


@router.get("/v1/config")
async def get_config():
    return await serving.get_config()


@router.get("/v1/models")
async def get_models():
    return await serving.get_models()


def attach_router(parent: APIRouter) -> None:
    parent.include_router(router)
