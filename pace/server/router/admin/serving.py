# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""Admin / status serving logic for the PACE router."""

import asyncio
import json

import aiohttp
from fastapi import HTTPException
from fastapi.responses import JSONResponse

from pace.server.router.decode_client import _make_timeout
from pace.server.router.encoder_runtime import primary_engine_url
from pace.server.router.serving_helpers import runtime
from pace.server.router.metrics import fetch_aggregated_cache_stats
from pace.server.router.completion.protocol import COMPLETION_ID_PREFIX
from pace.server.router.protocol import RequestStatusResponse
from pace.server.router.utils import engine_request_url, engine_session
from pace.utils.logging import PACE_WARNING


async def health_check():
    scheduler = runtime.scheduler
    return JSONResponse(
        {
            "status": "healthy",
            "service": "frontend",
            "scheduler_running": scheduler.is_running,
            "queue_size": scheduler.get_queue_size(),
            "active_requests": scheduler.get_active_requests_count(),
            "server_metrics_enabled": scheduler.scheduler_metrics_enabled,
        }
    )


async def get_request_status(request_id: str):
    scheduler = runtime.scheduler
    status = await scheduler.get_request_status(request_id)
    if status:
        return RequestStatusResponse(
            request_id=request_id,
            status=status["status"],
            message=status.get("message"),
            created_at=status.get("created_at"),
        )

    gid = request_id.removeprefix(COMPLETION_ID_PREFIX)
    matches = [
        req
        for req in scheduler.active_requests.values()
        if getattr(req, "group_id", None) == gid
    ]
    if matches:
        return JSONResponse(
            {
                "id": f"{COMPLETION_ID_PREFIX}{gid}",
                "statuses": [
                    {"index": req.prompt_index, "status": str(req.status.name)}
                    for req in sorted(matches, key=lambda r: r.prompt_index)
                ],
            }
        )
    raise HTTPException(status_code=404, detail="Request not found")


async def get_queue_status():
    scheduler = runtime.scheduler
    return {
        "queue_size": scheduler.get_queue_size(),
        "active_requests": scheduler.get_active_requests_count(),
    }


async def get_server_wide_metrics():
    scheduler = runtime.scheduler
    metrics = scheduler.server_metrics()
    try:
        agg = await fetch_aggregated_cache_stats(scheduler.engine_urls)
        for key, value in (agg.get("pool") or {}).items():
            if isinstance(value, (int, float)):
                metrics[f"kv_cache_pool_{key}"] = value
        for key, value in (agg.get("prefix_cache") or {}).items():
            if isinstance(value, (int, float)):
                metrics[key] = value
    except Exception as e:
        PACE_WARNING(f"Failed to fetch cache_stats for server metrics: {e!r}")
    return metrics


async def get_config():
    args = runtime.args
    op_config = {}
    raw_op_config = getattr(args, "op_config", None)
    if raw_op_config:
        try:
            op_config = json.loads(raw_op_config)
        except (ValueError, TypeError):
            op_config = {}
    return JSONResponse(
        {
            "model": args.model,
            "kv_cache_type": getattr(args, "kv_cache_type", "N/A"),
            "attention_backend": op_config.get("attention_backend", "N/A"),
        }
    )


async def get_models():
    args = runtime.args
    target = primary_engine_url() or f"http://{args.server_host}:{args.server_port}"
    try:
        async with engine_session(target, timeout=_make_timeout()) as client:
            async with client.get(
                engine_request_url(target, "/get_models")
            ) as response:
                if response.status == 200:
                    return await response.json()
                error_text = await response.text()
                raise HTTPException(
                    status_code=response.status,
                    detail=f"Backend error: {error_text}",
                )
    except (aiohttp.ClientError, asyncio.TimeoutError) as e:
        raise HTTPException(status_code=502, detail="Failed to fetch models") from e
