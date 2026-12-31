# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""Serving logic for OpenAI ``/v1/embeddings``."""

from fastapi.responses import JSONResponse

from pace.server.router.embeddings.protocol import (
    EmbeddingData,
    EmbeddingRequest,
    EmbeddingResponse,
)
from pace.server.router.encoder_runtime import run_encoder
from pace.server.router.protocol import UsageInfo
from pace.server.router.serving_helpers import openai_error


async def create_embedding(request: EmbeddingRequest):
    if request.dimensions is not None:
        return openai_error(
            400,
            "The 'dimensions' field is not supported by this embeddings endpoint.",
            param="dimensions",
            code="unsupported_parameter",
        )

    if request.encoding_format == "base64":
        return openai_error(
            400,
            "The 'encoding_format' value 'base64' is not supported by this "
            "embeddings endpoint.",
            param="encoding_format",
            code="unsupported_parameter",
        )

    params = {}
    if request.pooling is not None:
        params["pooling"] = request.pooling
    if request.normalize is not None:
        params["normalize"] = request.normalize

    result = await run_encoder(
        "/embeddings", request.model, request.input, params, "embedding"
    )
    if isinstance(result, JSONResponse):
        return result

    embeddings_list = result.get("embeddings", [])
    prompt_tokens = result.get("prompt_tokens", 0)
    data = [
        EmbeddingData(index=idx, embedding=vec)
        for idx, vec in enumerate(embeddings_list)
    ]
    response = EmbeddingResponse(
        data=data,
        model=request.model,
        usage=UsageInfo(
            prompt_tokens=prompt_tokens,
            completion_tokens=0,
            total_tokens=prompt_tokens,
        ),
    )
    return JSONResponse(response.model_dump())
