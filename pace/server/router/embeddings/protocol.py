# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""Request/response models for ``/v1/embeddings``."""

from typing import List, Literal, Optional, Union

from pydantic import BaseModel, Field

from pace.server.router.protocol import UsageInfo


class EmbeddingRequest(BaseModel):
    """OpenAI v1/embeddings request body (with PACE pooling extensions)."""

    model: str
    input: Union[str, List[str], List[int], List[List[int]]]
    encoding_format: Optional[Literal["float", "base64"]] = "float"
    dimensions: Optional[int] = None
    user: Optional[str] = None

    pooling: Optional[Literal["cls", "mean", "last"]] = None
    normalize: Optional[bool] = None


class EmbeddingData(BaseModel):
    object: Literal["embedding"] = "embedding"
    index: int
    embedding: List[float]


class EmbeddingResponse(BaseModel):
    """Non-streaming response matching the OpenAI embedding list object."""

    object: Literal["list"] = "list"
    data: List[EmbeddingData]
    model: str
    usage: UsageInfo = Field(default_factory=UsageInfo)
