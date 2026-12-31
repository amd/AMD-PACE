# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""Request/response models for the vLLM-SR ``/classify`` (``http_classify``) contract."""

from typing import List

from pydantic import BaseModel


class SrClassifyRequest(BaseModel):
    """vLLM-SR ``http_classify`` request body."""

    inputs: str


class LabelScore(BaseModel):
    """One class of a ``label_distribution.v1`` reply (sequence classifier)."""

    label: str
    score: float


class TokenSpan(BaseModel):
    """One entity span of a ``token_spans.v1`` reply (token classifier)."""

    label: str
    score: float
    start: int
    end: int
    text: str


class TokenSpansResponse(BaseModel):
    """``token_spans.v1`` reply body."""

    spans: List[TokenSpan]
