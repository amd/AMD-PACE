# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""OpenAI ``/v1/completions`` request and response models."""

import time
import uuid
from typing import Any, Dict, List, Literal, Optional, Union

from pydantic import Field, model_validator

from pace.server.router.utils import sampling_to_engine_config
from pace.server.router.protocol import OpenAIBaseModel, UsageInfo

COMPLETION_ID_PREFIX = "cmpl-"


class CompletionRequest(OpenAIBaseModel):
    """OpenAI v1/completions request body."""

    model: str
    prompt: Union[str, List[str], List[int], List[List[int]]]
    best_of: Optional[int] = None
    echo: Optional[bool] = False
    frequency_penalty: Optional[float] = Field(default=0.0, ge=-2.0, le=2.0)
    logit_bias: Optional[Dict[str, float]] = None
    logprobs: Optional[int] = Field(default=None, ge=0, le=5)
    max_tokens: Optional[int] = Field(default=16, ge=0)
    n: Optional[int] = Field(default=1, ge=1)
    presence_penalty: Optional[float] = Field(default=0.0, ge=-2.0, le=2.0)
    seed: Optional[int] = None
    stop: Optional[Union[str, List[str]]] = None
    stream: Optional[bool] = False
    suffix: Optional[str] = None
    temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    top_p: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    user: Optional[str] = None
    stream_options: Optional[Dict[str, Any]] = None
    # PACE extensions (not in OpenAI spec).
    top_k: Optional[int] = None
    min_p: Optional[float] = None
    min_tokens: Optional[int] = None
    repetition_penalty: Optional[float] = None
    ignore_eos: Optional[bool] = None
    do_sample: Optional[bool] = None
    mlperf_mode: bool = False
    skip_special_tokens: bool = True

    @property
    def include_usage(self) -> bool:
        return bool(self.stream_options and self.stream_options.get("include_usage"))

    @model_validator(mode="before")
    @classmethod
    def validate_and_normalize(cls, data):
        if not isinstance(data, dict):
            return data

        if data.get("best_of") is not None and data["best_of"] != 1:
            raise ValueError(
                "best_of is deprecated by OpenAI and not supported by PACE. "
                "Remove 'best_of' from your request."
            )
        n = data.get("n")
        if n is not None and n != 1:
            raise ValueError(
                "n > 1 is not currently supported. The PACE engine generates "
                "one completion per request. Submit separate requests with "
                "different seeds to obtain multiple completions."
            )

        return data

    def to_engine_config(self) -> Optional[Dict[str, Any]]:
        return sampling_to_engine_config(
            max_tokens=self.max_tokens,
            min_tokens=self.min_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
            top_k=self.top_k,
            min_p=self.min_p,
            seed=self.seed,
            frequency_penalty=self.frequency_penalty,
            presence_penalty=self.presence_penalty,
            repetition_penalty=self.repetition_penalty,
            ignore_eos=self.ignore_eos,
            do_sample=self.do_sample,
            logprobs=self.logprobs,
            echo=bool(self.echo),
            logit_bias=self.logit_bias,
        )


class CompletionResponseChoice(OpenAIBaseModel):
    index: int
    text: str
    logprobs: Optional[Any] = None
    finish_reason: Optional[str] = None


class CompletionResponse(OpenAIBaseModel):
    """Non-streaming response matching the OpenAI text_completion object."""

    id: str = Field(default_factory=lambda: f"{COMPLETION_ID_PREFIX}{uuid.uuid4()}")
    object: Literal["text_completion"] = "text_completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: List[CompletionResponseChoice]
    usage: UsageInfo = Field(default_factory=UsageInfo)


# Stream chunks use model_dump_json(exclude_none=True): token chunks omit
# usage; the trailing usage chunk uses an empty choices list.


class CompletionResponseStreamChoice(OpenAIBaseModel):
    index: int
    text: str
    logprobs: Optional[Any] = None
    finish_reason: Optional[str] = None


class CompletionStreamResponse(OpenAIBaseModel):
    """A single SSE chunk of the OpenAI streaming text_completion object."""

    id: str = Field(default_factory=lambda: f"{COMPLETION_ID_PREFIX}{uuid.uuid4()}")
    object: Literal["text_completion"] = "text_completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: List[CompletionResponseStreamChoice]
    usage: Optional[UsageInfo] = None
