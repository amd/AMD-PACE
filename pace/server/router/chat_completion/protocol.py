# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""OpenAI ``/v1/chat/completions`` request and response models."""

import time
import uuid
from typing import Any, Dict, List, Literal, Optional, Union

from pydantic import Field, field_validator, model_serializer, model_validator

from pace.server.router.utils import sampling_to_engine_config
from pace.server.router.protocol import (
    DeltaToolCall,
    OpenAIBaseModel,
    ToolCall,
    UsageInfo,
)

CHAT_ID_PREFIX = "chatcmpl-"


class ChatCompletionToolsParam(OpenAIBaseModel):
    type: Literal["function"] = "function"
    function: Dict[str, Any]

    @model_validator(mode="after")
    def _require_name(self) -> "ChatCompletionToolsParam":
        if not self.function.get("name"):
            raise ValueError("each tool requires function.name")
        return self


class ChatMessage(OpenAIBaseModel):
    """Chat message; list ``content`` parts are normalized to a text string."""

    role: Literal["system", "user", "assistant", "developer", "tool"]
    content: Union[str, List[Dict[str, Any]], None] = None
    tool_calls: List[ToolCall] = Field(default_factory=list)
    tool_call_id: Optional[str] = None

    @model_serializer(mode="wrap")
    def _omit_empty_tool_fields(self, handler):
        data = handler(self)
        if not data.get("tool_calls"):
            data.pop("tool_calls", None)
        if data.get("tool_call_id") is None:
            data.pop("tool_call_id", None)
        return data

    @field_validator("content", mode="before")
    @classmethod
    def _normalize_content(cls, v):
        from pace.server.router.tokenizer_utils import normalize_text_content

        return normalize_text_content(v)


class ChatCompletionRequest(OpenAIBaseModel):
    """OpenAI v1/chat/completions request body."""

    model: str
    messages: List[ChatMessage]
    frequency_penalty: Optional[float] = Field(default=0.0, ge=-2.0, le=2.0)
    logit_bias: Optional[Dict[str, float]] = None
    logprobs: Optional[int] = Field(default=None, ge=0, le=5)
    max_tokens: Optional[int] = Field(default=16, ge=0)
    max_completion_tokens: Optional[int] = Field(default=None, ge=1)
    n: Optional[int] = Field(default=1, ge=1)
    presence_penalty: Optional[float] = Field(default=0.0, ge=-2.0, le=2.0)
    seed: Optional[int] = None
    stop: Optional[Union[str, List[str]]] = None
    stream: Optional[bool] = False
    stream_options: Optional[Dict[str, Any]] = None
    temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    top_p: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    user: Optional[str] = None
    top_k: Optional[int] = None
    min_p: Optional[float] = None
    min_tokens: Optional[int] = None
    repetition_penalty: Optional[float] = None
    ignore_eos: Optional[bool] = None
    do_sample: Optional[bool] = None
    skip_special_tokens: bool = True
    add_generation_prompt: bool = True
    chat_template_kwargs: Optional[Dict[str, Any]] = None
    tools: List[ChatCompletionToolsParam] = Field(default_factory=list)
    tool_choice: Union[str, Dict[str, Any]] = "auto"

    @property
    def include_usage(self) -> bool:
        return bool(self.stream_options and self.stream_options.get("include_usage"))

    @model_validator(mode="before")
    @classmethod
    def validate_and_normalize(cls, data):
        if not isinstance(data, dict):
            return data
        n = data.get("n")
        if n is not None and n != 1:
            raise ValueError(
                "n > 1 is not currently supported. The PACE engine generates "
                "one completion per request. Submit separate requests with "
                "different seeds to obtain multiple completions."
            )
        return data

    @model_validator(mode="after")
    def _apply_max_completion_tokens(self) -> "ChatCompletionRequest":
        if self.max_completion_tokens is not None:
            self.max_tokens = self.max_completion_tokens
        return self

    @model_validator(mode="after")
    def _validate_tool_choice(self) -> "ChatCompletionRequest":
        if isinstance(self.tool_choice, str):
            if self.tool_choice not in ("auto", "none", "required"):
                raise ValueError(
                    "tool_choice must be 'auto', 'none', 'required', or a "
                    "{'type': 'function', 'function': {'name': ...}} object"
                )
        else:
            name = (self.tool_choice.get("function") or {}).get("name")
            if not name:
                raise ValueError("named tool_choice requires function.name")
            if name not in {t.function["name"] for t in self.tools}:
                raise ValueError(f"tool_choice names unknown tool {name!r}")
        if self.tool_choice != "none" and not self.tools:
            self.tool_choice = "none"
        return self

    @property
    def tool_schemas(self) -> Optional[List[Dict[str, Any]]]:
        if not self.tools or self.tool_choice == "none":
            return None
        return [t.model_dump() for t in self.tools]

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
            echo=False,
            logit_bias=self.logit_bias,
        )


class ChatCompletionResponseChoice(OpenAIBaseModel):
    index: int
    message: ChatMessage
    logprobs: Optional[Any] = None
    finish_reason: Optional[str] = None


class ChatCompletionResponse(OpenAIBaseModel):
    """Non-streaming response matching the OpenAI chat.completion object."""

    id: str = Field(default_factory=lambda: f"{CHAT_ID_PREFIX}{uuid.uuid4()}")
    object: Literal["chat.completion"] = "chat.completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: List[ChatCompletionResponseChoice]
    usage: UsageInfo = Field(default_factory=UsageInfo)


class DeltaMessage(OpenAIBaseModel):
    """Incremental chat delta; only the fields present in a chunk are set."""

    role: Optional[str] = None
    content: Optional[str] = None
    tool_calls: List[DeltaToolCall] = Field(default_factory=list)


class ChatCompletionResponseStreamChoice(OpenAIBaseModel):
    index: int
    delta: DeltaMessage
    logprobs: Optional[Any] = None
    finish_reason: Optional[str] = None


class ChatCompletionStreamResponse(OpenAIBaseModel):
    """A single SSE chunk of the OpenAI streaming chat.completion.chunk object."""

    id: str = Field(default_factory=lambda: f"{CHAT_ID_PREFIX}{uuid.uuid4()}")
    object: Literal["chat.completion.chunk"] = "chat.completion.chunk"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: List[ChatCompletionResponseStreamChoice]
    usage: Optional[UsageInfo] = None
