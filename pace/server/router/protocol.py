# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""Shared router protocol types: ``OpenAIBaseModel``, usage, and tool calls."""

import uuid
from typing import ClassVar, List, Literal, Optional, Set

from pydantic import BaseModel, ConfigDict, Field, model_validator

from pace.utils.logging import PACE_DEBUG


class OpenAIBaseModel(BaseModel):
    """Allow unknown fields; debug-log keys that are not declared on the model."""

    model_config = ConfigDict(extra="allow")
    field_names: ClassVar[Optional[Set[str]]] = None

    @model_validator(mode="wrap")
    @classmethod
    def __log_extra_fields__(cls, data, handler):
        result = handler(data)
        if not isinstance(data, dict):
            return result
        field_names = cls.field_names
        if field_names is None:
            field_names = set()
            for field_name, field in cls.model_fields.items():
                field_names.add(field_name)
                if alias := getattr(field, "alias", None):
                    field_names.add(alias)
            cls.field_names = field_names
        extra_keys = data.keys() - field_names
        if extra_keys:
            PACE_DEBUG(
                f"{cls.__name__}: ignoring unrecognized fields {sorted(extra_keys)}"
            )
        return result


TOOL_CALL_ID_PREFIX = "chatcmpl-tool-"


def make_tool_call_id() -> str:
    return f"{TOOL_CALL_ID_PREFIX}{uuid.uuid4()}"


class FunctionCall(OpenAIBaseModel):
    name: str
    arguments: str


class ToolCall(OpenAIBaseModel):
    id: str = Field(default_factory=make_tool_call_id)
    type: Literal["function"] = "function"
    function: FunctionCall


class DeltaFunctionCall(OpenAIBaseModel):
    name: Optional[str] = None
    arguments: Optional[str] = None


class DeltaToolCall(OpenAIBaseModel):
    index: int
    id: Optional[str] = None
    type: Optional[Literal["function"]] = None
    function: Optional[DeltaFunctionCall] = None


class ExtractedToolCallInformation(OpenAIBaseModel):
    tools_called: bool
    tool_calls: List[ToolCall] = Field(default_factory=list)
    content: Optional[str] = None


class UsageInfo(OpenAIBaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class RequestStatusResponse(OpenAIBaseModel):
    request_id: str
    status: str
    message: Optional[str] = None
    created_at: Optional[str] = None
