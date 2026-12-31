# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""OpenAI ``/v1/responses`` request and response models."""

import time
import uuid
from typing import Any, Dict, List, Literal, Optional, Union

from pydantic import Field, PrivateAttr, model_validator

from pace.server.router.utils import sampling_to_engine_config
from pace.server.router.protocol import OpenAIBaseModel
from pace.utils.logging import PACE_WARNING

RESPONSE_ID_PREFIX = "resp_"
MESSAGE_ID_PREFIX = "msg_"
FUNCTION_CALL_ID_PREFIX = "fc_"
CALL_ID_PREFIX = "call_"


def new_response_id() -> str:
    return f"{RESPONSE_ID_PREFIX}{uuid.uuid4()}"


def new_message_id() -> str:
    return f"{MESSAGE_ID_PREFIX}{uuid.uuid4()}"


def new_function_call_id() -> str:
    return f"{FUNCTION_CALL_ID_PREFIX}{uuid.uuid4()}"


def new_call_id() -> str:
    return f"{CALL_ID_PREFIX}{uuid.uuid4()}"


class ResponsesTool(OpenAIBaseModel):
    type: Literal["function"] = "function"
    name: str
    description: Optional[str] = None
    parameters: Dict[str, Any] = Field(default_factory=dict)
    strict: Optional[bool] = None

    def to_chat_tool(self) -> Dict[str, Any]:
        # Key order must match chat (name, description, parameters) so templates
        # that serialize with tojson render byte-identical prompts.
        function: Dict[str, Any] = {"name": self.name}
        if self.description is not None:
            function["description"] = self.description
        function["parameters"] = self.parameters
        if self.strict is not None:
            function["strict"] = self.strict
        return {"type": "function", "function": function}


class ResponsesRequest(OpenAIBaseModel):
    model: str
    input: Union[str, List[Dict[str, Any]]]
    instructions: Optional[str] = None
    max_output_tokens: Optional[int] = Field(default=None, ge=1)
    metadata: Optional[Dict[str, Any]] = None
    previous_response_id: Optional[str] = None
    store: Optional[bool] = False
    stream: Optional[bool] = False
    temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    top_p: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    top_k: Optional[int] = None
    seed: Optional[int] = None
    stop: Optional[Union[str, List[str]]] = None
    frequency_penalty: Optional[float] = Field(default=None, ge=-2.0, le=2.0)
    presence_penalty: Optional[float] = Field(default=None, ge=-2.0, le=2.0)
    tool_choice: Optional[Union[str, Dict[str, Any]]] = "auto"
    tools: List[ResponsesTool] = Field(default_factory=list)
    parallel_tool_calls: Optional[bool] = True
    background: Optional[bool] = False
    user: Optional[str] = None
    skip_special_tokens: bool = True
    chat_template_kwargs: Optional[Dict[str, Any]] = None
    _request_id: str = PrivateAttr(default_factory=new_response_id)

    @property
    def request_id(self) -> str:
        return self._request_id

    @model_validator(mode="after")
    def _reject_unsupported(self) -> "ResponsesRequest":
        if self.background:
            raise ValueError("background responses are not currently supported")
        if isinstance(self.input, list) and not self.input:
            raise ValueError("input must not be an empty list")
        if isinstance(self.input, str) and self.input == "" and not self.instructions:
            raise ValueError("input must not be empty")
        return self

    @model_validator(mode="after")
    def _validate_tool_choice(self) -> "ResponsesRequest":
        if isinstance(self.tool_choice, dict):
            name = self.tool_choice.get("name")
            if not name:
                raise ValueError("named tool_choice requires 'name'")
            if name not in {t.name for t in self.tools}:
                raise ValueError(f"tool_choice names unknown tool {name!r}")
        elif self.tool_choice not in (None, "auto", "none", "required"):
            raise ValueError(
                "tool_choice must be 'auto', 'none', 'required', or a "
                "{'type': 'function', 'name': ...} object"
            )
        if not self.tools:
            self.tool_choice = "none"
        return self

    @property
    def tool_schemas(self) -> Optional[List[Dict[str, Any]]]:
        if not self.tools or self.tool_choice == "none":
            return None
        return [t.to_chat_tool() for t in self.tools]

    def effective_max_tokens(self) -> int:
        return self.max_output_tokens if self.max_output_tokens is not None else 16

    def to_engine_config(self) -> Optional[Dict[str, Any]]:
        warn_unused_presence_penalty(self.presence_penalty)
        return sampling_to_engine_config(
            max_tokens=self.effective_max_tokens(),
            temperature=self.temperature,
            top_p=self.top_p,
            top_k=self.top_k,
            seed=self.seed,
            frequency_penalty=(
                self.frequency_penalty if self.frequency_penalty is not None else 0.0
            ),
            presence_penalty=(
                self.presence_penalty if self.presence_penalty is not None else 0.0
            ),
        )


class InputTokensDetails(OpenAIBaseModel):
    cached_tokens: int = 0


class OutputTokensDetails(OpenAIBaseModel):
    reasoning_tokens: int = 0


class ResponseUsage(OpenAIBaseModel):
    input_tokens: int
    input_tokens_details: InputTokensDetails = Field(default_factory=InputTokensDetails)
    output_tokens: int
    output_tokens_details: OutputTokensDetails = Field(
        default_factory=OutputTokensDetails
    )
    total_tokens: int

    @classmethod
    def from_token_counts(
        cls, input_tokens: int, output_tokens: int
    ) -> "ResponseUsage":
        return cls(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=input_tokens + output_tokens,
        )


class ResponseOutputText(OpenAIBaseModel):
    type: Literal["output_text"] = "output_text"
    text: str
    annotations: List[Any] = Field(default_factory=list)


class ResponseOutputMessage(OpenAIBaseModel):
    id: str = Field(default_factory=new_message_id)
    type: Literal["message"] = "message"
    role: Literal["assistant"] = "assistant"
    status: Literal["in_progress", "completed", "incomplete"] = "completed"
    content: List[ResponseOutputText] = Field(default_factory=list)


class ResponseFunctionToolCall(OpenAIBaseModel):
    id: str = Field(default_factory=new_function_call_id)
    type: Literal["function_call"] = "function_call"
    status: Literal["in_progress", "completed", "incomplete"] = "completed"
    call_id: str = Field(default_factory=new_call_id)
    name: str
    arguments: str


ResponseOutputItem = Union[ResponseOutputMessage, ResponseFunctionToolCall]


class ResponsesResponse(OpenAIBaseModel):
    id: str = Field(default_factory=new_response_id)
    object: Literal["response"] = "response"
    created_at: int = Field(default_factory=lambda: int(time.time()))
    status: Literal[
        "completed", "in_progress", "incomplete", "cancelled", "failed", "queued"
    ]
    error: Optional[Any] = None
    incomplete_details: Optional[Dict[str, Any]] = None
    instructions: Optional[str] = None
    max_output_tokens: Optional[int] = None
    model: str
    output: List[ResponseOutputItem] = Field(default_factory=list)
    parallel_tool_calls: bool = True
    previous_response_id: Optional[str] = None
    temperature: Optional[float] = None
    tool_choice: Union[str, Dict[str, Any]] = "auto"
    tools: List[Any] = Field(default_factory=list)
    top_p: Optional[float] = None
    usage: Optional[ResponseUsage] = None
    metadata: Optional[Dict[str, Any]] = None
    store: Optional[bool] = False

    @classmethod
    def from_request(
        cls,
        request: ResponsesRequest,
        *,
        created_at: int,
        output: List[ResponseOutputItem],
        status: str,
        usage: Optional[ResponseUsage] = None,
        incomplete_details: Optional[Dict[str, Any]] = None,
    ) -> "ResponsesResponse":
        return cls(
            id=request.request_id,
            created_at=created_at,
            status=status,
            instructions=request.instructions,
            max_output_tokens=request.max_output_tokens,
            model=request.model,
            output=output,
            parallel_tool_calls=bool(request.parallel_tool_calls),
            previous_response_id=request.previous_response_id,
            temperature=request.temperature,
            tool_choice=request.tool_choice or "auto",
            tools=[t.model_dump(exclude_none=True) for t in request.tools],
            top_p=request.top_p,
            usage=usage,
            metadata=request.metadata,
            store=request.store,
            incomplete_details=incomplete_details,
        )


def warn_unused_presence_penalty(value: Optional[float]) -> None:
    if value is not None and value != 0.0:
        PACE_WARNING(
            "presence_penalty is accepted but has no effect on the PACE engine."
        )
