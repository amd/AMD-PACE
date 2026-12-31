# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""Translate Responses input items to chat messages and build output items."""

import json
from typing import Any, Dict, List, Optional, Union

from pace.server.router.protocol import FunctionCall, ToolCall
from pace.server.router.responses.protocol import (
    ResponseFunctionToolCall,
    ResponseOutputMessage,
    ResponseOutputText,
    new_call_id,
    new_function_call_id,
    new_message_id,
)

_TEXT_PART_TYPES = frozenset({"text", "input_text", "output_text"})
_MESSAGE_ITEM_TYPES = frozenset({"message", "input_message"})
_UNSUPPORTED_ITEM_TYPES = frozenset({"reasoning"})
_ROLES = frozenset({"system", "user", "assistant", "developer"})


def normalize_content(content: Any) -> Optional[str]:
    from pace.server.router.tokenizer_utils import normalize_text_content

    return normalize_text_content(
        content,
        text_part_types=_TEXT_PART_TYPES,
        allow_string_parts=True,
        api="PACE /v1/responses",
    )


def should_continue_final_message(
    request_input: Union[str, List[Dict[str, Any]]],
) -> bool:
    if isinstance(request_input, str) or not request_input:
        return False
    last = request_input[-1]
    if not isinstance(last, dict):
        return False
    if last.get("type", "message") not in ("message", "reasoning"):
        return False
    return last.get("status") in ("in_progress", "incomplete")


def construct_input_messages(
    *,
    request_instructions: Optional[str] = None,
    request_input: Union[str, List[Dict[str, Any]]],
    prev_msg: Optional[List[Dict[str, Any]]] = None,
    prev_response_output: Optional[List[Any]] = None,
) -> List[Dict[str, Any]]:
    messages: List[Dict[str, Any]] = []
    if request_instructions:
        messages.append({"role": "system", "content": request_instructions})
    if prev_msg:
        messages.extend(m for m in prev_msg if m.get("role") != "system")
    if prev_response_output:
        for item in prev_response_output:
            if item.type == "message":
                for part in item.content:
                    messages.append({"role": "assistant", "content": part.text})
            elif item.type == "function_call":
                _append_tool_call(messages, item.call_id, item.name, item.arguments)
    if isinstance(request_input, str):
        messages.append({"role": "user", "content": request_input})
    else:
        messages.extend(_items_to_messages(request_input))
    if not messages:
        raise ValueError("Responses input produced no chat messages")
    return messages


def _append_tool_call(
    messages: List[Dict[str, Any]], call_id: str, name: str, arguments: str
) -> None:
    tool_call = ToolCall(
        id=call_id, function=FunctionCall(name=name, arguments=arguments)
    )
    if (
        messages
        and messages[-1].get("role") == "assistant"
        and "tool_calls" in messages[-1]
    ):
        messages[-1]["tool_calls"].append(tool_call)
    else:
        messages.append({"role": "assistant", "tool_calls": [tool_call]})


def _items_to_messages(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    messages: List[Dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("Each input item must be an object")
        item_type = item.get("type", "message")
        if item_type in _UNSUPPORTED_ITEM_TYPES:
            raise ValueError(
                f"Input item type {item_type!r} is not supported by "
                "PACE /v1/responses"
            )
        if item_type == "function_call":
            name = item.get("name")
            call_id = item.get("call_id")
            if not name or not call_id:
                raise ValueError("function_call requires 'name' and 'call_id'")
            _append_tool_call(messages, call_id, name, item.get("arguments") or "{}")
            continue
        if item_type == "function_call_output":
            call_id = item.get("call_id")
            if not call_id:
                raise ValueError("function_call_output requires 'call_id'")
            output = item.get("output")
            if output is None:
                raise ValueError("function_call_output requires 'output'")
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": (
                        output if isinstance(output, str) else json.dumps(output)
                    ),
                }
            )
            continue
        if item_type not in _MESSAGE_ITEM_TYPES:
            raise ValueError(f"Unsupported input item type {item_type!r}")
        role = item.get("role")
        if role not in _ROLES:
            raise ValueError(f"Unsupported message role {role!r}")
        content = normalize_content(item.get("content"))
        messages.append({"role": role, "content": content or ""})
    return messages


def build_output_message(
    text: str,
    *,
    message_id: Optional[str] = None,
    status: str = "completed",
) -> ResponseOutputMessage:
    return ResponseOutputMessage(
        id=message_id or new_message_id(),
        status=status,
        content=[ResponseOutputText(text=text)],
    )


def build_function_call_items(
    tool_calls: List[ToolCall],
) -> List[ResponseFunctionToolCall]:
    return [
        ResponseFunctionToolCall(
            id=new_function_call_id(),
            call_id=new_call_id(),
            name=call.function.name,
            arguments=call.function.arguments,
        )
        for call in tool_calls
    ]
