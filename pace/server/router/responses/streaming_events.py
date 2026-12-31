# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""Responses SSE event builders."""

import json
from typing import Any, Dict, List, Optional, Tuple

from pace.server.router.responses.protocol import (
    ResponseFunctionToolCall,
    ResponseOutputText,
    new_call_id,
)
from pace.server.router.responses.utils import build_output_message


def responses_sse(event_type: str, sequence_number: int, **fields) -> str:
    payload = {"type": event_type, "sequence_number": sequence_number, **fields}
    return (
        f"event: {event_type}\ndata: {json.dumps(payload, default=_json_default)}\n\n"
    )


def _json_default(obj):
    if hasattr(obj, "model_dump"):
        return obj.model_dump(exclude_none=True)
    raise TypeError(f"Object of type {type(obj)!r} is not JSON serializable")


def _sse_error(message: str) -> str:
    return f"event: error\ndata: {json.dumps({'error': {'message': message}})}\n\n"


class _StreamItems:
    def __init__(self, next_seq, lazy: bool):
        self._next_seq = next_seq
        self._lazy = lazy
        self.message: Optional[Any] = None
        self.text_parts: List[str] = []
        self.calls: Dict[int, Dict[str, Any]] = {}

    @property
    def next_output_index(self) -> int:
        return (1 if self.message is not None else 0) + len(self.calls)

    def _sse(self, event_type: str, **fields) -> str:
        return responses_sse(event_type, self._next_seq(), **fields)

    def open_message(self) -> List[str]:
        if self.message is not None:
            return []
        self.message = build_output_message("", status="in_progress")
        mid = self.message.id
        return [
            self._sse("response.output_item.added", output_index=0, item=self.message),
            self._sse(
                "response.content_part.added",
                output_index=0,
                content_index=0,
                item_id=mid,
                part=ResponseOutputText(text=""),
            ),
        ]

    def text_delta(self, text: str) -> List[str]:
        lines = self.open_message() if self._lazy else []
        self.text_parts.append(text)
        lines.append(
            self._sse(
                "response.output_text.delta",
                output_index=0,
                content_index=0,
                item_id=self.message.id,
                delta=text,
                logprobs=[],
            )
        )
        return lines

    def open_call(self, index: int, name: str) -> List[str]:
        item = ResponseFunctionToolCall(
            call_id=new_call_id(), name=name, arguments="", status="in_progress"
        )
        entry = {"item": item, "arguments": "", "output_index": self.next_output_index}
        self.calls[index] = entry
        return [
            self._sse(
                "response.output_item.added",
                output_index=entry["output_index"],
                item=item,
            )
        ]

    def call_arguments_delta(self, index: int, delta: str) -> List[str]:
        entry = self.calls.get(index)
        if entry is None:
            return []
        entry["arguments"] += delta
        return [
            self._sse(
                "response.function_call_arguments.delta",
                output_index=entry["output_index"],
                item_id=entry["item"].id,
                delta=delta,
            )
        ]

    def close(self, final_text: str) -> Tuple[List[str], List[Any]]:
        lines: List[str] = []
        output: List[Any] = []
        if self.message is not None:
            mid = self.message.id
            done = build_output_message(final_text, message_id=mid, status="completed")
            lines += [
                self._sse(
                    "response.output_text.done",
                    output_index=0,
                    content_index=0,
                    item_id=mid,
                    text=final_text,
                    logprobs=[],
                ),
                self._sse(
                    "response.content_part.done",
                    output_index=0,
                    content_index=0,
                    item_id=mid,
                    part=ResponseOutputText(text=final_text),
                ),
                self._sse("response.output_item.done", output_index=0, item=done),
            ]
            output.append(done)
        for index in sorted(self.calls):
            entry = self.calls[index]
            item = entry["item"]
            done_call = ResponseFunctionToolCall(
                id=item.id,
                call_id=item.call_id,
                name=item.name,
                arguments=entry["arguments"],
                status="completed",
            )
            lines += [
                self._sse(
                    "response.function_call_arguments.done",
                    output_index=entry["output_index"],
                    item_id=item.id,
                    arguments=entry["arguments"],
                ),
                self._sse(
                    "response.output_item.done",
                    output_index=entry["output_index"],
                    item=done_call,
                ),
            ]
            output.append(done_call)
        return lines, output
