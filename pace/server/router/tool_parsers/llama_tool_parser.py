# *******************************************************************************
# Modifications Copyright (c) 2026 Advanced Micro Devices, Inc. All rights
# reserved. Notified per clause 4(b) of the license.
# Portions of this file consist of AI-generated content
# *******************************************************************************

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Llama3/4 JSON tool parser (bare JSON, optional python_tag)."""

import json
import re
from typing import Any, Dict, List, Optional, Sequence

import partial_json_parser
from partial_json_parser.core.options import Allow

from pace.server.router.chat_completion.protocol import DeltaMessage
from pace.server.router.protocol import (
    DeltaFunctionCall,
    DeltaToolCall,
    ExtractedToolCallInformation,
    FunctionCall,
    ToolCall,
    make_tool_call_id,
)
from pace.server.router.tool_parsers.abstract_tool_parser import ToolParser
from pace.server.router.tool_parsers.utils import (
    find_common_prefix,
    is_complete_json,
    partial_json_loads,
)
from pace.utils.logging import PACE_WARNING


def _normalize_call(obj: Dict[str, Any]) -> Dict[str, Any]:
    if "parameters" in obj and "arguments" not in obj:
        obj["arguments"] = obj["parameters"]
    if "name" not in obj and isinstance(obj.get("function"), str):
        obj["name"] = obj["function"]
    return obj


class Llama3JsonToolParser(ToolParser):
    bot_token: str = "<|python_tag|>"
    tool_call_start_regex = re.compile(r"\{")

    def __init__(self, tokenizer: Any, tools: Optional[List[Any]] = None):
        super().__init__(tokenizer, tools)
        self.json_decoder = json.JSONDecoder()
        self._stream_text: str = ""
        self._emitted_content: str = ""
        self._finished: bool = False

    def extract_tool_calls(
        self, model_output: str, request: Any
    ) -> ExtractedToolCallInformation:
        if self.bot_token not in model_output and "{" not in model_output:
            return ExtractedToolCallInformation(
                tools_called=False, tool_calls=[], content=model_output
            )

        tool_calls: List[ToolCall] = []
        # Tracks where the last object ended so nested braces are not re-parsed
        # as the start of a new call.
        end_index = -1

        try:
            for match in self.tool_call_start_regex.finditer(model_output):
                start_index = match.start()
                if start_index <= end_index:
                    continue

                obj, json_end_index = self.json_decoder.raw_decode(
                    model_output[start_index:]
                )
                end_index = start_index + json_end_index

                obj = _normalize_call(obj)
                tool_calls.append(
                    ToolCall(
                        type="function",
                        function=FunctionCall(
                            name=obj["name"],
                            arguments=json.dumps(obj["arguments"], ensure_ascii=False),
                        ),
                    )
                )
        except Exception as exc:
            PACE_WARNING(f"Error extracting tool call from response: {exc}")
            return ExtractedToolCallInformation(
                tools_called=False, tool_calls=[], content=model_output
            )

        if tool_calls:
            marker = self._tool_marker_index(model_output)
            preamble = model_output[:marker] if marker > 0 else ""
            return ExtractedToolCallInformation(
                tools_called=True,
                tool_calls=tool_calls,
                content=preamble if preamble else None,
            )
        return ExtractedToolCallInformation(
            tools_called=False, tool_calls=[], content=model_output
        )

    def _tool_marker_index(self, text: str) -> int:
        bot = text.find(self.bot_token)
        brace = text.find("{")
        if bot < 0:
            return brace
        if brace < 0:
            return bot
        return min(bot, brace)

    def extract_tool_calls_streaming(
        self,
        previous_text: str,
        current_text: str,
        delta_text: str,
        previous_token_ids: Sequence[int],
        current_token_ids: Sequence[int],
        delta_token_ids: Sequence[int],
        request: Any,
    ) -> Optional[DeltaMessage]:
        self._stream_text = current_text
        marker = self._tool_marker_index(current_text)
        if marker < 0:
            self._emitted_content += delta_text
            return DeltaMessage(content=delta_text)

        content: Optional[str] = None
        prev_marker = self._tool_marker_index(previous_text) if previous_text else -1
        if prev_marker < 0 and marker > len(previous_text):
            content = current_text[len(previous_text) : marker]

        parse_text = current_text[marker:]
        # Withhold partial strings until the name has been sent: OpenAI expects
        # a function name to arrive whole, never in fragments.
        flags = Allow.ALL if self.current_tool_name_sent else Allow.ALL & ~Allow.STR

        try:
            tool_call_arr, is_complete = self._parse_calls(parse_text, flags)
        except partial_json_parser.core.exceptions.MalformedJSON:
            if content:
                self._emitted_content += content
            return DeltaMessage(content=content) if content else None
        except Exception as exc:
            PACE_WARNING(f"Error handling streaming tool call: {exc}")
            if content:
                self._emitted_content += content
            return DeltaMessage(content=content) if content else None

        if not tool_call_arr:
            if content:
                self._emitted_content += content
            return DeltaMessage(content=content) if content else None

        if self.current_tool_id < 0:
            self.current_tool_id = 0
            self.streamed_args_for_tool.append("")

        emitted: List[DeltaToolCall] = []

        while True:
            try:
                current_tool_call: Dict[str, Any] = tool_call_arr[self.current_tool_id]
            except IndexError:
                current_tool_call = {}

            newer_call_pending = len(tool_call_arr) > self.current_tool_id + 1

            if not self.current_tool_name_sent:
                name = current_tool_call.get("name")
                if not name:
                    break
                emitted.append(
                    DeltaToolCall(
                        index=self.current_tool_id,
                        type="function",
                        id=make_tool_call_id(),
                        function=DeltaFunctionCall(name=name),
                    )
                )
                self.current_tool_name_sent = True
                arg_delta = self._argument_delta(current_tool_call, is_complete)
                if arg_delta is not None:
                    emitted.extend(arg_delta.tool_calls)
            else:
                arg_delta = self._argument_delta(current_tool_call, is_complete)
                if arg_delta is not None:
                    emitted.extend(arg_delta.tool_calls)

            if not newer_call_pending:
                break

            flush = self._flush_previous_arguments(current_tool_call)
            if flush is not None:
                emitted.extend(flush.tool_calls)
            self.current_tool_id += 1
            self.current_tool_name_sent = False
            while len(self.streamed_args_for_tool) <= self.current_tool_id:
                self.streamed_args_for_tool.append("")

        self.prev_tool_call_arr = tool_call_arr
        if content:
            self._emitted_content += content
        if not emitted and not content:
            return None
        return DeltaMessage(content=content, tool_calls=emitted)

    def finish_streaming(self) -> Optional[DeltaMessage]:
        if self._finished:
            return None
        self._finished = True
        text = self._stream_text
        if not text:
            return None
        if self.current_tool_name_sent:
            return None
        extracted = self.extract_tool_calls(text, None)
        if extracted.tools_called:
            return None
        full = extracted.content or text
        if full.startswith(self._emitted_content):
            rest = full[len(self._emitted_content) :]
        elif not self._emitted_content:
            rest = full
        else:
            return None
        if not rest:
            return None
        self._emitted_content += rest
        return DeltaMessage(content=rest)

    def _parse_calls(self, current_text: str, flags: Allow):
        """Walk the concatenated JSON objects, returning them and their state."""
        tool_call_arr: List[Dict[str, Any]] = []
        is_complete: List[bool] = []
        start_idx = (
            len(self.bot_token) if current_text.startswith(self.bot_token) else 0
        )
        while start_idx < len(current_text):
            obj, end_idx = partial_json_loads(current_text[start_idx:], flags)
            is_complete.append(
                is_complete_json(current_text[start_idx : start_idx + end_idx])
            )
            start_idx += end_idx
            while (
                start_idx < len(current_text) and current_text[start_idx] in "; \t\n\r"
            ):
                start_idx += 1
            tool_call_arr.append(_normalize_call(obj))
        return tool_call_arr, is_complete

    def _flush_previous_arguments(
        self, current_tool_call: Dict[str, Any]
    ) -> Optional[DeltaMessage]:
        if self.current_tool_id < 0:
            return None
        arguments = current_tool_call.get("arguments")
        if not arguments:
            return None
        args_json = json.dumps(arguments, ensure_ascii=False)
        sent = len(self.streamed_args_for_tool[self.current_tool_id])
        diff = args_json[sent:]
        if not diff:
            return None
        self.streamed_args_for_tool[self.current_tool_id] += diff
        return DeltaMessage(
            tool_calls=[
                DeltaToolCall(
                    index=self.current_tool_id,
                    function=DeltaFunctionCall(arguments=diff),
                )
            ]
        )

    def _argument_delta(
        self, current_tool_call: Dict[str, Any], is_complete: List[bool]
    ) -> Optional[DeltaMessage]:
        arguments = current_tool_call.get("arguments")
        if not arguments:
            return None

        sent = len(self.streamed_args_for_tool[self.current_tool_id])
        args_json = json.dumps(arguments, ensure_ascii=False)

        diff: Optional[str] = None
        if (
            self.current_tool_id < len(is_complete)
            and is_complete[self.current_tool_id]
        ):
            diff = args_json[sent:]
        else:
            try:
                previous = self.prev_tool_call_arr[self.current_tool_id].get(
                    "arguments"
                )
            except IndexError:
                previous = None
            if previous:
                prev_json = json.dumps(previous, ensure_ascii=False)
                if args_json != prev_json:
                    # The partial parser optimistically closes quotes and
                    # braces; only send the prefix both agree on.
                    diff = find_common_prefix(prev_json, args_json)[sent:]

        if not diff:
            return None
        self.streamed_args_for_tool[self.current_tool_id] += diff
        return DeltaMessage(
            tool_calls=[
                DeltaToolCall(
                    index=self.current_tool_id,
                    function=DeltaFunctionCall(arguments=diff),
                )
            ]
        )
