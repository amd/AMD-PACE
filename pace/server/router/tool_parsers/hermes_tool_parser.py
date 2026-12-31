# *******************************************************************************
# Modifications Copyright (c) 2026 Advanced Micro Devices, Inc. All rights
# reserved. Notified per clause 4(b) of the license.
# Portions of this file consist of AI-generated content
# *******************************************************************************

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Hermes tool parser for Qwen ``<tool_call>{...}</tool_call>`` syntax."""

import json
import re
from typing import Any, List, Optional, Sequence, Tuple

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
    is_complete_json,
    partial_tag_overlap,
)
from pace.utils.logging import PACE_WARNING


class Hermes2ProToolParser(ToolParser):
    tool_call_start_token: str = "<tool_call>"
    tool_call_end_token: str = "</tool_call>"
    tool_call_regex = re.compile(
        r"<tool_call>(.*?)</tool_call>|<tool_call>(.*)", re.DOTALL
    )

    def __init__(self, tokenizer: Any, tools: Optional[List[Any]] = None):
        super().__init__(tokenizer, tools)
        if self.model_tokenizer is None:
            raise ValueError(
                "The model tokenizer must be passed to the ToolParser constructor."
            )
        self._sent_content_idx: int = 0
        self._stream_text: str = ""
        self._finished: bool = False

    def adjust_request(self, request: Any) -> Any:
        if (
            getattr(request, "tools", None)
            and getattr(request, "tool_choice", None) != "none"
        ):
            request.skip_special_tokens = False
        return request

    def extract_tool_calls(
        self, model_output: str, request: Any
    ) -> ExtractedToolCallInformation:
        if self.tool_call_start_token not in model_output:
            return ExtractedToolCallInformation(
                tools_called=False, tool_calls=[], content=model_output
            )

        try:
            # Each match is a 2-tuple: group 1 for a closed tag pair, group 2
            # for a tag that runs to end-of-string.
            function_call_tuples = self.tool_call_regex.findall(model_output)
            raw_function_calls = [
                json.loads(match[0] if match[0] else match[1])
                for match in function_call_tuples
            ]
            tool_calls = [
                ToolCall(
                    type="function",
                    function=FunctionCall(
                        name=function_call["name"],
                        arguments=json.dumps(
                            function_call["arguments"], ensure_ascii=False
                        ),
                    ),
                )
                for function_call in raw_function_calls
            ]
            content = model_output[: model_output.find(self.tool_call_start_token)]
            return ExtractedToolCallInformation(
                tools_called=True,
                tool_calls=tool_calls,
                content=content if content else None,
            )
        except Exception as exc:
            PACE_WARNING(f"Error extracting tool call from response: {exc}")
            return ExtractedToolCallInformation(
                tools_called=False, tool_calls=[], content=model_output
            )

    def _extract_content(self, current_text: str) -> Optional[str]:
        if self.tool_call_start_token not in current_text:
            overlap = partial_tag_overlap(current_text, self.tool_call_start_token)
            sendable_idx = len(current_text) - overlap
        else:
            sendable_idx = current_text.index(self.tool_call_start_token)

        if sendable_idx > self._sent_content_idx:
            content = current_text[self._sent_content_idx : sendable_idx]
            self._sent_content_idx = sendable_idx
            return content
        return None

    def _extract_tool_call_jsons(self, text: str) -> List[Tuple[str, bool]]:
        results: List[Tuple[str, bool]] = []
        pos = 0
        while True:
            start = text.find(self.tool_call_start_token, pos)
            if start == -1:
                break
            json_start = start + len(self.tool_call_start_token)
            json_end = text.find(self.tool_call_end_token, json_start)
            if json_end != -1:
                results.append((text[json_start:json_end].strip(), True))
                pos = json_end + len(self.tool_call_end_token)
            else:
                raw = text[json_start:]
                overlap = partial_tag_overlap(raw, self.tool_call_end_token)
                if overlap:
                    raw = raw[:-overlap]
                tc_json = raw.strip()
                # Valid JSON without the closing tag means the body is done and
                # only the tag tokens are outstanding.
                results.append(
                    (tc_json, is_complete_json(tc_json) if tc_json else False)
                )
                break
        return results

    @staticmethod
    def _extract_tool_name(tc_json: str) -> Optional[str]:
        match = re.search(r'"name"\s*:\s*"([^"]+)"', tc_json)
        return match.group(1) if match else None

    @staticmethod
    def _extract_tool_args(tc_json: str, is_complete: bool) -> Optional[str]:
        """Pull the raw ``arguments`` value out of a tool-call JSON body.

        For ``{"name": "f", "arguments": {"x": 1}}`` this returns ``{"x": 1}``.
        When the body is complete the trailing ``}`` closing the *outer* object
        is stripped; partial bodies are returned as-is so they can be diffed.
        """
        match = re.search(r'"arguments"\s*:\s*', tc_json)
        if not match:
            return None
        raw = tc_json[match.end() :]
        if is_complete:
            raw = raw.rstrip()
            if raw.endswith("}"):
                raw = raw[:-1].rstrip()
        return raw

    def _compute_args_diff(
        self, index: int, tc_json: str, is_complete: bool
    ) -> Optional[str]:
        args = self._extract_tool_args(tc_json, is_complete)
        if args is None or len(args) <= len(self.streamed_args_for_tool[index]):
            return None
        diff = args[len(self.streamed_args_for_tool[index]) :]
        self.streamed_args_for_tool[index] = args
        self.prev_tool_call_arr[index]["arguments"] = args
        return diff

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
        try:
            content = self._extract_content(current_text)
            tool_call_jsons = self._extract_tool_call_jsons(current_text)
            tool_call_deltas: List[DeltaToolCall] = []

            for i, (tc_json, is_complete) in enumerate(tool_call_jsons):
                if i >= len(self.prev_tool_call_arr):
                    self.prev_tool_call_arr.append({})
                    self.streamed_args_for_tool.append("")

                if "name" not in self.prev_tool_call_arr[i]:
                    name = self._extract_tool_name(tc_json)
                    if not name:
                        # Tool i is incomplete, so i+1 cannot be started yet.
                        break
                    self.prev_tool_call_arr[i]["name"] = name
                    self.current_tool_id = i
                    tool_call_deltas.append(
                        DeltaToolCall(
                            index=i,
                            type="function",
                            id=make_tool_call_id(),
                            function=DeltaFunctionCall(name=name),
                        )
                    )

                args_diff = self._compute_args_diff(i, tc_json, is_complete)
                if args_diff:
                    tool_call_deltas.append(
                        DeltaToolCall(
                            index=i,
                            function=DeltaFunctionCall(arguments=args_diff),
                        )
                    )

            if content or tool_call_deltas:
                return DeltaMessage(content=content, tool_calls=tool_call_deltas)
            return None
        except Exception as exc:
            PACE_WARNING(f"Error handling streaming tool call: {exc}")
            return None

    def finish_streaming(self) -> Optional[DeltaMessage]:
        if self._finished:
            return None
        self._finished = True
        text = self._stream_text
        if not text:
            return None
        # Already committed to a tool call — do not dump markup as content.
        if any(tc.get("name") for tc in self.prev_tool_call_arr):
            return None
        extracted = self.extract_tool_calls(text, None)
        if extracted.tools_called:
            return None
        rest = text[self._sent_content_idx :]
        if not rest:
            return None
        self._sent_content_idx = len(text)
        return DeltaMessage(content=rest)
