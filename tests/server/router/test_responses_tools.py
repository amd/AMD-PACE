# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""Tests for tool calling on /v1/responses.

The envelope translation is the only place the Responses and chat shapes
diverge, so most of these cover flat items becoming nested chat messages and
parser output becoming ``function_call`` items.
"""

import json
import unittest

from pydantic import ValidationError

from pace.server.router.chat_completion.protocol import ChatCompletionRequest
from pace.server.router.protocol import (
    ExtractedToolCallInformation,
    FunctionCall,
    ToolCall,
)
from pace.server.router.responses import serving
from pace.server.router.responses.protocol import (
    ResponseFunctionToolCall,
    ResponsesRequest,
    ResponsesResponse,
    ResponsesTool,
)
from pace.server.router.responses.streaming_events import _StreamItems
from pace.server.router.responses.utils import (
    build_function_call_items,
    build_output_message,
    construct_input_messages,
)

WEATHER_TOOL = {
    "type": "function",
    "name": "get_weather",
    "description": "Get the current weather for a city",
    "parameters": {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
    },
}


class ResponsesToolProtocolTests(unittest.TestCase):
    def test_flat_tool_renests_for_chat_template(self):
        tool = ResponsesTool(**WEATHER_TOOL)
        chat_tool = tool.to_chat_tool()
        self.assertEqual(chat_tool["type"], "function")
        self.assertEqual(chat_tool["function"]["name"], "get_weather")
        self.assertEqual(
            chat_tool["function"]["description"], WEATHER_TOOL["description"]
        )
        self.assertEqual(
            chat_tool["function"]["parameters"], WEATHER_TOOL["parameters"]
        )

    def test_description_omitted_when_absent(self):
        chat_tool = ResponsesTool(name="f").to_chat_tool()
        self.assertNotIn("description", chat_tool["function"])

    def test_strict_preserved_when_set(self):
        chat_tool = ResponsesTool(name="f", strict=True).to_chat_tool()
        self.assertTrue(chat_tool["function"]["strict"])

    def test_renested_tool_matches_chat_byte_for_byte(self):
        """The same tool must reach the template identically on both surfaces.

        Templates serialize tools with ``tojson``, so key order is prompt text
        the model reads.  A reordered key changes generation even though the
        schema is equivalent, which made a Llama 3.2 turn degenerate.
        """
        chat_request = ChatCompletionRequest(
            model="m",
            messages=[{"role": "user", "content": "hi"}],
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": WEATHER_TOOL["name"],
                        "description": WEATHER_TOOL["description"],
                        "parameters": WEATHER_TOOL["parameters"],
                    },
                }
            ],
        )
        responses_request = ResponsesRequest(
            model="m", input="hi", tools=[WEATHER_TOOL]
        )
        self.assertEqual(
            json.dumps(responses_request.tool_schemas),
            json.dumps(chat_request.tool_schemas),
        )

    def test_tool_schemas_exposed_for_rendering(self):
        request = ResponsesRequest(model="m", input="hi", tools=[WEATHER_TOOL])
        self.assertEqual(len(request.tool_schemas), 1)
        self.assertEqual(request.tool_schemas[0]["function"]["name"], "get_weather")

    def test_tool_schemas_none_without_tools(self):
        self.assertIsNone(ResponsesRequest(model="m", input="hi").tool_schemas)

    def test_tool_schemas_none_when_choice_is_none(self):
        request = ResponsesRequest(
            model="m", input="hi", tools=[WEATHER_TOOL], tool_choice="none"
        )
        self.assertIsNone(request.tool_schemas)

    def test_tool_choice_collapses_to_none_without_tools(self):
        self.assertEqual(ResponsesRequest(model="m", input="hi").tool_choice, "none")

    def test_named_tool_choice_uses_flat_name(self):
        request = ResponsesRequest(
            model="m",
            input="hi",
            tools=[WEATHER_TOOL],
            tool_choice={"type": "function", "name": "get_weather"},
        )
        self.assertEqual(request.tool_choice["name"], "get_weather")

    def test_named_tool_choice_must_exist(self):
        with self.assertRaises(ValidationError):
            ResponsesRequest(
                model="m",
                input="hi",
                tools=[WEATHER_TOOL],
                tool_choice={"type": "function", "name": "nope"},
            )

    def test_invalid_tool_choice_string_rejected(self):
        with self.assertRaises(ValidationError):
            ResponsesRequest(
                model="m", input="hi", tools=[WEATHER_TOOL], tool_choice="perhaps"
            )


class InputItemTranslationTests(unittest.TestCase):
    def test_function_call_becomes_assistant_tool_call(self):
        messages = construct_input_messages(
            request_input=[
                {"type": "message", "role": "user", "content": "weather?"},
                {
                    "type": "function_call",
                    "call_id": "call_1",
                    "name": "get_weather",
                    "arguments": '{"city": "Austin"}',
                },
            ]
        )
        self.assertEqual(messages[0], {"role": "user", "content": "weather?"})
        self.assertEqual(messages[1]["role"], "assistant")
        call = messages[1]["tool_calls"][0]
        self.assertEqual(call.id, "call_1")
        self.assertEqual(call.function.name, "get_weather")

    def test_function_call_output_becomes_tool_message(self):
        messages = construct_input_messages(
            request_input=[
                {"type": "function_call_output", "call_id": "call_1", "output": "72F"}
            ]
        )
        self.assertEqual(
            messages[0], {"role": "tool", "tool_call_id": "call_1", "content": "72F"}
        )

    def test_non_string_output_is_json_encoded(self):
        messages = construct_input_messages(
            request_input=[
                {
                    "type": "function_call_output",
                    "call_id": "call_1",
                    "output": {"temp": 72},
                }
            ]
        )
        self.assertEqual(json.loads(messages[0]["content"]), {"temp": 72})

    def test_parallel_calls_merge_into_one_assistant_message(self):
        messages = construct_input_messages(
            request_input=[
                {
                    "type": "function_call",
                    "call_id": "c1",
                    "name": "a",
                    "arguments": "{}",
                },
                {
                    "type": "function_call",
                    "call_id": "c2",
                    "name": "b",
                    "arguments": "{}",
                },
            ]
        )
        # Chat nests parallel calls in a single assistant message.
        self.assertEqual(len(messages), 1)
        self.assertEqual(
            [c.function.name for c in messages[0]["tool_calls"]], ["a", "b"]
        )

    def test_call_then_output_then_call_starts_a_new_message(self):
        messages = construct_input_messages(
            request_input=[
                {
                    "type": "function_call",
                    "call_id": "c1",
                    "name": "a",
                    "arguments": "{}",
                },
                {"type": "function_call_output", "call_id": "c1", "output": "ok"},
                {
                    "type": "function_call",
                    "call_id": "c2",
                    "name": "b",
                    "arguments": "{}",
                },
            ]
        )
        self.assertEqual(
            [m["role"] for m in messages], ["assistant", "tool", "assistant"]
        )

    def test_function_call_requires_name_and_call_id(self):
        with self.assertRaises(ValueError):
            construct_input_messages(
                request_input=[{"type": "function_call", "arguments": "{}"}]
            )

    def test_function_call_output_requires_call_id(self):
        with self.assertRaises(ValueError):
            construct_input_messages(
                request_input=[{"type": "function_call_output", "output": "x"}]
            )

    def test_function_call_output_requires_output(self):
        with self.assertRaises(ValueError):
            construct_input_messages(
                request_input=[{"type": "function_call_output", "call_id": "c1"}]
            )


class HistoryReplayTests(unittest.TestCase):
    """previous_response_id must replay tool calls, or the model repeats them."""

    def test_prior_function_call_is_replayed(self):
        prior = [
            ResponseFunctionToolCall(
                call_id="call_1", name="get_weather", arguments='{"city": "Austin"}'
            )
        ]
        messages = construct_input_messages(
            request_input=[
                {"type": "function_call_output", "call_id": "call_1", "output": "72F"}
            ],
            prev_response_output=prior,
        )
        self.assertEqual([m["role"] for m in messages], ["assistant", "tool"])
        self.assertEqual(messages[0]["tool_calls"][0].function.name, "get_weather")

    def test_prior_message_and_call_both_replayed(self):
        prior = [
            build_output_message("Let me check."),
            ResponseFunctionToolCall(call_id="call_1", name="f", arguments="{}"),
        ]
        messages = construct_input_messages(
            request_input="and now?", prev_response_output=prior
        )
        self.assertEqual(
            [m["role"] for m in messages], ["assistant", "assistant", "user"]
        )
        self.assertEqual(messages[0]["content"], "Let me check.")
        self.assertIn("tool_calls", messages[1])


class OutputItemTests(unittest.TestCase):
    def test_function_call_items_get_responses_native_ids(self):
        calls = [
            ToolCall(
                id="chatcmpl-tool-abc",
                function=FunctionCall(name="f", arguments='{"a":1}'),
            )
        ]
        items = build_function_call_items(calls)
        self.assertEqual(len(items), 1)
        self.assertTrue(items[0].id.startswith("fc_"))
        # The chat-surface id must not leak into a Responses payload.
        self.assertTrue(items[0].call_id.startswith("call_"))
        self.assertEqual(items[0].name, "f")
        self.assertEqual(items[0].arguments, '{"a":1}')

    def test_unique_ids_per_call(self):
        calls = [
            ToolCall(function=FunctionCall(name="a", arguments="{}")),
            ToolCall(function=FunctionCall(name="b", arguments="{}")),
        ]
        items = build_function_call_items(calls)
        self.assertEqual(len({i.call_id for i in items}), 2)
        self.assertEqual(len({i.id for i in items}), 2)


class _FakeParser:
    def __init__(self, extracted):
        self._extracted = extracted

    def extract_tool_calls(self, text, request):
        return self._extracted


class BuildOutputItemsTests(unittest.TestCase):
    def _request(self, **kwargs):
        return ResponsesRequest(model="m", input="hi", **kwargs)

    def test_without_parser_returns_a_message(self):
        items, called = serving._build_output_items("hello", self._request(), None)
        self.assertFalse(called)
        self.assertEqual(items[0].type, "message")
        self.assertEqual(items[0].content[0].text, "hello")

    def test_tool_call_becomes_its_own_item(self):
        extracted = ExtractedToolCallInformation(
            tools_called=True,
            tool_calls=[ToolCall(function=FunctionCall(name="f", arguments="{}"))],
            content=None,
        )
        items, called = serving._build_output_items(
            "<tool_call>...</tool_call>",
            self._request(tools=[WEATHER_TOOL]),
            _FakeParser(extracted),
        )
        self.assertTrue(called)
        self.assertEqual([i.type for i in items], ["function_call"])

    def test_leading_text_yields_message_then_call(self):
        extracted = ExtractedToolCallInformation(
            tools_called=True,
            tool_calls=[ToolCall(function=FunctionCall(name="f", arguments="{}"))],
            content="Checking.",
        )
        items, called = serving._build_output_items(
            "Checking.<tool_call>...</tool_call>",
            self._request(tools=[WEATHER_TOOL]),
            _FakeParser(extracted),
        )
        self.assertEqual([i.type for i in items], ["message", "function_call"])
        self.assertEqual(items[0].content[0].text, "Checking.")

    def test_no_call_falls_back_to_message(self):
        extracted = ExtractedToolCallInformation(
            tools_called=False, tool_calls=[], content="just prose"
        )
        items, called = serving._build_output_items(
            "just prose", self._request(tools=[WEATHER_TOOL]), _FakeParser(extracted)
        )
        self.assertFalse(called)
        self.assertEqual([i.type for i in items], ["message"])


class ResponseSerializationTests(unittest.TestCase):
    def test_mixed_output_round_trips(self):
        request = ResponsesRequest(model="m", input="hi", tools=[WEATHER_TOOL])
        response = ResponsesResponse.from_request(
            request,
            created_at=0,
            output=[
                build_output_message("text"),
                ResponseFunctionToolCall(name="f", arguments="{}"),
            ],
            status="completed",
        )
        data = response.model_dump()
        self.assertEqual(
            [i["type"] for i in data["output"]], ["message", "function_call"]
        )
        # Tools are echoed in the flat Responses shape, not chat's nested one.
        self.assertEqual(data["tools"][0]["name"], "get_weather")
        self.assertNotIn("function", data["tools"][0])


class StreamItemsTests(unittest.TestCase):
    def _items(self, lazy=True):
        counter = {"n": 0}

        def next_seq():
            counter["n"] += 1
            return counter["n"] - 1

        return _StreamItems(next_seq, lazy=lazy)

    def test_message_opens_once(self):
        items = self._items()
        self.assertEqual(len(items.open_message()), 2)
        self.assertEqual(items.open_message(), [])

    def test_call_indices_follow_a_message(self):
        items = self._items()
        items.open_message()
        items.open_call(0, "a")
        items.open_call(1, "b")
        self.assertEqual(items.calls[0]["output_index"], 1)
        self.assertEqual(items.calls[1]["output_index"], 2)

    def test_call_indices_start_at_zero_without_a_message(self):
        items = self._items()
        items.open_call(0, "a")
        self.assertEqual(items.calls[0]["output_index"], 0)

    def test_arguments_accumulate(self):
        items = self._items()
        items.open_call(0, "f")
        items.call_arguments_delta(0, '{"a"')
        items.call_arguments_delta(0, ": 1}")
        self.assertEqual(items.calls[0]["arguments"], '{"a": 1}')

    def test_arguments_delta_for_unopened_call_is_ignored(self):
        items = self._items()
        self.assertEqual(items.call_arguments_delta(3, "x"), [])

    def test_close_emits_done_events_and_final_output(self):
        items = self._items()
        items.text_delta("hello")
        items.open_call(0, "f")
        items.call_arguments_delta(0, '{"a": 1}')
        lines, output = items.close("hello")

        self.assertEqual([i.type for i in output], ["message", "function_call"])
        self.assertEqual(output[1].arguments, '{"a": 1}')
        self.assertEqual(output[1].status, "completed")
        joined = "".join(lines)
        self.assertIn("response.output_text.done", joined)
        self.assertIn("response.function_call_arguments.done", joined)
        self.assertIn("response.output_item.done", joined)

    def test_close_with_no_items_produces_nothing(self):
        lines, output = self._items().close("")
        self.assertEqual(lines, [])
        self.assertEqual(output, [])


if __name__ == "__main__":
    unittest.main()
