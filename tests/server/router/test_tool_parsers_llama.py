# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""Tests for the llama3_json tool parser."""

import json
import unittest

from pace.server.router.tool_parsers import (
    ToolParserManager,
    default_parser_for_architecture,
)
from pace.server.router.tool_parsers.llama_tool_parser import Llama3JsonToolParser


class _FakeTokenizer:
    def get_vocab(self):
        return {}


class _FakeRequest:
    def __init__(self, tools=None, tool_choice="auto", skip_special_tokens=True):
        self.tools = tools or []
        self.tool_choice = tool_choice
        self.skip_special_tokens = skip_special_tokens


def _stream(parser, full_text, chunk_size=3):
    content_parts = []
    calls = {}
    previous = ""
    for i in range(0, len(full_text), chunk_size):
        current = full_text[: i + chunk_size]
        result = parser.extract_tool_calls_streaming(
            previous_text=previous,
            current_text=current,
            delta_text=full_text[i : i + chunk_size],
            previous_token_ids=[],
            current_token_ids=[],
            delta_token_ids=[],
            request=_FakeRequest(),
        )
        previous = current
        if result is None:
            continue
        if result.content:
            content_parts.append(result.content)
        for tc in result.tool_calls:
            entry = calls.setdefault(tc.index, {"name": None, "arguments": ""})
            if tc.function and tc.function.name:
                entry["name"] = tc.function.name
            if tc.function and tc.function.arguments:
                entry["arguments"] += tc.function.arguments
    flush = parser.finish_streaming()
    if flush is not None and flush.content:
        content_parts.append(flush.content)
    return "".join(content_parts), [calls[k] for k in sorted(calls)]


class RegistrationTests(unittest.TestCase):
    def test_new_parsers_registered(self):
        registered = ToolParserManager.list_registered()
        for name in ("llama3_json", "llama4_json"):
            self.assertIn(name, registered)
        self.assertNotIn("pythonic", registered)

    def test_lazy_lookup_resolves_classes(self):
        self.assertIs(
            ToolParserManager.get_tool_parser("llama3_json"), Llama3JsonToolParser
        )

    def test_architecture_defaults(self):
        self.assertEqual(
            default_parser_for_architecture("LlamaForCausalLM"), "llama3_json"
        )
        self.assertEqual(
            default_parser_for_architecture("Llama4ForCausalLM"), "llama4_json"
        )


class Llama3JsonNonStreamingTests(unittest.TestCase):
    def setUp(self):
        self.parser = Llama3JsonToolParser(_FakeTokenizer())

    def test_extracts_call_with_parameters_key(self):
        output = '{"name": "get_weather", "parameters": {"city": "Austin"}}'
        result = self.parser.extract_tool_calls(output, _FakeRequest())

        self.assertTrue(result.tools_called)
        self.assertEqual(result.tool_calls[0].function.name, "get_weather")
        self.assertEqual(
            json.loads(result.tool_calls[0].function.arguments), {"city": "Austin"}
        )

    def test_extracts_call_with_arguments_key(self):
        output = '{"name": "get_weather", "arguments": {"city": "Austin"}}'
        result = self.parser.extract_tool_calls(output, _FakeRequest())
        self.assertEqual(
            json.loads(result.tool_calls[0].function.arguments), {"city": "Austin"}
        )

    def test_function_key_as_name_accepted(self):
        output = '{"function": "get_weather", "parameters": {"city": "Austin"}}'
        result = self.parser.extract_tool_calls(output, _FakeRequest())
        self.assertTrue(result.tools_called)
        self.assertEqual(result.tool_calls[0].function.name, "get_weather")

    def test_nested_function_object_is_not_treated_as_a_name(self):
        output = '{"function": {"name": "get_weather"}, "parameters": {}}'
        result = self.parser.extract_tool_calls(output, _FakeRequest())
        self.assertFalse(result.tools_called)

    def test_python_tag_prefix_tolerated(self):
        output = (
            '<|python_tag|>{"name": "get_weather", "parameters": {"city": "Austin"}}'
        )
        result = self.parser.extract_tool_calls(output, _FakeRequest())
        self.assertTrue(result.tools_called)

    def test_semicolon_separated_calls(self):
        output = (
            '{"name": "get_weather", "parameters": {"city": "Austin"}};'
            '{"name": "get_time", "parameters": {"city": "Austin"}}'
        )
        result = self.parser.extract_tool_calls(output, _FakeRequest())
        self.assertEqual(
            [c.function.name for c in result.tool_calls], ["get_weather", "get_time"]
        )

    def test_preamble_before_json_preserved_as_content(self):
        output = (
            'Let me check.{"name": "get_weather", "parameters": {"city": "Austin"}}'
        )
        result = self.parser.extract_tool_calls(output, _FakeRequest())
        self.assertTrue(result.tools_called)
        self.assertEqual(result.content, "Let me check.")
        self.assertEqual(result.tool_calls[0].function.name, "get_weather")

    def test_nested_braces_not_treated_as_new_call(self):
        output = '{"name": "f", "parameters": {"obj": {"a": 1}}}'
        result = self.parser.extract_tool_calls(output, _FakeRequest())
        self.assertEqual(len(result.tool_calls), 1)
        self.assertEqual(
            json.loads(result.tool_calls[0].function.arguments), {"obj": {"a": 1}}
        )

    def test_plain_text_is_not_a_call(self):
        result = self.parser.extract_tool_calls("Just an answer.", _FakeRequest())
        self.assertFalse(result.tools_called)

    def test_missing_name_degrades_to_content(self):
        result = self.parser.extract_tool_calls(
            '{"parameters": {"city": "Austin"}}', _FakeRequest()
        )
        self.assertFalse(result.tools_called)


class Llama3JsonStreamingTests(unittest.TestCase):
    def test_streams_single_call(self):
        text = '{"name": "get_weather", "parameters": {"city": "Austin"}}'
        _, calls = _stream(Llama3JsonToolParser(_FakeTokenizer()), text)
        self.assertEqual(calls[0]["name"], "get_weather")
        self.assertEqual(json.loads(calls[0]["arguments"]), {"city": "Austin"})

    def test_streams_function_key_variant(self):
        text = '{"function": "get_weather", "parameters": {"city": "Austin"}}'
        _, calls = _stream(Llama3JsonToolParser(_FakeTokenizer()), text)
        self.assertEqual(calls[0]["name"], "get_weather")

    def test_streamed_args_match_non_streamed(self):
        text = '{"name": "f", "parameters": {"a": 1, "s": "x,y"}}'
        _, calls = _stream(Llama3JsonToolParser(_FakeTokenizer()), text)
        batch = Llama3JsonToolParser(_FakeTokenizer()).extract_tool_calls(
            text, _FakeRequest()
        )
        self.assertEqual(
            json.loads(calls[0]["arguments"]),
            json.loads(batch.tool_calls[0].function.arguments),
        )

    def test_chunk_size_does_not_change_result(self):
        text = '{"name": "search", "parameters": {"q": "hello world", "n": 5}}'
        results = [
            _stream(Llama3JsonToolParser(_FakeTokenizer()), text, chunk_size=n)[1]
            for n in (1, 2, 5, 13)
        ]
        for calls in results[1:]:
            self.assertEqual(calls, results[0])

    def test_plain_text_streams_as_content(self):
        content, calls = _stream(Llama3JsonToolParser(_FakeTokenizer()), "No tools.")
        self.assertEqual(content, "No tools.")
        self.assertEqual(calls, [])

    def test_tool_name_sent_exactly_once(self):
        text = '{"name": "get_weather", "parameters": {"city": "Austin"}}'
        parser = Llama3JsonToolParser(_FakeTokenizer())
        names = 0
        previous = ""
        for i in range(len(text)):
            result = parser.extract_tool_calls_streaming(
                previous_text=previous,
                current_text=text[: i + 1],
                delta_text=text[i],
                previous_token_ids=[],
                current_token_ids=[],
                delta_token_ids=[],
                request=_FakeRequest(),
            )
            previous = text[: i + 1]
            if result:
                names += sum(
                    1 for tc in result.tool_calls if tc.function and tc.function.name
                )
        self.assertEqual(names, 1)

    def test_one_chunk_complete_json_emits_tool_call(self):
        text = '{"name": "get_weather", "parameters": {"city": "Austin"}}'
        _, calls = _stream(
            Llama3JsonToolParser(_FakeTokenizer()), text, chunk_size=len(text)
        )
        self.assertEqual(calls[0]["name"], "get_weather")
        self.assertEqual(json.loads(calls[0]["arguments"]), {"city": "Austin"})

    def test_streams_semicolon_separated_calls(self):
        text = (
            '{"name": "get_weather", "parameters": {"city": "Austin"}};'
            '{"name": "get_time", "parameters": {"tz": "UTC"}}'
        )
        _, calls = _stream(Llama3JsonToolParser(_FakeTokenizer()), text)
        self.assertEqual([c["name"] for c in calls], ["get_weather", "get_time"])

    def test_one_chunk_emits_all_semicolon_separated_calls(self):
        text = (
            '{"name": "get_weather", "parameters": {"city": "Austin"}};'
            '{"name": "get_time", "parameters": {"tz": "UTC"}};'
            '{"name": "get_date", "parameters": {"fmt": "iso"}}'
        )
        _, calls = _stream(
            Llama3JsonToolParser(_FakeTokenizer()), text, chunk_size=len(text)
        )
        self.assertEqual(
            [c["name"] for c in calls], ["get_weather", "get_time", "get_date"]
        )
        self.assertEqual(json.loads(calls[1]["arguments"]), {"tz": "UTC"})
        self.assertEqual(json.loads(calls[2]["arguments"]), {"fmt": "iso"})

    def test_preamble_before_json_streams_as_content(self):
        text = 'Let me check.{"name": "get_weather", "parameters": {"city": "Austin"}}'
        content, calls = _stream(Llama3JsonToolParser(_FakeTokenizer()), text)
        self.assertEqual(content, "Let me check.")
        self.assertEqual(calls[0]["name"], "get_weather")

    def test_finish_streaming_flushes_incomplete_json(self):
        content, calls = _stream(
            Llama3JsonToolParser(_FakeTokenizer()), "Say hi.{", chunk_size=1
        )
        self.assertEqual(content, "Say hi.{")
        self.assertEqual(calls, [])

    def test_finish_streaming_noop_after_successful_call(self):
        text = '{"name": "f", "parameters": {}}'
        parser = Llama3JsonToolParser(_FakeTokenizer())
        _stream(parser, text)
        self.assertIsNone(parser.finish_streaming())


if __name__ == "__main__":
    unittest.main()
