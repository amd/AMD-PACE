# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""Tests for the tool parser framework and the Hermes parser."""

import json
import unittest

from pace.server.router.tool_parsers import (
    ToolParser,
    ToolParserManager,
    default_parser_for_architecture,
)
from pace.server.router.tool_parsers.hermes_tool_parser import Hermes2ProToolParser
from pace.server.router.tool_parsers.utils import (
    find_common_prefix,
    is_complete_json,
    partial_tag_overlap,
)


class _FakeTokenizer:
    def get_vocab(self):
        return {"<tool_call>": 151657, "</tool_call>": 151658}


class _FakeRequest:
    """Stand-in for a request, covering the fields parsers touch."""

    def __init__(self, tools=None, tool_choice="auto", skip_special_tokens=True):
        self.tools = tools or []
        self.tool_choice = tool_choice
        self.skip_special_tokens = skip_special_tokens


def _hermes():
    return Hermes2ProToolParser(_FakeTokenizer())


class ToolParserUtilsTests(unittest.TestCase):
    def test_partial_tag_overlap_detects_truncated_tag(self):
        self.assertEqual(partial_tag_overlap("hello <tool_", "<tool_call>"), 6)
        self.assertEqual(partial_tag_overlap("hello <", "<tool_call>"), 1)

    def test_partial_tag_overlap_without_overlap(self):
        self.assertEqual(partial_tag_overlap("plain text", "<tool_call>"), 0)

    def test_partial_tag_overlap_ignores_complete_tag(self):
        # A full tag is the caller's job to handle; only prefixes are reported.
        self.assertEqual(partial_tag_overlap("x<tool_call>", "<tool_call>"), 0)

    def test_is_complete_json(self):
        self.assertTrue(is_complete_json('{"a": 1}'))
        self.assertFalse(is_complete_json('{"a": 1'))

    def test_find_common_prefix(self):
        self.assertEqual(
            find_common_prefix('{"fruit": "ap"}', '{"fruit": "apple"}'),
            '{"fruit": "ap',
        )


class ToolParserManagerTests(unittest.TestCase):
    def test_hermes_is_registered(self):
        self.assertIn("hermes", ToolParserManager.list_registered())

    def test_lazy_lookup_returns_class(self):
        self.assertIs(ToolParserManager.get_tool_parser("hermes"), Hermes2ProToolParser)

    def test_unknown_parser_raises_with_choices(self):
        with self.assertRaises(KeyError) as ctx:
            ToolParserManager.get_tool_parser("does-not-exist")
        self.assertIn("hermes", str(ctx.exception))

    def test_register_module_rejects_non_parser(self):
        with self.assertRaises(TypeError):
            ToolParserManager.register_module(name="bogus", module=dict)

    def test_register_module(self):
        class _Custom(ToolParser):
            pass

        ToolParserManager.register_module("custom-test-parser", _Custom)
        self.assertIs(ToolParserManager.get_tool_parser("custom-test-parser"), _Custom)
        ToolParserManager.tool_parsers.pop("custom-test-parser")

    def test_architecture_defaults(self):
        self.assertEqual(default_parser_for_architecture("Qwen3ForCausalLM"), "hermes")
        # Architectures with no tool-call template must not guess.
        self.assertIsNone(default_parser_for_architecture("OPTForCausalLM"))
        self.assertIsNone(default_parser_for_architecture(None))


class HermesNonStreamingTests(unittest.TestCase):
    def test_extracts_single_call(self):
        output = (
            '<tool_call>\n{"name": "get_weather", '
            '"arguments": {"city": "Austin"}}\n</tool_call>'
        )
        result = _hermes().extract_tool_calls(output, _FakeRequest())

        self.assertTrue(result.tools_called)
        self.assertEqual(len(result.tool_calls), 1)
        self.assertEqual(result.tool_calls[0].function.name, "get_weather")
        self.assertEqual(
            json.loads(result.tool_calls[0].function.arguments), {"city": "Austin"}
        )
        self.assertIsNone(result.content)

    def test_extracts_parallel_calls(self):
        output = (
            '<tool_call>{"name": "a", "arguments": {"x": 1}}</tool_call>'
            '<tool_call>{"name": "b", "arguments": {"y": 2}}</tool_call>'
        )
        result = _hermes().extract_tool_calls(output, _FakeRequest())

        self.assertTrue(result.tools_called)
        self.assertEqual([c.function.name for c in result.tool_calls], ["a", "b"])

    def test_preserves_leading_content(self):
        output = (
            "Let me check that.\n"
            '<tool_call>{"name": "a", "arguments": {}}</tool_call>'
        )
        result = _hermes().extract_tool_calls(output, _FakeRequest())

        self.assertTrue(result.tools_called)
        self.assertEqual(result.content, "Let me check that.\n")

    def test_plain_text_is_not_a_tool_call(self):
        result = _hermes().extract_tool_calls("Just an answer.", _FakeRequest())

        self.assertFalse(result.tools_called)
        self.assertEqual(result.tool_calls, [])
        self.assertEqual(result.content, "Just an answer.")

    def test_malformed_json_degrades_to_content(self):
        output = '<tool_call>{"name": "a", "arguments":</tool_call>'
        result = _hermes().extract_tool_calls(output, _FakeRequest())

        self.assertFalse(result.tools_called)
        self.assertEqual(result.content, output)

    def test_tool_calls_get_unique_ids(self):
        output = (
            '<tool_call>{"name": "a", "arguments": {}}</tool_call>'
            '<tool_call>{"name": "b", "arguments": {}}</tool_call>'
        )
        result = _hermes().extract_tool_calls(output, _FakeRequest())
        ids = [c.id for c in result.tool_calls]

        self.assertEqual(len(set(ids)), 2)
        self.assertTrue(all(i.startswith("chatcmpl-tool-") for i in ids))


class HermesAdjustRequestTests(unittest.TestCase):
    def test_disables_skip_special_tokens_when_tools_present(self):
        request = _FakeRequest(tools=[{"type": "function"}])
        _hermes().adjust_request(request)
        # <tool_call> is a special token in Qwen; stripping it hides the call.
        self.assertFalse(request.skip_special_tokens)

    def test_left_alone_without_tools(self):
        request = _FakeRequest()
        _hermes().adjust_request(request)
        self.assertTrue(request.skip_special_tokens)

    def test_left_alone_when_tool_choice_none(self):
        request = _FakeRequest(tools=[{"type": "function"}], tool_choice="none")
        _hermes().adjust_request(request)
        self.assertTrue(request.skip_special_tokens)


def _stream(parser, full_text, chunk_size=3):
    """Feed ``full_text`` through the streaming API in fixed-size chunks.

    Returns the accumulated content string and the reassembled tool calls, which
    is what a client would end up with.
    """
    content_parts = []
    calls = {}
    previous = ""
    for i in range(0, len(full_text), chunk_size):
        delta = full_text[i : i + chunk_size]
        current = full_text[: i + chunk_size]
        result = parser.extract_tool_calls_streaming(
            previous_text=previous,
            current_text=current,
            delta_text=delta,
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


class HermesStreamingTests(unittest.TestCase):
    def test_streams_single_call(self):
        text = (
            '<tool_call>{"name": "get_weather", '
            '"arguments": {"city": "Austin", "unit": "F"}}</tool_call>'
        )
        content, calls = _stream(_hermes(), text)

        self.assertEqual(content, "")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["name"], "get_weather")
        self.assertEqual(
            json.loads(calls[0]["arguments"]), {"city": "Austin", "unit": "F"}
        )

    def test_streamed_args_match_non_streamed(self):
        text = (
            '<tool_call>{"name": "f", "arguments": '
            '{"nested": {"deep": [1, 2, 3]}, "s": "a,b}c"}}</tool_call>'
        )
        _, calls = _stream(_hermes(), text)
        batch = _hermes().extract_tool_calls(text, _FakeRequest())

        self.assertEqual(
            json.loads(calls[0]["arguments"]),
            json.loads(batch.tool_calls[0].function.arguments),
        )

    def test_streams_content_before_call(self):
        text = 'Checking now.<tool_call>{"name": "f", "arguments": {}}</tool_call>'
        content, calls = _stream(_hermes(), text)

        self.assertEqual(content, "Checking now.")
        self.assertEqual(calls[0]["name"], "f")

    def test_never_leaks_partial_tag_as_content(self):
        text = 'Hello<tool_call>{"name": "f", "arguments": {}}</tool_call>'
        content, _ = _stream(_hermes(), text, chunk_size=1)

        self.assertEqual(content, "Hello")
        self.assertNotIn("<", content)

    def test_streams_parallel_calls(self):
        text = (
            '<tool_call>{"name": "a", "arguments": {"x": 1}}</tool_call>'
            '<tool_call>{"name": "b", "arguments": {"y": 2}}</tool_call>'
        )
        _, calls = _stream(_hermes(), text)

        self.assertEqual([c["name"] for c in calls], ["a", "b"])
        self.assertEqual(json.loads(calls[0]["arguments"]), {"x": 1})
        self.assertEqual(json.loads(calls[1]["arguments"]), {"y": 2})

    def test_plain_text_streams_as_content_only(self):
        content, calls = _stream(_hermes(), "No tools needed here.")

        self.assertEqual(content, "No tools needed here.")
        self.assertEqual(calls, [])

    def test_tool_name_sent_exactly_once(self):
        text = '<tool_call>{"name": "f", "arguments": {"a": 1, "b": 2}}</tool_call>'
        parser = _hermes()
        names_seen = 0
        previous = ""
        for i in range(0, len(text)):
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
                names_seen += sum(
                    1 for tc in result.tool_calls if tc.function and tc.function.name
                )
        self.assertEqual(names_seen, 1)

    def test_chunk_size_does_not_change_result(self):
        text = (
            '<tool_call>{"name": "search", '
            '"arguments": {"q": "hello world", "n": 5}}</tool_call>'
        )
        results = [_stream(_hermes(), text, chunk_size=n)[1] for n in (1, 2, 5, 17)]
        for calls in results[1:]:
            self.assertEqual(calls, results[0])

    def test_finish_streaming_flushes_held_partial_tag(self):
        content, calls = _stream(_hermes(), "Hello<tool", chunk_size=1)
        self.assertEqual(content, "Hello<tool")
        self.assertEqual(calls, [])

    def test_finish_streaming_flushes_malformed_tool_json(self):
        # No extractable name, so streaming never commits to a tool call.
        text = '<tool_call>{"arguments": {'
        content, calls = _stream(_hermes(), text, chunk_size=1)
        self.assertEqual(content, text)
        self.assertEqual(calls, [])

    def test_finish_streaming_noop_after_successful_call(self):
        text = '<tool_call>{"name": "f", "arguments": {}}</tool_call>'
        parser = _hermes()
        _stream(parser, text)
        self.assertIsNone(parser.finish_streaming())


if __name__ == "__main__":
    unittest.main()
