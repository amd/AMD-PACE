# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""Tests for tool calling on /v1/chat/completions.

Covers the protocol surface, the template hand-off, and the assistant-message
shaping that turns parsed tool calls into an OpenAI response.
"""

import unittest
from unittest.mock import Mock

from pydantic import ValidationError

from pace.server.router.chat_completion import serving as chat_api
from pace.server.router.chat_completion.protocol import (
    ChatCompletionRequest,
    ChatMessage,
)
from pace.server.router.protocol import FunctionCall, ToolCall
from pace.server.router.tokenizer_utils import drop_eos_tokens, eos_token_ids

WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}


class ChatToolProtocolTests(unittest.TestCase):
    def test_tools_default_to_empty_and_disable_tool_choice(self):
        request = ChatCompletionRequest(
            model="m", messages=[{"role": "user", "content": "hi"}]
        )
        self.assertEqual(request.tools, [])
        # With nothing to advertise, tool_choice collapses to "none" so the
        # template is never handed an empty catalog.
        self.assertEqual(request.tool_choice, "none")
        self.assertIsNone(request.tool_schemas)

    def test_tool_schemas_round_trip_the_nested_shape(self):
        request = ChatCompletionRequest(
            model="m",
            messages=[{"role": "user", "content": "hi"}],
            tools=[WEATHER_TOOL],
        )
        schemas = request.tool_schemas
        self.assertEqual(len(schemas), 1)
        self.assertEqual(schemas[0]["function"]["name"], "get_weather")
        self.assertIn("parameters", schemas[0]["function"])

    def test_tool_schemas_suppressed_when_choice_is_none(self):
        request = ChatCompletionRequest(
            model="m",
            messages=[{"role": "user", "content": "hi"}],
            tools=[WEATHER_TOOL],
            tool_choice="none",
        )
        self.assertIsNone(request.tool_schemas)

    def test_tool_requires_a_name(self):
        with self.assertRaises(ValidationError):
            ChatCompletionRequest(
                model="m",
                messages=[{"role": "user", "content": "hi"}],
                tools=[{"type": "function", "function": {"description": "no name"}}],
            )

    def test_invalid_tool_choice_string_rejected(self):
        with self.assertRaises(ValidationError):
            ChatCompletionRequest(
                model="m",
                messages=[{"role": "user", "content": "hi"}],
                tools=[WEATHER_TOOL],
                tool_choice="maybe",
            )

    def test_named_tool_choice_must_reference_a_declared_tool(self):
        with self.assertRaises(ValidationError):
            ChatCompletionRequest(
                model="m",
                messages=[{"role": "user", "content": "hi"}],
                tools=[WEATHER_TOOL],
                tool_choice={"type": "function", "function": {"name": "nope"}},
            )

    def test_named_tool_choice_accepted(self):
        request = ChatCompletionRequest(
            model="m",
            messages=[{"role": "user", "content": "hi"}],
            tools=[WEATHER_TOOL],
            tool_choice={"type": "function", "function": {"name": "get_weather"}},
        )
        self.assertEqual(request.tool_choice["function"]["name"], "get_weather")

    def test_tool_role_message_accepted(self):
        request = ChatCompletionRequest(
            model="m",
            messages=[
                {"role": "user", "content": "weather?"},
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "get_weather", "arguments": "{}"},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "72F"},
            ],
        )
        self.assertEqual(request.messages[2].role, "tool")
        self.assertEqual(request.messages[2].tool_call_id, "call_1")


class ChatMessageSerializationTests(unittest.TestCase):
    def test_empty_tool_fields_are_omitted(self):
        data = ChatMessage(role="assistant", content="hello").model_dump()
        self.assertNotIn("tool_calls", data)
        self.assertNotIn("tool_call_id", data)

    def test_tool_calls_kept_when_present(self):
        message = ChatMessage(
            role="assistant",
            content=None,
            tool_calls=[ToolCall(function=FunctionCall(name="f", arguments='{"a":1}'))],
        )
        data = message.model_dump()
        self.assertEqual(len(data["tool_calls"]), 1)
        self.assertEqual(data["tool_calls"][0]["function"]["name"], "f")
        # OpenAI sends content: null alongside tool calls rather than dropping it.
        self.assertIsNone(data["content"])

    def test_tool_call_id_kept_on_tool_message(self):
        data = ChatMessage(
            role="tool", content="72F", tool_call_id="call_1"
        ).model_dump()
        self.assertEqual(data["tool_call_id"], "call_1")


class DropEosTokensTests(unittest.TestCase):
    def test_removes_eos_token(self):
        tokenizer = Mock()
        tokenizer.eos_token_id = 151645
        self.assertEqual(drop_eos_tokens([100, 200, 151645], tokenizer), [100, 200])

    def test_handles_multiple_eos_ids(self):
        tokenizer = Mock()
        tokenizer.eos_token_id = [151645, 151643]
        self.assertEqual(drop_eos_tokens([1, 151643, 2, 151645], tokenizer), [1, 2])

    def test_no_eos_configured_is_a_passthrough(self):
        tokenizer = Mock()
        tokenizer.eos_token_id = None
        self.assertEqual(drop_eos_tokens([1, 2, 3], tokenizer), [1, 2, 3])

    def test_eos_token_ids_normalizes_to_a_set(self):
        tokenizer = Mock()
        tokenizer.eos_token_id = [1, 2]
        self.assertEqual(eos_token_ids(tokenizer), frozenset({1, 2}))


class _FakeParser:
    """Minimal parser stand-in returning a preset extraction."""

    def __init__(self, extracted):
        self._extracted = extracted

    def extract_tool_calls(self, text, request):
        return self._extracted


class BuildAssistantMessageTests(unittest.TestCase):
    def _request(self, **kwargs):
        return ChatCompletionRequest(
            model="m", messages=[{"role": "user", "content": "hi"}], **kwargs
        )

    def test_without_parser_returns_plain_content(self):
        message, finish = chat_api.build_assistant_message(
            "hello", self._request(), None
        )
        self.assertEqual(message.content, "hello")
        self.assertEqual(message.tool_calls, [])
        self.assertIsNone(finish)

    def test_tool_calls_set_finish_reason(self):
        from pace.server.router.protocol import ExtractedToolCallInformation

        extracted = ExtractedToolCallInformation(
            tools_called=True,
            tool_calls=[ToolCall(function=FunctionCall(name="f", arguments="{}"))],
            content=None,
        )
        message, finish = chat_api.build_assistant_message(
            "<tool_call>...</tool_call>",
            self._request(tools=[WEATHER_TOOL]),
            _FakeParser(extracted),
        )
        self.assertEqual(finish, "tool_calls")
        self.assertEqual(message.tool_calls[0].function.name, "f")
        self.assertIsNone(message.content)

    def test_no_tool_called_falls_back_to_text(self):
        from pace.server.router.protocol import ExtractedToolCallInformation

        extracted = ExtractedToolCallInformation(
            tools_called=False, tool_calls=[], content="just prose"
        )
        message, finish = chat_api.build_assistant_message(
            "just prose", self._request(tools=[WEATHER_TOOL]), _FakeParser(extracted)
        )
        self.assertIsNone(finish)
        self.assertEqual(message.content, "just prose")
        self.assertEqual(message.tool_calls, [])


class ChatTemplateToolRenderingTests(unittest.TestCase):
    """The catalog must reach apply_chat_template, or nothing else can work."""

    def test_tools_forwarded_to_template(self):
        from pace.server.router.tokenizer_utils import render_chat_prompt

        tokenizer = Mock()
        tokenizer.chat_template = "dummy"
        tokenizer.apply_chat_template = Mock(return_value={"input_ids": [1, 2, 3]})

        render_chat_prompt(
            [{"role": "user", "content": "hi"}],
            tokenizer=tokenizer,
            tools=[WEATHER_TOOL],
        )
        kwargs = tokenizer.apply_chat_template.call_args.kwargs
        self.assertEqual(kwargs["tools"], [WEATHER_TOOL])

    def test_tools_omitted_when_absent(self):
        from pace.server.router.tokenizer_utils import render_chat_prompt

        tokenizer = Mock()
        tokenizer.chat_template = "dummy"
        tokenizer.apply_chat_template = Mock(return_value={"input_ids": [1]})

        render_chat_prompt([{"role": "user", "content": "hi"}], tokenizer=tokenizer)
        self.assertNotIn("tools", tokenizer.apply_chat_template.call_args.kwargs)

    def test_tools_cannot_be_smuggled_via_chat_template_kwargs(self):
        from pace.server.router.tokenizer_utils import render_chat_prompt

        tokenizer = Mock()
        tokenizer.chat_template = "dummy"
        tokenizer.apply_chat_template = Mock(return_value={"input_ids": [1]})

        render_chat_prompt(
            [{"role": "user", "content": "hi"}],
            chat_template_kwargs={"tools": [WEATHER_TOOL]},
            tokenizer=tokenizer,
        )
        # Advertising tools the router will not parse back out is worse than
        # not advertising them at all.
        self.assertNotIn("tools", tokenizer.apply_chat_template.call_args.kwargs)


if __name__ == "__main__":
    unittest.main()
