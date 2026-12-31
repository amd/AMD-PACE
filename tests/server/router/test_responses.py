# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

import json
import os
import unittest
from unittest.mock import AsyncMock, Mock, patch

from pydantic import ValidationError

import pace.server.router.request_handler as request_handler
from pace.server.router.responses.protocol import ResponsesRequest
from pace.server.router.responses.serving import (
    cancel_responses,
    create_responses,
    reset_store,
    retrieve_responses,
)
from pace.server.router.responses.utils import construct_input_messages
from pace.server.router.scheduler import IterativeScheduler
from pace.server.router.stream_drain import set_scheduler

os.environ["PACE_LOG_LEVEL"] = "none"


class ResponsesUtilsTests(unittest.TestCase):
    def test_string_input_becomes_user_message(self):
        messages = construct_input_messages(request_input="hello")
        self.assertEqual(messages, [{"role": "user", "content": "hello"}])

    def test_instructions_are_system_and_do_not_keep_previous_system(self):
        messages = construct_input_messages(
            request_instructions="be brief",
            request_input="hello",
            prev_msg=[
                {"role": "system", "content": "old"},
                {"role": "user", "content": "prior"},
            ],
        )
        self.assertEqual(
            messages,
            [
                {"role": "system", "content": "be brief"},
                {"role": "user", "content": "prior"},
                {"role": "user", "content": "hello"},
            ],
        )

    def test_message_list_and_input_text_parts(self):
        messages = construct_input_messages(
            request_input=[
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": "Hello "},
                        {"type": "text", "text": "world"},
                    ],
                }
            ]
        )
        self.assertEqual(messages, [{"role": "user", "content": "Hello world"}])

    def test_reasoning_items_rejected(self):
        with self.assertRaises(ValueError):
            construct_input_messages(
                request_input=[{"type": "reasoning", "content": []}]
            )


class ResponsesProtocolTests(unittest.TestCase):
    def test_tools_accepted_in_flat_shape(self):
        req = ResponsesRequest(
            model="facebook/opt-6.7b",
            input="hi",
            tools=[{"type": "function", "name": "f", "parameters": {}}],
        )
        self.assertEqual(req.tools[0].name, "f")

    def test_background_rejected(self):
        with self.assertRaises(ValidationError):
            ResponsesRequest(model="facebook/opt-6.7b", input="hi", background=True)

    def test_empty_input_rejected(self):
        with self.assertRaises(ValidationError):
            ResponsesRequest(model="facebook/opt-6.7b", input="")

    def test_to_engine_config_maps_max_output_tokens(self):
        req = ResponsesRequest(
            model="facebook/opt-6.7b", input="hi", max_output_tokens=32
        )
        self.assertEqual(req.effective_max_tokens(), 32)
        self.assertEqual(req.to_engine_config()["max_new_tokens"], 32)

    def test_request_id_is_server_assigned(self):
        a = ResponsesRequest(model="facebook/opt-6.7b", input="hi")
        b = ResponsesRequest(
            model="facebook/opt-6.7b", input="hi", request_id="resp_client-chosen"
        )
        self.assertTrue(a.request_id.startswith("resp_"))
        self.assertTrue(b.request_id.startswith("resp_"))
        self.assertNotEqual(b.request_id, "resp_client-chosen")
        self.assertNotIn("request_id", ResponsesRequest.model_fields)


class ResponsesRouterTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.mock_args = Mock()
        self.mock_args.model = "facebook/opt-6.7b"
        self.mock_args.server_host = "localhost"
        self.mock_args.server_port = 3000
        self.mock_args.enable_auto_tool_choice = False

        self.scheduler = IterativeScheduler(
            "http://localhost:3000", scheduler_metrics_enabled=True
        )

        mock_tokenizer = Mock()
        mock_tokenizer.encode = Mock(return_value=[1, 2, 3, 4, 5])
        mock_tokenizer.decode = Mock(return_value="Hello, how are you?")
        mock_tokenizer.apply_chat_template = Mock(
            return_value={
                "input_ids": [1, 2, 3, 4, 5],
                "attention_mask": [1, 1, 1, 1, 1],
            }
        )
        mock_tokenizer.chat_template = (
            "{% for m in messages %}{{ m.content }}{% endfor %}"
        )
        self.mock_tokenizer = mock_tokenizer

        reset_store()
        request_handler.set_dependencies(self.scheduler, self.mock_args, mock_tokenizer)
        set_scheduler(self.scheduler)
        await self.scheduler.start()

    async def asyncTearDown(self):
        reset_store()
        if self.scheduler and self.scheduler.is_running:
            await self.scheduler.stop()

    def _setup_engine_mock(
        self, mock_session, prefill_token_id=100, decode_token_id=200
    ):
        captured_request_ids = []

        def create_mock_post(url, json=None):
            async def mock_json():
                if json and "prefill_batch" in json:
                    req_id = json["prefill_batch"][0]["req_id"]
                    captured_request_ids.append(req_id)
                    return {
                        "status": "success",
                        "results": [
                            {
                                "result": {
                                    req_id: {
                                        "token_ids": [prefill_token_id],
                                        "status": "DECODING_IN_PROGRESS",
                                        "num_tokens_generated": 1,
                                    }
                                }
                            }
                        ],
                    }
                result_dict = {}
                for req_id in captured_request_ids:
                    result_dict[req_id] = {
                        "token_ids": [decode_token_id],
                        "status": "COMPLETED",
                        "num_tokens_generated": 1,
                    }
                return {"status": "success", "result": result_dict}

            mock_response = AsyncMock()
            mock_response.status = 200
            mock_response.raise_for_status = Mock()
            mock_response.json = mock_json

            mock_context = AsyncMock()
            mock_context.__aenter__ = AsyncMock(return_value=mock_response)
            mock_context.__aexit__ = AsyncMock(return_value=None)
            return mock_context

        mock_session_instance = AsyncMock()
        mock_session_instance.post = Mock(side_effect=create_mock_post)
        mock_session_instance.__aenter__ = AsyncMock(return_value=mock_session_instance)
        mock_session_instance.__aexit__ = AsyncMock(return_value=None)
        mock_session.return_value = mock_session_instance

    def _create_request(self, **kwargs) -> ResponsesRequest:
        defaults = {
            "model": self.mock_args.model,
            "input": "Hello, how are you?",
            "stream": False,
            "max_output_tokens": 16,
            "temperature": 0.7,
        }
        defaults.update(kwargs)
        return ResponsesRequest(**defaults)

    async def _collect_sse(self, response):
        events = []
        async for chunk in response.body_iterator:
            chunk_str = chunk.decode() if isinstance(chunk, bytes) else chunk
            event_type = None
            data = None
            for line in chunk_str.strip().split("\n"):
                if line.startswith("event: "):
                    event_type = line[7:]
                elif line.startswith("data: "):
                    data = json.loads(line[6:])
            if event_type is not None:
                events.append((event_type, data))
        return events

    @patch("pace.server.router.scheduler.aiohttp.ClientSession")
    async def test_responses_non_streaming_basic(self, mock_session):
        self._setup_engine_mock(mock_session, 100, 200)

        response = await create_responses(self._create_request())
        data = json.loads(response.body.decode())

        self.assertTrue(data["id"].startswith("resp_"))
        self.assertEqual(data["object"], "response")
        self.assertEqual(data["status"], "completed")
        self.assertEqual(data["model"], self.mock_args.model)
        self.assertEqual(data["output"][0]["type"], "message")
        self.assertEqual(data["output"][0]["role"], "assistant")
        self.assertEqual(data["output"][0]["content"][0]["type"], "output_text")
        self.assertIsInstance(data["output"][0]["content"][0]["text"], str)
        self.assertIn("input_tokens", data["usage"])
        self.assertIn("output_tokens", data["usage"])
        self.assertEqual(
            data["usage"]["total_tokens"],
            data["usage"]["input_tokens"] + data["usage"]["output_tokens"],
        )

    @patch("pace.server.router.scheduler.aiohttp.ClientSession")
    async def test_responses_streaming_basic(self, mock_session):
        self._setup_engine_mock(mock_session, 100, 200)

        response = await create_responses(self._create_request(stream=True))
        self.assertEqual(response.media_type, "text/event-stream")

        events = await self._collect_sse(response)
        types = [t for t, _ in events]
        self.assertIn("response.created", types)
        self.assertIn("response.in_progress", types)
        self.assertIn("response.output_text.delta", types)
        self.assertIn("response.completed", types)
        self.assertNotIn("[DONE]", types)
        completed = dict(events)["response.completed"]
        self.assertEqual(completed["response"]["object"], "response")
        self.assertEqual(completed["response"]["status"], "completed")

    async def test_responses_invalid_model(self):
        response = await create_responses(
            self._create_request(model="non-existent-model")
        )
        self.assertEqual(response.status_code, 404)
        data = json.loads(response.body.decode())
        self.assertEqual(data["error"]["code"], "model_not_found")

    async def test_responses_missing_template_returns_400(self):
        original_template = self.mock_tokenizer.chat_template
        self.mock_tokenizer.chat_template = None
        try:
            response = await create_responses(self._create_request())
        finally:
            self.mock_tokenizer.chat_template = original_template
        self.assertEqual(response.status_code, 400)
        data = json.loads(response.body.decode())
        self.assertEqual(data["error"]["code"], "no_chat_template")

    @patch("pace.server.router.scheduler.aiohttp.ClientSession")
    async def test_responses_retrieve_after_store(self, mock_session):
        self._setup_engine_mock(mock_session, 100, 200)
        created = json.loads(
            (await create_responses(self._create_request(store=True))).body.decode()
        )
        retrieved = json.loads((await retrieve_responses(created["id"])).body.decode())
        self.assertEqual(retrieved["id"], created["id"])
        self.assertEqual(retrieved["output"], created["output"])

    @patch("pace.server.router.scheduler.aiohttp.ClientSession")
    async def test_responses_default_store_is_not_retrievable(self, mock_session):
        self._setup_engine_mock(mock_session, 100, 200)
        created = json.loads(
            (await create_responses(self._create_request())).body.decode()
        )
        self.assertFalse(created.get("store"))
        retrieved = await retrieve_responses(created["id"])
        self.assertEqual(retrieved.status_code, 404)

    @patch("pace.server.router.scheduler.aiohttp.ClientSession")
    async def test_previous_response_id_threads_history(self, mock_session):
        self._setup_engine_mock(mock_session, 100, 200)
        first = json.loads(
            (
                await create_responses(self._create_request(input="first", store=True))
            ).body.decode()
        )
        await create_responses(
            self._create_request(
                input="second", previous_response_id=first["id"], store=True
            )
        )
        rendered = self.mock_tokenizer.apply_chat_template.call_args_list[-1]
        messages = rendered.kwargs.get("messages") or rendered[0][0]
        roles = [m["role"] for m in messages]
        self.assertIn("assistant", roles)
        self.assertEqual(messages[-1]["role"], "user")
        self.assertEqual(messages[-1]["content"], "second")

    @patch("pace.server.router.scheduler.aiohttp.ClientSession")
    async def test_cancel_completed_response_rejected(self, mock_session):
        self._setup_engine_mock(mock_session, 100, 200)
        created = json.loads(
            (await create_responses(self._create_request(store=True))).body.decode()
        )
        cancelled = await cancel_responses(created["id"])
        self.assertEqual(cancelled.status_code, 400)

    @patch("pace.server.router.scheduler.aiohttp.ClientSession")
    async def test_cancel_streaming_works_with_default_store(self, mock_session):
        """store=false still registers a cancellable in-flight response."""
        self._setup_engine_mock(mock_session, 100, 200)
        stream = await create_responses(self._create_request(stream=True, store=False))
        response_id = stream.headers["X-Request-ID"]
        cancelled = await cancel_responses(response_id)
        self.assertEqual(cancelled.status_code, 200)
        data = json.loads(cancelled.body.decode())
        self.assertEqual(data["id"], response_id)
        self.assertEqual(data["status"], "cancelled")
        await stream.body_iterator.aclose()

    async def test_unknown_response_id_404(self):
        response = await retrieve_responses("resp_does-not-exist")
        self.assertEqual(response.status_code, 404)
