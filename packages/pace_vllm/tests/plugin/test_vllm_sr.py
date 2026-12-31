# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""vLLM-SR ``http_classify`` endpoint plugin (``pace_vllm.vllm_sr``).

Covers the two reply contracts, pass-through of native vLLM ``/classify`` requests, the
plugin's gating tasks and that vLLM's endpoint-plugin loader lets it replace ``/classify``.
These tests use fake vLLM handlers: no model, engine or libpace_cpp.so is needed.
"""

from __future__ import annotations

import asyncio
import time
import unittest
from importlib.metadata import entry_points
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from pace_vllm.vllm_sr import VllmSrPlugin, merge_bio


class _Handler:
    """Stands in for vLLM's ServingClassification / ServingPooling."""

    def __init__(self, id2label, payload, status=200):
        self.model_config = SimpleNamespace(
            hf_config=SimpleNamespace(id2label=id2label)
        )
        self._payload, self._status = payload, status
        self.requests = []

    async def __call__(self, request, raw_request):
        self.requests.append(request)
        return JSONResponse(self._payload, status_code=self._status)


def _app(plugin, **state) -> TestClient:
    app = FastAPI()
    for k, v in state.items():
        setattr(app.state, k, v)
    plugin.attach_router(app)
    return TestClient(app)


class TestMergeBio(unittest.TestCase):
    def test_merges_and_takes_max_score(self) -> None:
        text = "call John Smith now"
        toks = [
            {"label": "O", "score": 0.9, "start": 0, "end": 4},
            {"label": "B-PERSON", "score": 0.6, "start": 5, "end": 9},
            {"label": "I-PERSON", "score": 0.9, "start": 10, "end": 15},
            {"label": "O", "score": 0.9, "start": 16, "end": 19},
        ]
        spans = merge_bio(toks, text)
        self.assertEqual(
            spans,
            [
                {
                    "label": "PERSON",
                    "start": 5,
                    "end": 15,
                    "score": 0.9,
                    "text": "John Smith",
                }
            ],
        )

    def test_new_type_starts_a_new_span(self) -> None:
        toks = [
            {"label": "B-A", "score": 0.5, "start": 0, "end": 1},
            {"label": "I-B", "score": 0.5, "start": 2, "end": 3},
        ]
        self.assertEqual([s["label"] for s in merge_bio(toks, "x y")], ["A", "B"])


class TestLabelDistribution(unittest.TestCase):
    def setUp(self) -> None:
        payload = {
            "data": [
                {"index": 0, "label": "b", "probs": [0.1, 0.7, 0.2], "num_classes": 3}
            ]
        }
        self.handler = _Handler({0: "a", 1: "b", 2: "c"}, payload)
        self.client = _app(VllmSrPlugin(), serving_classification=self.handler)

    def test_vllm_sr_request_gets_label_distribution(self) -> None:
        r = self.client.post("/classify", json={"inputs": "hello"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(
            r.json(),
            [
                {"label": "a", "score": 0.1},
                {"label": "b", "score": 0.7},
                {"label": "c", "score": 0.2},
            ],
        )
        self.assertEqual(self.handler.requests[0].input, "hello")

    def test_native_request_is_passed_to_vllm_unchanged(self) -> None:
        r = self.client.post("/classify", json={"input": "hello"})
        self.assertEqual(r.status_code, 200)
        self.assertIn("data", r.json())  # vLLM's own reply shape, not the vLLM-SR list
        self.assertEqual(self.handler.requests[0].input, "hello")

    def test_upstream_error_is_forwarded(self) -> None:
        h = _Handler({0: "a"}, {"error": {"message": "boom"}}, status=400)
        r = _app(VllmSrPlugin(), serving_classification=h).post(
            "/classify", json={"inputs": "x"}
        )
        self.assertEqual((r.status_code, r.json()["error"]["message"]), (400, "boom"))

    def test_inputs_must_be_a_string(self) -> None:
        self.assertEqual(
            self.client.post("/classify", json={"inputs": ["a"]}).status_code, 400
        )

    def test_invalid_json_is_rejected(self) -> None:
        r = self.client.post(
            "/classify", content=b"{", headers={"content-type": "application/json"}
        )
        self.assertEqual(r.status_code, 400)


class TestTokenSpans(unittest.TestCase):
    def test_token_classifier_gets_spans(self) -> None:
        vocab = {"[UNK]": 0, "my": 1, "name": 2, "is": 3, "john": 4, "smith": 5}
        tok = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
        tok.pre_tokenizer = Whitespace()
        rows = [[0.9, 0.05, 0.05]] * 3 + [
            [0.1, 0.8, 0.1],
            [0.1, 0.1, 0.8],
        ]  # my name is john smith
        handler = _Handler(
            {0: "O", 1: "B-PERSON", 2: "I-PERSON"},
            {"data": [{"index": 0, "data": rows}]},
        )
        plugin = VllmSrPlugin()
        plugin._tokenizer = tok
        client = _app(plugin, serving_pooling=handler)

        r = client.post("/classify", json={"inputs": "my name is john smith"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(
            r.json(),
            {
                "spans": [
                    {
                        "label": "PERSON",
                        "start": 11,
                        "end": 21,
                        "score": 0.8,
                        "text": "john smith",
                    }
                ]
            },
        )
        self.assertEqual(handler.requests[0].task, "token_classify")

    def test_native_classify_on_a_token_model_is_not_supported(self) -> None:
        client = _app(VllmSrPlugin(), serving_pooling=_Handler({0: "O"}, {}))
        self.assertEqual(client.post("/classify", json={"input": "x"}).status_code, 501)


class TestRouteMatchesVllm(unittest.TestCase):
    """The replaced /classify keeps the behaviour of vLLM's own route."""

    PAYLOAD = {
        "data": [{"index": 0, "label": "a", "probs": [0.4, 0.6], "num_classes": 2}]
    }

    def test_route_is_in_the_openapi_schema(self) -> None:
        app = FastAPI()
        VllmSrPlugin().attach_router(app)
        self.assertIn("/classify", app.openapi()["paths"])

    def test_native_request_needs_a_json_content_type(self) -> None:
        client = _app(
            VllmSrPlugin(), serving_classification=_Handler({0: "a"}, self.PAYLOAD)
        )
        r = client.post(
            "/classify",
            content=b'{"input": "x"}',
            headers={"content-type": "text/plain"},
        )
        self.assertIn(r.status_code, (400, 422))

    def test_malformed_native_request_takes_fastapis_validation_error_path(
        self,
    ) -> None:
        client = _app(
            VllmSrPlugin(), serving_classification=_Handler({0: "a"}, self.PAYLOAD)
        )
        r = client.post("/classify", json={"input": 5})
        self.assertEqual(r.status_code, 422)  # vLLM's handler maps this to 400
        self.assertEqual(r.json()["detail"][0]["loc"][0], "body")

    def test_vllm_sr_request_does_not_depend_on_the_content_type(self) -> None:
        # The router's request headers are configurable, so its content type is not enforced.
        client = _app(
            VllmSrPlugin(),
            serving_classification=_Handler({0: "a", 1: "b"}, self.PAYLOAD),
        )
        r = client.post(
            "/classify",
            content=b'{"inputs": "x"}',
            headers={"content-type": "application/vnd.custom+json"},
        )
        self.assertEqual(r.status_code, 200)

    def test_requests_are_counted_for_server_load_tracking(self) -> None:
        seen = []

        class Counting(_Handler):
            async def __call__(self, request, raw_request):
                seen.append(raw_request.app.state.server_load_metrics)
                return await super().__call__(request, raw_request)

        handler = Counting({0: "a", 1: "b"}, self.PAYLOAD)
        client = _app(
            VllmSrPlugin(),
            serving_classification=handler,
            enable_server_load_tracking=True,
            server_load_metrics=0,
        )
        for body in ({"inputs": "x"}, {"input": "x"}):
            self.assertEqual(client.post("/classify", json=body).status_code, 200)
        self.assertEqual(seen, [1, 1])  # counted while in flight
        self.assertEqual(client.app.state.server_load_metrics, 0)  # and released

    def test_work_is_cancelled_when_the_client_disconnects(self) -> None:
        state = {"cancelled": False}

        class Slow(_Handler):
            async def __call__(self, request, raw_request):
                try:
                    await asyncio.sleep(10)
                except asyncio.CancelledError:
                    state["cancelled"] = True
                    raise

        app = FastAPI()
        app.state.serving_classification = Slow({0: "a"}, {})
        VllmSrPlugin().attach_router(app)
        pending = [
            {
                "type": "http.request",
                "body": b'{"inputs": "x"}',
                "more_body": False,
            }
        ]

        async def receive():
            if pending:
                return pending.pop(0)
            await asyncio.sleep(0.05)
            return {"type": "http.disconnect"}

        async def send(message):
            pass

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/classify",
            "raw_path": b"/classify",
            "root_path": "",
            "query_string": b"",
            "headers": [(b"content-type", b"application/json")],
            "server": ("test", 80),
            "client": ("test", 1),
        }
        start = time.monotonic()
        asyncio.run(app(scope, receive, send))
        self.assertTrue(state["cancelled"])
        self.assertLess(time.monotonic() - start, 5)


class TestPluginRegistration(unittest.TestCase):
    def test_only_classifier_servers_load_it(self) -> None:
        self.assertEqual(
            set(VllmSrPlugin.required_tasks), {"classify", "token_classify"}
        )
        self.assertNotIn("embed", VllmSrPlugin.required_tasks)

    def test_vllm_loader_lets_it_replace_classify(self) -> None:
        from vllm.plugins.endpoint_plugins.interface import attach_endpoint_plugins

        handler = _Handler(
            {0: "a", 1: "b"},
            {
                "data": [
                    {"index": 0, "label": "a", "probs": [0.4, 0.6], "num_classes": 2}
                ]
            },
        )
        app = FastAPI()
        app.state.serving_classification = handler

        @app.post("/classify")
        async def native():  # stands in for vLLM's own route
            return {"native": True}

        with patch("vllm.plugins.load_endpoint_plugins", return_value=[VllmSrPlugin()]):
            attach_endpoint_plugins(app, ("classify",))
        r = TestClient(app).post("/classify", json={"inputs": "hi"})
        self.assertEqual(
            r.json(), [{"label": "a", "score": 0.4}, {"label": "b", "score": 0.6}]
        )
        self.assertEqual(
            sum(1 for rt in app.routes if getattr(rt, "path", "") == "/classify"), 1
        )

    def test_entry_point_is_declared(self) -> None:
        eps = {e.name: e.value for e in entry_points(group="vllm.endpoint_plugins")}
        self.assertEqual(eps.get("pace_vllm_sr"), "pace_vllm.vllm_sr:VllmSrPlugin")


if __name__ == "__main__":
    unittest.main()
