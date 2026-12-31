# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""Tests for the thin forward-only ``EncoderClient`` (no micro-batching)."""

import unittest
from unittest.mock import patch

import aiohttp

from pace.server.router.encoder_client import (
    EncoderClient,
    EncoderClientError,
    EncoderEngineRequest,
)

os_environ_patch = patch.dict("os.environ", {"PACE_LOG_LEVEL": "none"})


class _FakeResponse:
    def __init__(self, status, body, text=""):
        self.status = status
        self._body = body
        self._text = text

    async def json(self):
        return self._body

    async def text(self):
        return self._text

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


class _FakeEngine:
    def __init__(self, status=200, error=None):
        self.calls = []
        self.status = status
        self.error = error
        self.closed = False

    def post(self, url, json=None):
        self.calls.append((url, json))
        engine = self

        class _Call:
            async def __aenter__(self):
                if engine.error is not None:
                    raise engine.error
                if engine.status != 200:
                    return _FakeResponse(engine.status, {}, "bad input")
                return _FakeResponse(
                    200, {"status": "success", "result": {"ids": json["input"]}}
                )

            async def __aexit__(self, *exc):
                return False

        return _Call()

    async def close(self):
        self.closed = True


class EncoderEngineRequestTests(unittest.TestCase):
    def test_to_dict(self):
        req = EncoderEngineRequest(
            model="org/pii",
            path="/embeddings",
            inputs=[[1, 2], [3]],
            params={"normalize": True},
        )
        self.assertEqual(
            req.to_dict(),
            {"model": "org/pii", "input": [[1, 2], [3]], "normalize": True},
        )


class EncoderClientTests(unittest.IsolatedAsyncioTestCase):
    def _client(self, engine):
        client = EncoderClient("org/pii", "http://localhost:3001")
        patcher = patch.object(client, "_get_session", return_value=engine)
        patcher.start()
        self.addCleanup(patcher.stop)
        return client

    async def test_submit_forwards_ids_and_returns_result(self):
        engine = _FakeEngine()
        client = self._client(engine)
        result = await client.submit("/embeddings", [[7, 8]], {"normalize": True})
        self.assertEqual(result, {"ids": [[7, 8]]})
        url, payload = engine.calls[0]
        self.assertEqual(url, "http://localhost:3001/embeddings")
        self.assertEqual(
            payload,
            {"model": "org/pii", "input": [[7, 8]], "normalize": True},
        )

    async def test_engine_error(self):
        engine = _FakeEngine(status=400)
        client = self._client(engine)
        with self.assertRaises(EncoderClientError) as ctx:
            await client.submit("/embeddings", [[1]], {})
        self.assertEqual(ctx.exception.status, 400)

    async def test_unreachable_is_502(self):
        engine = _FakeEngine(error=aiohttp.ClientConnectionError("refused"))
        client = self._client(engine)
        with self.assertRaises(EncoderClientError) as ctx:
            await client.submit("/embeddings", [[1]], {})
        self.assertEqual(ctx.exception.status, 502)

    async def test_empty_inputs_rejected(self):
        client = EncoderClient("org/pii", "http://localhost:3001")
        with self.assertRaises(EncoderClientError) as ctx:
            await client.submit("/embeddings", [], {})
        self.assertEqual(ctx.exception.status, 400)

    async def test_submit_many_forwards_batch_and_returns_results(self):
        engine = _FakeEngine()

        def batch_reply(url, json=None):
            engine.calls.append((url, json))
            return _FakeResponse(
                200, {"results": [{"ids": item} for item in json["batch"]]}
            )

        engine.post = batch_reply
        client = self._client(engine)
        results = await client.submit_many(
            "/embeddings", [[[1]], [[2, 3]]], {"normalize": True}
        )
        self.assertEqual(results, [{"ids": [[1]]}, {"ids": [[2, 3]]}])
        self.assertEqual(
            engine.calls[0][1],
            {
                "model": "org/pii",
                "batch": [[[1]], [[2, 3]]],
                "normalize": True,
            },
        )


if __name__ == "__main__":
    unittest.main()
