# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""Tests for per-replica encode coalesce (``EncoderPacker``)."""

import asyncio
import os
import unittest
from unittest.mock import patch

import aiohttp

from pace.server.router.encoder_client import EncoderClient, EncoderClientError
from pace.server.router.encoder_packer import EncoderPacker

os.environ["PACE_LOG_LEVEL"] = "none"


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
        self.release = asyncio.Event()
        self.release.set()
        self.closed = False

    def post(self, url, json=None):
        self.calls.append((url, json))
        engine = self

        class _Call:
            async def __aenter__(self):
                await engine.release.wait()
                if engine.error is not None:
                    raise engine.error
                if engine.status != 200:
                    return _FakeResponse(engine.status, {}, "bad input")
                return _FakeResponse(
                    200,
                    {"results": [{"ids": item} for item in json["batch"]]},
                )

            async def __aexit__(self, *exc):
                return False

        return _Call()

    async def close(self):
        self.closed = True


class EncoderPackerTests(unittest.IsolatedAsyncioTestCase):
    def _packer(self, engine, **limits):
        client = EncoderClient("org/pii", "http://localhost:3001")
        patcher = patch.object(client, "_get_session", return_value=engine)
        patcher.start()
        self.addCleanup(patcher.stop)
        limits.setdefault("max_num_seqs", 64)
        return EncoderPacker(client, **limits)

    async def _queue_behind_first(self, packer, engine, submissions):
        engine.release.clear()
        first = asyncio.create_task(packer.submit("/embeddings", [[1]], {}))
        await asyncio.sleep(0)
        tasks = [asyncio.create_task(packer.submit(*args)) for args in submissions]
        await asyncio.sleep(0)
        engine.release.set()
        return await first, await asyncio.gather(*tasks, return_exceptions=True)

    async def test_idle_request_is_sent_immediately_and_alone(self):
        engine = _FakeEngine()
        packer = self._packer(engine)

        result = await packer.submit("/embeddings", [[7, 8]], {"normalize": True})

        self.assertEqual(result, {"ids": [[7, 8]]})
        url, payload = engine.calls[0]
        self.assertEqual(url, "http://localhost:3001/embeddings")
        self.assertEqual(
            payload,
            {"model": "org/pii", "batch": [[[7, 8]]], "normalize": True},
        )

    async def test_requests_queued_while_busy_share_one_call(self):
        engine = _FakeEngine()
        packer = self._packer(engine)

        _, results = await self._queue_behind_first(
            packer,
            engine,
            [("/embeddings", [[i]], {}) for i in range(5)],
        )

        self.assertEqual(len(engine.calls), 2)
        self.assertEqual(len(engine.calls[1][1]["batch"]), 5)
        self.assertEqual(results, [{"ids": [[i]]} for i in range(5)])
        self.assertEqual((packer.forwards, packer.requests), (2, 6))

    async def test_different_endpoint_or_params_are_not_packed_together(self):
        engine = _FakeEngine()
        packer = self._packer(engine)

        await self._queue_behind_first(
            packer,
            engine,
            [
                ("/embeddings", [[1]], {"pooling": "cls"}),
                ("/classify", [[2]], {"return_probabilities": True}),
                ("/embeddings", [[3]], {"pooling": "cls"}),
                ("/embeddings", [[4]], {"pooling": "mean"}),
            ],
        )

        packed = [(url, payload["batch"]) for url, payload in engine.calls[1:]]
        self.assertEqual(
            packed,
            [
                ("http://localhost:3001/embeddings", [[[1]], [[3]]]),
                ("http://localhost:3001/classify", [[[2]]]),
                ("http://localhost:3001/embeddings", [[[4]]]),
            ],
        )

    async def test_max_num_seqs_caps_sequences_per_call(self):
        engine = _FakeEngine()
        packer = self._packer(engine, max_num_seqs=3)

        await self._queue_behind_first(
            packer,
            engine,
            [("/embeddings", [[1], [2]], {}) for _ in range(3)],
        )

        self.assertEqual([len(p["batch"]) for _, p in engine.calls[1:]], [1, 1, 1])

    async def test_max_num_tokens_keeps_long_inputs_apart(self):
        engine = _FakeEngine()
        packer = self._packer(engine, max_num_tokens=5)

        await self._queue_behind_first(
            packer,
            engine,
            [
                ("/embeddings", [[1]], {}),
                ("/embeddings", [[9, 9, 9, 9, 9]], {}),
            ],
        )

        self.assertEqual(
            [p["batch"] for _, p in engine.calls[1:]],
            [[[[1]]], [[[9, 9, 9, 9, 9]]]],
        )

    async def test_oversized_single_request_is_413(self):
        packer = self._packer(_FakeEngine(), max_num_seqs=2)
        with self.assertRaises(EncoderClientError) as ctx:
            await packer.submit("/embeddings", [[1], [2], [3]], {})
        self.assertEqual(ctx.exception.status, 413)

    async def test_empty_inner_sequence_is_rejected_before_enqueue(self):
        engine = _FakeEngine()
        packer = self._packer(engine)
        with self.assertRaises(EncoderClientError) as ctx:
            await packer.submit("/embeddings", [[]], {})
        self.assertEqual(ctx.exception.status, 400)
        self.assertEqual(engine.calls, [])

    async def test_empty_inner_sequence_does_not_poison_a_busy_batch(self):
        engine = _FakeEngine()
        packer = self._packer(engine)
        _, results = await self._queue_behind_first(
            packer,
            engine,
            [
                ("/embeddings", [[]], {}),
                ("/embeddings", [[7]], {}),
            ],
        )
        self.assertIsInstance(results[0], EncoderClientError)
        self.assertEqual(results[0].status, 400)
        self.assertEqual(results[1], {"ids": [[7]]})
        self.assertEqual(engine.calls[1][1]["batch"], [[[7]]])

    async def test_engine_error_fails_every_request_in_the_call(self):
        engine = _FakeEngine(status=400)
        packer = self._packer(engine)

        with self.assertRaises(EncoderClientError) as ctx:
            await packer.submit("/embeddings", [[1]], {})
        self.assertEqual(ctx.exception.status, 400)
        self.assertIn("bad input", ctx.exception.message)

    async def test_unreachable_engine_is_502_and_the_queue_keeps_draining(self):
        engine = _FakeEngine(error=aiohttp.ClientConnectionError("refused"))
        packer = self._packer(engine)

        with self.assertRaises(EncoderClientError) as ctx:
            await packer.submit("/embeddings", [[1]], {})
        self.assertEqual(ctx.exception.status, 502)

        engine.error = None
        self.assertEqual(await packer.submit("/embeddings", [[2]], {}), {"ids": [[2]]})

    async def test_malformed_engine_reply_is_502(self):
        engine = _FakeEngine()
        packer = self._packer(engine)

        def short_reply(url, json=None):
            return _FakeResponse(200, {"results": []})

        engine.post = short_reply
        with self.assertRaises(EncoderClientError) as ctx:
            await packer.submit("/embeddings", [[1]], {})
        self.assertEqual(ctx.exception.status, 502)

    async def test_cancelled_request_is_dropped_from_the_queue(self):
        engine = _FakeEngine()
        packer = self._packer(engine)
        engine.release.clear()
        first = asyncio.create_task(packer.submit("/embeddings", [[1]], {}))
        await asyncio.sleep(0)
        gone = asyncio.create_task(packer.submit("/embeddings", [[2]], {}))
        kept = asyncio.create_task(packer.submit("/embeddings", [[3]], {}))
        await asyncio.sleep(0)
        gone.cancel()
        engine.release.set()

        await first
        self.assertEqual(await kept, {"ids": [[3]]})
        self.assertEqual(engine.calls[1][1]["batch"], [[[3]]])

    async def test_close_fails_queued_and_in_flight_requests(self):
        engine = _FakeEngine()
        packer = self._packer(engine)
        engine.release.clear()
        in_flight = asyncio.create_task(packer.submit("/embeddings", [[1]], {}))
        await asyncio.sleep(0)
        queued = asyncio.create_task(packer.submit("/embeddings", [[2]], {}))
        await asyncio.sleep(0)

        await packer.close()

        for task in (in_flight, queued):
            with self.assertRaises(EncoderClientError) as ctx:
                await task
            self.assertEqual(ctx.exception.status, 503)


if __name__ == "__main__":
    unittest.main()
