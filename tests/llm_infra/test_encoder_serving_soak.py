# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""Serving soak: thin EncoderClient forward against a real encoder engine.

Each engine process serves one model and listens on exactly one transport.
This soak fires concurrent token-id requests through ``EncoderClient`` and
checks every result matches a one-at-a-time reference.

Skipped unless ``PACE_ENCODER_SOAK=1``, because it builds a model and takes
minutes.

    PACE_ENCODER_SOAK=1 python -m unittest \\
        tests.llm_infra.test_encoder_serving_soak -v

Knobs: ``PACE_SOAK_CLIENTS`` (default 32), ``PACE_SOAK_ITERS`` (default 10).
"""

import asyncio
import os
import random
import socket
import tempfile
import threading
import time
import unittest

import torch

from pace.server import transport

SOAK_ENABLED = os.environ.get("PACE_ENCODER_SOAK") == "1"

N_CLIENTS = int(os.environ.get("PACE_SOAK_CLIENTS", "32"))
N_ITERS = int(os.environ.get("PACE_SOAK_ITERS", "10"))

# Varied so packed calls mix padded lengths, which is what scatter must undo.
LENGTHS = [8, 16, 24, 32, 48, 64, 96, 128]

# bf16 rounding across batch compositions is the only difference that should
# ever appear between a packed result and its one-at-a-time reference.
TOLERANCE = 2e-2

MODEL_NAME = "soak-modernbert"


def text_of(n_words):
    return " ".join(f"token{i}" for i in range(n_words))


def _free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class _EngineServer:
    """The real engine app on one transport, in a background thread."""

    def __init__(self, app, *, uds=None, port=None):
        self.app, self.uds, self.port = app, uds, port
        self.holder = {}
        self.thread = None

    @property
    def engine_url(self):
        return f"unix:{self.uds}" if self.uds else f"http://127.0.0.1:{self.port}"

    def __enter__(self):
        self.thread = threading.Thread(
            target=transport.serve,
            kwargs=dict(
                app=self.app,
                uds=self.uds,
                host="127.0.0.1" if self.port else None,
                port=self.port,
                log_config=None,
                on_server=lambda s: self.holder.setdefault("server", s),
            ),
            daemon=True,
        )
        self.thread.start()
        deadline = time.time() + 60
        while time.time() < deadline:
            server = self.holder.get("server")
            if server is not None and server.started:
                return self
            time.sleep(0.05)
        raise AssertionError("engine server did not start")

    def __exit__(self, *exc):
        self.holder["server"].should_exit = True
        self.thread.join(timeout=60)
        return False


@unittest.skipUnless(SOAK_ENABLED, "set PACE_ENCODER_SOAK=1 to run the soak")
class EncoderServingSoakTests(unittest.TestCase):
    """Concurrent requests through the router's batcher, one transport each."""

    build_dir = None
    reference = None
    previous_executor = None

    @classmethod
    def setUpClass(cls):
        from transformers import AutoModel, AutoTokenizer, ModernBertConfig

        from pace.llm import EmbeddingModel
        from pace.server.engine import server as engine
        from pace.server.engine.encoder_executor import EncoderExecutor

        cls.build_dir = tempfile.mkdtemp(prefix="pace-serving-soak-")
        tokenizer = AutoTokenizer.from_pretrained("answerdotai/ModernBERT-base")
        config = ModernBertConfig(
            vocab_size=max(len(tokenizer), tokenizer.vocab_size),
            max_position_embeddings=2048,
            pad_token_id=tokenizer.pad_token_id or 0,
            hidden_size=512,
            num_hidden_layers=8,
            num_attention_heads=8,
            intermediate_size=1024,
            local_attention=64,
            global_attn_every_n_layers=2,
        )
        path = os.path.join(cls.build_dir, MODEL_NAME)
        torch.manual_seed(0)
        built = AutoModel.from_config(config)
        built.eval()
        built.save_pretrained(path)
        tokenizer.save_pretrained(path)

        cls.tokenizer = tokenizer
        encoder = EncoderExecutor(
            MODEL_NAME, EmbeddingModel(path, dtype=torch.bfloat16)
        )
        cls.reference = {
            n: torch.tensor(
                encoder.embed_many([[list(tokenizer.encode(text_of(n)))]])[0][
                    "embeddings"
                ][0]
            )
            for n in LENGTHS
        }
        cls.previous_executor = engine.get_executor()
        engine.set_executor(encoder)

    @classmethod
    def tearDownClass(cls):
        import shutil

        from pace.server.engine import server as engine

        engine.set_executor(cls.previous_executor)
        if cls.build_dir:
            shutil.rmtree(cls.build_dir, ignore_errors=True)

    async def _drive(self, engine_url):
        from pace.server.router.encoder_client import EncoderClient

        client = EncoderClient(MODEL_NAME, engine_url, tokenizer=self.tokenizer)
        mismatches = []
        request_count = 0

        async def run_client(cid):
            nonlocal request_count
            rng = random.Random(cid)
            for _ in range(N_ITERS):
                n = rng.choice(LENGTHS)
                token_ids = list(self.tokenizer.encode(text_of(n)))
                result = await client.submit("/embeddings", [token_ids], {})
                request_count += 1
                got = torch.tensor(result["embeddings"][0])
                if not torch.allclose(got, self.reference[n], atol=TOLERANCE, rtol=0):
                    diff = (got - self.reference[n]).abs().max().item()
                    mismatches.append(f"client {cid} len={n} max_diff={diff:.4f}")

        try:
            await asyncio.gather(*(run_client(i) for i in range(N_CLIENTS)))
        finally:
            await client.close()
        return request_count, mismatches

    def _soak(self, **listen):
        from pace.server.engine.frontend import app

        with _EngineServer(app, **listen) as server:
            request_count, mismatches = asyncio.run(self._drive(server.engine_url))

        self.assertEqual(request_count, N_CLIENTS * N_ITERS)
        self.assertEqual(
            mismatches,
            [],
            f"{len(mismatches)} result(s) diverged from their "
            "one-at-a-time reference:\n" + "\n".join(mismatches[:5]),
        )

    def test_forward_over_uds(self):
        self._soak(uds=os.path.join(self.build_dir, "engine.sock"))

    def test_forward_over_tcp(self):
        self._soak(port=_free_port())


if __name__ == "__main__":
    unittest.main()
