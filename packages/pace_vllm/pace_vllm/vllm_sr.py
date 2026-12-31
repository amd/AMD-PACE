# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""vLLM-SR ``http_classify`` endpoint for a vLLM server running the pace-vllm plugin.

vLLM-SR's ``http_classify`` backend POSTs ``{"inputs": "<text>"}`` to ``/classify`` on the
host and port configured for the model, and expects one of two replies:

* ``label_distribution.v1``: ``[{"label": str, "score": float}, ...]``, one entry per class
  (sequence classifiers such as domain and jailbreak).
* ``token_spans.v1``: ``{"spans": [{"label", "score", "start", "end", "text"}]}``
  (token classifiers such as PII).

vLLM's own ``/classify`` takes ``{"input": ...}`` and returns a different shape, and a token
classifier has no ``/classify`` at all. This endpoint plugin replaces ``/classify`` so the
vLLM-SR config can point straight at the vLLM server, with no separate adapter process:

* A body with ``"inputs"`` is a vLLM-SR request. The contract is chosen by the served model:
  a sequence classifier answers ``label_distribution.v1``, a token classifier answers
  ``token_spans.v1``. Labels come from the model's ``id2label``.
* Any other body is passed to vLLM's own classify handler unchanged.

The plugin is opt-in (vLLM loads endpoint plugins only when named in ``VLLM_PLUGINS``)::

    VLLM_PLUGINS=pace,pace_vllm_sr vllm serve <model> --runner pooling --max-model-len 512
"""

from __future__ import annotations

import json
from argparse import Namespace
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from pydantic import TypeAdapter, ValidationError
from starlette.datastructures import State
from vllm.entrypoints.pooling.classify.protocol import (
    ClassificationCompletionRequest,
    ClassificationRequest,
)
from vllm.entrypoints.pooling.pooling.protocol import PoolingCompletionRequest
from vllm.entrypoints.serve.utils.api_utils import (
    load_aware_call,
    validate_json_request,
    with_cancellation,
)
from vllm.logger import init_logger

logger = init_logger("pace_vllm.vllm_sr")


def merge_bio(tokens: list[dict[str, Any]], text: str) -> list[dict[str, Any]]:
    """Merge per-token BIO predictions into character spans.

    ``tokens`` are ``{"label", "score", "start", "end"}`` dicts. ``B-X`` opens a span, ``I-X``
    extends it and ``O`` closes it. A span's score is the highest token score, so a span is
    flagged as soon as one of its tokens clears the router's threshold.
    """
    spans: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    for t in tokens:
        lab = t["label"]
        if lab == "O":
            cur = None
            continue
        typ = lab[2:] if lab[:2] in ("B-", "I-") else lab
        if lab.startswith("I-") and cur is not None and cur["label"] == typ:
            cur["end"] = t["end"]
            cur["_s"].append(float(t["score"]))
        else:
            cur = {
                "label": typ,
                "start": t["start"],
                "end": t["end"],
                "_s": [float(t["score"])],
            }
            spans.append(cur)
    for sp in spans:
        sp["score"] = max(sp.pop("_s"))
        sp["text"] = text[sp["start"] : sp["end"]]
    return spans


def _error(message: str, status: int) -> JSONResponse:
    return JSONResponse(
        {"error": {"message": message, "code": status}}, status_code=status
    )


def _id2label(handler: Any) -> list[str]:
    m = handler.model_config.hf_config.id2label
    return [m[i] for i in range(len(m))]


def _require_supported_vllm() -> None:
    """Reuse the platform plugin's vLLM-version gate (same supported range)."""
    from pace_vllm import _check_vllm_version_supported

    supported, vllm_version, range_spec, reason = _check_vllm_version_supported()
    if not supported:
        raise RuntimeError(
            f"pace_vllm_sr requires vllm {range_spec} ({reason}); got {vllm_version}."
        )


class VllmSrPlugin:
    """``vllm.endpoint_plugins`` entry: serves vLLM-SR ``http_classify`` on ``/classify``."""

    name = "pace_vllm_sr"
    # Only classifiers. An embedding or generation server skips the plugin.
    required_tasks = ("classify", "token_classify")

    def __init__(self) -> None:
        self._tokenizer: Any = None

    def attach_router(self, app: FastAPI) -> None:
        _require_supported_vllm()
        app.add_api_route("/classify", self._classify, methods=["POST"])

    async def init_state(
        self, engine_client: Any, state: State, args: Namespace
    ) -> None:
        # Render-only server (nothing to classify) or a sequence classifier
        # (its own /classify handler already answers): no token-span setup.
        if (
            engine_client is None
            or getattr(state, "serving_classification", None) is not None
        ):
            return
        handler = getattr(state, "serving_pooling", None)
        if handler is None:
            return
        # Token classifier: character offsets come from the model's fast
        # tokenizer. AutoTokenizer resolves local dirs and hub ids alike; its
        # backend `tokenizers.Tokenizer` is what exposes per-token offsets.
        from transformers import AutoTokenizer

        hf_tokenizer = AutoTokenizer.from_pretrained(
            handler.model_config.tokenizer, use_fast=True
        )
        backend = getattr(hf_tokenizer, "backend_tokenizer", None)
        if backend is None:
            raise RuntimeError(
                "pace_vllm_sr needs a fast tokenizer to map PII tokens to "
                f"character offsets, but {handler.model_config.tokenizer!r} "
                "loaded a slow tokenizer"
            )
        backend.enable_truncation(handler.model_config.max_model_len)
        self._tokenizer = backend

    async def _classify(self, raw_request: Request) -> Response:
        """Route handler. Reads the body first, then runs the vLLM-wrapped dispatch."""
        try:
            body = await raw_request.json()
        except ValueError:
            return _error("request body is not valid JSON", 400)
        return await self._dispatch(raw_request=raw_request, body=body)

    # Same wrappers as vLLM's own /classify route: cancel the work when the client
    # disconnects and count the request for server-load tracking. They must run after the
    # body is read, because with_cancellation consumes the request's receive channel.
    @with_cancellation
    @load_aware_call
    async def _dispatch(self, raw_request: Request, body: Any) -> Response:
        state = raw_request.app.state
        if not isinstance(body, dict) or "inputs" not in body:
            return await self._native(state, body, raw_request)
        text = body["inputs"]
        if not isinstance(text, str):
            return _error('"inputs" must be a string', 400)
        if getattr(state, "serving_classification", None) is not None:
            return await self._label_distribution(
                state.serving_classification, text, raw_request
            )
        if (
            getattr(state, "serving_pooling", None) is not None
            and self._tokenizer is not None
        ):
            return await self._token_spans(state.serving_pooling, text, raw_request)
        return _error("the served model is not a classifier", 501)

    @staticmethod
    async def _native(state: State, body: Any, raw_request: Request) -> Response:
        """vLLM's own /classify, for requests that are not from vLLM-SR.

        Applies vLLM's JSON content-type check, which its route enforces as a dependency.
        vLLM-SR requests skip it because the router's request headers are configurable.
        """
        await validate_json_request(raw_request)
        handler = getattr(state, "serving_classification", None)
        if handler is None:
            return _error("The model does not support Classification API", 501)
        try:
            request = TypeAdapter(ClassificationRequest).validate_python(body)
        except ValidationError as exc:  # same error path as a body FastAPI rejects
            raise RequestValidationError(
                [
                    {**e, "loc": ("body", *e["loc"])}
                    for e in exc.errors(include_url=False)
                ]
            ) from exc
        return await handler(request, raw_request)

    @staticmethod
    async def _label_distribution(
        handler: Any, text: str, raw_request: Request
    ) -> Response:
        out = await handler(ClassificationCompletionRequest(input=text), raw_request)
        if out.status_code != 200:
            return out
        probs = json.loads(out.body)["data"][0]["probs"]
        labels = _id2label(handler)
        return JSONResponse(
            [{"label": labels[i], "score": float(p)} for i, p in enumerate(probs)]
        )

    async def _token_spans(
        self, handler: Any, text: str, raw_request: Request
    ) -> Response:
        out = await handler(
            PoolingCompletionRequest(input=text, task="token_classify"), raw_request
        )
        if out.status_code != 200:
            return out
        rows = json.loads(out.body)["data"][0][
            "data"
        ]  # one probability vector per token, special tokens included
        labels = _id2label(handler)
        tokens = []
        for (start, end), row in zip(self._tokenizer.encode(text).offsets, rows):
            if start == end:  # special token
                continue
            k = max(range(len(row)), key=row.__getitem__)
            tokens.append(
                {"label": labels[k], "score": row[k], "start": start, "end": end}
            )
        return JSONResponse({"spans": merge_bio(tokens, text)})
