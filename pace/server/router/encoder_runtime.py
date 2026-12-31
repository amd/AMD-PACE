# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""Shared encoder instance state and forward helper for embeddings/classify APIs."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Union

from fastapi.responses import JSONResponse

from pace.llm.models.hf_utils import load_tokenizer
from pace.server.router.encoder_client import EncoderClient, EncoderClientError
from pace.server.router.encoder_packer import EncoderPacker
from pace.server.router.serving_helpers import openai_error
from pace.server.router.tokenizer_utils import normalize_prompts
from pace.utils.logging import PACE_INFO, PACE_WARNING


def encoder_aliases(names: List[str]) -> Dict[str, str]:
    """Map every accepted name to the lower-cased full model name it stands for."""
    aliases = {name.strip().lower(): name.strip().lower() for name in names}
    owners: Dict[str, List[str]] = {}
    for name in aliases:
        basename = name.rsplit("/", 1)[-1]
        if basename != name:
            owners.setdefault(basename, []).append(name)
    for basename, full_names in owners.items():
        if len(full_names) == 1 and basename not in aliases:
            aliases[basename] = full_names[0]
    return aliases


class EncoderRuntime:
    def __init__(self) -> None:
        self._clients: List[EncoderClient] = []
        self._packers: List[Optional[EncoderPacker]] = []
        self._aliases: Dict[str, str] = {}
        self._primary_engine_url: Optional[str] = None
        self._rr_index: int = 0
        self._encoder_pack: bool = False
        self._max_num_seqs: int = 64
        self._max_num_tokens: int = 0

    @property
    def clients(self) -> List[EncoderClient]:
        return self._clients

    @property
    def primary_client(self) -> Optional[EncoderClient]:
        return self._clients[0] if self._clients else None

    @property
    def primary_engine_url(self) -> Optional[str]:
        return self._primary_engine_url

    @property
    def tokenizer(self):
        client = self.primary_client
        return client.tokenizer if client is not None else None

    def set_engine_instances(
        self,
        model: str,
        engine_urls: List[str],
        is_encoder: bool,
        *,
        encoder_pack: bool = False,
        encoder_max_num_seqs: int = 64,
        encoder_max_num_tokens: int = 0,
    ) -> None:
        self._rr_index = 0
        self._encoder_pack = bool(encoder_pack)
        self._max_num_seqs = max(1, int(encoder_max_num_seqs))
        self._max_num_tokens = max(0, int(encoder_max_num_tokens))
        if is_encoder and engine_urls:
            PACE_INFO(
                f"Loading encoder tokenizer for '{model}' "
                f"({len(engine_urls)} instance(s)"
                + (
                    f", pack max_num_seqs={self._max_num_seqs}"
                    + (
                        f", max_num_tokens={self._max_num_tokens}"
                        if self._max_num_tokens
                        else ""
                    )
                    if self._encoder_pack
                    else ", pack=off"
                )
                + ")"
            )
            tokenizer = load_tokenizer(model)
            self._clients = [
                EncoderClient(model, url, tokenizer=tokenizer) for url in engine_urls
            ]
            if self._encoder_pack:
                self._packers = [
                    EncoderPacker(
                        client,
                        max_num_seqs=self._max_num_seqs,
                        max_num_tokens=self._max_num_tokens,
                    )
                    for client in self._clients
                ]
            else:
                self._packers = [None] * len(self._clients)
            self._aliases = encoder_aliases([model])
        else:
            self._clients = []
            self._packers = []
            self._aliases = {}
        self._primary_engine_url = engine_urls[0] if engine_urls else None

    async def close(self) -> None:
        for packer, client in zip(self._packers, self._clients):
            if packer is not None:
                await packer.close()
            else:
                await client.close()
        self._clients = []
        self._packers = []

    def _resolve_index(self, requested_model: str) -> Union[int, JSONResponse]:
        if not self._clients:
            return openai_error(
                404,
                "No encoder model is loaded; cannot serve embedding or "
                "classification requests.",
                param="model",
                code="model_not_found",
            )
        canonical = self._aliases.get(requested_model.strip().lower())
        if canonical is None:
            known = sorted(self._aliases)
            PACE_WARNING(
                f"Requested model {requested_model} is not served here "
                f"(available: {', '.join(known) if known else 'none'})"
            )
            return openai_error(
                404,
                f"Encoder model '{requested_model}' is not loaded. "
                f"Available models: {', '.join(known)}.",
                param="model",
                code="model_not_found",
            )
        index = self._rr_index % len(self._clients)
        self._rr_index += 1
        return index

    async def run(
        self,
        path: str,
        requested_model: str,
        inputs: Any,
        params: Dict[str, Any],
        label: str,
    ) -> Union[dict, JSONResponse]:
        resolved = self._resolve_index(requested_model)
        if isinstance(resolved, JSONResponse):
            return resolved
        client = self._clients[resolved]
        packer = self._packers[resolved]
        if client.tokenizer is None:
            return openai_error(
                500,
                f"No tokenizer loaded for encoder model '{client.model}'.",
                err_type="api_error",
            )
        if inputs == [] or inputs == "":
            return openai_error(
                400,
                "input must contain at least one string or token-id sequence.",
                param="input",
            )
        try:
            # Match EmbeddingModel._tokenize: truncate text to the model max length.
            token_inputs = normalize_prompts(inputs, client.tokenizer, truncation=True)
        except (TypeError, ValueError, RuntimeError) as exc:
            return openai_error(400, str(exc), param="input")
        PACE_INFO(
            f"Received {label} request for model {client.model} "
            f"({len(token_inputs)} sequence(s))"
        )
        try:
            if packer is not None:
                return await packer.submit(path, token_inputs, params)
            return await client.submit(path, token_inputs, params)
        except EncoderClientError as exc:
            return openai_error(exc.status, exc.message, err_type="api_error")


runtime = EncoderRuntime()


def set_engine_instances(
    model: str,
    engine_urls: List[str],
    is_encoder: bool,
    *,
    encoder_pack: bool = False,
    encoder_max_num_seqs: int = 64,
    encoder_max_num_tokens: int = 0,
) -> None:
    runtime.set_engine_instances(
        model,
        engine_urls,
        is_encoder,
        encoder_pack=encoder_pack,
        encoder_max_num_seqs=encoder_max_num_seqs,
        encoder_max_num_tokens=encoder_max_num_tokens,
    )


async def close_encoder_backends() -> None:
    await runtime.close()


def primary_engine_url() -> Optional[str]:
    return runtime.primary_engine_url


def encoder_tokenizer():
    return runtime.tokenizer


async def run_encoder(
    path: str,
    requested_model: str,
    inputs: Any,
    params: Dict[str, Any],
    label: str,
) -> Union[dict, JSONResponse]:
    return await runtime.run(path, requested_model, inputs, params, label)
