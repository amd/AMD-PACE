# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""Thin router→engine forward for a single encoder model (token ids)."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import aiohttp

from pace.server.router.decode_client import _make_timeout
from pace.server.router.utils import engine_request_url, engine_session


class EncoderClientError(Exception):
    """An engine call failed; ``status`` is the HTTP status to report."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


@dataclass
class EncoderEngineRequest:
    """Internal encode hop: typed object → ``to_dict()`` → POST body."""

    model: str
    path: str
    inputs: List[List[int]]
    params: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model": self.model,
            "input": self.inputs,
            **self.params,
        }


class EncoderClient:
    """One encode engine URL and optional tokenizer; forward-only."""

    def __init__(self, model: str, engine_url: str, tokenizer=None):
        self.model = model
        self.engine_url = engine_url
        self.tokenizer = tokenizer
        self._session: Optional[aiohttp.ClientSession] = None

    def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = engine_session(self.engine_url, timeout=_make_timeout())
        return self._session

    async def _post(self, path: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        try:
            session = self._get_session()
            url = engine_request_url(self.engine_url, path)
            async with session.post(url, json=payload) as response:
                if response.status != 200:
                    error_text = await response.text()
                    raise EncoderClientError(
                        response.status, f"Backend error: {error_text}"
                    )
                return await response.json()
        except EncoderClientError:
            raise
        except (aiohttp.ClientError, asyncio.TimeoutError, OSError):
            raise EncoderClientError(
                502, f"Failed to reach the engine for {self.model}."
            ) from None
        except Exception as exc:  # noqa: BLE001
            raise EncoderClientError(500, f"Encoder call failed: {exc}") from exc

    async def submit(
        self, path: str, inputs: List[List[int]], params: Dict[str, Any]
    ) -> Dict[str, Any]:
        if not inputs:
            raise EncoderClientError(400, "input must contain at least one sequence.")
        req = EncoderEngineRequest(
            model=self.model, path=path, inputs=inputs, params=params
        )
        body = await self._post(path, req.to_dict())
        result = body.get("result")
        if not isinstance(result, dict):
            raise EncoderClientError(
                502, f"Engine for {self.model} returned a malformed result."
            )
        return result

    async def submit_many(
        self,
        path: str,
        batch_inputs: List[List[List[int]]],
        params: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        if not batch_inputs:
            raise EncoderClientError(400, "batch must contain at least one request.")
        for inputs in batch_inputs:
            if not inputs:
                raise EncoderClientError(
                    400, "each batch entry must contain at least one sequence."
                )
        payload = {
            "model": self.model,
            "batch": batch_inputs,
            **params,
        }
        body = await self._post(path, payload)
        results = body.get("results")
        if not isinstance(results, list) or len(results) != len(batch_inputs):
            raise EncoderClientError(
                502, f"Engine for {self.model} returned a malformed batch result."
            )
        if not all(isinstance(item, dict) for item in results):
            raise EncoderClientError(
                502, f"Engine for {self.model} returned a malformed batch result."
            )
        return results

    async def close(self) -> None:
        if self._session is not None and not self._session.closed:
            await self._session.close()
        self._session = None
