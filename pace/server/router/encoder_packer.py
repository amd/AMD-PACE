# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""Per-replica coalesce for encode requests while a forward is in flight."""

from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, Hashable, List, Optional

from pace.server.router.encoder_client import EncoderClient, EncoderClientError
from pace.utils.logging import PACE_DEBUG


def _num_tokens(sequences: List[List[int]]) -> int:
    return sum(len(seq) for seq in sequences)


@dataclass
class _Job:
    path: str
    inputs: List[List[int]]
    params: Dict[str, Any]
    key: Hashable
    num_seqs: int
    num_tokens: int
    future: asyncio.Future = field(repr=False)


class EncoderPacker:
    def __init__(
        self,
        client: EncoderClient,
        max_num_seqs: int,
        max_num_tokens: int = 0,
    ):
        self.client = client
        self.max_num_seqs = max(1, int(max_num_seqs))
        self.max_num_tokens = max(0, int(max_num_tokens))
        self.forwards = 0
        self.requests = 0
        self._pending: Deque[_Job] = deque()
        self._inflight: List[_Job] = []
        self._drainer: Optional[asyncio.Task] = None

    def _fits(self, num_seqs: int, num_tokens: int) -> bool:
        if num_seqs > self.max_num_seqs:
            return False
        if self.max_num_tokens and num_tokens > self.max_num_tokens:
            return False
        return True

    def _reject_if_oversized(self, num_seqs: int, num_tokens: int) -> None:
        if not self._fits(num_seqs, num_tokens):
            raise EncoderClientError(
                413,
                f"Request has {num_seqs} sequence(s) / {num_tokens} token(s); "
                f"per-call limits are max_num_seqs={self.max_num_seqs}"
                + (
                    f", max_num_tokens={self.max_num_tokens}"
                    if self.max_num_tokens
                    else ""
                )
                + ". Split it into smaller requests.",
            )

    async def submit(
        self, path: str, inputs: List[List[int]], params: Dict[str, Any]
    ) -> Dict[str, Any]:
        if not inputs:
            raise EncoderClientError(400, "input must contain at least one sequence.")
        if any(not seq for seq in inputs):
            raise EncoderClientError(400, "token-id sequences must be non-empty.")
        num_seqs = len(inputs)
        num_tokens = _num_tokens(inputs)
        self._reject_if_oversized(num_seqs, num_tokens)
        loop = asyncio.get_running_loop()
        job = _Job(
            path=path,
            inputs=inputs,
            params=params,
            key=(path, tuple(sorted(params.items()))),
            num_seqs=num_seqs,
            num_tokens=num_tokens,
            future=loop.create_future(),
        )
        self._pending.append(job)
        if self._drainer is None or self._drainer.done():
            self._drainer = loop.create_task(self._drain())
        return await job.future

    async def close(self) -> None:
        if self._drainer is not None and not self._drainer.done():
            self._drainer.cancel()
        for job in [*self._inflight, *self._pending]:
            if not job.future.done():
                job.future.set_exception(
                    EncoderClientError(503, "The router is shutting down.")
                )
        self._inflight = []
        self._pending.clear()
        await self.client.close()

    def _take_batch(self) -> List[_Job]:
        while self._pending and self._pending[0].future.done():
            self._pending.popleft()
        if not self._pending:
            return []
        first = self._pending.popleft()
        batch = [first]
        num_seqs = first.num_seqs
        num_tokens = first.num_tokens
        # Every queued job has ≥1 seq and ≥1 token; a full first job cannot pack more.
        if num_seqs >= self.max_num_seqs or (
            self.max_num_tokens > 0 and num_tokens >= self.max_num_tokens
        ):
            return batch
        kept: Deque[_Job] = deque()
        while self._pending:
            job = self._pending.popleft()
            if job.future.done():
                continue
            next_seqs = num_seqs + job.num_seqs
            next_tokens = num_tokens + job.num_tokens
            if job.key == first.key and self._fits(next_seqs, next_tokens):
                batch.append(job)
                num_seqs, num_tokens = next_seqs, next_tokens
                if num_seqs >= self.max_num_seqs or (
                    self.max_num_tokens > 0 and num_tokens >= self.max_num_tokens
                ):
                    kept.extend(self._pending)
                    break
            else:
                kept.append(job)
        self._pending = kept
        return batch

    async def _drain(self) -> None:
        while self._pending:
            batch = self._take_batch()
            if batch:
                self._inflight = batch
                try:
                    await self._send(batch)
                finally:
                    self._inflight = []

    async def _send(self, batch: List[_Job]) -> None:
        first = batch[0]
        self.forwards += 1
        self.requests += len(batch)
        try:
            results = await self.client.submit_many(
                first.path, [job.inputs for job in batch], first.params
            )
            error = None
        except EncoderClientError as exc:
            error, results = exc, None
        except Exception as exc:  # noqa: BLE001
            error = EncoderClientError(500, f"Encoder call failed: {exc}")
            results = None

        for i, job in enumerate(batch):
            if job.future.done():
                continue
            if error is not None:
                job.future.set_exception(error)
            else:
                job.future.set_result(results[i])
        if len(batch) > 1:
            PACE_DEBUG(
                f"[ENCODER/{self.client.model}] packed {len(batch)} requests into "
                f"one {first.path} call"
            )
