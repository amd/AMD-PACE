# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-Generated code.
# ******************************************************************************

"""Internal scheduler request, metrics histograms, and HTTP configuration.

OpenAI wire models live under ``completion/``, ``chat_completion/``, and
``responses/``. This module owns the flattened engine ``Request``,
``sampling_to_engine_config``, ``RequestStats``, ``RequestStatus``, and
Prometheus definitions, plus engine URL/session helpers.
"""

import os
import asyncio
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, TypedDict, Union

from prometheus_client import Counter, Gauge, Histogram

from pace.server.utils import UDS_ENGINE_PREFIX

from pace.utils.logging import PACE_WARNING


class TokenStepResult(TypedDict, total=False):
    """Shape yielded by the engine client when logprobs are present.

    ``token_ids`` is always present. ``logprobs`` carries the sampled
    (generated) token logprobs for the step; ``prompt_logprobs`` carries the
    prompt/echo logprobs and appears only on the prefill step when echo is
    requested.
    """

    token_ids: List[int]
    logprobs: dict
    prompt_logprobs: dict


TTFT_BUCKETS = [
    0.1,
    0.2,
    0.25,
    0.3,
    0.4,
    0.5,
    0.75,
    1.0,
    1.5,
    2.0,
    2.5,
    3.0,
    4.0,
    5.0,
    7.5,
    10.0,
    15.0,
    20.0,
    30.0,
    60.0,
]
TPOT_BUCKETS = [
    0.05,
    0.075,
    0.1,
    0.125,
    0.15,
    0.175,
    0.2,
    0.25,
    0.3,
    0.35,
    0.4,
    0.5,
    0.6,
    0.75,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    5.0,
]

ttft_histogram = Histogram(
    "pace_ttft_seconds",
    "Time To First Token (seconds)",
    buckets=TTFT_BUCKETS,
)

tpot_histogram = Histogram(
    "pace_tpot_seconds",
    "Time Per Output Token (seconds)",
    buckets=TPOT_BUCKETS,
)

REQUEST_LATENCY_BUCKETS = [
    0.3,
    0.5,
    0.8,
    1.0,
    1.5,
    2.0,
    2.5,
    5.0,
    10.0,
    15.0,
    20.0,
    30.0,
    60.0,
    120.0,
    240.0,
    480.0,
]

e2e_latency_histogram = Histogram(
    "pace_e2e_request_latency_seconds",
    "End-to-end request latency (seconds)",
    buckets=REQUEST_LATENCY_BUCKETS,
)

queue_time_histogram = Histogram(
    "pace_request_queue_time_seconds",
    "Time spent waiting in queue before processing (seconds)",
    buckets=REQUEST_LATENCY_BUCKETS,
)

prompt_tokens_counter = Counter(
    "pace_prompt_tokens_total",
    "Total prompt tokens processed",
)

generation_tokens_counter = Counter(
    "pace_generation_tokens_total",
    "Total generation tokens produced",
)

requests_total_counter = Counter(
    "pace_requests_total",
    "Total requests by status (completed or error)",
    ["status"],
)

requests_running_gauge = Gauge(
    "pace_requests_running",
    "Number of requests currently being processed",
)

requests_waiting_gauge = Gauge(
    "pace_requests_waiting",
    "Number of requests waiting in queue",
)

prefix_cache_hits_gauge = Gauge(
    "pace_prefix_cache_hits", "Cumulative prefix-cache hits, in cached tokens"
)
prefix_cache_queries_gauge = Gauge(
    "pace_prefix_cache_queries", "Cumulative prefix-cache queries, in queried tokens"
)
prefix_cache_hit_rate_gauge = Gauge(
    "pace_prefix_cache_hit_rate", "Prefix-cache hit rate (cached/queried tokens, 0-1)"
)
kv_cache_usage_gauge = Gauge(
    "pace_kv_cache_usage_perc", "KV-cache pool utilization (0-1)"
)


def update_cache_gauges(cache_stats: Dict[str, Any]) -> None:
    """Refresh prefix-cache/pool Prometheus gauges from an engine cache_stats dict."""
    prefix = cache_stats.get("prefix_cache", {})
    pool = cache_stats.get("pool", {})
    if prefix:
        prefix_cache_hits_gauge.set(prefix.get("prefix_cache_hits", 0))
        prefix_cache_queries_gauge.set(prefix.get("prefix_cache_queries", 0))
        prefix_cache_hit_rate_gauge.set(prefix.get("prefix_cache_hit_rate", 0.0))
    if pool:
        kv_cache_usage_gauge.set(pool.get("utilization_pct", 0.0) / 100.0)


def sampling_to_engine_config(
    *,
    max_tokens: Optional[int] = None,
    min_tokens: Optional[int] = None,
    temperature: Optional[float] = None,
    top_p: Optional[float] = None,
    top_k: Optional[int] = None,
    min_p: Optional[float] = None,
    seed: Optional[int] = None,
    frequency_penalty: Optional[float] = None,
    presence_penalty: Optional[float] = None,
    repetition_penalty: Optional[float] = None,
    ignore_eos: Optional[bool] = None,
    do_sample: Optional[bool] = None,
    logprobs: Optional[int] = None,
    echo: bool = False,
    logit_bias: Optional[Dict[str, float]] = None,
) -> Optional[Dict[str, Any]]:
    """Map OpenAI sampling fields to engine ``SamplingConfig`` kwargs."""
    cfg: Dict[str, Any] = {}

    if max_tokens is not None:
        cfg["max_new_tokens"] = max(max_tokens, 1)
    if min_tokens is not None:
        min_new_tokens = min_tokens
        if "max_new_tokens" in cfg:
            min_new_tokens = min(min_new_tokens, cfg["max_new_tokens"])
        cfg["min_new_tokens"] = min_new_tokens
    if temperature is not None:
        cfg["temperature"] = temperature
    if top_p is not None:
        cfg["top_p"] = top_p
    if top_k is not None:
        cfg["top_k"] = top_k
    if min_p is not None:
        cfg["min_p"] = min_p
    if seed is not None:
        cfg["seed"] = seed
    if frequency_penalty is not None and frequency_penalty != 0.0:
        cfg["frequency_penalty"] = frequency_penalty
    if repetition_penalty is not None:
        cfg["repetition_penalty"] = repetition_penalty
    if ignore_eos is not None:
        cfg["ignore_eos"] = ignore_eos

    if do_sample is not None:
        cfg["do_sample"] = do_sample
    else:
        cfg["do_sample"] = bool(temperature is not None and temperature > 0)

    if logprobs is not None:
        cfg["return_logprobs"] = True
        cfg["logprobs_n"] = logprobs
        if echo:
            cfg["return_input_logprobs"] = True

    if presence_penalty is not None and presence_penalty != 0.0:
        PACE_WARNING(
            "presence_penalty is accepted but has no effect on the PACE engine."
        )
    if logit_bias is not None:
        PACE_WARNING("logit_bias is accepted but has no effect on the PACE engine.")

    return cfg if cfg else None


class RequestStatus(str, Enum):
    """Enum for request status values."""

    QUEUED = "queued"
    PROCESSING = "processing"
    COMPLETED = "completed"
    ERROR = "error"


@dataclass
class RequestStats:
    created_at: float = field(default_factory=time.time)
    finished_at: Optional[float] = None
    generated_tokens_count: int = 0
    input_length: int = 0
    prefill_finished_at: Optional[float] = None
    TTFT: Optional[float] = None
    TPOT: Optional[float] = None
    end_wait_time: Optional[float] = None

    def __getitem__(self, key):
        return getattr(self, key)

    def __setitem__(self, key, value):
        setattr(self, key, value)

    def get(self, key: str, default: Any = None) -> Any:
        """Mimic dict.get(): safely get attribute or default"""
        return getattr(self, key, default)


class Request:
    """Scheduler/engine job: prompt tokens, sampling config, and runtime state."""

    def __init__(
        self,
        *,
        prompt: List[int],
        token_queue: asyncio.Queue,
        engine_gen_config: Optional[Dict[str, Any]] = None,
        max_tokens: Optional[int] = None,
        stop: Optional[Union[str, List[str]]] = None,
        mlperf_mode: bool = False,
        echo: bool = False,
        suffix: Optional[str] = None,
        prompt_index: int = 0,
        group_id: Optional[str] = None,
    ):
        self.prompt: List[int] = list(prompt)
        self.request_id: str = str(uuid.uuid4())
        self.token_queue: asyncio.Queue = token_queue
        self.status: RequestStatus = RequestStatus.QUEUED
        self.assigned_engine_index: int = 0
        self.assigned_engine_url: Optional[str] = None
        self.response_queue: asyncio.Queue = asyncio.Queue()
        self.batch_submit_time: Optional[float] = None
        self.priority: str = "normal"
        self.req_stats = RequestStats()

        self.prompt_index: int = prompt_index
        self.group_id: Optional[str] = group_id
        self.engine_gen_config = engine_gen_config
        self.max_tokens = max_tokens
        self.mlperf_mode = mlperf_mode
        self.echo = echo
        self.suffix = suffix
        self.finish_reason: str = "stop"

        if isinstance(stop, str):
            self.stop_strings: List[str] = [stop]
        elif isinstance(stop, list):
            self.stop_strings = list(stop)
        else:
            self.stop_strings = []


class HTTPConfig:
    """HTTP timeout configuration for engine requests.

    Defaults optimized for LLM inference: total=300s, connect/sock_connect/sock_read=30s.
    Override via HTTP_TIMEOUT_* environment variables.
    """

    def __init__(self):
        self.total = float(os.environ.get("HTTP_TIMEOUT_TOTAL", "300"))
        self.connect = float(os.environ.get("HTTP_TIMEOUT_CONNECT", "30"))
        self.sock_connect = float(os.environ.get("HTTP_TIMEOUT_SOCK_CONNECT", "30"))
        self.sock_read = float(os.environ.get("HTTP_TIMEOUT_SOCK_READ", "30"))

        for name, value in vars(self).items():
            if value <= 0:
                raise ValueError(f"{name} timeout must be positive, got {value}")


http_config = HTTPConfig()


def engine_uds(engine_url: str) -> Optional[str]:
    """Socket path of a ``unix:<path>`` engine address, or None for HTTP."""
    if engine_url.startswith(UDS_ENGINE_PREFIX):
        return engine_url[len(UDS_ENGINE_PREFIX) :]
    return None


def engine_request_url(engine_url: str, path: str) -> str:
    """URL for one call into an engine addressed as ``http://...`` or ``unix:<path>``.

    aiohttp wants a valid URL even over a Unix socket; the connector picks the
    socket, so a placeholder host stands in.
    """
    if engine_uds(engine_url) is not None:
        return f"http://localhost{path}"
    return f"{engine_url.rstrip('/')}{path}"


def engine_session(engine_url: str, **kwargs):
    """aiohttp session that reaches ``engine_url`` over TCP or its Unix socket.

    Must be called from a running event loop. A session only ever talks to the
    one engine it was built for.
    """
    import aiohttp

    uds = engine_uds(engine_url)
    if uds is not None:
        kwargs["connector"] = aiohttp.UnixConnector(path=uds)
    return aiohttp.ClientSession(**kwargs)
