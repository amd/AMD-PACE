# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

import contextvars
import copy as _copy
import json as _json
import re as _re
import time

from pace_agent.watchdog import beat

# (seed, temperature). None keeps the value configured on the client.
_SAMPLING = contextvars.ContextVar("pace_agent_llm_sampling", default=None)


class sampling:
    """Use this seed and temperature for LLM calls on this thread until the block ends.

    A ``None`` field keeps the client's configured value. TAU-Bench sets a distinct seed
    per trial and samples the customer separately from the agent's temperature.
    """

    def __init__(self, seed=None, temperature=None):
        self._over = (seed, temperature)
        self._token = None

    def __enter__(self):
        self._token = _SAMPLING.set(self._over)
        return self

    def __exit__(self, exc_type, exc, tb):
        _SAMPLING.reset(self._token)
        return False


def _effective_sampling(seed, temperature):
    over = _SAMPLING.get()
    if not over:
        return seed, temperature
    oseed, otemp = over
    return (seed if oseed is None else oseed, temperature if otemp is None else otemp)


def _get(obj, key):
    """Read `key` from an SDK model (attribute) or a plain dict; None if absent."""
    if obj is None:
        return None
    return obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)


def _usage(prompt=None, completion=None, cached=None, reasoning=None):
    """Normalized token accounting shared by both API surfaces (None = not reported)."""
    return {
        "prompt": prompt,
        "completion": completion,
        "cached": cached,  # input tokens served from the prefix cache
        "reasoning": reasoning,  # output tokens spent "thinking"
    }


_INLINE_TOOL_CALL_RE = _re.compile(
    r"<\|tool_call_begin\|>(?P<id>.*?)<\|tool_call_argument_begin\|>"
    r"(?P<args>.*?)<\|tool_call_end\|>",
    _re.DOTALL,
)
_INLINE_TOOL_SECTION_RE = _re.compile(
    r"<\|tool_calls_section_begin\|>.*?<\|tool_calls_section_end\|>", _re.DOTALL
)


def _parse_inline_tool_calls(content):
    """Recover tool calls that a model emitted as SPECIAL TOKENS in the message *content*
    instead of the structured ``tool_calls`` field. Some OpenAI-compatible gateways (e.g.
    Moonshot/Kimi models) return, as plain content::

        <|tool_calls_section_begin|><|tool_call_begin|>functions.NAME:IDX
        <|tool_call_argument_begin|>{...json...}<|tool_call_end|><|tool_calls_section_end|>

    Without this, an agent loop sees no tool_calls and leaks the raw tokens as a final answer.
    Returns ``(calls, cleaned_content)``; ``calls`` is ``[]`` (and content is unchanged) when
    there are no such tokens."""
    if not content or "<|tool_call_begin|>" not in content:
        return [], content
    calls = []
    for raw in _INLINE_TOOL_CALL_RE.finditer(content):
        token_id = (raw.group("id") or "").strip()
        args = (raw.group("args") or "").strip()
        # token_id looks like "functions.browse_web:8" -> tool name "browse_web"
        name = token_id.split(".", 1)[1] if "." in token_id else token_id
        name = name.split(":", 1)[0].strip()
        if not name:
            continue
        calls.append(
            {
                "id": "call_"
                + _re.sub(r"[^0-9A-Za-z_]", "_", token_id or str(len(calls))),
                "name": name,
                "arguments": args or "{}",
            }
        )
    if not calls:
        return [], content
    cleaned = _INLINE_TOOL_SECTION_RE.sub("", content).strip() or None
    return calls, cleaned


def _add_tool_call_delta(calls, delta):
    """Fold one streamed tool-call delta into ``calls`` (index -> ``{"id", "name",
    "arguments"}``, the shape ``_parse_tools`` returns): the id and the name arrive once, the
    arguments as string fragments in order."""
    index = _get(delta, "index")
    call = calls.setdefault(
        len(calls) if index is None else index,
        {"id": None, "name": "", "arguments": ""},
    )
    if _get(delta, "id"):
        call["id"] = _get(delta, "id")
    fn = _get(delta, "function")
    call["name"] += _get(fn, "name") or ""
    call["arguments"] += _get(fn, "arguments") or ""


def _json_object(raw):
    """Parse a tool-call ``arguments`` payload into a dict (Anthropic wants an object)."""
    if isinstance(raw, dict):
        return raw
    try:
        parsed = _json.loads(raw or "{}")
    except (TypeError, ValueError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _unsupported(e):
    """True when the /responses ROUTE itself is not served (so we fall back to /chat).
    Narrow by design: a per-parameter 400 must NOT count. We treat as route-unsupported a
    404, the gateway's explicit api_not_supported signal, and the Azure/OpenAI gateway 400
    that reports the Responses API is not enabled for the negotiated api-version (e.g.
    "Responses API is enabled only for api-version 2025-03-01-preview and later") — on such a
    gateway the route is effectively unavailable, so /chat/completions is the right fallback.
    Also covers the AMD-style gateway that reports no Responses deployment at all
    (``Deployment of "v1" for "Responses" is not found!``).
    """
    if getattr(e, "status_code", None) == 404:
        return True
    msg = str(getattr(e, "message", "") or e).lower()
    return (
        "api_not_supported" in msg
        or "requested api is currently not supported" in msg
        or "responses api is enabled only for api-version" in msg
        or "responses api is not enabled" in msg
        or "responses api is not supported" in msg
        # gateway routes the model but has no Responses deployment behind it
        or ('for "responses" is not found' in msg)
        or ("responses" in msg and "deployment" in msg and "not found" in msg)
    )


def _sanitize_model_text(text):
    """Collapse a provider *refusal* payload that leaked into the ``content`` field.

    Some gateways, when the upstream model issues an Anthropic safety refusal, place the
    raw provider message object (e.g. ``{"stop_reason": "refusal", "content": [], ...}``)
    verbatim into the OpenAI-shaped ``content`` string. Returned as-is it pollutes the
    agent's final answer and the recorded trajectory, so detect that specific shape and
    collapse it to an empty string — a refusal carries no usable answer. Any other content
    (including ordinary JSON answers) is returned untouched."""
    if not isinstance(text, str):
        return text
    s = text.strip()
    if not (s.startswith("{") and "refusal" in s):
        return text
    try:
        obj = _json.loads(s)
    except (ValueError, TypeError):
        return text
    if not isinstance(obj, dict):
        return text
    details = obj.get("stop_details")
    is_refusal = obj.get("stop_reason") == "refusal" or (
        isinstance(details, dict) and details.get("type") == "refusal"
    )
    return "" if is_refusal else text


def _is_transient_upstream(e) -> bool:
    """True for gateway errors worth retrying: the usual retryable HTTP statuses, an
    unknown status (network/timeout), *and* a 404 that carries the gateway's transient
    ``upstream_error`` / ``api_not_supported`` signal.

    The last case matters for the AMD gateway: a valid chat model intermittently 404s with
    ``api_not_supported`` under load, and a single such drop otherwise aborts the whole
    task. It is only ever consulted on the /chat surface (see callers), where the route is
    already known to exist, so retrying a transient 404 there cannot mask a genuinely
    missing model — the fail-fast preflight catches that up front."""
    status = getattr(e, "status_code", None)
    if status in (408, 409, 429, 500, 502, 503, 504) or status is None:
        return True
    if status == 404:
        msg = str(getattr(e, "message", "") or e).lower()
        return (
            "api_not_supported" in msg
            or "upstream_error" in msg
            or "requested api is currently not supported" in msg
        )
    return False


class _Api:
    """One LLM API surface. Owns its OpenAI client (built once here, reused for every call).

    Subclasses build the request in their native shape (`_create`) and parse `(text, usage)`
    back (`_parse`); `call()` adds a param-compat retry: if the model rejects `temperature`
    (reasoning models do), drop it and retry, remembering the fix. Instantiated lazily by
    LLMClient on the first real call, so `openai` stays optional for replay/bench clients.
    """

    kind = "?"
    # extra request-body fields merged into every call, e.g. ``chat_template_kwargs`` for a
    # served chat template; set by LLMClient from the config's ``extra_body``
    extra_body = None

    def __init__(
        self,
        endpoint,
        model,
        temperature,
        seed,
        max_tokens,
        api_key,
        headers,
        api_version=None,
    ):
        from openai import OpenAI

        base = endpoint.rstrip("/")
        query = None
        if api_version:
            # Azure-style gateway (e.g. an Azure OpenAI deployment): the endpoint already points at
            # the deployment path and the API version travels as the `api-version` query param,
            # so we must NOT append the plain-OpenAI `/v1` route segment.
            query = {"api-version": api_version}
        elif not base.endswith("/v1"):
            base += "/v1"
        self.client = OpenAI(
            base_url=base,
            api_key=api_key,
            default_headers=headers,
            default_query=query,
            timeout=120,
        )
        self.model = model
        self.temperature = temperature
        self.seed = seed
        self.max_tokens = max_tokens
        self._send_temp = True  # send `temperature` until the model rejects it

    def call(self, messages):
        # relax-and-retry: on a 400 that names an unsupported param, learn the fix and retry.
        # `_relax` only returns True when it changed state (monotonic flags) -> loop terminates.
        while True:
            try:
                return self._parse(self._create(messages))
            except Exception as e:  # noqa: BLE001
                if self._relax(e):
                    continue
                raise

    def _relax(self, e):
        if (
            getattr(e, "status_code", None) == 400
            and self._send_temp
            and "temperature" in str(getattr(e, "message", "") or e).lower()
        ):
            self._send_temp = False  # reasoning models reject a non-default temperature
            return True
        return False

    def _create(self, messages):
        raise NotImplementedError

    def _parse(self, r):
        raise NotImplementedError


class _ChatApi(_Api):
    """OpenAI /chat/completions — the universal path; consumes chat messages as-is."""

    kind = "chat"

    def __init__(self, *args):
        super().__init__(*args)
        self._max_key = "max_tokens"  # reasoning models want "max_completion_tokens"

    def _create(self, messages):
        seed, temperature = _effective_sampling(self.seed, self.temperature)
        kw = {
            "model": self.model,
            "messages": messages,
            "seed": seed,
            self._max_key: self.max_tokens,
            "tool_choice": "none",
        }
        if self._send_temp:
            kw["temperature"] = temperature
        if self.extra_body:
            kw["extra_body"] = self.extra_body
        return self.client.chat.completions.create(**kw)

    def _parse(self, r):
        m = r.choices[0].message
        text = m.content or getattr(m, "reasoning_content", "") or ""
        return _sanitize_model_text(text), self._usage_of(getattr(r, "usage", None))

    def _relax(self, e):
        if (
            getattr(e, "status_code", None) == 400
            and self._max_key == "max_tokens"
            and "max_completion_tokens" in str(getattr(e, "message", "") or e).lower()
        ):
            self._max_key = "max_completion_tokens"
            return True
        return super()._relax(e)

    def call_tools(self, messages, tools, tool_choice):
        """Tool-calling turn: like ``call`` but advertises ``tools`` and returns the full
        assistant message (content + any tool_calls) in a backend-agnostic normalized shape.
        Shares the same relax-and-retry as ``call``."""
        while True:
            try:
                return self._parse_tools(
                    self._create_tools(messages, tools, tool_choice)
                )
            except Exception as e:  # noqa: BLE001
                if self._relax(e):
                    continue
                raise

    def _create_tools(self, messages, tools, tool_choice):
        seed, temperature = _effective_sampling(self.seed, self.temperature)
        kw = {
            "model": self.model,
            "messages": messages,
            "seed": seed,
            self._max_key: self.max_tokens,
        }
        if self._send_temp:
            kw["temperature"] = temperature
        if tools:
            kw["tools"] = tools
            kw["tool_choice"] = tool_choice
        if self.extra_body:
            kw["extra_body"] = self.extra_body
        return self.client.chat.completions.create(**kw)

    def stream(self, messages, max_tokens=None, min_tokens=None, **request):
        """One streamed /chat/completions turn, timed client-side: time to the first
        generated token (queueing + prefill), total latency, and the usage the server
        reports. ``min_tokens`` (with ``max_tokens``) pins the decode length so two
        platforms generate the same amount of work. ``request`` may override ``tools``,
        ``tool_choice``, ``temperature``, ``seed`` and ``extra_body`` for this call. Relaxes
        the same rejected params as ``call``, plus ``stream_options`` and ``min_tokens``
        for servers without them."""
        while True:
            try:
                return self._stream_once(messages, max_tokens, min_tokens, request)
            except Exception as e:  # noqa: BLE001
                if self._relax_stream(e):
                    continue
                raise

    def _stream_once(self, messages, max_tokens, min_tokens, request):
        tools = request.get("tools")
        seed, temperature = request.get("seed"), request.get("temperature")
        cap = max_tokens or self.max_tokens
        floor = getattr(self, "_min_cap", None)
        if floor and cap and cap < floor:
            cap = floor
        kw = {
            "model": self.model,
            "messages": messages,
            "seed": self.seed if seed is None else seed,
            self._max_key: cap,
            "tool_choice": (request.get("tool_choice") or "auto") if tools else "none",
            "stream": True,
        }
        if tools:
            kw["tools"] = tools
        if getattr(self, "_stream_usage", True):
            kw["stream_options"] = {"include_usage": True}
        if self._send_temp:
            kw["temperature"] = self.temperature if temperature is None else temperature
        extra = request.get("extra_body")
        body = dict((self.extra_body if extra is None else extra) or {})
        if min_tokens and getattr(self, "_send_min", True):
            body["min_tokens"] = min_tokens
        if body:
            kw["extra_body"] = body
        t0 = time.perf_counter()
        first, content, thought, usage, chunks = None, [], [], None, 0
        calls = {}  # streamed tool calls by index, assembled from their deltas
        for chunk in self.client.chat.completions.create(**kw):
            usage = getattr(chunk, "usage", None) or usage
            for choice in getattr(chunk, "choices", None) or []:
                delta = getattr(choice, "delta", None)
                if delta is None:
                    continue
                piece = getattr(delta, "content", None) or ""
                reason = getattr(delta, "reasoning_content", None) or ""
                tool_deltas = getattr(delta, "tool_calls", None) or []
                if piece or reason or tool_deltas:
                    if first is None:
                        first = time.perf_counter()
                    chunks += 1
                content.append(piece)
                thought.append(reason)
                for tool_delta in tool_deltas:
                    _add_tool_call_delta(calls, tool_delta)
        end = time.perf_counter()
        tool_calls = [calls[i] for i in sorted(calls)]
        if tools:
            # the shape `chat` records for a tool-calling turn (see _parse_tools)
            text = "".join(content)
            if not tool_calls:
                tool_calls, text = _parse_inline_tool_calls(text)
        else:
            text = "".join(content) or "".join(thought)
        if not tool_calls:
            text = _sanitize_model_text(text)
        return {
            "text": text or "",
            "tool_calls": tool_calls,
            "usage": self._usage_of(usage),
            "ttft_s": (first - t0) if first is not None else None,
            "latency_s": end - t0,
            "chunks": chunks,
        }

    def _relax_stream(self, e):
        msg = str(getattr(e, "message", "") or e).lower()
        if getattr(e, "status_code", None) == 400:
            if getattr(self, "_stream_usage", True) and "stream_options" in msg:
                self._stream_usage = False
                return True
            if getattr(self, "_send_min", True) and "min_tokens" in msg:
                self._send_min = False
                return True
            # an output cap below the server's minimum (Azure: "Invalid 'max_output_tokens':
            # ... Expected a value >= 16"): raise later caps to that minimum
            floor = _re.search(r"tokens.*below minimum.*>=\s*(\d+)", msg)
            if floor and int(floor.group(1)) > (getattr(self, "_min_cap", None) or 0):
                self._min_cap = int(floor.group(1))
                return True
        return self._relax(e)

    def _parse_tools(self, r):
        m = r.choices[0].message
        calls = [
            {
                "id": getattr(c, "id", None),
                "name": c.function.name,
                "arguments": c.function.arguments,
            }
            for c in (getattr(m, "tool_calls", None) or [])
        ]
        content = m.content
        if not calls:
            # some gateways surface tool calls as special tokens in the content rather than
            # the structured field — recover them so they aren't leaked as a final answer.
            inline, content = _parse_inline_tool_calls(content)
            if inline:
                calls = inline
            else:
                # no tool calls: a bare refusal payload would otherwise become the answer.
                content = _sanitize_model_text(content)
        msg = {"content": content, "tool_calls": calls}
        return msg, self._usage_of(getattr(r, "usage", None))

    @staticmethod
    def _usage_of(u):
        return _usage(
            prompt=_get(u, "prompt_tokens"),
            completion=_get(u, "completion_tokens"),
            cached=_get(_get(u, "prompt_tokens_details"), "cached_tokens"),
            reasoning=_get(_get(u, "completion_tokens_details"), "reasoning_tokens"),
        )


class _ResponsesApi(_Api):
    """OpenAI /responses — richer usage (cached prefix + reasoning tokens); rewrites messages
    into the Responses `input` shape."""

    kind = "responses"

    def _create(self, messages):
        # Pinned OpenAI SDK responses.create rejects seed with TypeError.
        _, temperature = _effective_sampling(self.seed, self.temperature)
        kw = {
            "model": self.model,
            "input": self._to_input(messages),
            "max_output_tokens": self.max_tokens,
            "tool_choice": "none",
        }
        if self._send_temp:
            kw["temperature"] = temperature
        if self.extra_body:
            kw["extra_body"] = self.extra_body
        return self.client.responses.create(**kw)

    def _parse(self, r):
        return _sanitize_model_text(self._text(r)), self._usage_of(
            getattr(r, "usage", None)
        )

    def call_stateful(self, new_messages, previous_response_id):
        """Server-side threaded turn: send only the new input with store=true and (after the
        first turn) previous_response_id. Returns (text, usage, response_id)."""
        while True:
            try:
                kw = {
                    "model": self.model,
                    "input": self._to_input(new_messages),
                    "max_output_tokens": self.max_tokens,
                    "store": True,
                    "tool_choice": "none",
                }
                if previous_response_id:
                    kw["previous_response_id"] = previous_response_id
                _, temperature = _effective_sampling(self.seed, self.temperature)
                if self._send_temp:
                    kw["temperature"] = temperature
                if self.extra_body:
                    kw["extra_body"] = self.extra_body
                r = self.client.responses.create(**kw)
                return (
                    self._text(r),
                    self._usage_of(getattr(r, "usage", None)),
                    getattr(r, "id", None),
                )
            except Exception as e:  # noqa: BLE001
                if self._relax(e):
                    continue
                raise

    def ping(self):
        """One-shot capability check: does this endpoint actually serve /responses?"""
        try:
            self.client.responses.create(
                model=self.model,
                input="ping",
                max_output_tokens=16,
                tool_choice="none",
            )
            return True
        except (
            Exception
        ) as e:  # noqa: BLE001 - a non-route error still means the route exists
            return not _unsupported(e)

    @staticmethod
    def _to_input(messages):
        # string content passes straight through; only list content (multimodal) is rewritten
        # into input_text / input_image parts.
        def part(p):
            if not isinstance(p, dict):
                return {"type": "input_text", "text": str(p)}
            if p.get("type") == "text":
                return {"type": "input_text", "text": p.get("text", "")}
            if p.get("type") == "image_url":
                u = p.get("image_url")
                return {
                    "type": "input_image",
                    "image_url": u.get("url") if isinstance(u, dict) else u,
                }
            return p

        out = []
        for m in messages:
            c = m.get("content", "")
            out.append(
                {
                    "role": m.get("role", "user"),
                    "content": [part(p) for p in c] if isinstance(c, list) else c,
                }
            )
        return out

    @staticmethod
    def _text(r):
        txt = getattr(r, "output_text", None)
        if txt:
            return txt
        chunks = []
        for item in getattr(r, "output", None) or []:
            if _get(item, "type") != "message":
                continue
            for p in _get(item, "content") or []:
                if _get(p, "type") in ("output_text", "text"):
                    chunks.append(_get(p, "text") or "")
        return "".join(chunks)

    @staticmethod
    def _usage_of(u):
        return _usage(
            prompt=_get(u, "input_tokens"),
            completion=_get(u, "output_tokens"),
            cached=_get(_get(u, "input_tokens_details"), "cached_tokens"),
            reasoning=_get(_get(u, "output_tokens_details"), "reasoning_tokens"),
        )


def _content_text(content):
    """Flatten OpenAI-style message content (str or list of parts) to plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(
            p.get("text", "") if isinstance(p, dict) and p.get("type") == "text" else ""
            for p in content
        ).strip()
    return str(content or "")


def _anthropic_content(content):
    """Message content with OpenAI ``image_url`` blocks rewritten as Anthropic ``image`` blocks.

    Callers that speak the OpenAI dialect (the GAIA vision/video adapters) send data-URI or
    http(s) ``image_url`` parts; the Messages API rejects them. Anything else, including
    blocks that are already Anthropic-shaped, passes through unchanged.
    """
    if not isinstance(content, list):
        return content
    out = []
    for block in content:
        if not (isinstance(block, dict) and block.get("type") == "image_url"):
            out.append(block)
            continue
        ref = block.get("image_url")
        url = (ref.get("url") if isinstance(ref, dict) else ref) or ""
        match = _re.match(r"data:([^;,]+)?(;base64)?,(.*)$", url, _re.DOTALL)
        if match and match.group(2):
            source = {
                "type": "base64",
                "media_type": match.group(1) or "image/png",
                "data": match.group(3),
            }
        else:
            source = {"type": "url", "url": url}
        out.append({"type": "image", "source": source})
    return out


class _AnthropicApi(_Api):
    """Anthropic Messages API (POST /v1/messages) via the `anthropic` SDK — the transport
    for Claude models. Differences from the OpenAI surface: `max_tokens` is required (not
    `max_completion_tokens`), system prompts are a top-level `system` param (not a message),
    the reply `content` is a list of blocks, and usage reports input/output (+ cache-read,
    thinking) tokens. Built lazily by LLMClient so `anthropic` stays an optional dependency.
    """

    kind = "anthropic"

    def __init__(
        self,
        endpoint,
        model,
        temperature,
        seed,
        max_tokens,
        api_key,
        headers,
        api_version=None,
    ):
        import anthropic

        base = endpoint.rstrip("/")
        if base.endswith("/v1"):  # the SDK appends /v1/messages itself
            base = base[:-3].rstrip("/")
        self.client = anthropic.Anthropic(
            base_url=base or None,
            api_key=api_key
            or "dummy",  # real auth is a header (e.g. gateway subscription)
            default_headers=headers,
            default_query={"api-version": api_version} if api_version else None,
            timeout=120,
        )
        self.model = model
        self.temperature = temperature
        self.seed = seed  # unused by Anthropic; kept for constructor parity
        self.max_tokens = max_tokens
        self._send_temp = True

    @staticmethod
    def _split(messages):
        """Lift system messages to Anthropic's top-level `system`; keep user/assistant turns."""
        system, convo = [], []
        for m in messages:
            role = m.get("role", "user")
            if role == "system":
                system.append(_content_text(m.get("content", "")))
            else:
                convo.append(
                    {"role": role, "content": _anthropic_content(m.get("content", ""))}
                )
        return ("\n\n".join(s for s in system if s) or None), convo

    def _create(self, messages):
        system, convo = self._split(messages)
        _, temperature = _effective_sampling(self.seed, self.temperature)
        kw = {"model": self.model, "max_tokens": self.max_tokens, "messages": convo}
        if system:
            kw["system"] = system
        if self._send_temp:
            kw["temperature"] = temperature
        return self.client.messages.create(**kw)

    def _parse(self, r):
        text = "".join(
            getattr(b, "text", "") or ""
            for b in (getattr(r, "content", None) or [])
            if getattr(b, "type", None) == "text"
        )
        return text, self._usage_of(getattr(r, "usage", None))

    # -- tool calling -------------------------------------------------------
    # PACE Agent agents speak the OpenAI tool dialect (flat `tools` schemas, a
    # `role: "tool"` result message). Anthropic instead nests tool activity in
    # content blocks, so translate both directions here rather than making a
    # native Messages endpoint look like /chat/completions.

    def call_tools(self, messages, tools, tool_choice):
        """Tool-calling turn against /v1/messages, in the normalized PACE Agent shape."""
        while True:
            try:
                return self._parse_tools(
                    self._create_tools(messages, tools, tool_choice)
                )
            except Exception as e:  # noqa: BLE001
                if self._relax(e):
                    continue
                raise

    @staticmethod
    def _tool_schemas(tools):
        """OpenAI ``{"function": {...}}`` schemas -> Anthropic ``input_schema`` schemas."""
        out = []
        for tool in tools or []:
            fn = tool.get("function", tool) if isinstance(tool, dict) else tool
            if not isinstance(fn, dict) or not fn.get("name"):
                continue
            schema = {"name": fn["name"], "input_schema": fn.get("parameters") or {}}
            if fn.get("description"):
                schema["description"] = fn["description"]
            out.append(schema)
        return out

    @staticmethod
    def _tool_choice(choice):
        """OpenAI tool_choice -> Anthropic tool_choice (None means "send no choice")."""
        if isinstance(choice, dict):
            name = (choice.get("function") or {}).get("name") or choice.get("name")
            return {"type": "tool", "name": name} if name else {"type": "auto"}
        if choice == "none":
            return {"type": "none"}
        if choice == "required":
            return {"type": "any"}
        return {"type": "auto"}

    @classmethod
    def _split_tool_messages(cls, messages):
        """Convert an OpenAI-shaped history into ``(system, anthropic_messages)``.

        Assistant ``tool_calls`` become ``tool_use`` blocks and ``role: "tool"``
        messages become ``tool_result`` blocks. Anthropic requires every
        ``tool_use`` in one assistant turn to be answered by ``tool_result``
        blocks in a *single* following user message, so consecutive tool results
        are merged instead of emitted as one message each.
        """
        system, convo = [], []
        for message in messages:
            role = message.get("role", "user")
            if role == "system":
                system.append(_content_text(message.get("content", "")))
                continue
            if role == "tool":
                block = {
                    "type": "tool_result",
                    "tool_use_id": message.get("tool_call_id"),
                    "content": _content_text(message.get("content", "")) or "",
                }
                # Append to the open tool-result turn when there is one.
                if (
                    convo
                    and convo[-1]["role"] == "user"
                    and isinstance(convo[-1]["content"], list)
                    and convo[-1]["content"]
                    and convo[-1]["content"][0].get("type") == "tool_result"
                ):
                    convo[-1]["content"].append(block)
                else:
                    convo.append({"role": "user", "content": [block]})
                continue
            if role == "assistant" and message.get("tool_calls"):
                blocks = []
                text = _content_text(message.get("content", ""))
                if text:
                    blocks.append({"type": "text", "text": text})
                for call in message["tool_calls"]:
                    fn = call.get("function") or call
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": call.get("id"),
                            "name": fn.get("name"),
                            "input": _json_object(fn.get("arguments")),
                        }
                    )
                convo.append({"role": "assistant", "content": blocks})
                continue
            convo.append(
                {
                    "role": role,
                    "content": _anthropic_content(message.get("content", "")),
                }
            )
        return ("\n\n".join(s for s in system if s) or None), convo

    def _create_tools(self, messages, tools, tool_choice):
        system, convo = self._split_tool_messages(messages)
        _, temperature = _effective_sampling(self.seed, self.temperature)
        kw = {"model": self.model, "max_tokens": self.max_tokens, "messages": convo}
        if system:
            kw["system"] = system
        if self._send_temp:
            kw["temperature"] = temperature
        schemas = self._tool_schemas(tools)
        if schemas:
            kw["tools"] = schemas
            kw["tool_choice"] = self._tool_choice(tool_choice)
        return self.client.messages.create(**kw)

    def _parse_tools(self, r):
        text_parts, calls = [], []
        for block in getattr(r, "content", None) or []:
            kind = getattr(block, "type", None)
            if kind == "text":
                text_parts.append(getattr(block, "text", "") or "")
            elif kind == "tool_use":
                calls.append(
                    {
                        "id": getattr(block, "id", None),
                        "name": getattr(block, "name", None),
                        # PACE Agent agents parse `arguments` as a JSON string.
                        "arguments": _json.dumps(getattr(block, "input", None) or {}),
                    }
                )
        content = "".join(text_parts) or None
        if not calls:
            content = _sanitize_model_text(content)
        return {"content": content, "tool_calls": calls}, self._usage_of(
            getattr(r, "usage", None)
        )

    @staticmethod
    def _usage_of(u):
        return _usage(
            prompt=_get(u, "input_tokens"),
            completion=_get(u, "output_tokens"),
            cached=_get(u, "cache_read_input_tokens"),
            reasoning=_get(_get(u, "output_tokens_details"), "thinking_tokens"),
        )


def _key_from_env(spec):
    """Resolve an API key from ``api_key_env``: one name, a list, or a comma-separated list.

    The first non-empty variable wins, so one config can serve a gateway and a local
    endpoint that spell the key differently. Returns ``(key, var_name)``; the name lets
    :meth:`LLMClient.from_config` decide whether this endpoint wants a gateway header.
    """
    import os

    if not spec:
        return None, None
    names = spec if isinstance(spec, (list, tuple)) else str(spec).split(",")
    for name in names:
        name = str(name).strip()
        if not name:
            continue
        val = os.environ.get(name)
        if val:
            return val, name
    return None, None


def _gateway_header(spec, key, key_var):
    """The extra auth header to send, or None.

    ``subscription_header`` is either a header name (always sent alongside the key) or a
    ``{api_key_env_name: header}`` map, which sends the header only when the key came from
    that variable — so one config can hit a gateway that needs it and a local endpoint
    that does not.
    """
    if not spec or not key:
        return None
    if isinstance(spec, dict):
        header = spec.get(key_var)
        return {header: key} if header else None
    return {spec: key}


class LLMClient:
    def __init__(
        self,
        endpoint,
        model,
        temperature=0.0,
        seed=0,
        max_tokens=1024,
        api_key="none",
        headers=None,
        api_version=None,
    ):
        self.endpoint = endpoint
        self.model = model
        self.temperature = temperature
        self.seed = seed
        self.max_tokens = max_tokens
        self.api_key = api_key or "none"  # Bearer token (OpenAI-compatible)
        self.headers = headers or None  # extra headers (e.g. gateway subscription key)
        self.api_version = (
            api_version or None
        )  # Azure-style gateway `api-version` query param
        self.api = None  # pinned surface "chat" | "responses"; None = infer
        self.vision = False  # backend can accept images (set via from_config)
        self.image_format = "openai"  # openai (vLLM) | anthropic (Claude)
        self.reasoning = None  # gpt-oss harmony reasoning effort: low|medium|high
        self.no_tools = (
            False  # closed-book: never advertise tools to the model (chat())
        )
        self.extra_body = None  # extra request-body fields (e.g. chat_template_kwargs)
        self._tape = None  # list of recorded responses (replay) or sink (record)
        self._pos = 0
        self._recording = False
        # opt-in request log (profile --trace): one entry per recorded response, so a trace
        # can re-send the exact requests to another platform. Off for `profile`.
        self._capture_requests = False
        self._requests = None
        self._request_logs = []  # [(tape, requests)] — one pair per recorded run
        self._api = None  # backend, selected + built once on first real call
        self._chat_apis = (
            {}
        )  # (target, model) -> lazily built backend; see _chat_backend()
        self._targets = {}  # name -> (endpoint, api_key, headers); see add_target()
        self._responses_ok = True  # False once /responses is probed and unsupported
        self.calls = []  # per-call timings
        self.prompt_tokens = []
        self.completion_tokens = []
        self.cached_tokens = []
        self.reasoning_tokens = []
        self._history = (
            []
        )  # client-owned conversation (B6): the agent sends only new turns
        self._prev_response_id = None  # /responses server-side thread id
        self._store_ok = True  # server-side storage available (learned on first use)

    @classmethod
    def from_config(cls, llm):
        """Build from a cfg.llm dict. Secrets come from the environment, never the config file:
        `api_key_env` names the env var holding the key (or a list/comma-separated list of
        candidate names, first non-empty wins); `subscription_header` (optional) sends that
        same key as a custom header, either always (a header name) or only for a given
        key variable (a `{api_key_env_name: header}` map).
        """
        llm = llm or {}
        key, key_var = _key_from_env(llm.get("api_key_env"))
        key = key or llm.get(
            "api_key"
        )  # direct value fallback (discouraged; prefer env)
        headers = _gateway_header(llm.get("subscription_header"), key, key_var)
        c = cls(
            endpoint=llm.get("endpoint", "http://localhost:8000"),
            model=llm.get("model", ""),
            temperature=llm.get("temperature", 0.0),
            seed=llm.get("seed", 0),
            max_tokens=llm.get("max_tokens", 2048),
            api_key=key or "none",
            headers=headers,
            api_version=llm.get("api_version"),
        )
        c.api = llm.get("api") or None
        c.vision = bool(llm.get("vision", False))
        c.image_format = llm.get("image_format", "openai")  # "anthropic" for Claude
        c.reasoning = llm.get("reasoning")  # gpt-oss reasoning effort (opt-in)
        c.no_tools = bool(llm.get("no_tools", False))  # closed-book mode (opt-in)
        c.extra_body = llm.get("extra_body") or None
        return c

    def image_content(self, b64, media_type="image/png"):
        """A single image block in the backend's expected shape. Default is OpenAI `image_url`
        (vLLM, gpt-5.x, Llama-4); Claude needs the Anthropic `image`/`source`
        block (set `image_format: "anthropic"`)."""
        if self.image_format == "anthropic":
            return {
                "type": "image",
                "source": {"type": "base64", "media_type": media_type, "data": b64},
            }
        return {
            "type": "image_url",
            "image_url": {"url": f"data:{media_type};base64,{b64}"},
        }

    def record_into(self, tape):
        self._tape, self._recording, self._pos = tape, True, 0
        # always drop the previous log: after capture_requests(False) the old _requests
        # would still be live and _log_request would append this run to the last trace
        self._requests = None
        if self._capture_requests:
            self._requests = []
            self._request_logs.append((tape, self._requests))

    def replay_from(self, tape):
        self._tape, self._recording, self._pos = list(tape), False, 0

    def capture_requests(self, enabled=True):
        """Also log each live call's request (messages, sampling params, usage, latency)
        alongside its recorded response, from the next ``record_into`` on. A trace that
        carries them can re-time the model on another platform (``pace-agent replay --scope llm``).
        """
        self._capture_requests = bool(enabled)

    def requests_for(self, tape):
        """The request log recorded alongside ``tape`` (index-aligned), or None."""
        for recorded, requests in self._request_logs:
            if recorded is tape:
                return requests
        return None

    def _log_request(
        self, kind, messages, usage, latency, model=None, target=None, **extra
    ):
        if not (self._recording and self._requests is not None):
            return
        entry = {"kind": kind, "messages": _copy.deepcopy(messages)}
        entry.update({k: _copy.deepcopy(v) for k, v in extra.items() if v is not None})
        if target:
            # a call routed to another endpoint: retime() must send it there, not to the
            # primary backend, and the extra_body below is the primary model's, not its
            entry["target"] = target
        if model and model != self.model:
            entry["model_override"] = model
        seed, temperature = _effective_sampling(self.seed, self.temperature)
        entry.update(
            params={
                "model": model or self.model,
                "temperature": temperature,
                "seed": seed,
                "max_tokens": self.max_tokens,
                "extra_body": None if target else _copy.deepcopy(self.extra_body),
            },
            usage=dict(usage),
            latency_s=latency,
        )
        self._requests.append(entry)

    def retime(self, request, max_tokens=None, min_tokens=None):
        """Send one recorded request (an entry of the request log) again and time it
        (``replay --scope llm``). The recorded tools and sampling params are reused; the recorded
        ``extra_body`` too, unless this client's config sets its own. A request recorded
        against another model or endpoint (``model_override`` / ``target``) is sent there
        again; a target this client does not have is an error, never a silent send to the
        planner. Always on the
        /chat/completions surface, streamed so time-to-first-token is observable; the
        Anthropic transport cannot stream here and is timed end to end instead. Transient
        upstream errors are retried like any live call; only the successful attempt is timed.
        """
        params = request.get("params") or {}
        target = request.get("target")
        overrides = {
            "tools": request.get("tools"),
            "tool_choice": request.get("tool_choice"),
            "temperature": params.get("temperature"),
            "seed": params.get("seed"),
            "extra_body": (
                self.extra_body
                if self.extra_body is not None and not target
                else params.get("extra_body")
            ),
        }
        if target and target not in self._targets:
            raise ValueError(
                f"recorded request was routed to LLM target {target!r}, which this client "
                "does not have; register it with add_target before replaying a "
                "split-model trace"
            )
        api = self._chat_backend(request.get("model_override"), target)
        last = None
        for attempt in range(6):
            try:
                if hasattr(api, "stream"):
                    return api.stream(
                        request["messages"],
                        max_tokens=max_tokens,
                        min_tokens=min_tokens,
                        **overrides,
                    )
                t0 = time.perf_counter()
                if overrides["tools"]:
                    msg, u = api.call_tools(
                        request["messages"],
                        overrides["tools"],
                        overrides["tool_choice"] or "auto",
                    )
                    text, tool_calls = msg.get("content") or "", msg.get("tool_calls")
                else:
                    (text, u), tool_calls = api.call(request["messages"]), []
                return {
                    "text": text,
                    "tool_calls": tool_calls or [],
                    "usage": u,
                    "ttft_s": None,
                    "latency_s": time.perf_counter() - t0,
                    "chunks": None,
                }
            except Exception as e:  # noqa: BLE001 - retry any transient error
                last = e
                if attempt == 5 or not _is_transient_upstream(e):
                    break
                time.sleep(min(2 ** (attempt + 1), 32))
        raise last

    def metrics(self):
        """Token accounting from the API `usage`; each field is None when unavailable
        (replay tape, or a backend that does not report it)."""

        def tot(xs):
            v = [x for x in xs if x is not None]
            return sum(v) if v else None

        out = tot(self.completion_tokens)
        rea = tot(self.reasoning_tokens)
        return {
            "llm_calls": len(self.calls),
            "api": self._api.kind if self._api else None,
            "context_tokens_total": tot(self.prompt_tokens),
            "context_tokens_max": max(
                [t for t in self.prompt_tokens if t is not None], default=None
            ),
            "cached_tokens_total": tot(self.cached_tokens),
            "output_tokens_total": out,
            "reasoning_tokens_total": rea,
            "work_tokens_total": (
                (out - rea) if (out is not None and rea is not None) else out
            ),
        }

    def complete(self, messages):
        if self._tape is not None and not self._recording:
            resp = self._tape[self._pos]
            self._pos += 1
            beat("replayed model response")
            return resp
        from pace_agent import shims

        t = time.perf_counter()
        with shims.tagged("model"):  # LLM time is model, not tool-io (7.13a)
            text, u = self._send(messages)
        dt = time.perf_counter() - t
        self.calls.append(dt)
        self.prompt_tokens.append(u["prompt"])
        self.completion_tokens.append(u["completion"])
        self.cached_tokens.append(u["cached"])
        self.reasoning_tokens.append(u["reasoning"])
        if self._recording:
            self._log_request("complete", messages, u, dt)
            self._tape.append(text)
        return text

    def add_target(self, name, endpoint, api_key="none", headers=None):
        """Register another endpoint that :meth:`chat` can send to via ``target=name``.

        Calls to a target are recorded on this client's tape and counted in its stats, so
        an agent that splits work across servers (e.g. vision on a local vLLM) still
        replays offline from one trajectory. The target never inherits this client's
        headers (a gateway subscription key is not sent to it) or ``image_format``: it
        speaks OpenAI chat completions unless its model is a Claude model.
        """
        self._targets[name] = (endpoint, api_key or "none", headers or None)
        self._chat_apis = {k: v for k, v in self._chat_apis.items() if k[0] != name}

    def chat(self, messages, tools=None, tool_choice="auto", model=None, target=None):
        """One OpenAI-style tool-calling turn.

        Returns a normalized assistant message ``{"content": str|None, "tool_calls":
        [{"id", "name", "arguments"}]}`` — the shape an agent loop needs to decide whether
        to call a tool or answer. Recorded/replayed on the SAME tape as ``complete`` (each
        entry is just the returned message), so a function-calling agent is deterministically
        replayable. Tool calls always use the /chat/completions surface.

        ``model`` overrides the configured model for this call only; ``target`` names an
        endpoint registered with :meth:`add_target`.

        In closed-book mode (``no_tools``) any supplied ``tools`` are dropped so the model is
        never told a tool exists; it must answer from its own reasoning.
        """
        if self.no_tools:
            tools, tool_choice = None, "none"
        if self._tape is not None and not self._recording:
            msg = self._tape[self._pos]
            self._pos += 1
            return msg
        from pace_agent import shims

        t = time.perf_counter()
        with shims.tagged("model"):
            msg, u = self._send_tools(messages, tools, tool_choice, model, target)
        dt = time.perf_counter() - t
        self.calls.append(dt)
        self.prompt_tokens.append(u["prompt"])
        self.completion_tokens.append(u["completion"])
        self.cached_tokens.append(u["cached"])
        self.reasoning_tokens.append(u["reasoning"])
        if self._recording:
            self._log_request(
                "chat",
                messages,
                u,
                dt,
                model=model,
                target=target,
                tools=tools,
                tool_choice=tool_choice,
            )
            self._tape.append(msg)
        return msg

    def _chat_backend(self, model=None, target=None):
        """Return the lazily built backend used for tool calling.

        On an OpenAI-style endpoint tool calling is a chat-completions concept, so route
        ``chat`` through /chat/completions even when :meth:`_backend` inferred /responses
        for plain ``complete``/``send`` (responses has no tool-calling surface). A NATIVE
        Anthropic endpoint serves only /v1/messages — there is no /chat/completions to
        fall back to — so tool calling goes through the Messages transport instead, which
        translates the OpenAI tool dialect in :meth:`_AnthropicApi.call_tools`.

        Returns:
            An ``_Api`` exposing ``call_tools`` for the endpoint's real wire protocol.
        """
        model = model or self.model
        key = (target, model)
        if key not in self._chat_apis:
            if target is None:
                endpoint, api_key, headers = self.endpoint, self.api_key, self.headers
            elif target in self._targets:
                endpoint, api_key, headers = self._targets[target]
            else:
                raise ValueError(
                    f"unknown LLM target {target!r}; call add_target first"
                )
            args = (
                endpoint,
                model,
                self.temperature,
                self.seed,
                self.max_tokens,
                api_key,
                headers,
                self.api_version if target is None else None,
            )
            # a target's protocol follows its own model, not this client's image_format
            anthropic = (
                str(model).lower().startswith("claude")
                if target is not None
                else self._is_anthropic(model)
            )
            self._chat_apis[key] = (
                _AnthropicApi(*args) if anthropic else _ChatApi(*args)
            )
            # the config's extra_body (e.g. chat_template_kwargs) belongs to the main
            # endpoint's served model; a named target is a different server
            if target is None:
                self._chat_apis[key].extra_body = self.extra_body
        return self._chat_apis[key]

    def _send_tools(self, messages, tools, tool_choice, model=None, target=None):
        """Call ``/chat/completions`` with tools, retrying transient upstream errors.

        Retries up to six times with exponential backoff on timeouts, rate limits, and
        gateway/server failures (including transient upstream 404s on a known-good model).
        Returns ``(assistant_message, usage)`` — the same normalized pair as
        :meth:`_ChatApi.call_tools`.
        """
        api = self._chat_backend(model, target)
        last = None
        for attempt in range(6):
            try:
                return api.call_tools(messages, tools, tool_choice)
            except Exception as e:  # noqa: BLE001 - retry any transient error
                last = e
                # tool calling always runs on /chat, so a transient upstream 404 here is a
                # gateway drop of a known-good model — retry it rather than lose the task.
                transient = _is_transient_upstream(e)
                if attempt == 5 or not transient:
                    break
                time.sleep(min(2 ** (attempt + 1), 32) + (len(messages) % 5) * 0.1)
        raise last

    def reset_session(self):
        """Start a fresh client-owned conversation."""
        self._history = []
        self._prev_response_id = None

    def send(self, new_messages):
        """Client-owned conversation turn (B6): the agent passes only the new messages; the
        client keeps the running history and picks the transport. On a /responses endpoint
        with server-side storage it sends just the new turn with previous_response_id +
        store=true (token-efficient); otherwise it resends the full history (portable).
        Correctness never depends on server state, and deterministic replay is unaffected
        (it replays the recorded tape)."""
        self._history.extend(new_messages)
        if self._tape is not None and not self._recording:  # deterministic replay
            resp = self._tape[self._pos]
            self._pos += 1
            self._history.append({"role": "assistant", "content": resp})
            return resp
        from pace_agent import shims

        conversation = list(self._history)  # the full turn, however it is transported
        t = time.perf_counter()
        with shims.tagged("model"):
            text, u, rid = self._send_session(new_messages)
        dt = time.perf_counter() - t
        self.calls.append(dt)
        self.prompt_tokens.append(u["prompt"])
        self.completion_tokens.append(u["completion"])
        self.cached_tokens.append(u["cached"])
        self.reasoning_tokens.append(u["reasoning"])
        self._prev_response_id = rid
        self._history.append({"role": "assistant", "content": text})
        if self._recording:
            self._log_request("send", conversation, u, dt)
            self._tape.append(text)
        return text

    def _send_session(self, new_messages):
        api = self._backend()
        # opportunistic server-side threading; falls back permanently if unsupported
        if api.kind == "responses" and self._store_ok:
            try:
                return api.call_stateful(new_messages, self._prev_response_id)
            except Exception:  # noqa: BLE001 - storage not supported -> portable resend
                self._store_ok = False
        text, u = self._send(self._history)  # portable full-history resend
        return text, u, None

    def _is_anthropic(self, model=None):
        # Claude speaks the native Messages API, not OpenAI /chat|/responses. The explicit
        # switch is image_format="anthropic" (config-driven); a "claude*" model id is a
        # convenience fallback so a mis-set image_format still routes correctly.
        return self.image_format == "anthropic" or str(
            model or self.model
        ).lower().startswith("claude")

    def _backend(self):
        # `api` pins the surface and wins over the Claude guess because it is deliberate; left
        # unset, /responses is preferred for its richer usage and probed because not every
        # endpoint serves it
        if self.api not in (None, "chat", "responses"):
            raise ValueError(
                f"llm api must be 'chat', 'responses' or unset, got {self.api!r}"
            )
        if self._api is None:
            args = (
                self.endpoint,
                self.model,
                self.temperature,
                self.seed,
                self.max_tokens,
                self.api_key,
                self.headers,
                self.api_version,
            )
            if self.api == "chat":
                self._api = _ChatApi(*args)
            elif self.api == "responses":
                self._api = _ResponsesApi(*args)
            elif self._is_anthropic():
                self._api = _AnthropicApi(*args)
                self._responses_ok = False
            else:
                resp = _ResponsesApi(*args)
                self._responses_ok = resp.ping()
                self._api = resp if self._responses_ok else _ChatApi(*args)
            self._api.extra_body = self.extra_body
        return self._api

    def _send(self, messages):
        # retry with exponential backoff — under high concurrency the gateway may 429/5xx/timeout
        api = self._backend()
        last = None
        for attempt in range(6):
            try:
                out = api.call(messages)
                beat(f"model answered ({api.kind})")
                return out
            except Exception as e:  # noqa: BLE001 - retry any transient error
                # a rejected request is still the endpoint responding: progress, not a stall
                beat(f"model call rejected, retry {attempt + 1}/6")
                last = e
                # A transient upstream 404 is only retried on the /chat surface (where the
                # route is known to exist); on /responses a 404 means the route is genuinely
                # unsupported and must fall through fast to the /chat fallback below.
                transient = _is_transient_upstream(e) and (
                    api.kind == "chat" or getattr(e, "status_code", None) != 404
                )
                if attempt == 5 or not transient:
                    break
                # backoff 2,4,8,16,32s with a deterministic per-attempt jitter (no RNG in workers)
                time.sleep(min(2 ** (attempt + 1), 32) + (len(messages) % 5) * 0.1)
        # both surfaces rejected the route: /responses was probed and unsupported, and now
        # /chat too -> a combined diagnosis instead of just the raw chat 404.
        if api.kind == "chat" and not self._responses_ok and _unsupported(last):
            raise RuntimeError(
                f"LLM endpoint {self.endpoint!r} served neither /responses nor "
                f"/chat/completions for model {self.model!r}; check the base_url path "
                f"and model id (gateway said: "
                f"{str(getattr(last, 'message', '') or last)[:160]})"
            ) from last
        raise last
