# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""OpenTelemetry SpanExporter that derives the DuckDB trace tables from GenAI spans.

Every model call, tool call and recorded op of a traced run is an OpenTelemetry GenAI span:
PACE Agent's own (tracer ``pace-agent``, opened by
:class:`~pace_agent.tracing.session.TraceSession` and the recorder) and those of frameworks
that emit GenAI spans themselves (AgentScope 2's ``TracingMiddleware``, among others). This
exporter is the only writer of the ``traces`` / ``tool_calls`` / ``tool_results`` /
``observations`` rows: each is a projection of one span.

The helpers below convert OpenAI-style chat messages to and from the GenAI conventions'
``gen_ai.input.messages`` / ``gen_ai.output.messages`` JSON (``role`` + typed ``parts``).
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

from pace_agent.tracing.store import dumps, epoch_ms, iso_now
from pace_agent.otel import CONTENT_ATTRS, RUN_ATTR

# Span attribute naming the sub-agent that made a model call (``planner``, ``webvoyager``, …).
# Not a GenAI semantic convention, so the exporter keeps it in the span's tags.
COMPONENT_ATTR = "pace_agent.component"
# On a model call span: how many leading messages of the request ``gen_ai.input.messages``
# leaves out, because the same client was sent them on its previous call.
INPUT_OFFSET_ATTR = "pace_agent.input.messages_offset"
# With an offset: how many tool results the whole request holds, left-out prefix included.
INPUT_TOOL_RESULTS_ATTR = "pace_agent.input.tool_results"


def tool_result_count(messages):
    """How many of the chat ``messages`` are tool results."""
    return sum(1 for m in messages or [] if _field(m, "role") == "tool")


# Instrumentation scope of the spans pace_agent.otel opens itself.
PACE_TRACER = "pace-agent"

# GenAI operations recorded as model calls; anything else that is not a tool call (agent
# invocations, workflow steps) is a container span and has no row of its own.
_LLM_OPS = ("chat", "complete", "text_completion", "generate_content", "embeddings")

_PREVIEW = 4000


class DuckDBSpanExporter:
    """Derive the store's rows from one trace session's spans. Exporting only queues a span,
    so the traced thread pays nothing for DuckDB; :meth:`flush` writes them when the run
    ends, outside the timings it reports."""

    def __init__(self, store, session):
        self.store = store
        self.session = session
        self.exported = 0
        self._queued = []

    def _note(self, msg):
        """Count a span reaching DuckDB and log it."""
        self.exported += 1
        from pace_agent.tracing.tracelog import trace_log

        trace_log(f"span #{self.exported} dumped via OTel exporter: {msg}")

    def export(self, spans):
        from opentelemetry.sdk.trace.export import SpanExportResult

        self._queued.extend(spans)
        return SpanExportResult.SUCCESS

    def flush(self):
        """Write the queued spans' rows to the store."""
        queued, self._queued = self._queued, []
        for span in queued:
            try:
                self._export_one(span)
            except Exception:  # noqa: BLE001 - one bad span must not lose the rest
                continue

    def shutdown(self):
        from pace_agent.tracing.tracelog import trace_log

        self.flush()
        trace_log(
            f"tracing flushed — {self.exported} span(s) dumped to "
            f"{getattr(self.store, 'path', 'otel_traces.duckdb')}"
        )
        return None

    def force_flush(self, timeout_millis=None):  # noqa: ARG002
        return True

    def _export_one(self, span):
        attrs = dict(span.attributes or {})
        scope = getattr(span, "instrumentation_scope", None)
        own = getattr(scope, "name", None) == PACE_TRACER
        op = str(
            attrs.get("gen_ai.operation.name")
            or attrs.get("operation.name")
            or span.name
            or ""
        ).lower()
        start_ns = span.start_time or 0
        end_ns = span.end_time or start_ns
        started_at, started_ms = _when(start_ns)
        ended_at, ended_ms = _when(end_ns)
        duration_ms = int(max(0, (end_ns - start_ns) / 1e6))
        status = getattr(span, "status", None)
        status_code = getattr(status, "status_code", None)
        is_error = bool(status_code and str(status_code).endswith("ERROR"))
        error_class = (
            (attrs.get("error.type") or getattr(status, "description", None) or "ERROR")
            if is_error
            else None
        )
        ctx = span.get_span_context()
        trace_hex = format(int(ctx.trace_id), "032x") if ctx else ""
        span_hex = format(int(ctx.span_id), "016x") if ctx else ""
        trace_id = attrs.get("pace_agent.trace_id") or (
            f"otel-{trace_hex[:12]}-{span_hex[:8]}" if trace_hex else span.name
        )
        session_id = f"trace-{self.session.session_id}"
        run = attrs.get(RUN_ATTR)
        model = (
            attrs.get("gen_ai.request.model")
            or attrs.get("gen_ai.response.model")
            or attrs.get("gen_ai.tool.name")
            or ""
        )
        from pace_agent.tracing.tracelog import duration_text

        if "tool" in op or "execute_tool" in op:
            name = attrs.get("gen_ai.tool.name") or span.name
            call_id = str(attrs.get("gen_ai.tool.call.id") or span_hex)
            index = attrs.get("pace_agent.call_index") or 0
            args = attrs.get("gen_ai.tool.call.arguments") or ""
            result = attrs.get("gen_ai.tool.call.result") or ""
            if not own:
                self._note(
                    f"execute_tool '{name}' took {duration_text((end_ns - start_ns) / 1e9)}"
                    f"{' (error)' if is_error else ''} -> tool_calls/tool_results"
                )
            common = {
                "trace_id": trace_id,
                "session_id": session_id,
                "api_family": attrs.get("pace_agent.api_family") or "otel",
                "endpoint_id": attrs.get("pace_agent.endpoint_id")
                or "toolkit.call_tool_function",
                "provider_key": self.session.provider_key,
                "model": str(model) if model else None,
                "tool_call_id": call_id,
                "tool_name": str(name),
                "tool_type": attrs.get("gen_ai.tool.type") or "function",
                "source_api_shape": attrs.get("pace_agent.source_api_shape")
                or "external_otel",
                "pace_run": run,
            }
            self.store.insert_tool_call(
                {
                    **common,
                    "tool_call_key": f"{trace_id}:call:{index}:{call_id}",
                    "call_started_at": started_at,
                    "call_started_at_ms": started_ms,
                    "call_completed_at": ended_at,
                    "call_completed_at_ms": ended_ms,
                    "call_arguments_bytes": len(str(args).encode("utf-8")),
                    "call_payload_bytes": len(str(args).encode("utf-8")),
                }
            )
            self.store.insert_tool_result(
                {
                    **common,
                    "tool_result_key": f"{trace_id}:result:{index}:{call_id}",
                    "result_received_at": ended_at,
                    "result_received_at_ms": ended_ms,
                    "result_forwarded_at": ended_at,
                    "result_forwarded_at_ms": ended_ms,
                    "result_content_bytes": len(str(result).encode("utf-8")),
                    "result_payload_bytes": len(str(result).encode("utf-8")),
                }
            )
            payload = {
                "tool_name": str(name),
                "tool_call_id": call_id,
                "arguments": args,
                "result": result,
            }
            if is_error:
                payload["error"] = error_class
            if not own:
                payload["attributes"] = {str(k): str(v) for k, v in attrs.items()}
            self.store.insert_observation(
                trace_id=trace_id,
                event_type="tool.call",
                event_name=str(name),
                payload=payload,
                ts=started_at,
            )
            return
        if not any(o in op for o in _LLM_OPS):
            return
        prompt = _int(attrs.get("gen_ai.usage.input_tokens"))
        completion = _int(attrs.get("gen_ai.usage.output_tokens"))
        cached = _int(attrs.get("gen_ai.usage.cache_read_input_tokens"))
        if cached is None:
            cached = _int(attrs.get("agentscope.usage.cache_input_tokens"))
        uncached = None
        if prompt is not None:
            uncached = prompt if cached is None else max(0, prompt - cached)
        # Derive the richer request/response columns from the GenAI span
        # attributes (messages, tool definitions, finish reasons, ids) so the
        # ``traces`` row is not mostly null.
        derived = _derive_trace_fields(attrs)
        response_model = attrs.get("gen_ai.response.model") or (
            str(model) if model else None
        )
        from pace_agent.tracing.tracelog import token_sizes

        who = attrs.get(COMPONENT_ATTR)
        if not own:
            self._note(
                f"{op or span.name} (model={model or '?'})"
                f"{f' [{who}]' if who else ''} {token_sizes(prompt, completion)} "
                f"took {duration_text((end_ns - start_ns) / 1e9)}"
                f"{' (error)' if is_error else ''}"
            )
        request_id = str(
            attrs.get("pace_agent.request_id")
            or attrs.get("gen_ai.response.id")
            or span_hex
        )
        if own:
            snapshot = {
                "traceId": trace_id,
                "requestId": request_id,
                "name": span.name,
                "request": {
                    "model": model,
                    "messages": _load_json(attrs.get("gen_ai.input.messages")),
                    "tools": _load_json(attrs.get("gen_ai.tool.definitions")),
                },
                "response": (
                    None
                    if is_error
                    else response_from_output(
                        _load_json(attrs.get("gen_ai.output.messages")),
                        attrs.get("pace_agent.kind"),
                    )
                ),
                "error": (
                    {
                        "class": error_class,
                        "message": getattr(status, "description", None),
                    }
                    if is_error
                    else None
                ),
            }
        else:
            snapshot = {
                "name": span.name,
                "attributes": {str(k): str(v) for k, v in attrs.items()},
            }
        self.store.insert_trace(
            {
                "trace_id": trace_id,
                "request_id": request_id,
                "api_family": attrs.get("pace_agent.api_family") or "otel",
                "endpoint_id": attrs.get("pace_agent.endpoint_id") or span.name,
                "provider_key": attrs.get("gen_ai.provider.name")
                or self.session.provider_key,
                "request_method": "POST",
                "request_path": attrs.get("pace_agent.request_path") or op or span.name,
                "capture_mode": "otel",
                "state": "failed" if is_error else "completed",
                "started_at": started_at,
                "started_at_ms": started_ms,
                "last_updated_at": ended_at,
                "last_updated_at_ms": ended_ms,
                "completed_at": ended_at,
                "completed_at_ms": ended_ms,
                "duration_ms": duration_ms,
                "status_code": 500 if is_error else 200,
                "success": 0 if is_error else 1,
                "error_class": error_class,
                "session_id": session_id,
                "session_source": "pace_agent" if own else "external_otel",
                "request_model": str(model) if model else None,
                "response_model": str(response_model) if response_model else None,
                "model": str(model) if model else None,
                "component": str(who) if who else None,
                "request_stream": 0,
                "request_messages_count": derived["request_messages_count"],
                "request_input_count": derived["request_messages_count"],
                "input_tokens": prompt,
                "cached_input_tokens": cached,
                "uncached_input_tokens": uncached,
                "output_tokens": completion,
                "total_tokens": (
                    None
                    if prompt is None or completion is None
                    else prompt + completion
                ),
                "response_id": attrs.get("gen_ai.response.id"),
                "request_preview": derived["request_preview"],
                "response_preview": (
                    dumps(
                        {"error": getattr(status, "description", None)}, limit=_PREVIEW
                    )
                    if is_error and own
                    else derived["response_preview"]
                ),
                "request_tools_count": derived["request_tools_count"],
                "request_tool_names": derived["request_tool_names"],
                "request_has_tool_result": derived["request_has_tool_result"],
                "request_tool_result_count": derived["request_tool_result_count"],
                "request_body_bytes": derived["request_body_bytes"],
                "response_tool_calls_count": derived["response_tool_calls_count"],
                "response_tool_names_called": derived["response_tool_names_called"],
                "response_has_tool_calls": derived["response_has_tool_calls"],
                "response_stop_reason": error_class or derived["response_stop_reason"],
                "response_body_bytes": derived["response_body_bytes"],
                "tags_json": _json_attrs(
                    {k: v for k, v in attrs.items() if k not in CONTENT_ATTRS}
                ),
                "snapshot_json": dumps(snapshot, limit=512_000),
                "pace_run": run,
            }
        )
        self.store.insert_observation(
            trace_id=trace_id,
            event_type="response.completed",
            event_name=span.name,
            payload={
                "success": not is_error,
                "operation": op,
                "model": str(model),
                "component": who,
                "input_tokens": prompt,
                "output_tokens": completion,
                "cached_input_tokens": cached,
                "tool_calls": _load_json(derived["response_tool_names_called"]) or [],
                "error": error_class,
            },
            ts=ended_at,
        )


def _when(ns):
    dt = datetime.fromtimestamp(ns / 1e9, tz=timezone.utc)
    return iso_now(dt), epoch_ms(dt)


def _int(v):
    if v is None:
        return None
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def _load_json(v):
    """Parse a GenAI span attribute that may be a JSON string or already decoded."""
    if v is None:
        return None
    if isinstance(v, (list, dict)):
        return v
    if isinstance(v, tuple):
        return list(v)
    try:
        return json.loads(v)
    except (TypeError, ValueError):
        return None


# -- OpenAI-style chat messages <-> GenAI ``parts`` messages ------------------------------


def _field(obj, key, default=None):
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _content_parts(content):
    """GenAI parts for an OpenAI message ``content`` (a string or a list of content parts).
    Inline images keep their type and size but not their bytes: the replay recording holds
    those."""
    if content is None:
        return []
    if isinstance(content, str):
        return [{"type": "text", "content": content}] if content else []
    parts = []
    for p in content if isinstance(content, list) else [content]:
        kind = _field(p, "type")
        if kind in ("text", "input_text", "output_text"):
            parts.append({"type": "text", "content": _field(p, "text", "") or ""})
        elif kind in ("image_url", "input_image", "image"):
            url = _field(p, "image_url")
            url = _field(url, "url", url) if url is not None else _field(p, "url", "")
            url = str(url or "")
            if url.startswith("data:"):
                mime = url[5:].split(";", 1)[0] or None
                parts.append(
                    {
                        "type": "blob",
                        "modality": "image",
                        "mime_type": mime,
                        "omitted_bytes": len(url),
                    }
                )
            else:
                parts.append({"type": "uri", "modality": "image", "uri": url})
        elif isinstance(p, str):
            parts.append({"type": "text", "content": p})
        else:
            parts.append({"type": str(kind or "unknown"), "content": dumps(p)})
    return parts


def genai_input_messages(messages):
    """``gen_ai.input.messages`` for OpenAI-style chat ``messages``."""
    out = []
    for m in messages or []:
        role = _field(m, "role") or "user"
        parts = []
        if role == "tool":
            parts.append(
                {
                    "type": "tool_call_response",
                    "id": _field(m, "tool_call_id"),
                    "response": _field(m, "content"),
                }
            )
        else:
            parts.extend(_content_parts(_field(m, "content")))
            for call in _field(m, "tool_calls") or []:
                parts.append(_tool_call_part(call))
        out.append({"role": role, "parts": parts})
    return out


def _tool_call_part(call):
    fn = _field(call, "function") or call
    return {
        "type": "tool_call",
        "id": _field(call, "id"),
        "name": _field(fn, "name"),
        "arguments": _field(fn, "arguments"),
    }


def genai_output_messages(result, kind):
    """``gen_ai.output.messages`` for a model reply: ``complete`` returns text, ``chat`` a
    ``{"content", "tool_calls"}`` dict."""
    if kind != "chat" or not isinstance(result, dict):
        text = result if isinstance(result, str) else dumps(result)
        return [
            {
                "role": "assistant",
                "parts": [{"type": "text", "content": text}],
                "finish_reason": "stop",
            }
        ]
    calls = result.get("tool_calls") or []
    parts = _content_parts(result.get("content"))
    parts.extend(_tool_call_part(c) for c in calls)
    return [
        {
            "role": "assistant",
            "parts": parts,
            "finish_reason": "tool_call" if calls else "stop",
        }
    ]


def response_from_output(out_msgs, kind):
    """The model reply ``gen_ai.output.messages`` was built from (see
    :func:`genai_output_messages`)."""
    if not isinstance(out_msgs, list) or not out_msgs:
        return None
    parts = [p for p in (out_msgs[0].get("parts") or []) if isinstance(p, dict)]
    text = "".join(p.get("content") or "" for p in parts if p.get("type") == "text")
    if kind != "chat":
        return text
    calls = [
        {
            "id": p.get("id"),
            "name": p.get("name"),
            "arguments": p.get("arguments") or "",
        }
        for p in parts
        if p.get("type") == "tool_call"
    ]
    return {"content": text or None, "tool_calls": calls}


def _part_text(part):
    if not isinstance(part, dict):
        return ""
    kind = part.get("type")
    if kind == "tool_call":
        name = part.get("name") or ""
        return f"[tool {name}]" if name else "[tool]"
    if kind == "tool_call_response":
        return str(part.get("response") or part.get("content") or "")
    if kind == "blob":
        return f"[{part.get('modality') or 'blob'}]"
    c = part.get("content")
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return " ".join(
            p.get("content", "") if isinstance(p, dict) else str(p) for p in c
        )
    if isinstance(part.get("text"), str):
        return part.get("text")
    return ""


def _messages_preview(messages, limit=_PREVIEW):
    if not isinstance(messages, list):
        return None
    chunks = []
    for m in messages:
        if not isinstance(m, dict):
            continue
        role = m.get("role", "")
        text = " ".join(
            _part_text(p) for p in m.get("parts", []) if _part_text(p)
        ).strip()
        if not text:
            c = m.get("content")
            if isinstance(c, str):
                text = c
        if text:
            chunks.append(f"{role}: {text}")
    joined = " | ".join(chunks)
    return joined[:limit] or None if joined else None


def _tool_def_names(defs):
    names = []
    if isinstance(defs, list):
        for d in defs:
            if not isinstance(d, dict):
                continue
            name = d.get("name") or (d.get("function") or {}).get("name")
            if name:
                names.append(str(name))
    return names


def _derive_trace_fields(attrs):
    """Extract request/response columns from GenAI span attributes.

    ``gen_ai.input.messages`` / ``gen_ai.output.messages`` / ``gen_ai.tool.definitions`` /
    ``gen_ai.response.finish_reasons`` are JSON. Message ``parts`` use types ``text`` /
    ``tool_call`` / ``tool_call_response``.
    """
    # Distinguish "attribute absent" (-> NULL, not captured) from "present but
    # empty" (-> 0). AgentScope attaches the full message payload to only some
    # chat spans, so we must not fabricate zero counts for the rest.
    has_in = attrs.get("gen_ai.input.messages") is not None
    has_out = attrs.get("gen_ai.output.messages") is not None
    in_msgs = _load_json(attrs.get("gen_ai.input.messages")) or []
    out_msgs = _load_json(attrs.get("gen_ai.output.messages")) or []
    tool_defs = _load_json(attrs.get("gen_ai.tool.definitions"))
    finish = _load_json(attrs.get("gen_ai.response.finish_reasons"))
    if finish is None and isinstance(attrs.get("gen_ai.response.finish_reasons"), str):
        finish = attrs.get("gen_ai.response.finish_reasons")

    def _iter_parts(msgs):
        for m in msgs if isinstance(msgs, list) else []:
            if isinstance(m, dict):
                for p in m.get("parts", []):
                    if isinstance(p, dict):
                        yield p

    tool_results = _int(attrs.get(INPUT_TOOL_RESULTS_ATTR))
    if tool_results is None:
        tool_results = sum(
            1 for p in _iter_parts(in_msgs) if p.get("type") == "tool_call_response"
        )
    out_tool_calls = [p for p in _iter_parts(out_msgs) if p.get("type") == "tool_call"]
    tool_names = [str(p.get("name")) for p in out_tool_calls if p.get("name")]
    tool_def_names = _tool_def_names(tool_defs)

    stop_reason = None
    if isinstance(finish, list) and finish:
        stop_reason = str(finish[0])
    elif isinstance(finish, str):
        stop_reason = finish

    def _blen(v):
        raw = attrs.get(v)
        return len(str(raw).encode("utf-8")) if raw else None

    return {
        "request_messages_count": (
            (_int(attrs.get(INPUT_OFFSET_ATTR)) or 0) + len(in_msgs) if has_in else None
        ),
        "request_preview": _messages_preview(in_msgs),
        "response_preview": _messages_preview(out_msgs),
        "request_tools_count": len(tool_def_names) if tool_defs is not None else None,
        "request_tool_names": dumps(tool_def_names) if tool_def_names else None,
        "request_has_tool_result": (1 if tool_results else 0) if has_in else None,
        "request_tool_result_count": tool_results if has_in else None,
        "request_body_bytes": _blen("gen_ai.input.messages"),
        "response_tool_calls_count": len(out_tool_calls) if has_out else None,
        "response_tool_names_called": dumps(tool_names) if tool_names else None,
        "response_has_tool_calls": (1 if out_tool_calls else 0) if has_out else None,
        "response_stop_reason": stop_reason,
        "response_body_bytes": _blen("gen_ai.output.messages"),
    }


def _json_attrs(attrs):
    return dumps({str(k): v for k, v in dict(attrs).items()}, limit=32_000)
