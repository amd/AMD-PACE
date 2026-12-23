# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""OpenTelemetry glue for PACE Agent.

Every traced model call, tool call and recorded op is an OpenTelemetry span following the
GenAI semantic conventions (``gen_ai.operation.name``, ``gen_ai.request.model``,
``gen_ai.usage.*``, ``gen_ai.input.messages`` / ``gen_ai.output.messages``,
``gen_ai.tool.*``). The installed TracerProvider exports them to:

* **an OTLP JSON file** (:class:`OtlpJsonFileExporter`), the format the OpenTelemetry
  Collector's file exporter writes, next to the run's DuckDB dump
* **DuckDB** via :class:`pace_agent.tracing.exporter.DuckDBSpanExporter`, which derives the
  ``traces`` / ``tool_calls`` / ``tool_results`` tables from the spans
* **OTLP** to a collector (Jaeger, Grafana Tempo, Phoenix, …), with message content
  stripped unless :func:`otlp_content` opts in

Endpoint resolution (first match wins, after an explicit config value):

* ``OTEL_EXPORTER_OTLP_ENDPOINT``
* ``PACE_AGENT_OTLP_ENDPOINT``
* config ``otel.otlp_endpoint``
"""

from __future__ import annotations

import json
import os
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from threading import Lock
from time import monotonic

_FALSE = ("0", "false", "no", "off", "disable", "disabled")
_TRUE = ("1", "true", "yes", "on", "enable", "enabled")


def env_flag(value):
    """True or False when ``value`` is an on/off word (``1``, ``true``, ``off``, ``disable``, …
    in any case), else None."""
    if not isinstance(value, str):
        return None
    word = value.strip().lower()
    return True if word in _TRUE else False if word in _FALSE else None


def otel_block(cfg):
    """The config's ``otel`` block, or ``{}`` when it is absent or not a mapping."""
    block = getattr(cfg, "otel", None)
    return block if isinstance(block, dict) else {}


_SERVICE = "pace-agent"
_PROVIDER_LOCK = Lock()
_OTLP_RUN = ContextVar("pace_agent_otlp_run", default=None)

# Span attributes PACE Agent adds beyond the GenAI conventions.
SESSION_ATTR = "pace_agent.session"
RUN_ATTR = "pace_agent.run"
TASK_OUTCOME_ATTR = "pace.task.outcome"
TASK_INCOMPLETE = "task_incomplete"

# GenAI attributes holding message or tool content: opt-in under the conventions, so they
# are not sent to a remote collector unless otlp_content() says so.
CONTENT_ATTRS = (
    "gen_ai.input.messages",
    "gen_ai.output.messages",
    "gen_ai.system_instructions",
    "gen_ai.tool.definitions",
    "gen_ai.tool.call.arguments",
    "gen_ai.tool.call.result",
    "agentscope.function.input",
    "agentscope.function.output",
)
PRIVATE_SPAN_ATTRS = frozenset(
    (*CONTENT_ATTRS, "exception.message", "exception.stacktrace")
)
# Studio's Input/Output panel does not look at the standard GenAI tool fields.
STUDIO_TOOL_FIELDS = {
    "gen_ai.tool.call.arguments": "agentscope.function.input",
    "gen_ai.tool.call.result": "agentscope.function.output",
}


def is_exception_event(name, keys):
    return (
        name == "exception"
        or name.endswith(".exception")
        or "exception.message" in keys
        or "exception.stacktrace" in keys
    )


def viewer_attributes(attrs, include_content, *, empty="", quoted='""'):
    """``attrs`` (key -> value) as an external viewer receives them. Without content, message
    and tool content and raw exception details are dropped. With it, the GenAI tool fields
    are also copied to the keys Studio's Input/Output panel reads, an ``empty`` result as
    ``quoted`` so Studio shows "" rather than null."""
    if not include_content:
        return {k: v for k, v in attrs.items() if k not in PRIVATE_SPAN_ATTRS}
    out = dict(attrs)
    for key, alias in STUDIO_TOOL_FIELDS.items():
        if key in attrs and alias not in attrs:
            out[alias] = quoted if attrs[key] == empty else attrs[key]
    return out


def viewer_keeps_event(name, keys, include_content):
    """Whether an external viewer receives the span event ``name`` with attribute ``keys``:
    without content, exception events (raw messages and stack traces) are withheld."""
    return include_content or not is_exception_event(name, keys)


def resolve_otlp_endpoint(cfg=None):
    """Return the OTLP traces endpoint, or None if export is off."""
    block = otel_block(cfg)
    if block.get("enabled") is False:
        return None
    specified = block.get("otlp_endpoint")
    if specified is None:
        specified = block.get("otlp")
    if specified in (False, "", 0):
        return None
    if specified not in (None, True, 1):
        return str(specified).rstrip("/")
    for key in ("OTEL_EXPORTER_OTLP_ENDPOINT", "PACE_AGENT_OTLP_ENDPOINT"):
        env = os.environ.get(key)
        if env and env_flag(env) is not False:
            return env.strip().rstrip("/")
    if specified in (True, 1):
        return "http://127.0.0.1:4318/v1/traces"
    return None


def resolve_otlp_protocol(cfg=None):
    block = otel_block(cfg)
    if block.get("otlp_protocol"):
        return str(block["otlp_protocol"]).lower()
    return (os.environ.get("OTEL_EXPORTER_OTLP_PROTOCOL") or "http/protobuf").lower()


def otlp_content(cfg=None):
    """True when spans sent to a remote OTLP collector keep their message content
    (config ``otel.otlp_content``, else the GenAI instrumentations' standard
    ``OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT``). The local file and DuckDB
    dump always keep it."""
    block = otel_block(cfg)
    if block.get("otlp_content") is not None:
        return bool(block["otlp_content"])
    return (
        env_flag(os.environ.get("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT"))
        is True
    )


def tracing_requested(cfg, out_dir=None):
    """True when DuckDB dump, OTLP, or an explicit enable flag is on."""
    from pace_agent.tracing.session import resolve_duckdb_path

    block = otel_block(cfg)
    if block.get("enabled") is False:
        return False
    if resolve_otlp_endpoint(cfg):
        return True
    if out_dir is not None and resolve_duckdb_path(cfg, out_dir):
        return True
    if block.get("enabled") is True:
        return True
    return env_flag(os.environ.get("PACE_AGENT_OTEL")) is True


def _resource(service_name):
    from opentelemetry.sdk.resources import Resource

    return Resource.create(
        {
            "service.name": service_name
            or os.environ.get("OTEL_SERVICE_NAME")
            or _SERVICE,
            "service.namespace": "amd.pace",
            "telemetry.sdk.language": "python",
        }
    )


def _otlp_exporter(endpoint, protocol):
    headers = os.environ.get("OTEL_EXPORTER_OTLP_HEADERS")
    header_map = None
    if headers:
        header_map = {}
        for part in headers.split(","):
            if "=" in part:
                k, v = part.split("=", 1)
                header_map[k.strip()] = v.strip()
    if protocol in ("grpc", "http/protobuf+grpc"):
        from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import (
            OTLPSpanExporter,
        )

        kw = {"endpoint": endpoint}
        if header_map:
            kw["headers"] = header_map
        return OTLPSpanExporter(**kw)
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

    url = endpoint
    if not url.endswith("/v1/traces"):
        url = endpoint + "/v1/traces"
    kw = {"endpoint": url}
    if header_map:
        kw["headers"] = header_map
    return OTLPSpanExporter(**kw)


def install_tracing(cfg=None, *, session=None, extra_exporters=None):
    """Install a process TracerProvider with an OTLP span processor, if configured.

    Returns ``(provider, cleanup_handle)``. Call :func:`uninstall_tracing` in
    ``finally``. Raises ImportError if the OpenTelemetry SDK is not installed.

    OpenTelemetry allows ``set_tracer_provider`` once per process. The provider
    is reused, but the OTLP batch processor and exporter belong to this run only,
    as do ``extra_exporters`` (each sent every span until uninstalled).
    If ``session`` is given, OTLP accepts spans only when that session is active
    at span start.
    """
    otlp = resolve_otlp_endpoint(cfg)
    try:
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
    except ImportError as exc:
        if otlp:
            raise ImportError(
                "OTLP export is configured but the OpenTelemetry SDK "
                "is not installed. Install it with: pip install 'pace-agent[otel]'"
            ) from exc
        raise

    exporter = None
    processor = None
    if otlp:
        try:
            exporter = _otlp_exporter(otlp, resolve_otlp_protocol(cfg))
        except ImportError as exc:
            raise ImportError(
                "OTLP export is configured but the OpenTelemetry OTLP exporter "
                "is not installed. Install it with: pip install 'pace-agent[otel]'"
            ) from exc

    removers = []
    try:
        provider, previous = _provider(otel_block(cfg).get("service_name"))
        for exp in extra_exporters or ():
            removers.append(add_span_exporter(exp))
        run = None
        if exporter is not None:
            exporter = ContentFilter(exporter, include_content=otlp_content(cfg))
            processor = BatchSpanProcessor(exporter)
            with _PROVIDER_LOCK:
                dispatcher = getattr(provider, "_pace_agent_otlp_dispatcher", None)
                if dispatcher is None:
                    dispatcher = _OtlpDispatcher()
                    provider.add_span_processor(dispatcher)
                    provider._pace_agent_otlp_dispatcher = dispatcher
            run = dispatcher.install(processor, session)
        if run is None and not removers:
            return provider, previous
        return provider, _Installed(run, removers)
    except BaseException:
        for remove in removers:
            remove()
        owned = processor if processor is not None else exporter
        if owned is not None:
            _shutdown(owned)
        raise


class _Installed:
    """What one :func:`install_tracing` call added: its OTLP run and its local exporters."""

    def __init__(self, run, removers):
        self.run = run
        self.removers = removers

    def close(self):
        try:
            for remove in self.removers:
                remove()
        finally:
            if self.run is not None:
                self.run.close()


def _provider(service=None):
    """The process SDK TracerProvider (installed on first use) and the one it replaced."""
    from opentelemetry import trace
    from opentelemetry.sdk.trace import TracerProvider

    with _PROVIDER_LOCK:
        previous = trace.get_tracer_provider()
        if isinstance(previous, TracerProvider):
            provider = previous
        else:
            provider = TracerProvider(resource=_resource(service))
            trace.set_tracer_provider(provider)
        if not getattr(provider, "_pace_agent_stamped", False):
            provider.add_span_processor(_RunStamp())
            provider._pace_agent_stamped = True
        if getattr(provider, "_pace_agent_router", None) is None:
            provider._pace_agent_router = _SessionRouter()
            provider.add_span_processor(provider._pace_agent_router)
    return provider, previous


def add_span_exporter(exporter, session=None):
    """Export to ``exporter`` every span ended from now on, synchronously: only the spans
    started in trace session ``session`` when given, else all of them. Returns the
    callable that detaches it again. Raises ImportError without the OpenTelemetry SDK.
    """
    provider, _previous = _provider()
    return provider._pace_agent_router.add(
        session.session_id if session is not None else None, exporter
    )


class _SessionRouter:
    """The one span processor behind :func:`add_span_exporter`. The SDK cannot remove a
    processor, so per-run exporters are registered here instead, under the trace session
    whose spans they take, and detached when the run ends: a finished run's exporters get
    no more spans and are released."""

    def __init__(self):
        self._lock = Lock()
        self._sinks = {}  # session id (None: every span) -> exporters

    def add(self, session_id, exporter):
        with self._lock:
            self._sinks.setdefault(session_id, []).append(exporter)
        return lambda: self._remove(session_id, exporter)

    def _remove(self, session_id, exporter):
        with self._lock:
            sinks = self._sinks.get(session_id, [])
            if exporter in sinks:
                sinks.remove(exporter)
            if not sinks:
                self._sinks.pop(session_id, None)

    def on_start(self, span, parent_context=None):  # noqa: ARG002
        return None

    def _on_ending(self, span):  # noqa: ARG002
        return None

    def on_end(self, span):
        if not span.context.trace_flags.sampled or not self._sinks:
            return
        # _RunStamp stamped the session the span started in; one started outside any
        # session belongs to none, whichever is active when it ends
        sid = (span.attributes or {}).get(SESSION_ATTR)
        with self._lock:
            sinks = [
                *self._sinks.get(None, ()),
                *(self._sinks.get(sid, ()) if sid else ()),
            ]
        for exporter in sinks:
            try:
                exporter.export((span,))
            except Exception:  # noqa: BLE001 - never fail the traced call
                pass

    def shutdown(self):
        with self._lock:
            sinks = [e for exporters in self._sinks.values() for e in exporters]
            self._sinks = {}
        for exporter in sinks:
            _shutdown(exporter)

    def force_flush(self, timeout_millis=30000):  # noqa: ARG002
        return True


class _OtlpRun:
    def __init__(self, dispatcher, session):
        self.dispatcher = dispatcher
        self.session = session
        self.previous = _OTLP_RUN.get()

    def close(self):
        try:
            self.dispatcher.remove(self)
        finally:
            if _OTLP_RUN.get() is self:
                _OTLP_RUN.set(self.previous)


class _OtlpDispatcher:
    """Keep one SDK registration, but own only the currently installed batch processors.

    Remember span ownership at start, independently of mutable span attributes or the
    context in which the span ends. Removing a run drops unfinished spans and prevents
    them from being sent to a different run's collector.
    """

    def __init__(self):
        self._lock = Lock()
        self._runs = {}
        self._closed = False

    def install(self, processor, session):
        run = _OtlpRun(self, session)
        with self._lock:
            if self._closed:
                raise RuntimeError("Cannot install OTLP on a shut-down provider")
            self._runs[run] = processor, set()
        _OTLP_RUN.set(run)
        return run

    def remove(self, run):
        with self._lock:
            entry = self._runs.pop(run, None)
            run.session = None
        if entry is not None:
            # BatchSpanProcessor.shutdown drains ended spans and closes the exporter.
            _shutdown(entry[0])

    def on_start(self, span, parent_context=None):  # noqa: ARG002
        run = _OTLP_RUN.get()
        if run is None:
            return
        context = span.get_span_context()
        if not context.trace_flags.sampled:
            return
        session = run.session
        if session is not None:
            from pace_agent.tracing.session import current_session

            if current_session() is not session:
                return
        with self._lock:
            entry = self._runs.get(run)
            if entry is not None:
                entry[1].add((context.trace_id, context.span_id))

    def _on_ending(self, span):  # noqa: ARG002
        return None

    def on_end(self, span):
        context = span.get_span_context()
        key = (context.trace_id, context.span_id)
        with self._lock:
            for processor, started in self._runs.values():
                if key in started:
                    started.remove(key)
                    processor.on_end(span)
                    break

    def force_flush(self, timeout_millis=30000):
        deadline = monotonic() + timeout_millis / 1000
        with self._lock:
            processors = [processor for processor, _ in self._runs.values()]
        flushed = True
        for processor in processors:
            remaining = int((deadline - monotonic()) * 1000)
            if remaining <= 0:
                return False
            if not processor.force_flush(remaining):
                flushed = False
        return flushed

    def shutdown(self):
        with self._lock:
            self._closed = True
            runs, self._runs = self._runs, {}
            for run in runs:
                run.session = None
        for processor, _ in runs.values():
            _shutdown(processor)


def _shutdown(processor_or_exporter):
    try:
        processor_or_exporter.shutdown()
    except Exception:  # noqa: BLE001
        pass


class _RunStamp:
    """Span processor tagging each span, PACE Agent's and other frameworks' alike, with the
    trace session and characterization run it was started in."""

    def on_start(self, span, parent_context=None):  # noqa: ARG002
        from pace_agent.tracing.store import current_live_run
        from pace_agent.tracing.session import current_session

        attrs = span.attributes or {}
        session = current_session()
        if session is not None and SESSION_ATTR not in attrs:
            span.set_attribute(SESSION_ATTR, session.session_id)
        run = current_live_run()
        if run is not None and RUN_ATTR not in attrs:
            span.set_attribute(RUN_ATTR, int(run))

    def _on_ending(self, span):  # noqa: ARG002
        return None

    def on_end(self, span):  # noqa: ARG002
        return None

    def shutdown(self):
        return None

    def force_flush(self, timeout_millis=30000):  # noqa: ARG002
        return True


class ContentFilter:
    """Redact remote spans by default; add Studio tool aliases when content is enabled."""

    def __init__(self, inner, *, include_content=False):
        self.inner = inner
        self.include_content = include_content

    def export(self, spans):
        from opentelemetry.sdk.trace import Event, ReadableSpan
        from opentelemetry.trace import Link, Status

        content = self.include_content
        outgoing = []
        for s in spans:
            outgoing.append(
                ReadableSpan(
                    name=s.name,
                    context=s.context,
                    parent=s.parent,
                    resource=self._resource(s.resource),
                    attributes=viewer_attributes(s.attributes or {}, content),
                    events=[
                        Event(
                            e.name,
                            viewer_attributes(e.attributes or {}, content),
                            e.timestamp,
                        )
                        for e in s.events
                        if viewer_keeps_event(e.name, e.attributes or {}, content)
                    ],
                    links=[
                        Link(
                            link.context,
                            viewer_attributes(link.attributes or {}, content),
                        )
                        for link in s.links
                    ],
                    kind=s.kind,
                    status=s.status if content else Status(s.status.status_code),
                    start_time=s.start_time,
                    end_time=s.end_time,
                    instrumentation_scope=self._scope(s.instrumentation_scope),
                )
            )
        return self.inner.export(outgoing)

    def _resource(self, resource):
        from opentelemetry.sdk.resources import Resource

        attrs = dict(resource.attributes) if resource is not None else {}
        kept = viewer_attributes(attrs, self.include_content)
        if kept == attrs:
            return resource
        return Resource(kept, resource.schema_url)

    def _scope(self, scope):
        from opentelemetry.sdk.util.instrumentation import InstrumentationScope

        attrs = dict(getattr(scope, "attributes", None) or {})
        kept = viewer_attributes(attrs, self.include_content)
        if kept == attrs:
            return scope
        return InstrumentationScope(scope.name, scope.version, scope.schema_url, kept)

    def shutdown(self):
        return self.inner.shutdown()

    def force_flush(self, timeout_millis=30000):
        return self.inner.force_flush(timeout_millis)


class OtlpJsonFileExporter:
    """Append spans to ``path`` as OTLP JSON: one ``ExportTraceServiceRequest`` per line, the
    format of the OpenTelemetry Collector's file exporter (readable by its
    ``otlpjsonfile`` receiver)."""

    def __init__(self, path):
        self.path = path
        self.written = 0
        self._f = open(path, "a", encoding="utf-8")
        os.chmod(path, 0o600)

    def export(self, spans):
        from opentelemetry.sdk.trace.export import SpanExportResult

        if self._f is None:
            return SpanExportResult.SUCCESS
        if spans:
            self._f.write(json.dumps(otlp_json(spans), ensure_ascii=False) + "\n")
            self._f.flush()
            self.written += len(spans)
        return SpanExportResult.SUCCESS

    def close(self):
        if self._f is not None:
            self._f.close()
            self._f = None

    def shutdown(self):
        self.close()

    def force_flush(self, timeout_millis=30000):  # noqa: ARG002
        return True


_ID_KEYS = ("traceId", "spanId", "parentSpanId")


def map_otlp_json_ids(doc, convert):
    """Convert the ID fields (not arbitrary bytes attributes) of an OTLP JSON request."""
    for rs in doc.get("resourceSpans", []):
        for ss in rs.get("scopeSpans", []):
            for span in ss.get("spans", []):
                for obj in (span, *span.get("links", [])):
                    for key in _ID_KEYS:
                        if obj.get(key):
                            obj[key] = convert(obj[key])


def otlp_json(spans):
    """``spans`` as an OTLP/JSON ``ExportTraceServiceRequest`` dict (ids as hex strings, enums
    as integers, as the OTLP JSON encoding requires)."""
    import base64

    from google.protobuf.json_format import MessageToDict
    from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans

    doc = MessageToDict(encode_spans(spans), use_integers_for_enums=True)
    map_otlp_json_ids(doc, lambda value: base64.b64decode(value).hex())
    return doc


def uninstall_tracing(provider, previous):
    """Flush pending spans and close this run's OTLP exporter, if installed.

    ``set_tracer_provider`` is write-once; shutting the provider down would
    drop traces from later tasks in this process (multi-query profile, tests).
    """
    if isinstance(previous, (_OtlpRun, _Installed)):
        previous.close()
    elif provider is not None:
        try:
            provider.force_flush()
        except Exception:  # noqa: BLE001
            pass


_SDK_MISSING = False


def _tracer():
    global _SDK_MISSING
    if _SDK_MISSING:
        return None
    try:
        from opentelemetry import trace
        from opentelemetry.sdk.trace import TracerProvider
    except ImportError:
        _SDK_MISSING = True
        return None
    try:
        provider = trace.get_tracer_provider()
        if not isinstance(provider, TracerProvider):
            return None
        return trace.get_tracer("pace-agent")
    except Exception:  # noqa: BLE001
        return None


@contextmanager
def genai_span(operation, **attrs):
    """Start a GenAI span, or a no-op if no SDK TracerProvider is installed."""
    tracer = _tracer()
    if tracer is None:
        yield None
        return
    from opentelemetry.trace import SpanKind, Status, StatusCode

    kind = (
        SpanKind.CLIENT
        if operation in ("chat", "complete", "embeddings")
        else SpanKind.INTERNAL
    )
    target = (
        attrs.get("gen_ai.request.model")
        or attrs.get("gen_ai.tool.name")
        or attrs.get("gen_ai.agent.name")
    )
    with tracer.start_as_current_span(
        f"{operation} {target}" if target else operation,
        kind=kind,
        record_exception=False,
        set_status_on_exception=False,
    ) as span:
        span.set_attribute("gen_ai.operation.name", operation)
        set_attributes(span, attrs)
        try:
            yield span
        except Exception as exc:  # noqa: BLE001
            span.set_status(Status(StatusCode.ERROR, str(exc)[:200]))
            span.set_attribute("error.type", type(exc).__name__)
            span.record_exception(exc)
            raise


def set_attributes(span, attrs):
    """Set ``attrs`` on ``span`` (a no-op for None), skipping None values and JSON-encoding
    the structured ones, which OpenTelemetry attributes cannot hold."""
    if span is None:
        return
    for key, value in attrs.items():
        if value is None:
            continue
        if isinstance(value, (dict, list, tuple)) and not (
            isinstance(value, (list, tuple)) and all(isinstance(v, str) for v in value)
        ):
            value = json.dumps(value, default=str, ensure_ascii=False)
        span.set_attribute(key, value)


def tool_span(name, bucket=None, tier=None):
    """Span around a PACE Agent tool dispatch (no-op without a TracerProvider)."""
    return genai_span(
        "execute_tool",
        **{
            "gen_ai.tool.name": name,
            "pace.tool.bucket": bucket,
            "pace.tool.tier": tier,
        },
    )


def agent_span(name, **attrs):
    """Root GenAI span for one agent task. LLM and tool spans nest under it."""
    payload = {"gen_ai.agent.name": name}
    payload.update(attrs)
    return genai_span("invoke_agent", **payload)


def task_completed(result):
    """The completion value reported by PACE, independent of answer correctness."""
    return (
        result.get("reached_answer") if isinstance(result, dict) else result is not None
    )


def task_output_messages(answer):
    """An actual final answer in GenAI message format, or None when there is no answer."""
    if answer is None:
        return None
    text = (
        answer
        if isinstance(answer, str)
        else json.dumps(answer, default=str, ensure_ascii=False)
    )
    return [{"role": "assistant", "parts": [{"type": "text", "content": text}]}]


def set_task_status(span, completed):
    """Only task boundaries with a known outcome get an explicit span status."""
    if span is None or not isinstance(completed, bool):
        return
    from opentelemetry.trace import Status, StatusCode

    span.set_attribute(TASK_OUTCOME_ATTR, "completed" if completed else "incomplete")
    if completed:
        span.set_status(Status(StatusCode.OK))
    else:
        span.set_attribute("error.type", TASK_INCOMPLETE)
        span.set_status(Status(StatusCode.ERROR))


def set_usage(span, prompt=None, completion=None, cached=None):
    if span is None:
        return
    if prompt is not None:
        span.set_attribute("gen_ai.usage.input_tokens", int(prompt))
    if completion is not None:
        span.set_attribute("gen_ai.usage.output_tokens", int(completion))
    if cached is not None:
        span.set_attribute("gen_ai.usage.cache_read_input_tokens", int(cached))


# keep the name importable for tests that want a guaranteed no-op context
noop_span = nullcontext
