# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""Active tracing session: LLM API calls and tool calls as OpenTelemetry GenAI
spans, written to an OTLP JSON file and the DuckDB dump derived from them."""

from __future__ import annotations

import contextlib
import contextvars
import copy
import os
import tempfile
import uuid
from pathlib import Path

from pace_agent.tracing.store import DuckDBTraceStore, NullTraceStore, dumps
from pace_agent.otel import SESSION_ATTR, otel_block, env_flag

_active = contextvars.ContextVar("pace_agent_otel_session", default=None)
# set inside a run with tracing off, which records nothing even when nested in a traced one
_disabled = contextvars.ContextVar("pace_agent_otel_disabled", default=False)

# recorded op arguments and outputs (page HTML, sandbox output, …) are cut to this many
# characters on the span; the replay recording keeps them whole
_OP_CONTENT = 4000


def current_session():
    return _active.get()


def carry_tracing():
    """The calling thread's tracing scope (trace session, live run, OpenTelemetry parent
    span) as ``within(fn)``, which runs ``fn()`` under it when called from a thread that has
    none: a plain ``ThreadPoolExecutor`` worker does not copy context variables."""
    from pace_agent.tracing.store import _LIVE_RUN

    session, run = current_session(), _LIVE_RUN.get()
    try:
        from opentelemetry import context as otel
    except ImportError:
        otel = None
    parent = otel.get_current() if otel is not None else None

    def within(fn):
        if session is None or current_session() is not None or _disabled.get():
            return fn()
        tokens = [(_active, _active.set(session)), (_LIVE_RUN, _LIVE_RUN.set(run))]
        attached = otel.attach(parent) if otel is not None else None
        try:
            return fn()
        finally:
            if attached is not None:
                otel.detach(attached)
            for var, token in reversed(tokens):
                var.reset(token)

    return within


def traced_tool(name, arguments, fn, *, llm=None, op=None, tool_call_id=None):
    """Run ``fn()`` as the tool call ``name``: recorded in the active trace session (a no-op
    without one), and with any model call made inside it attributed to that tool.

    The one way a tool call is traced: model-requested tools (``run_tool_loop``, agents that
    dispatch their own), under the model's ``tool_call_id`` when it gave one, and, with
    ``op``, the PACE Agent op the recorder dispatches.
    """
    from pace_agent.capture import current_capture

    ctx = current_capture()
    if ctx is not None and op is None:
        ctx.agent_tool_calls += 1
    session = current_session()
    if session is None or _is_replay(llm):
        return fn()
    return session.record_tool(
        name, arguments, fn, llm=llm, op=op, tool_call_id=tool_call_id
    )


def _is_replay(llm):
    return getattr(llm, "_tape", None) is not None and not getattr(
        llm, "_recording", False
    )


def apply_otel_cli(cfg, enabled=True):
    """``--otel``: turn tracing on (default DuckDB path unless the config names one) over
    the config and environment, storing the run in its trace dump alone; or turn it off.
    """
    block = dict(otel_block(cfg))
    if enabled:
        block["enabled"] = True
        if not block.get("duckdb"):
            block["duckdb"] = True
    else:
        block["enabled"] = False
        block["duckdb"] = False
    cfg.otel = block
    # travels with the config when it is copied/pickled for workers
    cfg._otel_cli = enabled
    return cfg


def otel_only(cfg):
    """Whether the run is stored in its trace dump alone, with no ``trajectory.msgpack`` or
    ``trace.json``: the case under ``--otel``."""
    return (
        bool(getattr(cfg, "_otel_cli", False))
        and otel_block(cfg).get("enabled") is not False
    )


def add_otel_args(parser):
    """``--otel``; everything else about tracing lives in the config's ``otel`` block."""
    parser.add_argument(
        "--otel",
        action="store_true",
        help="Trace LLM and tool calls as OpenTelemetry spans: <out>/otel_traces.jsonl "
        "(OTLP JSON) and the DuckDB tables derived from them, which then hold the whole "
        "run (no trajectory.msgpack or trace.json)",
    )
    return parser


def resolve_duckdb_path(cfg, out_dir):
    """Return the DuckDB path if tracing is enabled, else None.

    Precedence: CLI (``apply_otel_cli``) > config ``otel.enabled``
    > env ``PACE_AGENT_OTEL`` / ``PACE_AGENT_OTEL_DUCKDB`` >
    config ``otel_traces.duckdb``.
    """
    block = otel_block(cfg)
    if block.get("enabled") is False:
        return None
    env_gate = env_flag(os.environ.get("PACE_AGENT_OTEL"))
    if env_gate is False and block.get("enabled") is not True:
        return None
    specified = block.get("duckdb")
    env = (
        None
        if getattr(cfg, "_otel_per_task_dump", False)
        else os.environ.get("PACE_AGENT_OTEL_DUCKDB")
    )
    if env_flag(env) is False:
        env = None
    enabled_flag = block.get("enabled") is True or env_gate is True
    if specified in (None, False, "") and not env and not enabled_flag:
        return None
    if specified not in (None, False, "", True) and specified != 1:
        return os.path.abspath(str(specified))
    if env and env_flag(env) is not True:
        return os.path.abspath(env)
    return os.path.join(out_dir, "otel_traces.duckdb")


def per_task_dumps(cfg):
    """Point a multi-task run's tracing at one dump per task directory.

    Parallel workers cannot share one DuckDB file (each holds a write lock), and optimize reads
    each ``query_<i>/otel_traces.duckdb``. An explicit path from config or the environment
    is therefore turned into the per-task default. Returns the dropped path, or None.
    """
    specified = resolve_duckdb_path(cfg, "")
    if not specified or not os.path.isabs(specified):
        return None
    cfg.otel = {**otel_block(cfg), "duckdb": True}
    # Do not mutate the environment: the override is specific to this run and
    # travels with the config when it is copied/pickled for workers.
    cfg._otel_per_task_dump = True
    return specified


OTEL_FILE = "otel_traces.jsonl"


def otel_path(duckdb_path):
    """The OTLP JSON span file written alongside the DuckDB dump ``duckdb_path``."""
    base = os.path.basename(duckdb_path)
    if base == "otel_traces.duckdb":
        return os.path.join(os.path.dirname(duckdb_path), OTEL_FILE)
    return os.path.splitext(duckdb_path)[0] + ".otel.jsonl"


class TraceSession:
    """One traced run. Its model and tool calls are OpenTelemetry spans; with a DuckDB
    ``store``, an exporter of the session's spans writes them to it, so the store's trace
    tables hold exactly what the spans say."""

    def __init__(
        self,
        store,
        *,
        session_id=None,
        provider_key="pace_agent",
        meta=None,
        export_store=True,
    ):
        self.store = store
        self.session_id = session_id or uuid.uuid4().hex[:12]
        self.provider_key = provider_key
        self.meta = meta or {}
        self._seq = 0
        self._llm_wrapped = []
        self._sent = {}  # id(llm) -> the messages of its previous call
        self.last_trace_id = None
        if export_store:
            self._install_store_exporter()

    def _install_store_exporter(self):
        """Send this session's spans to the store, until the store closes."""
        if not isinstance(self.store, NullTraceStore):
            from pace_agent.tracing.exporter import DuckDBSpanExporter
            from pace_agent.otel import add_span_exporter

            exporter = DuckDBSpanExporter(self.store, self)
            try:
                detach = add_span_exporter(exporter, session=self)
            except ImportError as exc:
                raise ImportError(
                    "Dumping traces to DuckDB needs the OpenTelemetry SDK. Install it "
                    "with: pip install 'pace-agent[otel]'"
                ) from exc
            self.store.on_close(detach)
            self.store.on_close(exporter.flush)

    def next_ids(self):
        self._seq += 1
        req = f"req-{self._seq}"
        return f"trace-{self.session_id}-{req}", req

    def attach_llm(self, llm):
        """Trace ``llm``'s model calls (``chat``, ``complete``, ``send``) until this session
        ends. Each call is recorded in the session active when it is made, so a nested run
        reusing the client records into its own session; a call from a thread that carries
        no session (a plain worker thread) is recorded here, and one inside a run with
        tracing off nowhere."""
        if llm is None or getattr(llm, "_pace_otel_traced", False):
            return llm
        orig = {
            "chat": llm.chat,
            "complete": llm.complete,
            "send": getattr(llm, "send", None),
        }

        def traced(kind):
            def call(messages, *args, **kw):
                session = current_session() or (None if _disabled.get() else self)
                if session is None or _is_replay(llm):
                    return orig[kind](messages, *args, **kw)
                return session._llm_call(llm, orig[kind], messages, kind, args, kw)

            return call

        for kind, fn in orig.items():
            if fn is not None:
                setattr(llm, kind, traced(kind))
        llm._pace_otel_traced = True
        self._llm_wrapped.append((llm, orig))
        return llm

    def persist_trajectory(self, traj, trace=None):
        """Write the recorded run in full: its ops, model turns (with their requests when
        recorded with ``--trace``), page snapshots and run state, so the dump alone replays
        like ``trajectory.msgpack``. ``trace`` is the step log ``trace.json`` would hold.
        """
        from pace_agent.replay import codec

        if traj is None:
            return
        if hasattr(traj, "_for_persist"):
            traj = traj._for_persist()
        sid = f"trace-{self.session_id}"
        requests = list(getattr(traj, "llm_requests", None) or [])
        for i, response in enumerate(getattr(traj, "llm_tape", None) or []):
            req = requests[i] if i < len(requests) else None
            usage = (req or {}).get("usage") or {}
            self.store.insert_pace_llm(
                {
                    "seq": i,
                    "session_id": sid,
                    "kind": (req or {}).get("kind"),
                    "latency_s": (req or {}).get("latency_s"),
                    "prompt_tokens": usage.get("prompt"),
                    "completion_tokens": usage.get("completion"),
                    "response": codec.dumps(response),
                    "request": codec.dumps(req) if req is not None else None,
                }
            )
        tools = list(getattr(traj, "tools", None) or [])
        for i, call in enumerate(tools):
            payload = codec.dumps(
                {"args": call.args, "kw": call.kw, "output": call.output}
            )
            self.store.insert_pace_op(
                {
                    "seq": i,
                    "session_id": f"trace-{self.session_id}",
                    "op": call.op,
                    "bucket": call.bucket,
                    "io_pattern": 1 if call.io_pattern else 0,
                    "naive_time_s": float(call.naive_time or 0.0),
                    "payload": payload,
                }
            )
        snaps = list((traj.meta or {}).get("snapshots") or [])
        plain = all(isinstance(s, str) for s in snaps)
        if plain:
            for i, html in enumerate(snaps):
                self.store.insert_page_snapshot(i, html)
        meta = dict(traj.meta or {})
        has_snapshots = "snapshots" in meta
        meta.pop("snapshots", None)
        state = {
            "meta": meta,
            "has_snapshots": has_snapshots,
            # snapshots that are not plain HTML text round-trip here instead of page_snapshots
            "snapshots": None if plain else snaps,
            "shim_buckets": getattr(traj, "shim_buckets", None) or {},
            "run_metrics": getattr(traj, "run_metrics", None) or {},
            "has_requests": bool(requests),
        }
        self.store.insert_run_meta(
            {
                "session_id": sid,
                "e2e": float(getattr(traj, "e2e", 0.0) or 0.0),
                "llm_time": float(getattr(traj, "llm_time", 0.0) or 0.0),
                "agent": meta.get("agent"),
                "replay_mode": meta.get("replay_mode"),
                "meta_json": dumps(meta),
                "state": codec.dumps(state),
                "trace_json": dumps(trace) if trace is not None else None,
            }
        )

    def detach_llms(self):
        for llm, orig in self._llm_wrapped:
            for kind, fn in orig.items():
                if fn is not None:
                    setattr(llm, kind, fn)
            llm._pace_otel_traced = False
        self._llm_wrapped.clear()
        self._sent.clear()

    def record_tool(self, name, arguments, fn, *, llm=None, op=None, tool_call_id=None):
        """Run ``fn()`` as the tool call ``name``: an ``execute_tool`` span carrying its
        arguments and result, from which the exporter writes the ``tool_calls`` /
        ``tool_results`` rows. Without ``op`` it is a tool the model requested (a
        ``function``, attributed to the model call that requested it, under the model's
        ``tool_call_id``); with it, the PACE Agent op the recorder dispatched (an agent-side
        ``extension``, content cut to ``_OP_CONTENT``)."""
        from pace_agent.otel import set_attributes, tool_span
        from pace_agent.progress import component

        tool_call_id = tool_call_id or f"call_{uuid.uuid4().hex[:16]}"
        requested_by = self.last_trace_id
        limit = _OP_CONTENT if op is not None else None
        attrs = {
            SESSION_ATTR: self.session_id,
            "gen_ai.tool.call.id": tool_call_id,
            "gen_ai.tool.call.arguments": (
                arguments
                if isinstance(arguments, str) and limit is None
                else dumps(arguments, limit=limit)
            ),
            "pace_agent.call_index": 0,
        }
        if op is None:
            api_family, endpoint_id, _path = _llm_surface(llm, kind="chat")
            bucket, tier = "llm_tool", "live"
            attrs.update(
                {
                    "gen_ai.tool.type": "function",
                    "gen_ai.request.model": getattr(llm, "model", None),
                    "pace_agent.trace_id": requested_by
                    or f"trace-{self.session_id}-tool-{tool_call_id}",
                    "pace_agent.api_family": api_family,
                    "pace_agent.endpoint_id": endpoint_id,
                    "pace_agent.source_api_shape": "openai_chat_function_call",
                }
            )
        else:
            bucket, tier = op.bucket, "naive"
            attrs.update(
                {
                    "gen_ai.tool.type": "extension",
                    "pace_agent.api_family": "pace_agent",
                    "pace_agent.endpoint_id": f"op.{op.bucket}" if op.bucket else "op",
                    "pace_agent.source_api_shape": "pace_op",
                }
            )
        with tool_span(name, bucket=bucket, tier=tier) as span:
            set_attributes(span, attrs)
            try:
                if op is None:
                    with component(name):
                        output = fn()
                else:
                    output = fn()
            finally:
                # a model call inside the tool (browse_web's own agent) must not become the
                # requester of the sibling tools the same model turn asked for
                self.last_trace_id = requested_by
            text = output if isinstance(output, str) else dumps(output)
            if limit is not None and len(text) > limit:
                text = text[:limit] + f"...({len(text)} chars)"
            set_attributes(span, {"gen_ai.tool.call.result": text})
            return output

    def _llm_call(self, llm, orig, messages, kind, args=(), kw=None):
        """Make one model call, ``orig(messages, *args, **kw)``, inside a GenAI ``chat`` /
        ``text_completion`` span carrying the request, the reply and its usage, from which
        the exporter writes the ``traces`` row. ``kind`` is the client method: ``chat``,
        ``complete`` or ``send`` (a client-owned conversation, given only its new
        messages)."""
        from pace_agent.tracing.exporter import (
            COMPONENT_ATTR,
            INPUT_OFFSET_ATTR,
            INPUT_TOOL_RESULTS_ATTR,
            genai_input_messages,
            genai_output_messages,
            tool_result_count,
        )
        from pace_agent.otel import genai_span, set_attributes, set_usage
        from pace_agent.progress import current_component

        kw = kw or {}
        trace_id, request_id = self.next_ids()
        self.last_trace_id = trace_id
        model = kw.get("model") or getattr(llm, "model", None) or ""
        tools = (
            (kw.get("tools") or (args[0] if args else None)) if kind == "chat" else None
        )
        conversation = (
            [*(getattr(llm, "_history", None) or []), *messages]
            if kind == "send"
            else messages
        )
        offset = self._already_sent(llm, conversation)
        usage_seen = len(getattr(llm, "prompt_tokens", None) or [])
        with genai_span(
            "text_completion" if kind == "complete" else "chat",
            **{
                "gen_ai.request.model": model,
                "gen_ai.provider.name": self.provider_key,
            },
        ) as span:
            set_attributes(
                span,
                {
                    SESSION_ATTR: self.session_id,
                    COMPONENT_ATTR: current_component(),
                    "gen_ai.input.messages": genai_input_messages(
                        conversation[offset:]
                    ),
                    INPUT_OFFSET_ATTR: offset or None,
                    INPUT_TOOL_RESULTS_ATTR: (
                        tool_result_count(conversation) if offset else None
                    ),
                    "gen_ai.tool.definitions": list(tools) if tools else None,
                    "pace_agent.kind": kind,
                    "pace_agent.trace_id": trace_id,
                    "pace_agent.request_id": request_id,
                    **{
                        f"pace_agent.meta.{k}": str(v)
                        for k, v in (self.meta or {}).items()
                    },
                },
            )
            try:
                result = orig(messages, *args, **kw)
            finally:
                # the backend is chosen lazily (and may fall back) during the call
                api_family, endpoint_id, path = _llm_surface(
                    llm, kind=kind, model=model, target=kw.get("target")
                )
                set_attributes(
                    span,
                    {
                        "gen_ai.conversation.id": getattr(
                            llm, "_prev_response_id", None
                        ),
                        "pace_agent.api_family": api_family,
                        "pace_agent.endpoint_id": endpoint_id,
                        "pace_agent.request_path": path,
                    },
                )
            # a client records usage only for a call that succeeded
            if len(getattr(llm, "prompt_tokens", None) or []) > usage_seen:
                usage = _usage_of(llm)
                set_usage(
                    span,
                    prompt=usage.get("prompt"),
                    completion=usage.get("completion"),
                    cached=usage.get("cached"),
                )
            output = genai_output_messages(result, kind)
            set_attributes(
                span,
                {
                    "gen_ai.response.model": model,
                    "gen_ai.output.messages": output,
                    "gen_ai.response.finish_reasons": [output[0]["finish_reason"]],
                },
            )
            return result

    def _already_sent(self, llm, messages):
        """How many leading ``messages`` ``llm`` was sent on its previous call. An agent
        resends the whole conversation every turn, so recording all of it on every span
        makes the trace grow with the square of the turns; a span records only the messages
        after these (the GenAI conventions let instrumentations filter input messages).
        """
        if not isinstance(messages, list):
            self._sent.pop(id(llm), None)
            return 0
        previous = self._sent.get(id(llm))
        # a copy of each message: agents rewrite earlier messages in place (GAIA's context
        # budget replaces a tool result's content), and an edited prefix is recorded again
        self._sent[id(llm)] = [copy.copy(m) for m in messages]
        if previous and messages[: len(previous)] == previous:
            return len(previous)
        return 0


def _llm_surface(llm, *, kind, model=None, target=None):
    """``(api_family, endpoint_id, request_path)`` of the backend ``llm`` used for a ``kind``
    call: tool-calling ``chat`` has its own backend per (target, model)."""
    if kind == "chat":
        backends = getattr(llm, "_chat_apis", None) or {}
        backend = backends.get((target, model or getattr(llm, "model", None)))
        api = getattr(backend, "kind", None)
    else:
        api = getattr(getattr(llm, "_api", None), "kind", None) or getattr(
            llm, "api", None
        )
    if api == "anthropic":
        return "anthropic", "messages.create", "/v1/messages"
    # tool-calling turns always use /chat/completions, even on a /responses client
    if kind != "chat" and api == "responses":
        return "openai", "responses.create", "/v1/responses"
    return "openai", "chat.completions.create", "/v1/chat/completions"


def _usage_of(llm):
    def last(xs):
        xs = list(getattr(llm, xs, None) or [])
        return xs[-1] if xs else None

    return {
        "prompt": last("prompt_tokens"),
        "completion": last("completion_tokens"),
        "cached": last("cached_tokens"),
        "reasoning": last("reasoning_tokens"),
    }


@contextlib.contextmanager
def tracing_run(cfg, out_dir, *, llm=None, meta=None, attach_llm=True):
    """Dump LLM/tool traces for one profile run (DuckDB and/or OTLP), or yield None.

    ``attach_llm`` wraps ``LLMClient.chat``/``complete``/``send`` to record LLM turns directly. Set it
    ``False`` for workloads whose framework already emits OpenTelemetry LLM spans
    (``AGENTSCOPE_NATIVE``, e.g. an AgentScope ``Agent`` with ``TracingMiddleware``): the
    DuckDB exporter captures those, so wrapping the client too would record every call twice.
    """
    from pace_agent.tracing.tracelog import trace_log
    from pace_agent.otel import (
        install_tracing,
        resolve_otlp_endpoint,
        tracing_requested,
        uninstall_tracing,
    )

    path = resolve_duckdb_path(cfg, out_dir)
    otlp = resolve_otlp_endpoint(cfg)
    if not path and not otlp and not tracing_requested(cfg, out_dir):
        # A disabled run nested inside another run must not join its trace.
        token, off = _active.set(None), _disabled.set(True)
        try:
            yield None
        finally:
            _disabled.reset(off)
            _active.reset(token)
        return
    provider = otel_block(cfg).get("provider_key") or (
        os.environ.get("PACE_AGENT_OTEL_PROVIDER") or "pace_agent"
    )
    with contextlib.ExitStack() as artifacts:
        store = DuckDBTraceStore(path, fresh=True) if path else NullTraceStore()
        if path:
            artifacts.callback(store.close, publish=False)
        session = TraceSession(
            store, provider_key=provider, meta=meta, export_store=False
        )
        started = False
        completed = False
        try:
            with contextlib.ExitStack() as run:
                token, on = _active.set(session), _disabled.set(False)
                run.callback(_active.reset, token)
                run.callback(_disabled.reset, on)
                try:
                    otel_handle = install_tracing(cfg, session=session)
                except ImportError:
                    if otlp or path:
                        raise
                    trace_log(
                        "OpenTelemetry SDK not installed — no spans are recorded "
                        "(install the 'otel' extra)"
                    )
                else:
                    run.callback(uninstall_tracing, *otel_handle)
                if path:
                    from pace_agent.otel import OtlpJsonFileExporter, add_span_exporter

                    session._install_store_exporter()
                    span_path = otel_path(path)
                    with tempfile.NamedTemporaryFile(
                        dir=os.path.dirname(os.path.abspath(span_path)), delete=False
                    ) as tmp:
                        staged_spans = Path(tmp.name)
                    artifacts.callback(staged_spans.unlink, missing_ok=True)
                    span_file = OtlpJsonFileExporter(staged_spans)
                    run.callback(span_file.close)
                    run.callback(add_span_exporter(span_file, session=session))
                    trace_log(f"tracing to {span_path} (OTLP JSON) and {store.path}")
                run.callback(session.detach_llms)
                if llm is not None and attach_llm:
                    session.attach_llm(llm)
                started = True
                yield session
            completed = True
        finally:
            if started and path and (completed or not store.replacing):
                # Keep diagnostics for a failed first capture, but never replace a
                # previous dump with a failed recapture.
                store.close()
                os.replace(staged_spans, span_path)
