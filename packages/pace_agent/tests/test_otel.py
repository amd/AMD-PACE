# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

import json
import os
import shutil
import tempfile
import unittest
from unittest.mock import Mock, patch

from pace_agent.config import RunConfig
from pace_agent.otel import (
    genai_span,
    install_tracing,
    otlp_content,
    resolve_otlp_endpoint,
    set_usage,
    tool_span,
    uninstall_tracing,
)
from tests.stubs import StubLLM


def _sdk():
    try:
        from opentelemetry.sdk.trace import TracerProvider  # noqa: F401

        return True
    except ImportError:
        return False


def _memory_exporter():
    try:
        from opentelemetry.sdk.trace.export import InMemorySpanExporter
    except ImportError:
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
            InMemorySpanExporter,
        )
    return InMemorySpanExporter()


class TestOtlpResolve(unittest.TestCase):
    def test_config_wins_over_the_environment_and_can_turn_it_off(self):
        from pace_agent.otel import tracing_requested

        env = {
            "OTEL_EXPORTER_OTLP_ENDPOINT": "http://env:4318/",
            "PACE_AGENT_OTEL": "true",
        }
        with patch.dict(os.environ, env):
            self.assertEqual(resolve_otlp_endpoint(RunConfig()), "http://env:4318")
            explicit = RunConfig(otel={"otlp_endpoint": "http://collector:4318"})
            self.assertEqual(resolve_otlp_endpoint(explicit), "http://collector:4318")
            self.assertIsNone(
                resolve_otlp_endpoint(RunConfig(otel={"otlp_endpoint": False}))
            )
            disabled = RunConfig(otel={"enabled": False})
            self.assertIsNone(resolve_otlp_endpoint(disabled))
            self.assertFalse(tracing_requested(disabled))


@unittest.skipUnless(_sdk(), "opentelemetry SDK is not installed")
class TestGenAiSpans(unittest.TestCase):
    def setUp(self):
        self.exporter = _memory_exporter()
        self.provider, self.prev = install_tracing(
            RunConfig(otel={"enabled": False}), extra_exporters=(self.exporter,)
        )
        self.addCleanup(lambda: uninstall_tracing(self.provider, self.prev))

    def test_chat_span_carries_genai_attributes(self):
        with genai_span(
            "chat",
            **{"gen_ai.request.model": "test-model", "gen_ai.provider.name": "pace"},
        ) as span:
            set_usage(span, prompt=12, completion=4, cached=2)
        self.provider.force_flush()
        spans = self.exporter.get_finished_spans()
        self.assertTrue(spans)
        attrs = dict(spans[-1].attributes or {})
        self.assertEqual(attrs.get("gen_ai.operation.name"), "chat")
        self.assertEqual(attrs.get("gen_ai.request.model"), "test-model")
        self.assertEqual(attrs.get("gen_ai.usage.input_tokens"), 12)
        self.assertEqual(attrs.get("gen_ai.usage.output_tokens"), 4)

    def test_llm_wrap_emits_a_chat_span(self):
        from pace_agent.tracing.store import NullTraceStore
        from pace_agent.tracing.session import TraceSession

        llm = StubLLM(replies=["ok"])
        session = TraceSession(NullTraceStore())
        session.attach_llm(llm)
        try:
            llm.complete([{"role": "user", "content": "hi"}])
        finally:
            session.detach_llms()
        self.provider.force_flush()
        spans = self.exporter.get_finished_spans()
        names = [s.attributes.get("gen_ai.operation.name") for s in spans]
        self.assertIn("text_completion", names)
        span = spans[names.index("text_completion")]
        out = json.loads(span.attributes["gen_ai.output.messages"])
        self.assertEqual(out[0]["parts"], [{"type": "text", "content": "ok"}])
        self.assertIn('"content": "hi"', span.attributes["gen_ai.input.messages"])

    def test_remote_export_drops_message_content(self):
        from pace_agent.otel import CONTENT_ATTRS, ContentFilter

        inner = _memory_exporter()
        with genai_span(
            "chat",
            **{
                "gen_ai.request.model": "m",
                "gen_ai.input.messages": "[secret]",
                "agentscope.function.input": "[secret]",
            },
        ):
            pass
        span = self.exporter.get_finished_spans()[-1]
        ContentFilter(inner).export([span])
        sent = dict(inner.get_finished_spans()[0].attributes)
        self.assertEqual(sent.get("gen_ai.request.model"), "m")
        self.assertFalse(set(sent) & set(CONTENT_ATTRS))
        self.assertTrue(otlp_content(RunConfig(otel={"otlp_content": True})))
        with patch.dict(
            os.environ, {"OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT": ""}
        ):
            self.assertFalse(otlp_content(RunConfig()))

    def test_remote_export_drops_exception_payload_without_mutating_local_span(self):
        from opentelemetry.trace import StatusCode

        from pace_agent.otel import ContentFilter

        secret = "sensitive exception text"
        with self.assertRaisesRegex(ValueError, secret):
            with genai_span("chat") as span:
                span.set_attribute("exception.message", secret)
                span.add_event("retry", {"attempt": 1, "gen_ai.input.messages": secret})
                span.add_event("gen_ai.client.operation.exception", {"detail": secret})
                span.add_event("framework error", {"exception.stacktrace": secret})
                raise ValueError(secret)

        local = self.exporter.get_finished_spans()[-1]
        inner = _memory_exporter()
        ContentFilter(inner).export([local])
        (remote,) = inner.get_finished_spans()

        self.assertIs(remote.status.status_code, StatusCode.ERROR)
        self.assertIsNone(remote.status.description)
        self.assertEqual(remote.attributes["error.type"], "ValueError")
        self.assertNotIn("exception.message", remote.attributes)
        self.assertEqual([event.name for event in remote.events], ["retry"])
        self.assertEqual(remote.events[0].attributes, {"attempt": 1})

        self.assertEqual(local.status.description, secret)
        self.assertEqual(local.attributes["exception.message"], secret)

        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor

        private = {"gen_ai.input.messages": secret}
        provider = TracerProvider(resource=Resource({"service.name": "s", **private}))
        provider.add_span_processor(
            SimpleSpanProcessor(local_out := _memory_exporter())
        )
        with provider.get_tracer("scope", attributes=private).start_as_current_span(
            "chat"
        ):
            pass
        ContentFilter(inner).export(local_out.get_finished_spans())
        remote = inner.get_finished_spans()[-1]
        self.assertEqual(dict(remote.resource.attributes)["service.name"], "s")
        self.assertNotIn("gen_ai.input.messages", remote.resource.attributes)
        self.assertNotIn(
            "gen_ai.input.messages", remote.instrumentation_scope.attributes
        )
        exception = local.events[-1]
        self.assertEqual(exception.name, "exception")
        self.assertEqual(exception.attributes["exception.message"], secret)
        self.assertIn(secret, exception.attributes["exception.stacktrace"])

    def test_otlp_json_file_holds_the_spans(self):
        from pace_agent.tracing.store import live_run
        from pace_agent.otel import OtlpJsonFileExporter, add_span_exporter

        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        path = os.path.join(tmp, "spans.jsonl")
        out = OtlpJsonFileExporter(path)
        detach = add_span_exporter(out)
        with live_run(3, agent="a"):
            with genai_span("chat", **{"gen_ai.request.model": "m"}):
                pass
        detach()
        out.close()
        with open(path) as f:
            docs = [json.loads(line) for line in f]
        spans = [
            s
            for d in docs
            for rs in d["resourceSpans"]
            for ss in rs["scopeSpans"]
            for s in ss["spans"]
        ]
        by_name = {s["name"]: s for s in spans}
        chat, agent = by_name["chat m"], by_name["invoke_agent a"]
        self.assertRegex(chat["traceId"], "^[0-9a-f]{32}$")
        self.assertEqual(chat["parentSpanId"], agent["spanId"])
        attrs = {a["key"]: a["value"] for a in chat["attributes"]}
        self.assertEqual(attrs["pace_agent.run"], {"intValue": "3"})
        self.assertEqual(oct(os.stat(path).st_mode & 0o777), "0o600")

    def test_agent_span_parents_llm_and_tools(self):
        from pace_agent.otel import agent_span

        with agent_span("rag_rerank", **{"gen_ai.provider.name": "pace_agent"}):
            with genai_span("chat", **{"gen_ai.request.model": "m"}):
                pass
            with tool_span("dense_embed", bucket="retrieval", tier="naive"):
                pass
        self.provider.force_flush()
        by_op = {}
        for span in self.exporter.get_finished_spans():
            op = (span.attributes or {}).get("gen_ai.operation.name")
            if op:
                by_op[op] = span
        root = by_op["invoke_agent"]
        chat = by_op["chat"]
        tool = by_op["execute_tool"]
        self.assertEqual((root.attributes or {}).get("gen_ai.agent.name"), "rag_rerank")
        self.assertEqual(chat.parent.span_id, root.context.span_id)
        self.assertEqual(tool.parent.span_id, root.context.span_id)

    def test_profile_task_span_status_matches_reported_completion(self):
        from types import SimpleNamespace

        from opentelemetry.trace import StatusCode

        from pace_agent.profile.profiler import profile
        from pace_agent.rundir import RunDir

        statuses = {
            True: StatusCode.OK,
            False: StatusCode.ERROR,
            None: StatusCode.UNSET,
        }
        labels = {True: "completed", False: "incomplete", None: None}
        for outcomes in ((True,), (False,), (None,), (True, False)):
            with self.subTest(outcomes=outcomes), tempfile.TemporaryDirectory() as out:
                self.exporter.clear()
                results = [
                    {"reached_answer": done, "answer": "example" if done else None}
                    for done in outcomes
                ]
                agent = SimpleNamespace(
                    NAME="status-test", REPLAY_SAFE=False, run=Mock(side_effect=results)
                )
                cfg = RunConfig(
                    characterize_runs=len(outcomes),
                    otel={"enabled": False},
                )
                cfg.write_env = False
                with (
                    patch(
                        "pace_agent.profile.profiler.import_agent", return_value=agent
                    ),
                    patch("pace_agent.profile.profiler._llm", return_value=StubLLM()),
                ):
                    profile("status_test", cfg, out)

                completed = RunDir(out).read_result()["completed"]
                spans = self.exporter.get_finished_spans()
                (root,) = [s for s in spans if s.parent is None]
                self.assertEqual(root.status.status_code, statuses[completed])
                self.assertEqual(
                    root.attributes.get("pace.task.outcome"), labels[completed]
                )
                messages = root.attributes.get("gen_ai.output.messages")
                if completed:
                    self.assertEqual(
                        json.loads(messages)[0]["parts"][0]["content"], "example"
                    )
                else:
                    self.assertIsNone(messages)
                self.assertEqual(
                    root.attributes.get("error.type"),
                    "task_incomplete" if completed is False else None,
                )
                self.assertEqual(
                    [s.status.status_code for s in spans if s.parent is not None],
                    [statuses[done] for done in outcomes],
                )


class TestTracingRunOtlpOnly(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)

    def test_otlp_only_does_not_require_duckdb(self):
        from pace_agent.tracing.session import resolve_duckdb_path
        from pace_agent.otel import tracing_requested

        cfg = RunConfig(
            otel={"otlp_endpoint": "http://127.0.0.1:4318", "duckdb": False}
        )
        self.assertTrue(tracing_requested(cfg, self.tmp))
        self.assertIsNone(resolve_duckdb_path(cfg, self.tmp))

    def test_otlp_without_sdk_or_exporter_fails_closed(self):
        from pace_agent.tracing.session import tracing_run

        cfg = RunConfig(
            otel={"otlp_endpoint": "http://127.0.0.1:4318", "duckdb": False}
        )
        if not _sdk():
            with self.assertRaises(ImportError) as ctx:
                install_tracing(cfg)
            self.assertIn("pace-agent[otel]", str(ctx.exception))
            with self.assertRaises(ImportError):
                with tracing_run(cfg, self.tmp):
                    pass
            return
        with patch(
            "pace_agent.otel._otlp_exporter",
            side_effect=ImportError("missing exporter"),
        ):
            with self.assertRaises(ImportError) as ctx:
                install_tracing(cfg)
            self.assertIn("OTLP", str(ctx.exception))
            with self.assertRaises(ImportError):
                with tracing_run(cfg, self.tmp):
                    pass


@unittest.skipUnless(_sdk(), "opentelemetry SDK is not installed")
class TestOtlpRunIsolation(unittest.TestCase):
    def setUp(self):
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.sampling import ALWAYS_ON

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out_dir = tmp.name
        self.provider = TracerProvider(sampler=ALWAYS_ON, shutdown_on_exit=False)
        self.addCleanup(self.provider.shutdown)
        self.exporters = []

        def make_exporter(endpoint, protocol):
            exporter = Mock(wraps=_memory_exporter())
            self.exporters.append((endpoint, protocol, exporter))
            return exporter

        for stub in (
            patch(
                "opentelemetry.trace.get_tracer_provider", return_value=self.provider
            ),
            patch("pace_agent.otel._otlp_exporter", make_exporter),
            patch.dict(
                os.environ,
                {
                    "PACE_AGENT_OTEL": "false",
                    "PACE_AGENT_OTEL_DUCKDB": "false",
                    "OTEL_EXPORTER_OTLP_PROTOCOL": "http/protobuf",
                },
            ),
        ):
            stub.start()
            self.addCleanup(stub.stop)
        self.tracer = self.provider.get_tracer("test-framework")

    def _emit(self, name):
        with self.tracer.start_as_current_span(name) as span:
            span.set_attribute("gen_ai.input.messages", "[sensitive]")
            span.set_attribute("gen_ai.tool.call.arguments", '{"target":"down"}')
            span.set_attribute("gen_ai.tool.call.result", "")

    def _finished(self, endpoint, protocol="http/protobuf"):
        actual_endpoint, actual_protocol, exporter = self.exporters.pop(0)
        self.assertEqual((actual_endpoint, actual_protocol), (endpoint, protocol))
        exporter.shutdown.assert_called_once_with()
        return exporter.get_finished_spans()

    def test_sequential_runs_switch_endpoints_and_policies_and_can_disable(self):
        from pace_agent.tracing.session import tracing_run

        collector_a, collector_b = "http://a:4318", "http://b:4317"
        preexisting = self.tracer.start_span("before any run")
        cases = [
            (collector_a, "http/protobuf", False),
            (collector_a, "http/protobuf", True),
            (collector_b, "grpc", False),
            (collector_a, "http/protobuf", False),
        ]
        with patch.object(
            self.provider, "add_span_processor", wraps=self.provider.add_span_processor
        ) as register:
            for i, (endpoint, protocol, content) in enumerate(cases):
                cfg = RunConfig(
                    otel={
                        "otlp_endpoint": endpoint,
                        "otlp_protocol": protocol,
                        "otlp_content": content,
                        "duckdb": False,
                    }
                )
                with tracing_run(cfg, self.out_dir):
                    if i == 0:
                        preexisting.end()
                        unfinished = self.tracer.start_span("ends during the next run")
                    elif i == 1:
                        unfinished.end()
                    self._emit(f"run {i}")
                self._emit("between runs")

            disabled = RunConfig(otel={"enabled": False, "otlp_endpoint": collector_a})
            with tracing_run(disabled, self.out_dir) as session:
                self.assertIsNone(session)
                self._emit("disabled")
            self.provider.force_flush()
            # Run stamp, session router and reusable dispatcher, regardless of the run count.
            self.assertEqual(register.call_count, 3)

        self.assertEqual(len(self.exporters), len(cases))
        for i, (endpoint, protocol, content) in enumerate(cases):
            (span,) = self._finished(endpoint, protocol)
            self.assertEqual(span.name, f"run {i}")
            self.assertEqual(
                span.attributes.get("gen_ai.input.messages"),
                "[sensitive]" if content else None,
            )
            self.assertEqual(
                span.attributes.get("agentscope.function.input"),
                '{"target":"down"}' if content else None,
            )
            self.assertEqual(
                span.attributes.get("agentscope.function.output"),
                '""' if content else None,
            )
            self.assertEqual(
                span.attributes.get("gen_ai.tool.call.result"), "" if content else None
            )

    def test_nested_runs_do_not_share_exporters_and_flush_on_error(self):
        from pace_agent.tracing.session import tracing_run

        collector_a, collector_b = "http://a:4318", "http://b:4318"
        outer = RunConfig(otel={"otlp_endpoint": collector_a, "duckdb": False})
        inner = RunConfig(otel={"otlp_endpoint": collector_b, "duckdb": False})
        disabled = RunConfig(otel={"enabled": False})

        with tracing_run(outer, self.out_dir):
            self._emit("outer before")
            outer_span = self.tracer.start_span("outer span ended in inner run")
            with tracing_run(disabled, self.out_dir):
                self._emit("nested disabled")
            with self.assertRaisesRegex(RuntimeError, "run failed"):
                with tracing_run(inner, self.out_dir):
                    outer_span.end()
                    self._emit("inner")
                    raise RuntimeError("run failed")
            self._emit("outer after")

        self.assertEqual(len(self.exporters), 2)
        self.assertEqual(
            [span.name for span in self._finished(collector_a)],
            ["outer before", "outer span ended in inner run", "outer after"],
        )
        self.assertEqual(
            [span.name for span in self._finished(collector_b)],
            ["inner"],
        )

    def test_exporter_is_closed_if_processor_setup_fails(self):
        from pace_agent.tracing.session import tracing_run

        endpoint = "http://a:4318"
        cfg = RunConfig(
            otel={
                "otlp_endpoint": endpoint,
                "otlp_protocol": "http/protobuf",
                "duckdb": False,
            }
        )
        with patch(
            "opentelemetry.sdk.trace.export.BatchSpanProcessor",
            side_effect=ValueError("invalid batch settings"),
        ):
            with self.assertRaisesRegex(ValueError, "invalid batch settings"):
                with tracing_run(cfg, self.out_dir):
                    self.fail("run yielded despite failed processor setup")
        self.assertEqual(self._finished(endpoint), ())


if __name__ == "__main__":
    unittest.main()
