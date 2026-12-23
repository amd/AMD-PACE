# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

import json
import os
import pickle
import shutil
import stat
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pace_agent.tracing.store import DuckDBTraceStore
from pace_agent.tracing.session import (
    TraceSession,
    apply_otel_cli,
    per_task_dumps,
    resolve_duckdb_path,
    traced_tool,
    tracing_run,
)
from pace_agent.config import load_config
from pace_agent.toolloop import parse_arguments, run_tool_loop
from tests.stubs import StubLLM


def _tool_turn(name, args, call_id="c1"):
    return {
        "content": None,
        "tool_calls": [{"id": call_id, "name": name, "arguments": json.dumps(args)}],
    }


def _answer_turn(text):
    return {"content": text, "tool_calls": []}


class TestTraceDuckDB(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)

    def _store(self):
        try:
            import duckdb  # noqa: F401
        except ImportError:
            self.skipTest("duckdb is not installed")
        path = os.path.join(self.tmp, "traces.duckdb")
        return path, DuckDBTraceStore(path)

    def test_resolve_from_config_and_env(self):
        cfg = load_config(self._write({"otel": {"duckdb": True}}))
        self.assertEqual(
            resolve_duckdb_path(cfg, self.tmp),
            os.path.join(self.tmp, "otel_traces.duckdb"),
        )
        cfg = load_config(
            self._write({"otel": {"duckdb": os.path.join(self.tmp, "x.duckdb")}})
        )
        self.assertTrue(resolve_duckdb_path(cfg, self.tmp).endswith("x.duckdb"))
        cfg = load_config(self._write({}))
        self.assertIsNone(resolve_duckdb_path(cfg, self.tmp))

        apply_otel_cli(cfg, enabled=True)
        self.assertEqual(
            resolve_duckdb_path(cfg, self.tmp),
            os.path.join(self.tmp, "otel_traces.duckdb"),
        )
        apply_otel_cli(cfg, enabled=False)
        self.assertIsNone(resolve_duckdb_path(cfg, self.tmp))

        cfg = load_config(self._write({"otel": {"duckdb": True}}))
        apply_otel_cli(cfg, enabled=False)
        self.assertIsNone(resolve_duckdb_path(cfg, self.tmp))

        os.environ["PACE_AGENT_OTEL_DUCKDB"] = "1"
        self.addCleanup(os.environ.pop, "PACE_AGENT_OTEL_DUCKDB", None)
        cfg = load_config(self._write({}))
        self.assertEqual(
            resolve_duckdb_path(cfg, self.tmp),
            os.path.join(self.tmp, "otel_traces.duckdb"),
        )
        apply_otel_cli(cfg, enabled=False)
        self.assertIsNone(resolve_duckdb_path(cfg, self.tmp))

    def test_only_the_otel_flag_stores_the_run_in_the_dump_alone(self):
        import copy
        import pickle

        from pace_agent.tracing.session import otel_only

        default = os.path.join(self.tmp, "otel_traces.duckdb")
        cfg = load_config(self._write({"otel": {"duckdb": True}}))
        self.assertEqual(resolve_duckdb_path(cfg, self.tmp), default)
        self.assertFalse(otel_only(cfg))  # tracing from the config keeps the trajectory
        apply_otel_cli(cfg)
        self.assertTrue(otel_only(cfg))
        self.assertTrue(otel_only(copy.copy(cfg)))  # per-task copies
        self.assertTrue(otel_only(pickle.loads(pickle.dumps(cfg))))  # parallel workers
        apply_otel_cli(cfg, enabled=False)
        self.assertFalse(otel_only(cfg))
        self.assertIsNone(resolve_duckdb_path(cfg, self.tmp))

    def test_llm_and_tool_loop_land_in_duckdb(self):
        path, store = self._store()
        store.close()
        llm = StubLLM(
            tool_script=[_tool_turn("echo", {"x": 3}), _answer_turn("done: 4")]
        )
        seen = []

        def dispatch(name, arguments):
            args = parse_arguments(arguments)
            seen.append((name, args["x"]))
            return str(args["x"] + 1)

        class Cfg:
            otel = {"duckdb": path, "provider_key": "test"}

        with tracing_run(Cfg(), self.tmp, llm=llm):
            answer, _messages, events = run_tool_loop(
                llm,
                [{"role": "user", "content": "go"}],
                tools=[
                    {
                        "type": "function",
                        "function": {"name": "echo", "parameters": {}},
                    }
                ],
                dispatch=dispatch,
            )
        self.assertEqual(answer, "done: 4")
        self.assertEqual(seen, [("echo", 3)])
        self.assertEqual(events[0]["output"], "4")

        import duckdb

        con = duckdb.connect(path, read_only=True)
        traces = con.execute(
            "SELECT component, request_model, input_tokens, output_tokens, "
            "response_tool_names_called, success FROM traces ORDER BY started_at_ms"
        ).fetchall()
        # exactly one row per model call (the OTel span of the same call is not re-exported)
        self.assertEqual(len(traces), 2)
        self.assertTrue(all(t[0] == "planner" for t in traces))
        self.assertTrue(all(t[2] == 10 and t[3] == 5 for t in traces))
        self.assertEqual(json.loads(traces[0][4]), ["echo"])
        # one row per executed tool call, with its result
        tools = con.execute("SELECT tool_name FROM tool_calls").fetchall()
        self.assertEqual(tools, [("echo",)])
        results = con.execute("SELECT tool_name FROM tool_results").fetchall()
        self.assertEqual(results, [("echo",)])
        obs = con.execute("SELECT event_type FROM observations").fetchall()
        kinds = {o[0] for o in obs}
        self.assertIn("response.completed", kinds)
        self.assertIn("tool.call", kinds)
        con.close()

    def test_session_records_complete(self):
        path, store = self._store()
        session = TraceSession(store, session_id="abc", provider_key="t")
        llm = StubLLM(replies=["hello"])
        session.attach_llm(llm)
        self.assertEqual(llm.complete([{"role": "user", "content": "hi"}]), "hello")
        session.detach_llms()
        store.close()
        import duckdb

        con = duckdb.connect(path, read_only=True)
        n, endpoint, who = con.execute(
            "SELECT COUNT(*), MIN(endpoint_id), MIN(component) FROM traces"
        ).fetchone()
        self.assertEqual(n, 1)
        self.assertEqual(endpoint, "chat.completions.create")
        self.assertEqual(who, "planner")
        con.close()

    def test_chat_forwards_model_override(self):
        path, store = self._store()
        session = TraceSession(store, session_id="m", provider_key="t")
        llm = StubLLM(tool_script=[_answer_turn("ok")])
        seen = {}
        orig = llm.chat

        def chat(messages, tools=None, tool_choice="auto", model=None, target=None):
            seen.update(model=model, target=target)
            return orig(messages, tools=tools, tool_choice=tool_choice)

        llm.chat = chat
        session.attach_llm(llm)
        llm.chat([{"role": "user", "content": "hi"}], model="other", target="t2")
        session.detach_llms()
        store.close()
        self.assertEqual(seen, {"model": "other", "target": "t2"})
        import duckdb

        con = duckdb.connect(path, read_only=True)
        self.assertEqual(
            con.execute("SELECT request_model FROM traces").fetchone()[0], "other"
        )
        con.close()

    def test_a_model_span_records_only_the_messages_new_since_the_previous_call(self):
        self._store()[1].close()

        class Cfg:
            otel = {"duckdb": True, "otlp_endpoint": False}

        llm = StubLLM(tool_script=[_answer_turn("a1"), _answer_turn("a2")])
        history = [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "q1"},
        ]
        with tracing_run(Cfg(), self.tmp, llm=llm):
            history.append(
                {"role": "assistant", "content": llm.chat(history)["content"]}
            )
            history.append({"role": "user", "content": "q2"})
            llm.chat(history)
        with open(os.path.join(self.tmp, "otel_traces.jsonl")) as f:
            spans = [
                s
                for line in f
                for rs in json.loads(line)["resourceSpans"]
                for ss in rs["scopeSpans"]
                for s in ss["spans"]
            ]
        recorded = []
        for span in spans:
            attrs = {a["key"]: a["value"] for a in span["attributes"]}
            if "gen_ai.input.messages" in attrs:
                offset = attrs.get("pace_agent.input.messages_offset", {}).get(
                    "intValue"
                )
                messages = json.loads(attrs["gen_ai.input.messages"]["stringValue"])
                recorded.append((offset, [m["parts"][0]["content"] for m in messages]))
        self.assertEqual(recorded, [(None, ["s", "q1"]), ("2", ["a1", "q2"])])
        import duckdb

        con = duckdb.connect(
            os.path.join(self.tmp, "otel_traces.duckdb"), read_only=True
        )
        counts = con.execute(
            "SELECT request_messages_count FROM traces ORDER BY started_at_ms"
        ).fetchall()
        con.close()
        self.assertEqual(counts, [(2,), (4,)])

    def _rows(self, path, sql):
        import duckdb

        con = duckdb.connect(path, read_only=True)
        try:
            return con.execute(sql).fetchall()
        finally:
            con.close()

    def test_an_edited_prefix_is_recorded_again_and_tool_results_count_the_whole_request(
        self,
    ):
        self._store()[1].close()

        class Cfg:
            otel = {"duckdb": True, "otlp_endpoint": False}

        llm = StubLLM(tool_script=[_answer_turn("a")] * 3)
        history = [
            {"role": "user", "content": "q"},
            {"role": "tool", "tool_call_id": "c1", "content": "long page"},
        ]
        with tracing_run(Cfg(), self.tmp, llm=llm):
            llm.chat(history)
            history.append({"role": "user", "content": "q2"})
            llm.chat(history)
            history[1][
                "content"
            ] = "[trimmed]"  # in place, as GAIA's context budget does
            llm.chat(history)
        rows = self._rows(
            os.path.join(self.tmp, "otel_traces.duckdb"),
            "SELECT request_messages_count, request_tool_result_count, request_preview "
            "FROM traces ORDER BY started_at_ms",
        )
        self.assertEqual([r[:2] for r in rows], [(2, 1), (3, 1), (3, 1)])
        self.assertIn("[trimmed]", rows[2][2])

    def test_nested_runs_record_each_call_in_the_run_it_was_made_in(self):
        self._store()[1].close()
        outer, inner = (
            os.path.join(self.tmp, n, "t.duckdb") for n in ("outer", "inner")
        )
        for p in (outer, inner):
            os.makedirs(os.path.dirname(p))

        def cfg(path):
            return type("Cfg", (), {"otel": {"duckdb": path, "otlp_endpoint": False}})()

        llm = StubLLM(replies=["x"])

        def ask(text):
            return llm.complete([{"role": "user", "content": text}])

        with tracing_run(cfg(outer), self.tmp, llm=llm):
            ask("outer")
            with tracing_run(cfg(inner), self.tmp, llm=llm):
                ask("inner")
            with tracing_run(cfg(None), self.tmp, llm=llm):
                ask("untraced")
        sql = "SELECT request_preview FROM traces ORDER BY started_at_ms"
        self.assertEqual([r[0] for r in self._rows(outer, sql)], ["user: outer"])
        self.assertEqual([r[0] for r in self._rows(inner, sql)], ["user: inner"])

    def test_tool_rows_keep_the_model_call_id_and_the_turn_that_requested_them(self):
        self._store()[1].close()

        class Cfg:
            otel = {"duckdb": True, "otlp_endpoint": False}

        two_calls = {
            "content": None,
            "tool_calls": [
                {"id": "c1", "name": "browse", "arguments": "{}"},
                {"id": "c2", "name": "echo", "arguments": "{}"},
            ],
        }
        llm = StubLLM(tool_script=[two_calls, _answer_turn("done")], replies=["inner"])

        def dispatch(name, _arguments):
            # a tool with its own model call must not become the requester of its sibling
            if name == "browse":
                return llm.complete([{"role": "user", "content": "page"}])
            return "ok"

        with tracing_run(Cfg(), self.tmp, llm=llm):
            run_tool_loop(
                llm, [{"role": "user", "content": "go"}], tools=[], dispatch=dispatch
            )
        path = os.path.join(self.tmp, "otel_traces.duckdb")
        turns = self._rows(path, "SELECT trace_id FROM traces ORDER BY started_at_ms")
        first_turn = turns[0][0]
        self.assertEqual(
            self._rows(
                path,
                "SELECT tool_call_id, trace_id FROM tool_calls ORDER BY tool_call_id",
            ),
            [("c1", first_turn), ("c2", first_turn)],
        )

    def test_a_failed_call_has_no_usage_and_send_records_the_whole_conversation(self):
        self._store()[1].close()

        class Cfg:
            otel = {"duckdb": True, "otlp_endpoint": False}

        class SendLLM(StubLLM):
            """``send`` keeps the conversation client-side, as ``LLMClient`` does."""

            _history = []
            down = False

            def send(self, new_messages):
                reply = self._reply()
                self._history = [*self._history, *new_messages]
                return reply

            def _reply(self):
                if self.down:  # raises before recording usage, as LLMClient does
                    raise RuntimeError("down")
                return StubLLM.complete(self, [])

        llm = SendLLM(replies=["r"])
        with tracing_run(Cfg(), self.tmp, llm=llm):
            llm.send([{"role": "user", "content": "a"}])
            llm.send([{"role": "user", "content": "b"}])
            llm.down = True
            with self.assertRaises(RuntimeError):
                llm.send([{"role": "user", "content": "c"}])
        rows = self._rows(
            os.path.join(self.tmp, "otel_traces.duckdb"),
            "SELECT request_messages_count, input_tokens FROM traces ORDER BY started_at_ms",
        )
        self.assertEqual(rows, [(1, 10), (2, 10), (3, None)])

    def test_ops_dispatched_from_a_plain_worker_thread_join_the_run(self):
        from concurrent.futures import ThreadPoolExecutor

        from pace_agent.tracing.session import carry_tracing

        self._store()[1].close()

        class Cfg:
            otel = {"duckdb": True, "otlp_endpoint": False}

        with tracing_run(Cfg(), self.tmp):
            within = carry_tracing()
            with ThreadPoolExecutor(1) as pool:
                pool.submit(
                    within, lambda: traced_tool("fetch", "{}", lambda: "ok")
                ).result()
        self.assertEqual(
            self._rows(
                os.path.join(self.tmp, "otel_traces.duckdb"),
                "SELECT tool_name FROM tool_calls",
            ),
            [("fetch",)],
        )

    def test_finished_runs_leave_no_span_processors_or_exporters_behind(self):
        from opentelemetry import trace

        from pace_agent.otel import genai_span

        class Cfg:
            otel = {"duckdb": True, "otlp_endpoint": False}

        counts = []
        for i in range(3):
            with tracing_run(Cfg(), os.path.join(self.tmp, str(i))):
                with genai_span("chat"):
                    pass
            provider = trace.get_tracer_provider()
            counts.append(len(provider._active_span_processor._span_processors))
        self.assertEqual(len(set(counts)), 1, counts)
        self.assertEqual(provider._pace_agent_router._sinks, {})

    def test_each_run_starts_a_fresh_dump(self):
        self._store()[1].close()
        path = os.path.join(self.tmp, "otel_traces.duckdb")

        class Cfg:
            otel = {"duckdb": True}

        for _ in range(2):
            llm = StubLLM(replies=["hello"])
            with tracing_run(Cfg(), self.tmp, llm=llm):
                llm.complete([{"role": "user", "content": "hi"}])
        import duckdb

        con = duckdb.connect(path, read_only=True)
        self.assertEqual(con.execute("SELECT COUNT(*) FROM traces").fetchone()[0], 1)
        con.close()

    def test_journal_is_private_until_the_database_is_published(self):
        path, store = self._store()
        try:
            store.insert_trace(
                {"trace_id": "t", "snapshot_json": '{"response":"fixture"}'}
            )
            private = Path(store.staging_dir)
            self.assertEqual(stat.S_IMODE(private.stat().st_mode), 0o700)
            self.assertTrue(list(private.glob("*.wal")))
            self.assertFalse(os.path.exists(path))
            self.assertFalse(os.path.exists(path + ".wal"))
        finally:
            store.close()
        self.assertFalse(private.exists())
        self.assertEqual(stat.S_IMODE(os.stat(path).st_mode), 0o600)
        self.assertFalse(os.path.exists(path + ".wal"))

    def test_failed_recapture_preserves_the_previous_dump_and_spans(self):
        from pace_agent.config import RunConfig

        self._store()[1].close()
        cfg = RunConfig(otel={"duckdb": True})
        llm = StubLLM(replies=["previous"])
        with tracing_run(cfg, self.tmp, llm=llm):
            llm.complete([{"role": "user", "content": "previous run"}])
        dump = Path(self.tmp, "otel_traces.duckdb")
        spans = Path(self.tmp, "otel_traces.jsonl")
        previous = dump.read_bytes(), spans.read_bytes()
        cfg.otel["otlp_endpoint"] = "http://127.0.0.1:4318"
        with (
            patch(
                "pace_agent.otel._otlp_exporter", side_effect=ImportError("unavailable")
            ),
            self.assertRaises(ImportError),
            tracing_run(cfg, self.tmp),
        ):
            self.fail("the tracing body must not start")
        self.assertEqual((dump.read_bytes(), spans.read_bytes()), previous)
        cfg.otel.pop("otlp_endpoint")
        with self.assertRaisesRegex(RuntimeError, "capture failed"):
            with tracing_run(cfg, self.tmp, llm=llm):
                llm.complete([{"role": "user", "content": "replacement run"}])
                raise RuntimeError("capture failed")
        self.assertEqual((dump.read_bytes(), spans.read_bytes()), previous)
        self.assertFalse(list(Path(self.tmp).glob(".pace-otel-*")))

    def test_capture_does_not_replace_an_unrelated_file(self):
        from pace_agent.config import RunConfig
        from pace_agent.errors import ConfigError

        self._store()[1].close()
        dest = Path(self.tmp, "unrelated.duckdb")
        dest.write_text("not a PACE Agent dump")
        cfg = RunConfig(otel={"duckdb": str(dest)})
        with self.assertRaisesRegex(ConfigError, "non-PACE Agent dump"):
            with tracing_run(cfg, self.tmp):
                self.fail("the tracing body must not start")
        self.assertEqual(dest.read_text(), "not a PACE Agent dump")

    def test_traced_tool_attributes_inner_model_calls(self):
        self._store()[1].close()
        path = os.path.join(self.tmp, "otel_traces.duckdb")

        class Cfg:
            otel = {"duckdb": True}

        llm = StubLLM(replies=["inner"])
        with tracing_run(Cfg(), self.tmp, llm=llm):
            out = traced_tool(
                "browse_web",
                '{"goal": "x"}',
                lambda: llm.complete([{"role": "user", "content": "page"}]),
                llm=llm,
            )
        self.assertEqual(out, "inner")
        self.assertEqual(traced_tool("t", "{}", lambda: 7), 7)  # no session: plain call
        import duckdb

        con = duckdb.connect(path, read_only=True)
        self.assertEqual(
            con.execute("SELECT component FROM traces").fetchall(), [("webvoyager",)]
        )
        self.assertEqual(
            con.execute("SELECT tool_name FROM tool_calls").fetchall(),
            [("browse_web",)],
        )
        con.close()

    def test_every_model_span_of_the_session_becomes_a_row(self):
        try:
            from opentelemetry.sdk.trace import TracerProvider
        except ImportError:
            self.skipTest("opentelemetry-sdk is not installed")
        from pace_agent.otel import _RunStamp, _SessionRouter
        from pace_agent.tracing.exporter import DuckDBSpanExporter
        from pace_agent.tracing.session import _active

        path, store = self._store()
        session = TraceSession(
            store, session_id="o", provider_key="t", export_store=False
        )
        provider = TracerProvider()
        provider.add_span_processor(_RunStamp())
        router = _SessionRouter()
        provider.add_span_processor(router)
        exporter = DuckDBSpanExporter(store, session)
        router.add(session.session_id, exporter)
        store.on_close(exporter.flush)
        token = _active.set(session)
        try:
            for scope in ("agentscope", "pace-agent"):
                tracer = provider.get_tracer(scope)
                with tracer.start_as_current_span("chat m") as span:
                    span.set_attribute("gen_ai.operation.name", "chat")
                    span.set_attribute("gen_ai.request.model", scope)
                with tracer.start_as_current_span("invoke_agent a") as span:
                    span.set_attribute("gen_ai.operation.name", "invoke_agent")
            # a span of another session's run is not this dump's
            with tracer.start_as_current_span("chat other") as span:
                span.set_attribute("gen_ai.operation.name", "chat")
                span.set_attribute("pace_agent.session", "someone-else")
        finally:
            _active.reset(token)
        store.close()
        import duckdb

        con = duckdb.connect(path, read_only=True)
        self.assertEqual(
            con.execute("SELECT model FROM traces ORDER BY started_at_ms").fetchall(),
            [("agentscope",), ("pace-agent",)],
        )
        con.close()

    def test_dump_rows_are_derived_from_the_otlp_span_file(self):
        from pace_agent.tracing.dump import trajectory_from_duckdb
        from pace_agent.tracing.store import live_run
        from pace_agent.tracing.session import otel_path

        self._store()[1].close()
        path = os.path.join(self.tmp, "otel_traces.duckdb")

        class Cfg:
            otel = {"duckdb": True}

        llm = StubLLM(
            tool_script=[_tool_turn("echo", {"x": 3}), _answer_turn("done: 4")]
        )
        with tracing_run(Cfg(), self.tmp, llm=llm), live_run(1, agent="t"):
            run_tool_loop(
                llm,
                [{"role": "user", "content": "go"}],
                tools=[{"type": "function", "function": {"name": "echo"}}],
                dispatch=lambda name, arguments: "4",
            )
        with open(otel_path(path)) as f:
            spans = [
                s
                for line in f
                for rs in json.loads(line)["resourceSpans"]
                for ss in rs["scopeSpans"]
                for s in ss["spans"]
            ]
        ops = [
            {a["key"]: a["value"] for a in s["attributes"]}["gen_ai.operation.name"][
                "stringValue"
            ]
            for s in spans
        ]
        self.assertEqual(ops.count("chat"), 2)
        self.assertEqual(ops.count("execute_tool"), 1)
        self.assertEqual(ops.count("invoke_agent"), 1)

        import duckdb

        con = duckdb.connect(path, read_only=True)
        rows = con.execute(
            "SELECT pace_run, capture_mode, response_preview FROM traces "
            "ORDER BY started_at_ms"
        ).fetchall()
        tool = con.execute(
            "SELECT tool_name, tool_type, pace_run FROM tool_calls"
        ).fetchall()
        con.close()
        self.assertEqual([r[0] for r in rows], [1, 1])
        self.assertEqual({r[1] for r in rows}, {"otel"})
        self.assertEqual(rows[1][2], "assistant: done: 4")
        self.assertEqual(tool, [("echo", "function", 1)])
        # with no run state, a replay falls back to the replies rebuilt from the spans
        tape = trajectory_from_duckdb(path).llm_tape
        self.assertEqual(tape[0]["tool_calls"][0]["name"], "echo")
        self.assertEqual(tape[1], {"content": "done: 4", "tool_calls": []})

    def test_recorded_ops_are_extension_tool_rows(self):
        from pace_agent.tracing.session import traced_tool

        self._store()[1].close()
        path = os.path.join(self.tmp, "otel_traces.duckdb")

        class Cfg:
            otel = {"duckdb": True}

        class Op:
            name, bucket = "click", "browser"

        with tracing_run(Cfg(), self.tmp):
            out = traced_tool(
                "click",
                {"args": ["#go"], "kw": {}},
                lambda: "<html/>" + "x" * 5000,
                op=Op,
            )
        self.assertEqual(len(out), 5007)
        import duckdb

        con = duckdb.connect(path, read_only=True)
        row = con.execute(
            "SELECT tool_name, tool_type, endpoint_id, source_api_shape FROM tool_calls"
        ).fetchone()
        obs = json.loads(
            con.execute("SELECT payload_json FROM observations").fetchone()[0]
        )
        con.close()
        self.assertEqual(row, ("click", "extension", "op.browser", "pace_op"))
        # the span keeps the first 4000 characters; the caller still gets the whole output
        self.assertTrue(obs["result"].startswith("<html/>x"))
        self.assertTrue(obs["result"].endswith("...(5007 chars)"))
        self.assertIn("#go", obs["arguments"])

    def test_multi_task_run_writes_one_dump_per_task(self):
        class Cfg:
            otel = {"duckdb": "/shared/run.duckdb", "otlp_endpoint": "x"}

        cfg = Cfg()
        self.assertEqual(per_task_dumps(cfg), "/shared/run.duckdb")
        self.assertEqual(cfg.otel, {"duckdb": True, "otlp_endpoint": "x"})
        self.assertIsNone(per_task_dumps(cfg))

    def test_environment_path_isolated_per_task_without_changing_the_environment(self):
        from pace_agent.config import RunConfig

        self._store()[1].close()
        shared = Path(self.tmp, "shared.duckdb")
        shared.write_text("existing output")
        with patch.dict(os.environ, {"PACE_AGENT_OTEL_DUCKDB": str(shared)}):
            cfg = RunConfig()
            self.assertEqual(per_task_dumps(cfg), str(shared))
            self.assertEqual(resolve_duckdb_path(RunConfig(), self.tmp), str(shared))
            # Spawned workers receive the same run-local setting.
            cfg = pickle.loads(pickle.dumps(cfg))
            for index in range(2):
                out = Path(self.tmp, f"query_{index}")
                with tracing_run(cfg, out):
                    pass
                self.assertTrue((out / "otel_traces.duckdb").is_file())
            self.assertEqual(os.environ["PACE_AGENT_OTEL_DUCKDB"], str(shared))
        self.assertEqual(shared.read_text(), "existing output")

    def _write(self, payload):
        p = os.path.join(self.tmp, "run.json")
        with open(p, "w") as f:
            json.dump(payload, f)
        return p


if __name__ == "__main__":
    unittest.main()
