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
from argparse import Namespace
from unittest.mock import MagicMock, patch

from pace_agent.gaia_planner import models as gaia_models
from pace_agent.config import RunConfig, load_config
from pace_agent.errors import ConfigError
from pace_agent.benchmarks.gaia import adapter as gaia_agent
from pace_agent.llm.openai_compat import as_openai_client
from tests.stubs import StubLLM


class TestGaiaProfile(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)
        self.sample = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "..",
            "configs",
            "gaia_sample_tasks.json",
        )

    def test_expand_tasks_from_local_file(self):
        cfg = RunConfig(
            benchmark={
                "task_file": self.sample,
                "task_id": "gaia_015",
                "engine": "loop",
            }
        )
        tasks = gaia_agent.GaiaAdapter().expand_tasks(cfg)
        self.assertEqual(len(tasks), 1)
        self.assertEqual(tasks[0]["task_id"], "gaia_015")
        self.assertIn("Wharvton", tasks[0]["query"])
        self.assertEqual(tasks[0]["expected"], "Wharvton")
        self.assertEqual(tasks[0]["gaia"]["engine"], "loop")
        # the profiler fills the default scoring from SCORING, not the adapter
        self.assertEqual(cfg.scoring, {})

    def test_expand_tasks_requires_source(self):
        with self.assertRaises(ConfigError):
            gaia_agent.GaiaAdapter().expand_tasks(RunConfig())

    def test_openai_shim_exposes_tool_calls(self):
        llm = StubLLM(
            tool_script=[
                {
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "c1",
                            "name": "execute_code",
                            "arguments": '{"code":"1"}',
                        }
                    ],
                }
            ]
        )
        client = as_openai_client(llm)
        resp = client.chat.completions.create(
            model="x",
            messages=[{"role": "user", "content": "go"}],
            tools=[{"type": "function", "function": {"name": "execute_code"}}],
        )
        call = resp.choices[0].message.tool_calls[0]
        self.assertEqual(call.function.name, "execute_code")
        self.assertIn("code", call.function.arguments)

    def test_run_uses_profile_llm_via_shim(self):
        llm = StubLLM(replies=["FINAL ANSWER: 7"])
        result = gaia_models.PlannerRunResult(
            task_id="t1",
            answer="7",
            raw_answer="FINAL ANSWER: 7",
            messages=[],
            tool_events=[{"name": "execute_code", "arguments": "{}", "output": "2"}],
        )
        with patch("gaia_planner.langgraph_planner.LangGraphGaiaPlanner") as cls:
            planner = MagicMock()
            planner.run.return_value = result
            cls.return_value = planner
            out = gaia_agent.GaiaAdapter().run(llm, {"query": "q", "task_id": "t1"})
        self.assertEqual(out["answer"], "7")
        self.assertTrue(out["reached_answer"])
        self.assertEqual(out["per_step"][0]["tool"], "execute_code")
        planner.run.assert_called_once()
        client = cls.call_args.kwargs.get("client") or cls.call_args[1].get("client")
        self.assertTrue(hasattr(client.chat.completions, "create"))

    def test_profile_cli_expands_gaia_and_records_tasks(self):
        from pace_agent.cli import cmd_profile

        cfg_path = os.path.join(self.tmp, "run.json")
        with open(cfg_path, "w") as f:
            json.dump(
                {
                    "workload": "gaia",
                    "gaia": {"task_file": self.sample, "task_id": "gaia_015"},
                },
                f,
            )
        out = os.path.join(self.tmp, "out")
        args = Namespace(
            agent="gaia",
            config=cfg_path,
            out=out,
            query=None,
            list=False,
        )
        with patch("pace_agent.profile.profiler.profile") as prof:
            rc = cmd_profile(args)
        self.assertEqual(rc, 0)
        prof.assert_called_once()
        with open(os.path.join(out, "config.json")) as f:
            dumped = json.load(f)
        self.assertEqual(dumped["tasks"][0]["task_id"], "gaia_015")
        self.assertEqual(dumped["scoring"]["gold_key"], "expected")

    def test_run_gaia_module_delegates_to_profile(self):
        from pace_agent.examples import run_gaia

        cfg_path = os.path.join(self.tmp, "run.json")
        with open(cfg_path, "w") as f:
            json.dump({"workload": "gaia", "tasks": [{"query": "q"}]}, f)
        with patch("pace_agent.cli.cmd_profile", return_value=0) as cmd:
            rc = run_gaia.main(["--config", cfg_path])
        self.assertEqual(rc, 0)
        ns = cmd.call_args[0][0]
        self.assertEqual(ns.benchmark, "gaia")
        self.assertIsNone(ns.agent)
        self.assertEqual(ns.config, cfg_path)

    def test_run_gaia_config_accepts_env_fallbacks(self):
        from pace_agent.examples import run_gaia

        cfg_path = os.path.join(self.tmp, "run.json")
        with open(cfg_path, "w") as f:
            json.dump({"llm": {"model": "${GW_MODEL_X:-${OAI_MODEL_X}}"}}, f)
        with patch.dict(os.environ, {"GW_MODEL_X": "m1"}):
            os.environ.pop("OAI_MODEL_X", None)
            cfg, _, _ = run_gaia._extract_pace_agent_config(["--config", cfg_path])
        self.assertEqual(cfg["llm"]["model"], "m1")


class TestGaiaContextLog(unittest.TestCase):
    class _UsageLLM(StubLLM):
        def __init__(self):
            super().__init__(replies=["ok"])
            self.prompt_tokens, self.completion_tokens, self.cached_tokens = [], [], []

        def chat(self, messages, tools=None, tool_choice="auto"):
            out = super().chat(messages, tools, tool_choice)
            self.prompt_tokens[-1] = 120
            self.completion_tokens[-1] = 7
            self.cached_tokens[-1] = None
            return out

    def test_each_live_call_prints_its_sizes_and_component(self):
        import io
        from contextlib import redirect_stdout

        llm = self._UsageLLM()
        buf = io.StringIO()
        with redirect_stdout(buf), gaia_agent._context_log(llm, "t1"):
            llm.chat([{"role": "user", "content": "hello"}])
            token = gaia_agent._COMPONENT.set("browse_web")
            try:
                llm.chat([{"role": "user", "content": "hi"}])
            finally:
                gaia_agent._COMPONENT.reset(token)
        lines = buf.getvalue().splitlines()
        self.assertEqual(len(lines), 2)
        self.assertIn("call=1 planner", lines[0])
        self.assertIn("prompt=120 output=7 cached=n/a", lines[0])
        self.assertIn("call=2 browse_web", lines[1])
        self.assertIn("total prompt=240 output=14", lines[1])
        self.assertNotIn("chat", vars(llm))

    def test_can_be_turned_off(self):
        import io
        from contextlib import redirect_stdout

        llm = self._UsageLLM()
        buf = io.StringIO()
        with patch.dict(os.environ, {"GAIA_CONTEXT_LOG": "0"}):
            with redirect_stdout(buf), gaia_agent._context_log(llm, "t1"):
                llm.chat([{"role": "user", "content": "hello"}])
        self.assertEqual(buf.getvalue(), "")


class TestGaiaToolLog(unittest.TestCase):
    def _run_fake_planner(self):
        import io
        from contextlib import redirect_stdout
        from types import SimpleNamespace

        def call(name):
            return SimpleNamespace(function=SimpleNamespace(name=name, arguments="{}"))

        class FakePlanner:
            def __init__(self, **kwargs):
                self.client = kwargs["client"]

            def _turn(self):
                self.client.chat.completions.create(
                    messages=[{"role": "user", "content": "go"}]
                )

            def _call_tool(self, tool_call, *args, **kwargs):
                if tool_call.function.name == "browse_web":
                    self._turn()  # WebVoyager's own model call, not a planner turn
                    return '{"status": "success", "answer": "x"}'
                return "[status: error] boom"

            def run(self, task):
                self._turn()
                self._call_tool(call("browse_web"))
                self._turn()
                self._call_tool(call("execute_code"))
                self._turn()
                self._turn()
                return gaia_models.PlannerRunResult(
                    task_id=task.task_id,
                    answer="7",
                    raw_answer="FINAL ANSWER: 7",
                    messages=[],
                    tool_events=[],
                )

        buf = io.StringIO()
        with patch("gaia_planner.langgraph_planner.LangGraphGaiaPlanner", FakePlanner):
            with redirect_stdout(buf):
                gaia_agent.GaiaAdapter().run(StubLLM(), {"query": "q", "task_id": "t1"})
        return buf.getvalue()

    def test_tool_calls_and_sequence_are_printed(self):
        out = self._run_fake_planner()
        self.assertIn("[gaia tool] t1 #1 browse_web args={}", out)
        self.assertIn("#1 browse_web done in", out)
        self.assertIn("status=success", out)
        self.assertIn("#2 execute_code done in", out)
        self.assertIn("status=error", out)
        self.assertIn(
            "[gaia tools] t1 sequence: planner -> browse_web -> planner -> "
            "execute_code -> planner x2 -> answer",
            out,
        )

    def test_parallel_tool_calls_have_no_planner_between_them(self):
        self.assertEqual(
            gaia_agent._sequence_line(
                ["planner", "browse_web", "browse_web", "planner"]
            ),
            "planner -> browse_web -> browse_web -> planner -> answer",
        )

    def test_can_be_turned_off(self):
        with patch.dict(os.environ, {"GAIA_TOOL_LOG": "0"}):
            self.assertNotIn("[gaia tool", self._run_fake_planner())


class TestGaiaOfflineReplay(unittest.TestCase):
    """Under the end-to-end browser replay, the tools that touch the network, downloaded media
    or the sandbox (fetch_url, execute_code, provision, analyze_*) are not run: they return
    their recorded output. ``browse_web`` still runs, against the recorded pages."""

    TOOLS = ("fetch_url", "execute_code", "provision", "browse_web", "analyze_image")

    def _run(self, replaying, live_tools=False):
        from contextlib import nullcontext
        from types import SimpleNamespace

        from pace_agent.bench.workloads.browser import browser_override

        executed, outputs = [], {}

        class FakePlanner:
            def __init__(self, **kwargs):
                pass

            def _call_tool(self, tool_call, *args, **kwargs):
                executed.append(tool_call.function.name)
                return '{"status": "success"}'

            def run(self, task):
                for name in TestGaiaOfflineReplay.TOOLS:
                    call = SimpleNamespace(
                        function=SimpleNamespace(name=name, arguments="{}")
                    )
                    outputs[name] = self._call_tool(call)
                return gaia_models.PlannerRunResult(
                    task_id=task.task_id,
                    answer="7",
                    raw_answer="FINAL ANSWER: 7",
                    messages=[],
                    tool_events=[],
                )

        ctx = browser_override(lambda **kw: None) if replaying else nullcontext()
        env = {"GAIA_TOOL_LOG": "0"}
        if live_tools:
            env["PACE_AGENT_REPLAY_LIVE_TOOLS"] = "1"
        with patch.dict(os.environ, env):
            with patch(
                "gaia_planner.langgraph_planner.LangGraphGaiaPlanner", FakePlanner
            ):
                with ctx:
                    gaia_agent.GaiaAdapter().run(
                        StubLLM(), {"query": "q", "task_id": "t1"}
                    )
        return executed, outputs

    def test_live_run_executes_every_tool(self):
        executed, _ = self._run(replaying=False)
        self.assertEqual(executed, list(self.TOOLS))

    def test_a_sandbox_replay_runs_the_sandbox_and_its_downloads_again(self):
        from pace_agent.sandbox import rerunning

        with rerunning() as noted:
            executed, outputs = self._run(replaying=True)
        # fetch_url refills the workspace execute_code reads; analyze_image stays recorded
        self.assertEqual(
            executed, ["fetch_url", "execute_code", "provision", "browse_web"]
        )
        self.assertEqual([n["op"] for n in noted], ["execute_code", "provision"])
        self.assertEqual(json.loads(outputs["analyze_image"])["status"], "replayed")

    def test_a_rerun_is_compared_after_the_planner_truncation(self):
        from pace_agent.bench.tool_kinds import call_tool
        from pace_agent.bench.workloads.browser import replay_tool_outputs
        from pace_agent.gaia_planner import planner as gaia_planner
        from pace_agent.sandbox import rerunning

        full = "x" * 500 + "the answer is 42" + "y" * 500
        recorded = gaia_planner._truncate_text(full, 200)
        cut = lambda out: gaia_planner._truncate_text(out, 200)  # noqa: E731
        with rerunning() as noted, replay_tool_outputs({"c1": recorded}):
            for out in (full, full + "!"):
                got, _ = call_tool(
                    "execute_code",
                    "{}",
                    lambda out=out: out,
                    kind="sandbox",
                    tool_call_id="c1",
                    normalize=cut,
                )
                self.assertEqual(
                    got, recorded
                )  # the planner still gets the recorded output
        self.assertEqual([n["reproduced"] for n in noted], [True, False])

    def test_a_replay_keeps_the_recorded_sandbox_time(self):
        import time as _time
        from types import SimpleNamespace

        from pace_agent.bench.workloads.browser import (
            browser_override,
            replay_tool_outputs,
        )

        class FakePlanner:
            def __init__(self, **kwargs):
                pass

            def _call_tool(self, tool_call, *args, **kwargs):
                raise AssertionError("a recorded sandbox call must not run")

            def run(self, task):
                call = SimpleNamespace(
                    id="code_1",
                    function=SimpleNamespace(name="execute_code", arguments="{}"),
                )
                self._call_tool(call)
                return gaia_models.PlannerRunResult(
                    task_id=task.task_id,
                    answer="7",
                    raw_answer="FINAL ANSWER: 7",
                    messages=[],
                    tool_events=[],
                )

        with patch.dict(os.environ, {"GAIA_TOOL_LOG": "0"}):
            with patch(
                "gaia_planner.langgraph_planner.LangGraphGaiaPlanner", FakePlanner
            ):
                with (
                    browser_override(lambda **kw: None),
                    replay_tool_outputs(
                        {"code_1": '{"status": "success"}'}, seconds={"code_1": 0.2}
                    ),
                ):
                    t0 = _time.perf_counter()
                    gaia_agent.GaiaAdapter().run(
                        StubLLM(), {"query": "q", "task_id": "t1"}
                    )
                    took = _time.perf_counter() - t0
        self.assertGreaterEqual(took, 0.2)

    def test_a_live_run_records_each_sandbox_call_duration(self):
        from types import SimpleNamespace

        class FakePlanner:
            def __init__(self, **kwargs):
                pass

            def _call_tool(self, tool_call, *args, **kwargs):
                return '{"status": "success"}'

            def run(self, task):
                for i, name in enumerate(("execute_code", "fetch_url")):
                    self._call_tool(
                        SimpleNamespace(
                            id=f"c{i}",
                            function=SimpleNamespace(name=name, arguments="{}"),
                        )
                    )
                return gaia_models.PlannerRunResult(
                    task_id=task.task_id,
                    answer="7",
                    raw_answer="FINAL ANSWER: 7",
                    messages=[],
                    tool_events=[],
                )

        from pace_agent.capture import CaptureContext
        from pace_agent.replay.recorder import Recorder

        ctx = CaptureContext()
        with patch.dict(os.environ, {"GAIA_TOOL_LOG": "0"}):
            with patch(
                "gaia_planner.langgraph_planner.LangGraphGaiaPlanner", FakePlanner
            ):
                traj = Recorder().record(
                    gaia_agent.GaiaAdapter(),
                    StubLLM(),
                    "gaia",
                    task={"query": "q", "task_id": "t1"},
                    ctx=ctx,
                )
        self.assertEqual(list(ctx.sandbox_seconds), ["c0"])
        self.assertEqual(list(traj.meta["result"]["sandbox_seconds"]), ["c0"])

    def test_live_run_attributes_the_sandbox_tools_to_the_sandbox_bucket(self):
        from pace_agent.capture import capturing

        with capturing() as ctx:
            self._run(replaying=False)
        self.assertGreater(ctx.shim_totals.get("sandbox", 0.0), 0.0)

    def test_live_sandbox_tools_appear_in_the_otel_trace(self):
        try:
            import duckdb  # noqa: F401
            from opentelemetry.sdk.trace import TracerProvider  # noqa: F401
        except ImportError:
            self.skipTest("pace-agent[otel] is not installed")
        from pathlib import Path

        from pace_agent.tracing.store import live_run
        from pace_agent.tracing.session import tracing_run

        cfg = RunConfig(otel={"duckdb": True, "otlp_endpoint": False})
        with tempfile.TemporaryDirectory() as out:
            with tracing_run(cfg, out), live_run(0, agent="gaia"):
                self._run(replaying=False)
            traces = Path(out, "otel_traces.jsonl").read_text(encoding="utf-8")
        spans = [
            span
            for line in traces.splitlines()
            for resource in json.loads(line)["resourceSpans"]
            for scope in resource["scopeSpans"]
            for span in scope["spans"]
        ]
        (root,) = [s for s in spans if s["name"] == "invoke_agent gaia"]
        tools = [s for s in spans if s["name"].startswith("execute_tool ")]
        self.assertEqual(
            [s["name"] for s in tools], [f"execute_tool {n}" for n in self.TOOLS]
        )
        for span in tools:
            self.assertEqual(span["parentSpanId"], root["spanId"])
            self.assertGreaterEqual(
                int(span["endTimeUnixNano"]), int(span["startTimeUnixNano"])
            )

    def test_replay_skips_network_and_sandbox_tools_only(self):
        executed, outputs = self._run(replaying=True)
        self.assertEqual(executed, ["browse_web"])
        for name in ("fetch_url", "execute_code", "provision", "analyze_image"):
            self.assertEqual(json.loads(outputs[name])["status"], "replayed")

    def test_replay_returns_the_recorded_output_for_a_skipped_tool(self):
        from types import SimpleNamespace

        from pace_agent.bench.workloads.browser import (
            browser_override,
            replay_tool_outputs,
        )

        recorded = '{"status": "error", "error": "HTTP 429"}'
        executed, outputs = [], {}

        class FakePlanner:
            def __init__(self, **kwargs):
                pass

            def _call_tool(self, tool_call, *args, **kwargs):
                executed.append(tool_call.function.name)
                return "live"

            def run(self, task):
                call = SimpleNamespace(
                    id="toolu_1",
                    function=SimpleNamespace(name="fetch_url", arguments="{}"),
                )
                outputs["fetch_url"] = self._call_tool(call)
                return gaia_models.PlannerRunResult(
                    task_id=task.task_id,
                    answer="7",
                    raw_answer="FINAL ANSWER: 7",
                    messages=[],
                    tool_events=[],
                )

        import io
        from contextlib import redirect_stdout

        buf = io.StringIO()
        with patch.dict(os.environ, {"GAIA_TOOL_LOG": "1"}):
            with patch(
                "gaia_planner.langgraph_planner.LangGraphGaiaPlanner", FakePlanner
            ):
                with (
                    browser_override(lambda **kw: None),
                    replay_tool_outputs({"toolu_1": recorded}),
                    redirect_stdout(buf),
                ):
                    gaia_agent.GaiaAdapter().run(
                        StubLLM(), {"query": "q", "task_id": "t1"}
                    )
        self.assertEqual(executed, [])
        self.assertEqual(outputs["fetch_url"], recorded)
        # a recorded failure must not read as a failure of this run
        self.assertIn(
            "status=error [replayed from the recording, not run]", buf.getvalue()
        )

    def test_recorded_step_count_survives_a_trailing_hint(self):
        from types import SimpleNamespace

        from pace_agent.bench.workloads.browser import replay_tool_outputs

        hint = "\n\n[web strategy] this call returned no answer"
        outputs = {
            "ok": '{"status": "success", "iterations": 5}',
            "hinted": '{"status": "failed", "iterations": 15}' + hint,
            "none": '{"status": "success"}',
            "junk": "not json",
        }
        got = {}
        with replay_tool_outputs(outputs):
            for key in outputs:
                call = SimpleNamespace(id=key)
                got[key] = gaia_agent._recorded_iterations(call)
        self.assertEqual(got, {"ok": 5, "hinted": 15, "none": None, "junk": None})
        # outside a replay there is nothing recorded
        self.assertIsNone(gaia_agent._recorded_iterations(SimpleNamespace(id="ok")))

    def _web_task(self, replaying, recorded_iters=None):
        from types import SimpleNamespace

        from pace_agent.bench.workloads.browser import browser_override
        from pace_agent.benchmarks.gaia.web import InProcessWebVoyager

        seen = {}

        def fake_run(self, llm, task):
            seen.update(task)
            return {"snapshots": ["<p>1</p>"], "reached_answer": True, "answer": "x"}

        state = {"llm": object(), "snapshots": []}
        if recorded_iters:
            state["replay_web_iterations"] = recorded_iters
        tool = InProcessWebVoyager(SimpleNamespace(max_iterations=15), state)
        ctx = (
            browser_override(lambda **kw: None) if replaying else patch.dict(os.environ)
        )
        with (
            patch(
                "pace_agent.benchmarks.webvoyager.adapter.WebVoyagerAdapter.run",
                fake_run,
            ),
            ctx,
        ):
            tool.call("goal")
        self.assertEqual(state["snapshots"], ["<p>1</p>"])  # the pages reach this run
        return seen

    def test_a_live_browse_has_a_wall_clock_budget(self):
        task = self._web_task(replaying=False)
        self.assertEqual(task["max_seconds"], 180.0)
        self.assertEqual(task["max_iter"], 15)

    def test_a_replayed_browse_stops_at_the_recorded_step_not_the_clock(self):
        task = self._web_task(replaying=True, recorded_iters=5)
        self.assertNotIn("max_seconds", task)
        self.assertEqual(task["max_iter"], 5)

    def test_replay_can_run_every_tool_live(self):
        executed, _ = self._run(replaying=True, live_tools=True)
        self.assertEqual(executed, list(self.TOOLS))


class TestGaiaStepRecords(unittest.TestCase):
    """``trace.json`` strips ``html``, so step records must carry more than a page snapshot."""

    def test_tool_events_become_readable_steps(self):
        steps = gaia_agent._per_step(
            [
                {"name": "execute_code", "arguments": '{"code": "1+1"}', "output": "2"},
                {"name": "browse_web", "arguments": '{"goal": "moon"}', "output": "ok"},
            ],
        )
        self.assertEqual(
            steps,
            [
                {
                    "step": 1,
                    "tool": "execute_code",
                    "arguments": '{"code": "1+1"}',
                    "output": "2",
                },
                {
                    "step": 2,
                    "tool": "browse_web",
                    "arguments": '{"goal": "moon"}',
                    "output": "ok",
                },
            ],
        )

    def test_snapshots_are_not_trace_steps(self):
        steps = gaia_agent._per_step(
            [{"name": "browse_web", "arguments": "{}", "output": "ok"}]
        )
        self.assertEqual([s.get("tool") for s in steps], ["browse_web"])
        self.assertFalse(any(s.get("kind") == "page_snapshot" for s in steps))

    def test_long_fields_are_truncated(self):
        [step] = gaia_agent._per_step(
            [{"name": "execute_code", "arguments": "{}", "output": "x" * 5000}]
        )
        self.assertLessEqual(len(step["output"]), 400)
        self.assertTrue(step["output"].endswith("\u2026"))


class TestPageSnapshots(unittest.TestCase):
    def test_dedicated_snapshots_are_kept_off_the_step_records(self):
        from pace_agent.profile.profiler import _page_snapshots

        res = {
            "per_step": [{"step": 1, "tool": "browse_web"}],
            "snapshots": ["<p>x</p>", ""],
        }
        self.assertEqual(_page_snapshots(res), ["<p>x</p>"])

    def test_snapshots_is_the_one_place_pages_are_read_from(self):
        from pace_agent.profile.profiler import _page_snapshots

        self.assertEqual(_page_snapshots({"per_step": [{"html": "<p>x</p>"}]}), [])
        self.assertEqual(_page_snapshots("an answer"), [])


class TestConfigGaia(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)

    def test_a_gaia_block_is_read_as_the_benchmark_block(self):
        p = os.path.join(self.tmp, "run.json")
        with open(p, "w") as f:
            json.dump({"gaia": {"level": 1, "huggingface": True}}, f)
        cfg = load_config(p)
        self.assertEqual(cfg.benchmark["level"], 1)

    def _parallel(self, d):
        p = os.path.join(self.tmp, "run.json")
        with open(p, "w") as f:
            json.dump(d, f)
        return load_config(p).parallel

    def test_legacy_workers_aliases_set_parallel(self):
        self.assertEqual(self._parallel({"workers": 4}), 4)
        self.assertEqual(self._parallel({"gaia": {"workers": "3"}}), 3)
        self.assertEqual(self._parallel({"workers": 2, "gaia": {"workers": 5}}), 5)
        self.assertEqual(self._parallel({"benchmark": {"parallel": 7}}), 7)
        self.assertEqual(self._parallel({"parallel": 6, "workers": 2}), 6)
        self.assertEqual(self._parallel({}), 1)

    def test_non_integer_workers_fail(self):
        with self.assertRaises(ConfigError):
            self._parallel({"workers": "many"})

    def test_env_refs_expand(self):
        os.environ["PACE_AGENT_TEST_EP"] = "http://127.0.0.1:9"
        self.addCleanup(os.environ.pop, "PACE_AGENT_TEST_EP", None)
        p = os.path.join(self.tmp, "run.json")
        with open(p, "w") as f:
            json.dump({"llm": {"endpoint": "${PACE_AGENT_TEST_EP}", "model": "m"}}, f)
        cfg = load_config(p)
        self.assertEqual(cfg.llm["endpoint"], "http://127.0.0.1:9")

    def test_missing_env_ref_fails(self):
        p = os.path.join(self.tmp, "run.json")
        with open(p, "w") as f:
            json.dump({"llm": {"endpoint": "${PACE_AGENT_TEST_MISSING_XYZ}"}}, f)
        with self.assertRaises(ConfigError):
            load_config(p)

    def test_env_ref_falls_back_to_second_name(self):
        os.environ.pop("PACE_AGENT_TEST_PRIMARY", None)
        os.environ["PACE_AGENT_TEST_BACKUP"] = "http://backup/v1"
        self.addCleanup(os.environ.pop, "PACE_AGENT_TEST_BACKUP", None)
        p = os.path.join(self.tmp, "run.json")
        with open(p, "w") as f:
            json.dump(
                {
                    "llm": {
                        "endpoint": "${PACE_AGENT_TEST_PRIMARY:-${PACE_AGENT_TEST_BACKUP}}"
                    }
                },
                f,
            )
        self.assertEqual(load_config(p).llm["endpoint"], "http://backup/v1")

    def test_missing_ref_named_only_when_every_alternative_is_empty(self):
        p = os.path.join(self.tmp, "run.json")
        with open(p, "w") as f:
            json.dump(
                {"llm": {"endpoint": "${PACE_AGENT_A_XYZ:-${PACE_AGENT_B_XYZ}}"}}, f
            )
        with self.assertRaises(ConfigError) as ctx:
            load_config(p)
        self.assertIn("PACE_AGENT_A_XYZ", str(ctx.exception))
        self.assertIn("PACE_AGENT_B_XYZ", str(ctx.exception))

    def test_subscription_header_map_follows_the_key_source(self):
        from pace_agent.llm.client import LLMClient

        spec = {
            "endpoint": "http://x/v1",
            "model": "m",
            "api_key_env": ["PACE_AGENT_GW_KEY", "PACE_AGENT_LOCAL_KEY"],
            "subscription_header": {"PACE_AGENT_GW_KEY": "Ocp-Apim-Subscription-Key"},
        }
        for name in ("PACE_AGENT_GW_KEY", "PACE_AGENT_LOCAL_KEY"):
            os.environ.pop(name, None)
            self.addCleanup(os.environ.pop, name, None)

        os.environ["PACE_AGENT_GW_KEY"] = "gw"
        self.assertEqual(
            LLMClient.from_config(spec).headers,
            {"Ocp-Apim-Subscription-Key": "gw"},
        )

        # the local key supplies auth but must not carry the gateway header
        del os.environ["PACE_AGENT_GW_KEY"]
        os.environ["PACE_AGENT_LOCAL_KEY"] = "local"
        client = LLMClient.from_config(spec)
        self.assertEqual(client.api_key, "local")
        self.assertIsNone(client.headers)

    def test_api_key_env_accepts_a_candidate_list(self):
        from pace_agent.llm.client import LLMClient

        os.environ.pop("PACE_AGENT_KEY_PRIMARY", None)
        os.environ["PACE_AGENT_KEY_BACKUP"] = "sk-backup"
        self.addCleanup(os.environ.pop, "PACE_AGENT_KEY_BACKUP", None)
        client = LLMClient.from_config(
            {
                "endpoint": "http://x/v1",
                "model": "m",
                "api_key_env": ["PACE_AGENT_KEY_PRIMARY", "PACE_AGENT_KEY_BACKUP"],
            }
        )
        self.assertEqual(client.api_key, "sk-backup")


_SAMPLE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..",
    "configs",
    "gaia_sample_tasks.json",
)


class TestRunGaiaCliTranslation(unittest.TestCase):
    """Without --config, run_gaia writes a profile config that profile copies into the run
    dir, so it must carry every setting the legacy runner honored but no secret."""

    _ENV = (
        "LLM_GATEWAY_KEY",
        "OPENAI_API_KEY",
        "HF_TOKEN",
        "HUGGINGFACE_HUB_TOKEN",
        "GAIA_LOCAL_KEY",
        "GAIA_LOCAL_BASE_URL",
        "PACE_AGENT_GAIA_API_KEY",
        "PACE_AGENT_GAIA_LEGACY",
    )

    def _translate(self, *argv, env=None):
        from pace_agent.examples import run_gaia

        seen = {}

        def fake_profile(ns):
            from pace_agent.benchmarks.gaia.adapter import GaiaAdapter
            from pace_agent.config import load_config

            GaiaAdapter().settings(
                load_config(ns.config)
            )  # the profile path would reject it
            with open(ns.config) as f:
                seen["text"] = f.read()
            seen["env"] = {k: os.environ.get(k) for k in self._ENV}
            seen["out"] = ns.out
            return 0

        with (
            patch.dict(os.environ),
            patch("pace_agent.cli.cmd_profile", side_effect=fake_profile),
        ):
            for k in self._ENV:
                os.environ.pop(k, None)
            os.environ.pop("PACE_AGENT_GAIA_OUT", None)
            os.environ.update(env or {})
            self.assertEqual(run_gaia.main([_SAMPLE, *argv]), 0)
        self.out = seen["out"]
        return json.loads(seen["text"]), seen["text"], seen["env"]

    def test_explicit_secrets_stay_out_of_the_saved_config(self):
        secrets = ("sk-cli-secret", "hf-cli-secret", "local-cli-secret")
        cfg, text, env = self._translate(
            "--api-key",
            secrets[0],
            "--hf-token",
            secrets[1],
            "--local-base-url",
            "http://local:8001/v1",
            "--local-api-key",
            secrets[2],
            "--sandbox-memory-mb",
            "2048",
        )
        for secret in secrets:
            self.assertNotIn(secret, text)
        self.assertEqual(cfg["llm"]["api_key_env"], ["PACE_AGENT_GAIA_API_KEY"])
        self.assertEqual(env["PACE_AGENT_GAIA_API_KEY"], secrets[0])
        self.assertEqual(env["HF_TOKEN"], secrets[1])
        self.assertEqual(env["GAIA_LOCAL_KEY"], secrets[2])
        self.assertEqual(cfg["benchmark"]["local_base_url"], "http://local:8001/v1")
        self.assertEqual(cfg["benchmark"]["sandbox_memory_mb"], 2048)

    def test_gateway_key_is_named_and_sends_its_header(self):
        from pace_agent.llm.client import LLMClient

        cfg, text, _ = self._translate(env={"LLM_GATEWAY_KEY": "gw-secret"})
        self.assertNotIn("gw-secret", text)
        self.assertEqual(cfg["llm"]["api_key_env"], ["LLM_GATEWAY_KEY"])
        with patch.dict(os.environ, {"LLM_GATEWAY_KEY": "gw-secret"}):
            client = LLMClient.from_config(cfg["llm"])
        self.assertEqual(client.headers, {"Ocp-Apim-Subscription-Key": "gw-secret"})

    def test_requested_key_wins_over_another_configured_key(self):
        env = {"LLM_GATEWAY_KEY": "gw-secret", "OPENAI_API_KEY": "oa-secret"}
        cfg, _, _ = self._translate("--api-key", "oa-secret", env=env)
        self.assertEqual(cfg["llm"]["api_key_env"], ["OPENAI_API_KEY"])

    def test_modality_limits_are_carried(self):
        cfg, _, _ = self._translate(
            "--video-max-frames",
            "4",
            "--video-max-height",
            "240",
            "--video-download-timeout",
            "30",
            "--audio-whisper-size",
            "tiny",
            "--audio-download-timeout",
            "45",
        )
        self.assertEqual(
            {
                k: v
                for k, v in cfg["benchmark"].items()
                if k.startswith(("video_", "audio_"))
            },
            {
                "video_model": None,
                "audio_model": None,
                "video_max_frames": 4,
                "video_max_height": 240,
                "video_download_timeout": 30,
                "audio_whisper_size": "tiny",
                "audio_download_timeout": 45,
            },
        )

    def test_output_dir_flag_picks_the_run_location(self):
        self._translate("--output-dir", "/tmp/gaia-run")
        self.assertEqual(self.out, "/tmp/gaia-run")
        self._translate("--output-dir=/tmp/gaia-eq")
        self.assertEqual(self.out, "/tmp/gaia-eq")
        self._translate("--out", "/tmp/gaia-short")
        self.assertEqual(self.out, "/tmp/gaia-short")


class TestGaiaTaskSelection(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)

    def test_task_id_lookup_respects_source(self):
        path = os.path.join(self.tmp, "tasks.json")
        with open(path, "w") as f:
            json.dump(
                [
                    {"task_id": "dup", "question": "from a", "source": "a"},
                    {"task_id": "dup", "question": "from b", "source": "b"},
                ],
                f,
            )
        tasks = gaia_agent.GaiaAdapter().expand_tasks(
            RunConfig(benchmark={"task_file": path, "task_id": "dup", "source": "a"})
        )
        self.assertEqual([t["query"] for t in tasks], ["from a"])

    def test_external_webvoyager_is_rejected_before_any_run(self):
        with patch.dict(os.environ, {"GAIA_USE_EXTERNAL_WEBVOYAGER": "1"}):
            with self.assertRaises(ConfigError):
                gaia_agent.GaiaAdapter().expand_tasks(
                    RunConfig(benchmark={"task_file": _SAMPLE})
                )

    def test_task_defaults_reach_expanded_tasks(self):
        from pace_agent.cli import cmd_profile

        cfg_path = os.path.join(self.tmp, "run.json")
        with open(cfg_path, "w") as f:
            json.dump(
                {
                    "workload": "gaia",
                    "benchmark": {
                        "task_file": _SAMPLE,
                        "task_id": "gaia_015",
                        "engine": "loop",
                    },
                    "task_defaults": {"max_iter": 5, "gaia": {"no_tools": True}},
                },
                f,
            )
        out = os.path.join(self.tmp, "out")
        args = Namespace(agent="gaia", config=cfg_path, out=out, query=None, list=False)
        with patch("pace_agent.profile.profiler.profile"):
            self.assertEqual(cmd_profile(args), 0)
        with open(os.path.join(out, "config.json")) as f:
            task = json.load(f)["tasks"][0]
        self.assertEqual(task["max_iter"], 5)
        self.assertEqual(task["gaia"], {"engine": "loop", "no_tools": True})


class TestSuiteSettingsReachExplicitTasks(unittest.TestCase):
    def test_suite_knobs_fill_in_under_each_tasks_own_settings(self):
        cfg = RunConfig(
            benchmark={
                "no_tools": True,
                "engine": "loop",
                "local_base_url": "http://l:1/v1",
                "huggingface": True,  # dataset selection is not a run knob
            }
        )
        tasks = gaia_agent.GaiaAdapter().apply_suite_settings(
            cfg, [{"query": "a"}, {"query": "b", "gaia": {"engine": "langgraph"}}]
        )
        self.assertEqual(
            tasks[0]["gaia"],
            {"no_tools": True, "engine": "loop", "local_base_url": "http://l:1/v1"},
        )
        self.assertEqual(tasks[1]["gaia"]["engine"], "langgraph")
        self.assertTrue(tasks[1]["gaia"]["no_tools"])

    def test_no_suite_knobs_leaves_tasks_alone(self):
        tasks = [{"query": "a"}]
        self.assertEqual(
            gaia_agent.GaiaAdapter().apply_suite_settings(RunConfig(), tasks), tasks
        )

    def test_config_with_listed_tasks_and_query_override_run_with_the_knobs(self):
        from pace_agent.cli import cmd_profile

        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        cfg_path = os.path.join(tmp, "run.json")
        with open(cfg_path, "w") as f:
            json.dump(
                {
                    "benchmark": {"no_tools": True},
                    "tasks": [{"query": "q", "task_id": "t"}],
                },
                f,
            )
        for query in (None, ["from the command line"]):
            seen = []
            args = Namespace(
                agent="gaia",
                config=cfg_path,
                out=os.path.join(tmp, f"out{bool(query)}"),
                query=query,
                list=False,
            )
            with patch(
                "pace_agent.profile.profiler.profile",
                lambda _agent, cfg, _out: seen.extend(cfg.tasks),
            ):
                self.assertEqual(cmd_profile(args), 0)
            self.assertEqual(len(seen), 1)
            self.assertEqual(seen[0]["gaia"], {"no_tools": True})


class TestGaiaToolRouting(unittest.TestCase):
    """Vision/audio tools reach their own model and endpoint, still on the recorded tape."""

    def _run(self, llm, block):
        captured = {}

        class FakePlanner:
            def __init__(self, **kwargs):
                captured.update(kwargs)

            def _call_tool(self, *args, **kwargs):
                return ""

            def run(self, task):
                return gaia_models.PlannerRunResult(
                    task_id=task.task_id,
                    answer="7",
                    raw_answer="FINAL ANSWER: 7",
                    messages=[],
                    tool_events=[],
                )

        env = {"GAIA_LOCAL_KEY": "lk", "GAIA_TOOL_LOG": "0", "GAIA_CONTEXT_LOG": "0"}
        with (
            patch.dict(os.environ, env),
            patch("gaia_planner.langgraph_planner.LangGraphGaiaPlanner", FakePlanner),
            patch("gaia_planner.adapters.SandboxResources") as resources,
            patch.object(gaia_agent, "_mount_sandbox_extras"),
        ):
            gaia_agent.GaiaAdapter().run(
                llm, {"query": "q", "task_id": "t1", "gaia": block}
            )
            self.env_after = dict(os.environ)
        return captured, resources

    def test_modality_limits_reach_the_adapters(self):
        captured, _ = self._run(
            StubLLM(),
            {
                "video_max_frames": 4,
                "video_max_height": 240,
                "video_download_timeout": 30,
                "audio_whisper_size": "tiny",
                "audio_download_timeout": 45,
            },
        )
        video = captured["video_adapter"].config
        audio = captured["audio_adapter"].config
        self.assertEqual(
            (video.max_frames, video.max_height, video.download_timeout_seconds),
            (4, 240, 30),
        )
        self.assertEqual(
            (audio.whisper_model_size, audio.download_timeout_seconds), ("tiny", 45)
        )

    def test_unset_modality_limits_keep_adapter_defaults(self):
        captured, _ = self._run(StubLLM(), {})
        self.assertEqual(captured["video_adapter"].config.max_frames, 32)
        self.assertEqual(captured["audio_adapter"].config.whisper_model_size, "base")

    def test_closed_book_task_leaves_verification_on_for_later_tasks(self):
        with patch.dict(os.environ):
            os.environ.pop("GAIA_ENFORCE_VERIFY", None)
            captured, _ = self._run(StubLLM(), {"no_tools": True})
        self.assertTrue(captured["config"].no_tools)
        self.assertNotIn("GAIA_ENFORCE_VERIFY", self.env_after)

    def test_sandbox_mounts_are_set_up_once_per_process(self):
        gaia_agent._mount_sandbox_extras.cache_clear()
        self.addCleanup(gaia_agent._mount_sandbox_extras.cache_clear)
        with (
            patch("gaia_planner.cli._mount_sandbox_user_site") as user_site,
            patch("gaia_planner.cli._mount_stockfish") as stockfish,
        ):
            gaia_agent._mount_sandbox_extras()
            gaia_agent._mount_sandbox_extras()
        user_site.assert_called_once_with()
        stockfish.assert_called_once_with()

    def test_local_endpoint_calls_are_recorded_with_their_model(self):
        from pace_agent.llm.client import LLMClient, _ChatApi

        llm = LLMClient("http://planner:8000/v1", "planner-m")
        captured, resources = self._run(
            llm,
            {
                "local_base_url": "http://local:8001/v1",
                "video_model": "vl-m",
                "image_model": "vl-m",
                "audio_model": "vl-m",
                "sandbox_memory_mb": 2048,
            },
        )
        resources.assert_called_once_with(memory_mb=2048)
        sent = []

        def fake_call_tools(api, messages, tools, tool_choice):
            sent.append((str(api.client.base_url), api.model))
            usage = {"prompt": 1, "completion": 1, "cached": None, "reasoning": None}
            return {"content": "seen", "tool_calls": []}, usage

        tape = []
        llm.record_into(tape)
        with patch.object(_ChatApi, "call_tools", fake_call_tools):
            captured["image_adapter"].client.chat.completions.create(
                model="vl-m", messages=[{"role": "user", "content": "look"}]
            )
        self.assertEqual(sent, [("http://local:8001/v1/", "vl-m")])
        self.assertEqual(len(tape), 1)

    def test_named_target_does_not_inherit_api_version(self):
        from pace_agent.llm.client import LLMClient

        llm = LLMClient(
            "https://example.com/openai/deployments/example-model",
            "example-model",
            api_version="2024-12-01-preview",
        )
        llm.add_target("local", "http://localhost:8001")
        local = llm._chat_backend(target="local")
        main = llm._chat_backend()
        self.assertTrue(str(local.client.base_url).rstrip("/").endswith("/v1"))
        self.assertFalse(getattr(local.client, "default_query", None))
        self.assertFalse(str(main.client.base_url).rstrip("/").endswith("/v1"))
        self.assertEqual(
            main.client.default_query, {"api-version": "2024-12-01-preview"}
        )

    def test_targets_never_get_the_gateway_header(self):
        from pace_agent.llm.client import LLMClient

        llm = LLMClient(
            "http://gw/v1", "m", headers={"Ocp-Apim-Subscription-Key": "gw-secret"}
        )
        llm.add_target("local", "http://local:8001/v1")
        api = llm._chat_backend(target="local")
        self.assertNotIn("Ocp-Apim-Subscription-Key", api.client.default_headers)

    def test_target_protocol_ignores_the_planner_image_format(self):
        from pace_agent.llm.client import LLMClient, _ChatApi

        llm = LLMClient("http://gw/v1", "claude-x")
        llm.image_format = "anthropic"
        llm.add_target("local", "http://local:8001/v1")
        api = llm._chat_backend(model="qwen-vl", target="local")
        self.assertIsInstance(api, _ChatApi)

    def test_facade_forwards_only_a_different_model(self):
        class Recorder:
            model = "planner-m"

            def chat(self, messages, tools=None, tool_choice="auto", **route):
                self.route = route
                return {"content": "x", "tool_calls": []}

        llm = Recorder()
        create = as_openai_client(llm).chat.completions.create
        create(model="planner-m", messages=[])
        self.assertEqual(llm.route, {})
        create(model="vl-m", messages=[])
        self.assertEqual(llm.route, {"model": "vl-m"})


class TestOfflineConfigRead(unittest.TestCase):
    def test_unset_provider_refs_do_not_block_offline_readers(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        path = os.path.join(tmp, "config.json")
        with open(path, "w") as f:
            json.dump(
                {"llm": {"endpoint": "${PACE_AGENT_TEST_UNSET_EP}"}, "parallel": 3}, f
            )
        os.environ.pop("PACE_AGENT_TEST_UNSET_EP", None)
        with self.assertRaises(ConfigError):
            load_config(path)
        self.assertEqual(load_config(path, resolve_env=False).parallel, 3)


class TestToolFreeAnswerIsRecorded(unittest.TestCase):
    def test_empty_step_list_still_saves_an_llm_only_trajectory(self):
        import io
        from contextlib import redirect_stderr, redirect_stdout

        from pace_agent.profile.profiler import profile
        from pace_agent.replay import codec

        class Agent:
            REPLAY_SAFE = False

            def run(self, llm, task):
                llm.complete([{"role": "user", "content": "q"}])
                return {"answer": "7", "reached_answer": True, "per_step": []}

        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        cfg = RunConfig(tasks=[{"query": "q"}], num_runs=1, warmup=0, telemetry="off")
        with (
            patch("pace_agent.profile.profiler.import_agent", return_value=Agent()),
            patch("pace_agent.profile.profiler._llm", return_value=StubLLM()),
            redirect_stdout(io.StringIO()),
            redirect_stderr(io.StringIO()),
        ):
            profile("agent.py", cfg, tmp)
        with open(os.path.join(tmp, "trajectory.msgpack"), "rb") as f:
            traj = codec.loads(f.read())
        self.assertEqual(traj.meta["replay_mode"], "llm-only")


if __name__ == "__main__":
    unittest.main()
