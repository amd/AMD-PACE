# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

import os
import shutil
import tempfile
import time
import unittest

from unittest.mock import patch

from pace_agent import op
from pace_agent.optimize import _mode_for, optimize
from pace_agent.profile.attribution import attribute
from pace_agent.profile.profiler import import_agent
from pace_agent.registry import TOOLS, PaceAgentTool
from pace_agent.replay import Player, Recorder
from pace_agent.replay.trajectory import Trajectory
from pace_agent.rundir import RunDir
from pace_agent.sandbox import describe, pooled_summary, replay_summary, same_result
from tests.stubs import StubLLM


class _SandboxAgentCase(unittest.TestCase):
    """A recorded run of an agent whose one tool is a sandbox op counting its executions."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.runs = runs = {"n": 0}

        @op("probe_sandbox", sandbox=True)
        def _run_code(code):
            runs["n"] += 1
            time.sleep(0.02)
            return {"stdout": "42\n", "exit_code": 0}

        self.addCleanup(TOOLS.pop, "probe_sandbox", None)
        path = os.path.join(self.tmp, "sandbox_agent.py")
        with open(path, "w") as f:
            f.write(
                "from pace_agent import get_tool\n"
                "def run(llm):\n"
                "    out = get_tool('probe_sandbox').run('naive', 'print(6 * 7)')\n"
                "    return llm.complete([{'role': 'user', 'content': out['stdout']}])\n"
            )
        self.agent = import_agent(path)
        self.traj = Recorder().record(self.agent, StubLLM(), os.path.abspath(path))


class TestSandboxOp(_SandboxAgentCase):
    """A sandbox op is recorded like any op, in the ``sandbox`` bucket, and a replay keeps
    its recorded output and time instead of running the code again."""

    def test_a_sandbox_op_is_side_effecting_in_the_sandbox_bucket(self):
        tool = TOOLS["probe_sandbox"]
        self.assertTrue(tool.sandbox)
        self.assertFalse(tool.side_effect_free)
        self.assertEqual(tool.bucket, "sandbox")
        self.assertFalse(PaceAgentTool.sandbox)

    def test_the_profile_attributes_its_time_to_the_sandbox_bucket(self):
        (call,) = self.traj.tools
        self.assertEqual((call.op, call.bucket), ("probe_sandbox", "sandbox"))
        self.assertGreater(call.naive_time, 0.0)
        self.assertEqual(attribute(self.traj)["buckets"]["sandbox"], call.naive_time)

    def test_a_replay_reuses_the_recorded_output_and_time(self):
        after_record = self.runs["n"]
        out = Player().replay(self.traj, self.agent, StubLLM(), "naive", 2)
        self.assertEqual(self.runs["n"], after_record)
        self.assertTrue(out["contract"]["validated"])
        self.assertGreaterEqual(min(out["e2e"]), self.traj.tools[0].naive_time)


class TestSandboxRerun(_SandboxAgentCase):
    """With ``sandbox=True`` a replay runs each recorded sandbox call again, timed in the
    run, notes whether it reproduced the recorded output, and still hands the agent the
    recorded output."""

    def test_the_player_runs_the_sandbox_again(self):
        after_record = self.runs["n"]
        out = Player().replay(
            self.traj, self.agent, StubLLM(), "naive", 3, sandbox=True
        )
        self.assertEqual(self.runs["n"], after_record + 3)
        s = out["sandbox"]
        self.assertTrue(s["rerun"])
        self.assertEqual((s["calls"], s["reproduced"], s["compared"]), (1, 3, 3))
        self.assertEqual(s["replayed_s"]["n"], 3)
        self.assertGreaterEqual(s["replayed_s"]["median"], 0.02)
        self.assertEqual(len(out["per_tool"]["probe_sandbox"]), 3)

    def test_without_it_the_summary_says_the_recorded_time_was_kept(self):
        out = Player().replay(self.traj, self.agent, StubLLM(), "naive", 1)
        self.assertEqual(
            out["sandbox"],
            {"rerun": False, "recorded_s": self.traj.tools[0].naive_time, "calls": 1},
        )

    def test_a_workspace_op_is_served_from_the_recording_and_run_again_with_the_sandbox(
        self,
    ):
        downloads = {"n": 0}

        @op("probe_download", kind="workspace")
        def download(url):
            downloads["n"] += 1
            return "saved"

        self.addCleanup(TOOLS.pop, "probe_download", None)
        path = os.path.join(self.tmp, "workspace_agent.py")
        with open(path, "w") as f:
            f.write(
                "from pace_agent import get_tool\n"
                "def run(llm):\n"
                "    get_tool('probe_download').run('naive', 'http://x')\n"
                "    out = get_tool('probe_sandbox').run('naive', 'print(6 * 7)')\n"
                "    return llm.complete([{'role': 'user', 'content': out['stdout']}])\n"
            )
        agent = import_agent(path)
        traj = Recorder().record(agent, StubLLM(), os.path.abspath(path))
        recorded = downloads["n"]
        Player().replay(traj, agent, StubLLM(), "naive", 2)
        self.assertEqual(downloads["n"], recorded)  # served from the recording
        out = Player().replay(traj, agent, StubLLM(), "naive", 2, sandbox=True)
        self.assertEqual(
            downloads["n"], recorded + 2
        )  # refilled before each sandbox call
        # only the sandbox call is checked against its recording
        self.assertEqual((out["sandbox"]["calls"], out["sandbox"]["compared"]), (1, 2))

    def test_a_rerun_that_fails_is_reported_not_raised(self):
        def broken(code):
            raise RuntimeError("nsjail not found")

        op("probe_sandbox", sandbox=True)(broken)
        out = Player().replay(
            self.traj, self.agent, StubLLM(), "naive", 2, sandbox=True
        )
        s = out["sandbox"]
        self.assertEqual((s["reproduced"], s["compared"]), (0, 2))
        self.assertIn("nsjail not found", s["error"])

    def test_a_failed_rerun_invalidates_the_replay(self):
        def broken(code):
            raise RuntimeError("nsjail not found")

        run_dir = os.path.join(self.tmp, "run_failing")
        os.makedirs(run_dir)
        RunDir(run_dir).write_result({"cmd": "profile"})
        self.traj.save(run_dir)
        op("probe_sandbox", sandbox=True)(broken)
        for optimized_tools in (True, False):
            with self.subTest(optimized_tools=optimized_tools):
                r = optimize(
                    run_dir, num_runs=1, optimized_tools=optimized_tools, sandbox=True
                )
                self.assertFalse(r["valid"])
                self.assertIsNone(r["e2e_speedup"])
                self.assertIn("sandbox call failed when run again", r["invalid_reason"])
                self.assertIn("nsjail not found", r["sandbox"]["error"])

    def test_a_rerun_with_a_different_output_is_not_reproduced(self):
        op("probe_sandbox", sandbox=True)(lambda code: {"stdout": "41\n"})
        out = Player().replay(
            self.traj, self.agent, StubLLM(), "naive", 1, sandbox=True
        )
        self.assertEqual(out["sandbox"]["reproduced"], 0)

    def test_optimize_passes_it_to_both_kinds_of_replay(self):
        run_dir = os.path.join(self.tmp, "run")
        os.makedirs(run_dir)
        RunDir(run_dir).write_result({"cmd": "profile"})
        self.traj.save(run_dir)
        for optimized_tools in (True, False):
            with self.subTest(optimized_tools=optimized_tools):
                before = self.runs["n"]
                r = optimize(
                    run_dir, num_runs=2, optimized_tools=optimized_tools, sandbox=True
                )
                self.assertEqual(self.runs["n"], before + 2)
                self.assertTrue(r["sandbox"]["rerun"])
                self.assertEqual(r["sandbox"]["reproduced"], 2)
        with open(os.path.join(run_dir, "report.md")) as f:
            self.assertIn("## Sandbox\n\n- 1 sandbox call(s) run again", f.read())
        r = optimize(run_dir, num_runs=1)
        self.assertFalse(r["sandbox"]["rerun"])

    def test_the_browser_replay_keeps_the_recorded_sandbox_time(self):
        from pace_agent.replay import browser_replay as br

        self.traj.meta["result"] = {}
        before = self.runs["n"]
        one = br._replay_once(self.traj, self.agent, [], "naive", "pace", False, False)
        self.assertEqual(self.runs["n"], before)
        self.assertGreaterEqual(one["e2e"], self.traj.tools[0].naive_time)

    def test_the_browser_replay_runs_a_sandbox_op_again(self):
        from pace_agent.replay import browser_replay as br

        self.traj.meta["result"] = {}  # what a browser agent records: its result dict
        before = self.runs["n"]
        one = br._replay_once(
            self.traj, self.agent, [], "naive", "pace", False, False, sandbox=True
        )
        self.assertEqual(self.runs["n"], before + 1)
        self.assertEqual([n["op"] for n in one["sandbox"]], ["probe_sandbox"])
        self.assertTrue(one["sandbox"][0]["reproduced"])


class TestSameResult(unittest.TestCase):
    """A sandbox call run again reproduces its recorded output when the two are equal once
    the timings an execution reports about itself are dropped."""

    def test_timings_are_ignored(self):
        rec = {
            "stdout": "42\n",
            "exit_code": 0,
            "wall_time_ms": 12.0,
            "metadata": {"a": 1},
        }
        new = {"stdout": "42\n", "exit_code": 0, "wall_time_ms": 30.5, "metadata": {}}
        self.assertTrue(same_result(rec, new))
        self.assertTrue(
            same_result(
                "[status: success]\n(exit_code=0, wall_time=12ms)",
                "[status: success]\n(exit_code=0, wall_time=98ms)",
            )
        )
        self.assertTrue(
            same_result(
                '{"stdout": "1", "wall_time_ms": 3.5}',
                '{"stdout": "1", "wall_time_ms": 9}',
            )
        )
        self.assertTrue(same_result((1, [2]), [1, (2,)]))

    def test_the_nsjail_log_of_a_failed_call_is_compared_without_its_run(self):
        def failed(stamp, pid, ws, error="ModuleNotFoundError: No module named 'x'"):
            return (
                f"[status: error]\nstderr:\n{error}\nNSJAIL LOG:\n"
                f"[W][2026-12-10T{stamp}+0530][{pid}] addEnv():259 'LC_ALL' not set\n"
                f"[I][2026-12-10T{stamp}+0530] Mount: '/tmp/nsjail_ws_{ws}' -> '/sandbox'\n"
                f"[I][2026-12-10T{stamp}+0530] pid={pid + 1} ([STANDALONE MODE]) exited "
                "with status: 1, (PIDs left: 0)\n"
            )

        rec = failed("18:40:18", 240319, "q7zq1ox5")
        self.assertTrue(same_result(rec, failed("18:52:51", 255997, "zob6aorp")))
        # the program's own output still has to match
        other = failed("18:52:51", 255997, "zob6aorp", error="NameError: name 'y'")
        self.assertFalse(same_result(rec, other))
        # outside nsjail's log lines nothing is masked
        self.assertFalse(
            same_result("pid=1 /tmp/nsjail_ws_a", "pid=2 /tmp/nsjail_ws_b")
        )

    def test_a_different_output_is_not_reproduced(self):
        self.assertFalse(same_result({"stdout": "42\n"}, {"stdout": "41\n"}))
        self.assertFalse(same_result("(exit_code=0)", "(exit_code=1)"))
        self.assertFalse(same_result({"stdout": "42\n"}, None))


class TestReplaySummary(unittest.TestCase):
    def test_a_run_without_sandbox_work_has_no_summary(self):
        self.assertIsNone(replay_summary(Trajectory()))

    def test_sandbox_time_an_agent_attributed_itself_counts(self):
        traj = Trajectory(shim_buckets={"sandbox": 1.5})
        self.assertEqual(replay_summary(traj), {"rerun": False, "recorded_s": 1.5})
        reruns = [[{"op": "execute_code", "seconds": 1.0, "reproduced": True}]] * 2
        s = replay_summary(traj, reruns)
        self.assertEqual((s["calls"], s["reproduced"], s["compared"]), (1, 2, 2))
        self.assertEqual(s["replayed_s"]["median"], 1.0)

    def test_a_sandbox_replay_with_nothing_to_run_says_so(self):
        s = replay_summary(Trajectory(), [[], []])
        self.assertEqual((s["rerun"], s["calls"], s["replayed_s"]), (True, 0, None))
        self.assertIn("no sandbox call to run again", describe(s))

    def test_the_tasks_of_a_multi_task_replay_are_pooled(self):
        from pace_agent.optimize import _multi_report

        def task(calls, here, reproduced):
            return {
                "replay_mode": "deterministic",
                "optimized_tools": False,
                "valid": True,
                "e2e": {"reference": {"median": 1.0}},
                "sandbox": {
                    "rerun": True,
                    "recorded_s": 1.0,
                    "calls": calls,
                    "replayed_s": {"median": here},
                    "reproduced": reproduced,
                    "compared": 2,
                },
            }

        r = _multi_report([task(1, 0.5, 2), task(2, 0.25, 1)], optimized_tools=False)
        s = r["sandbox"]
        self.assertEqual((s["calls"], s["reproduced"], s["compared"]), (3, 3, 4))
        self.assertEqual((s["recorded_s"], s["replayed_s"]["median"]), (2.0, 0.75))
        self.assertNotIn("sandbox", _multi_report([{"error": "x"}], False))

    def test_unknown_call_counts_stay_unknown_when_pooled(self):
        s = pooled_summary([{"rerun": False, "recorded_s": 1.5}, None])
        self.assertEqual(s, {"rerun": False, "recorded_s": 1.5})
        self.assertTrue(describe(s).startswith("sandbox work: recorded 1.50s, kept"))
        self.assertIsNone(pooled_summary([None, {}]))

    def test_a_requested_rerun_that_could_not_run_says_so(self):
        s = pooled_summary(
            [{"rerun": False, "recorded_s": 1.0, "calls": 2, "requested": True}]
        )
        self.assertTrue(s["requested"])
        self.assertIn("this replay cannot run them again", describe(s))
        self.assertNotIn("add sandbox to --scope", describe(s))


class TestSandboxReplayModes(unittest.TestCase):
    """A sandbox replay runs the agent: a browser agent's run is replayed end to end, pages or
    not, since its sandbox calls happen inside the agent."""

    def test_a_browser_run_is_replayed_end_to_end(self):
        pages = Trajectory(meta={"snapshots": ["<html></html>"]})
        # the profiler records a run that opened no page as llm-only (older runs: an empty
        # browser-snapshot)
        no_pages = Trajectory(meta={"replay_mode": "llm-only"})
        no_pages_old = Trajectory(meta={"replay_mode": "browser-snapshot"})
        tools = Trajectory(meta={"replay_mode": "deterministic"})
        self.assertEqual(_mode_for(pages, {}), "browser-snapshot")
        self.assertEqual(_mode_for(pages, {"sandbox": True}), "browser-e2e")
        for t in (no_pages, no_pages_old):
            self.assertEqual(_mode_for(t, {}), "llm-only")
            self.assertEqual(_mode_for(t, {"sandbox": True}), "browser-e2e")
        self.assertEqual(_mode_for(tools, {"sandbox": True}), "deterministic")

    def test_the_browser_replay_of_a_run_without_pages_needs_the_sandbox(self):
        from pace_agent.replay import browser_replay as br

        note = {"op": "execute_code", "seconds": 0.3, "reproduced": True}

        def fake_once(
            traj, agent, files, path, impl, isolate_observe, isolate_ops, sandbox=False
        ):
            self.assertEqual(files, [])
            return {
                "e2e": 1.0,
                "observe_s": [],
                "isolated": [],
                "ops": [],
                "sandbox": [note] if sandbox else None,
            }

        traj = Trajectory(meta={"replay_mode": "browser-snapshot"}, e2e=2.0)
        opts = {"num_runs": 2, "replay": "naive", "optimized_tools": False}
        with (
            patch.object(br, "_replay_once", fake_once),
            patch("pace_agent.profile.profiler.import_agent", return_value=object()),
        ):
            self.assertFalse(br._browser_e2e_replay(traj, "", opts)["valid"])
            r = br._browser_e2e_replay(traj, "", {**opts, "sandbox": True})
        self.assertTrue(r["valid"])
        self.assertEqual((r["sandbox"]["calls"], r["sandbox"]["reproduced"]), (1, 2))

    def test_a_failed_rerun_on_any_path_invalidates_the_browser_replay(self):
        from pace_agent.replay import browser_replay as br

        ok = {"op": "execute_code", "seconds": 0.3, "reproduced": True}
        bad = {
            "op": "execute_code",
            "seconds": 0.01,
            "reproduced": False,
            "error": "RuntimeError: boom",
        }

        def fake_once(
            traj, agent, files, path, impl, isolate_observe, isolate_ops, sandbox=False
        ):
            page = {"naive_ms": 2.0, "pace_ms": 1.0, "parity": True}
            return {
                "e2e": 1.0 if path == "naive" else 0.5,
                "observe_s": [],
                "isolated": [page] if isolate_observe else [],
                "ops": [],
                # the optimized path's sandbox call failed at once: a "faster" path
                "sandbox": [ok] if path == "naive" else [bad],
            }

        traj = Trajectory(meta={"snapshots": ["<html></html>"]}, e2e=3.0)
        opts = {"num_runs": 2, "replay": "both", "sandbox": True}
        with (
            patch.object(br, "_replay_once", fake_once),
            patch("pace_agent.profile.profiler.import_agent", return_value=object()),
        ):
            r = br._browser_e2e_replay(traj, "", opts)
        self.assertFalse(r["valid"])
        self.assertIsNone(r["e2e_speedup"])
        self.assertIsNone(r["e2e"]["speedup"])
        self.assertIn("boom", r["invalid_reason"])
        self.assertEqual(r["sandbox"]["error"], "RuntimeError: boom")

    def test_with_nothing_to_compare_no_speedup_is_claimed(self):
        import io
        from contextlib import redirect_stdout

        from pace_agent import cli
        from pace_agent.optimize import _multi_report
        from pace_agent.replay import browser_replay as br

        def fake_once(
            traj, agent, files, path, impl, isolate_observe, isolate_ops, sandbox=False
        ):
            # the two paths ran the same code: any difference is noise
            e2e = 1.0 if path == "naive" else 0.5
            return {
                "e2e": e2e,
                "observe_s": [],
                "isolated": [],
                "ops": [],
                "sandbox": [],
            }

        traj = Trajectory(meta={"replay_mode": "llm-only"}, e2e=2.0)
        opts = {"num_runs": 2, "replay": "both", "sandbox": True}
        with (
            patch.object(br, "_replay_once", fake_once),
            patch("pace_agent.profile.profiler.import_agent", return_value=object()),
        ):
            r = br._browser_e2e_replay(traj, "", opts)
        self.assertFalse(r["valid"])
        self.assertTrue(r["nothing_to_compare"])
        self.assertEqual(r["e2e"]["reference"]["median"], 1.0)
        self.assertIsNone(r["e2e"]["candidate"])
        self.assertIsNone(r["e2e_speedup"])
        self.assertIn("no speedup is claimed", r["invalid_reason"])
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(cli._print_optimize(r, "optimized"), 1)
        self.assertIn("replayed E2E: naive 1.00s", out.getvalue())
        # in a multi-task replay it is a task without browser work, not a failure
        multi = _multi_report([{**r, "trajectory": "t1"}])
        self.assertEqual(multi["aggregate"]["n_no_browser"], 1)
        self.assertEqual(multi["aggregate"]["n_failed"], 0)
        # unless a sandbox call failed when run again: that invalidates the workload
        sandbox = {
            "rerun": True,
            "recorded_s": 0.3,
            "calls": 1,
            "replayed_s": {"median": 0.01},
            "reproduced": 0,
            "compared": 1,
            "error": "boom",
        }
        failed = {**r, "trajectory": "t2", "sandbox": sandbox}
        clean = {
            "replay_mode": "browser-e2e",
            "trajectory": "t3",
            "n_snapshots": 1,
            "valid": True,
            "parity_all_pass": True,
            "e2e": {"reference": {"median": 2.0}, "candidate": {"median": 1.0}},
            "e2e_source": {"reference": "measured", "candidate": "measured"},
            "live_equivalent": {"reference_s": 3.0, "candidate_s": 2.0},
            "e2e_speedup": 2.0,
        }
        multi = _multi_report([failed, clean])
        self.assertEqual(multi["aggregate"]["n_no_browser"], 0)
        self.assertFalse(multi["aggregate"]["valid"])


class _CountingExecutor:
    """An nsjail-style executor double: prints 42 for any request and counts them."""

    def __init__(self):
        self.requests = []

    def execute_sync(self, request):
        from nsjail_agent.models import ExecutionResult

        self.requests.append(request)
        return ExecutionResult(
            status="success", exit_code=0, stdout="42\n", stderr="", wall_time_ms=1.0
        )

    async def execute(self, request):
        return self.execute_sync(request)


_EXECUTOR_AGENT = """
import asyncio

from nsjail_agent.models import ExecutionRequest
from pace_agent.sandbox import recorded_executor

EXECUTOR = None
ASYNC = False


def run(llm):
    executor = recorded_executor(EXECUTOR)
    request = ExecutionRequest(code="print(6 * 7)")
    if ASYNC:
        result = asyncio.run(executor.execute(request))
    else:
        result = executor.execute_sync(request)
    return llm.complete([{"role": "user", "content": result.stdout}])
"""


class TestRecordedExecutor(unittest.TestCase):
    """An nsjail executor wrapped by ``recorded_executor`` records each execution as the
    sandbox op ``sandbox_execute``; a replay hands the agent the recorded result."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.addCleanup(TOOLS.pop, "sandbox_execute", None)
        path = os.path.join(self.tmp, "executor_agent.py")
        with open(path, "w") as f:
            f.write(_EXECUTOR_AGENT)
        self.path = os.path.abspath(path)
        self.agent = import_agent(path)
        self.executor = self.agent.EXECUTOR = _CountingExecutor()

    def _record(self):
        llm = StubLLM()
        traj = Recorder().record(self.agent, llm, self.path)
        return traj, llm

    def test_an_execution_is_recorded_as_a_sandbox_op(self):
        traj, _ = self._record()
        (call,) = traj.tools
        self.assertEqual((call.op, call.bucket), ("sandbox_execute", "sandbox"))
        self.assertEqual(call.args[0]["code"], "print(6 * 7)")
        self.assertEqual(call.output["stdout"], "42\n")
        self.assertEqual(len(self.executor.requests), 1)

    def test_the_async_path_is_recorded_too(self):
        self.agent.ASYNC = True
        traj, _ = self._record()
        self.assertEqual([t.op for t in traj.tools], ["sandbox_execute"])

    def test_a_replay_hands_back_the_recorded_result(self):
        traj, _ = self._record()
        out = Player().replay(traj, self.agent, StubLLM(), "naive", 2)
        self.assertEqual(len(self.executor.requests), 1)
        self.assertTrue(out["contract"]["validated"])

    def test_the_wrapper_is_an_executor_for_the_nsjail_adapters(self):
        from nsjail_agent.tool_adapter import AnyExecutor
        from pace_agent.sandbox import recorded_executor

        self.assertIsInstance(recorded_executor(self.executor), AnyExecutor)

    def test_wrappers_sharing_a_name_keep_their_own_executor(self):
        from nsjail_agent.models import ExecutionRequest
        from pace_agent.registry import get_tool
        from pace_agent.sandbox import recorded_executor

        a, b = _CountingExecutor(), _CountingExecutor()
        wrap_a, wrap_b = recorded_executor(a), recorded_executor(b)
        wrap_a.execute_sync(ExecutionRequest(code="print(1)"))
        self.assertEqual((len(a.requests), len(b.requests)), (1, 0))
        wrap_b.execute_sync(ExecutionRequest(code="print(2)"))
        self.assertEqual((len(a.requests), len(b.requests)), (1, 1))
        # the op has no executor of its own outside a wrapper's call
        with self.assertRaises(RuntimeError):
            get_tool("sandbox_execute").dispatch("naive", {"code": "print(3)"})

    def test_a_name_taken_by_another_op_is_refused(self):
        from pace_agent.sandbox import recorded_executor

        op("taken_by_a_tool")(lambda x: x)
        self.addCleanup(TOOLS.pop, "taken_by_a_tool", None)
        with self.assertRaises(ValueError):
            recorded_executor(self.executor, name="taken_by_a_tool")


class TestTestgenSandbox(unittest.TestCase):
    """testgen runs the tests it writes as the sandbox op ``run_generated_tests``."""

    def test_each_test_run_is_recorded_and_replayed_from_the_recording(self):
        from pace_agent.examples import testgen

        traj = Recorder().record(testgen, StubLLM(), "pace_agent.examples.testgen")
        self.assertTrue(traj.tools)
        self.assertEqual(
            {(t.op, t.bucket) for t in traj.tools}, {("run_generated_tests", "sandbox")}
        )
        out = Player().replay(traj, testgen, StubLLM(), "naive", 1)
        self.assertTrue(out["contract"]["validated"])


if __name__ == "__main__":
    unittest.main()
