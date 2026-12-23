# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

import os
import shutil
import tempfile
import unittest
from unittest.mock import patch

from pace_agent.tracing.dump import find_dump, trajectory_from_duckdb
from pace_agent.tracing.store import DuckDBTraceStore
from pace_agent.tracing.session import TraceSession, apply_otel_cli
from pace_agent.capture import CaptureContext
from pace_agent.optimize import _otel_dump_replay, optimize
from pace_agent.profile.profiler import import_agent
from pace_agent.registry import TOOLS, PaceAgentTool
from pace_agent.replay import Player, Recorder
from pace_agent.replay.trajectory import ToolCall, Trajectory
from tests.stubs import StubLLM

AGENT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "e2e", "agent_ops.py")


class TestOptimizeTraceDump(unittest.TestCase):
    def setUp(self):
        try:
            import duckdb  # noqa: F401
        except ImportError:
            self.skipTest("duckdb is not installed")
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)

    def test_optimize_replays_ops_from_duckdb(self):
        dump = os.path.join(self.tmp, "otel_traces.duckdb")
        store = DuckDBTraceStore(dump)
        session = TraceSession(store, session_id="opt")
        agent = import_agent(AGENT)
        traj = Recorder().record(
            agent,
            StubLLM(replies=["ANSWER: done"]),
            AGENT,
            task={"query": "hello"},
            ctx=CaptureContext(),
        )
        session.persist_trajectory(traj)
        store.close()

        # the dump holds the whole recording: it replays exactly like trajectory.msgpack
        loaded = trajectory_from_duckdb(dump)
        self.assertEqual(loaded.meta.get("replay_mode"), "deterministic")
        from pace_agent.replay import codec

        self.assertEqual(loaded.llm_tape, traj.llm_tape)
        self.assertEqual(codec.dumps(loaded.tools), codec.dumps(traj.tools))
        self.assertEqual(find_dump(dump), os.path.abspath(dump))
        self.assertEqual(find_dump(self.tmp), os.path.abspath(dump))
        rep = optimize(dump, impl="optimized", num_runs=2)
        self.assertEqual(rep["replay_mode"], "deterministic")
        self.assertTrue(rep["valid"])

        # a dump without the run state (older, or written by another tool) is projected
        import duckdb

        con = duckdb.connect(dump)
        con.execute("UPDATE run_meta SET state = NULL")
        con.close()
        loaded = trajectory_from_duckdb(dump)
        self.assertGreater(len(loaded.tools), 0)
        self.assertEqual(loaded.meta.get("replay_mode"), "otel-dump")

        base = optimize(dump, impl="optimized", num_runs=2, optimized_tools=False)
        self.assertEqual(base["e2e_source"], {"reference": "projected"})
        self.assertEqual(base["agent"], AGENT)
        self.assertEqual(set(base["per_tool"]), {o.op for o in traj.tools})
        self.assertIsNone(base["e2e_speedup"])

        rep = optimize(dump, impl="optimized", num_runs=2)
        self.assertEqual(rep.get("replay_mode"), "otel-dump")
        self.assertTrue(rep.get("valid"))
        self.assertGreater(rep.get("coverage", {}).get("total_calls", 0), 0)
        self.assertTrue(
            os.path.exists(os.path.join(self.tmp, "report.md"))
            or any(
                n.startswith("optimize_") and n.endswith(".json")
                for n in os.listdir(self.tmp)
            )
        )

    def _profile(self, out, reply="ANSWER: done", cli=False, **otel):
        from contextlib import redirect_stdout
        from io import StringIO
        from unittest.mock import patch

        from pace_agent.config import RunConfig
        from pace_agent.profile.profiler import profile

        cfg = RunConfig(tasks=[{"query": "hello"}], num_runs=1, warmup=0, otel=otel)
        if cli:
            apply_otel_cli(cfg)
        with (
            patch(
                "pace_agent.profile.profiler._llm",
                return_value=StubLLM(replies=[reply]),
            ),
            redirect_stdout(StringIO()),
        ):
            profile(AGENT, cfg, out)
        return out

    def test_profile_writes_dump_beside_the_trajectory(self):
        import duckdb

        from pace_agent.rundir import RunDir

        out = self._profile(os.path.join(self.tmp, "run"), duckdb=True)
        dump = os.path.join(out, "otel_traces.duckdb")
        self.assertTrue(os.path.exists(os.path.join(out, "trajectory.msgpack")))
        self.assertEqual(RunDir(out).read_result()["otel_duckdb"], dump)
        con = duckdb.connect(dump, read_only=True)
        n_traces = con.execute("SELECT COUNT(*) FROM traces").fetchone()[0]
        n_ops = con.execute("SELECT COUNT(*) FROM pace_ops").fetchone()[0]
        con.close()
        # the replays of the recorded run add no rows: one model call, its recorded ops
        self.assertEqual(n_traces, 1)
        self.assertGreater(n_ops, 0)
        # the run dir and the dump on its own replay the same recording
        from_dir = optimize(out, impl="optimized", num_runs=1)
        rep = optimize(dump, impl="optimized", num_runs=1)
        self.assertEqual(from_dir["replay_mode"], "deterministic")
        self.assertEqual(rep["replay_mode"], "deterministic")
        for key in ("total_calls", "candidate_calls", "covered_ops"):
            self.assertEqual(rep["coverage"][key], from_dir["coverage"][key])

    def test_otel_flag_stores_the_run_in_the_dump_alone(self):
        import stat

        out = self._profile(os.path.join(self.tmp, "only"), cli=True)
        dump = os.path.join(out, "otel_traces.duckdb")
        self.assertTrue(os.path.exists(dump))
        self.assertFalse(os.path.exists(os.path.join(out, "trajectory.msgpack")))
        self.assertFalse(os.path.exists(os.path.join(out, "trace.json")))
        self.assertEqual(stat.S_IMODE(os.stat(dump).st_mode), 0o600)
        # every reader finds the recording in the dump
        traj = Trajectory.load(out)
        self.assertEqual(traj.meta["replay_mode"], "deterministic")
        self.assertEqual(traj.meta["agent"], AGENT)
        self.assertGreater(len(traj.tools), 0)
        rep = optimize(out, impl="optimized", num_runs=1)
        self.assertEqual(rep["replay_mode"], "deterministic")
        self.assertTrue(rep["valid"])

    def test_otel_flag_replaces_old_artifacts_in_a_reused_run_directory(self):
        from pathlib import Path

        out = self._profile(os.path.join(self.tmp, "reused"), reply="first")
        # A legacy pickle should neither win replay selection nor have to be read.
        Path(out, "trajectory.pkl").write_bytes(b"old legacy artifact")
        self._profile(out, cli=True, reply="second")
        dump = os.path.join(out, "otel_traces.duckdb")
        for name in ("trajectory.msgpack", "trajectory.pkl", "trace.json"):
            self.assertFalse(os.path.exists(os.path.join(out, name)), name)
        self.assertEqual(Trajectory.load(out).llm_tape, ["second"])
        self.assertEqual(trajectory_from_duckdb(dump).llm_tape, ["second"])

    def test_trace_manifest_keeps_successes_when_one_dump_is_diagnostics_only(self):
        import json
        from contextlib import redirect_stderr, redirect_stdout
        from io import StringIO
        from pathlib import Path
        from unittest.mock import patch

        from pace_agent.cli import main
        from pace_agent.trace import task_dirs

        class FailingLLM(StubLLM):
            def complete(self, messages):
                raise RuntimeError("model failed")

        class RecordingLLM(StubLLM):
            def requests_for(self, tape):
                return [
                    {
                        "kind": "complete",
                        "messages": [{"role": "user", "content": "ok"}],
                    }
                    for _ in tape
                ]

        out = Path(self.tmp, "batch")
        cfg = Path(self.tmp, "config.json")
        cfg.write_text(
            json.dumps(
                {
                    "tasks": [{"query": "fail"}, {"query": "ok"}],
                    "num_runs": 1,
                    "warmup": 0,
                }
            )
        )
        with (
            patch(
                "pace_agent.profile.profiler._llm",
                side_effect=[FailingLLM(), RecordingLLM()],
            ),
            redirect_stdout(StringIO()),
            redirect_stderr(StringIO()),
        ):
            rc = main(
                [
                    "profile",
                    AGENT,
                    "--config",
                    str(cfg),
                    "--out",
                    str(out),
                    "--trace",
                    "--otel",
                ]
            )
        self.assertEqual(rc, 0)
        bad = out / "query_0"
        self.assertTrue((bad / "otel_traces.duckdb").is_file())
        self.assertEqual(task_dirs(str(out)), [str(out / "query_1")])
        manifest = json.loads((out / "trace_manifest.json").read_text())
        self.assertTrue(manifest["replayable"])
        self.assertEqual([task["task"] for task in manifest["tasks"]], ["query_1"])
        report = optimize(str(out), impl="optimized", num_runs=1)
        failed, successful = report["tasks"]
        self.assertEqual(failed["task"], "query_0")
        self.assertIn("model failed", failed["error"])
        self.assertEqual(successful["task"], "query_1")
        self.assertTrue(successful["valid"])

    def test_empty_dump_does_not_count_as_a_trajectory(self):
        from pace_agent.trace import task_dirs

        path = os.path.join(self.tmp, "otel_traces.duckdb")
        DuckDBTraceStore(path).close()
        self.assertEqual(task_dirs(self.tmp), [])

    def test_characterization_runs_are_tagged_in_the_dump(self):
        import json
        from contextlib import redirect_stdout
        from io import StringIO
        from unittest.mock import patch

        import duckdb

        from pace_agent.config import RunConfig
        from pace_agent.profile.profiler import profile

        out = os.path.join(self.tmp, "char")
        cfg = RunConfig(
            tasks=[{"query": "hello"}],
            num_runs=1,
            warmup=0,
            characterize_runs=3,
        )
        apply_otel_cli(cfg)
        with (
            patch(
                "pace_agent.profile.profiler._llm",
                return_value=StubLLM(replies=["ANSWER: done"]),
            ),
            redirect_stdout(StringIO()),
        ):
            profile(AGENT, cfg, out)
        con = duckdb.connect(os.path.join(out, "otel_traces.duckdb"), read_only=True)
        runs = con.execute(
            "SELECT pace_run, COUNT(*) FROM traces GROUP BY 1 ORDER BY 1"
        ).fetchall()
        meta = json.loads(con.execute("SELECT meta_json FROM run_meta").fetchone()[0])
        n_chosen = con.execute("SELECT COUNT(*) FROM pace_llm").fetchone()[0]
        selected = meta["characterization"]["selected_run"]
        con.close()
        self.assertEqual([r for r, _ in runs], [0, 1, 2])
        # the stored recording is the selected run's model calls
        self.assertEqual(dict(runs)[selected], n_chosen)

    def test_dump_keeps_the_model_requests_of_a_trace(self):
        from pace_agent.trace import task_dirs

        out = os.path.join(self.tmp, "traced")
        os.makedirs(out)
        req = {
            "kind": "chat",
            "messages": [{"role": "user", "content": "q"}],
            "params": {"temperature": 0.0, "max_tokens": 64},
            "usage": {"prompt": 12, "completion": 3},
            "latency_s": 0.5,
        }
        recorded = Trajectory(
            llm_tape=["ANSWER: done"],
            llm_requests=[req],
            llm_time=0.5,
            e2e=0.6,
            shim_buckets={"llm": 0.5},
            meta={"agent": AGENT, "replay_mode": "llm-only"},
        )
        store = DuckDBTraceStore(os.path.join(out, "otel_traces.duckdb"))
        TraceSession(store, session_id="t").persist_trajectory(recorded)
        store.close()

        self.assertEqual(task_dirs(out), [out])
        traj = Trajectory.load(out)
        self.assertEqual(traj.llm_requests, [req])
        self.assertEqual(traj.llm_tape, recorded.llm_tape)
        self.assertEqual((traj.llm_time, traj.e2e), (0.5, 0.6))
        self.assertEqual(traj.shim_buckets, {"llm": 0.5})

    def test_otel_flag_refuses_a_dump_outside_the_run_dir(self):
        from pace_agent.errors import ConfigError

        with self.assertRaisesRegex(ConfigError, "--otel stores the run"):
            self._profile(
                os.path.join(self.tmp, "elsewhere"),
                cli=True,
                duckdb=os.path.join(self.tmp, "other.duckdb"),
            )

    def test_llm_only_dump_is_a_clean_no_op(self):
        dump = os.path.join(self.tmp, "otel_traces.duckdb")
        store = DuckDBTraceStore(dump)
        store.insert_trace(
            {
                "trace_id": "t1",
                "request_id": "r1",
                "snapshot_json": '{"response": "hi"}',
                "duration_ms": 10,
                "success": 1,
            }
        )
        store.close()
        loaded = trajectory_from_duckdb(dump)
        self.assertEqual(loaded.meta.get("replay_mode"), "llm-only")
        self.assertEqual(loaded.llm_tape, ["hi"])
        rep = optimize(dump, impl="pace", num_runs=1)
        self.assertEqual(rep.get("replay_mode"), "llm-only")
        self.assertFalse(rep.get("valid"))

    def test_dump_of_a_run_whose_model_calls_all_failed_is_refused(self):
        from pace_agent.errors import TraceNotReplayable

        dump = os.path.join(self.tmp, "otel_traces.duckdb")
        store = DuckDBTraceStore(dump)
        store.insert_trace(
            {
                "trace_id": "t1",
                "request_id": "r1",
                "state": "failed",
                "success": 0,
                "error_class": "APIConnectionError",
                "response_preview": '{"error": "Connection error."}',
            }
        )
        store.close()
        with self.assertRaisesRegex(
            TraceNotReplayable, "APIConnectionError: Connection error"
        ):
            optimize(dump, impl="optimized", num_runs=1)


class TestDumpReplayOfSideEffectingOps(unittest.TestCase):
    def test_available_tiers_do_not_rerun_side_effecting_ops(self):
        effects = []

        class PureOp(PaceAgentTool):
            name = "legacy_replay_pure"
            bucket = "custom"

            def naive(self, value):
                return value + 1

            def optimized(self, value):
                return value + 1

        class SideEffectingOp(PureOp):
            name = "legacy_replay_side_effecting"
            side_effect_free = False

            def naive(self, value):
                effects.append("naive")
                return super().naive(value)

            def optimized(self, value):
                effects.append("optimized")
                return super().optimized(value)

        pure, side_effecting = PureOp(), SideEffectingOp()
        # A dump without run state supplies a tools-only trajectory to the handler.
        recorded = [
            ToolCall(side_effecting.name, "custom", False, (1,), {}, 2, 0.25),
            ToolCall(side_effecting.name, "custom", False, (2,), {}, 3, 0.75),
        ]
        pure_call = ToolCall(pure.name, "custom", False, (3,), {}, 4, 0.125)
        with patch.dict(TOOLS, {pure.name: pure, side_effecting.name: side_effecting}):
            for impl in ("optimized", "naive"):
                self.assertFalse(side_effecting.implementations()[impl].is_fallback)
                for include_pure in (False, True):
                    with self.subTest(impl=impl, include_pure=include_pure):
                        effects.clear()
                        traj = Trajectory(
                            tools=recorded + ([pure_call] if include_pure else []),
                            e2e=2.0,
                            meta={"replay_mode": "otel-dump"},
                        )
                        with patch.object(
                            Player, "isolate", autospec=True, side_effect=Player.isolate
                        ) as isolate:
                            report = _otel_dump_replay(
                                traj, "", {"impl": impl, "num_runs": 1}
                            )

                        self.assertEqual(effects, [])
                        fallback = report["per_tool"][side_effecting.name]
                        self.assertFalse(fallback["is_candidate"])
                        self.assertEqual(fallback["reference"]["n"], 2)
                        self.assertEqual(fallback["reference"]["median"], 0.5)
                        self.assertEqual(fallback["candidate"], fallback["reference"])
                        self.assertEqual(fallback["speedup"], 1.0)
                        coverage = report["coverage"]
                        self.assertEqual(coverage["total_calls"], len(traj.tools))
                        self.assertEqual(coverage["candidate_calls"], int(include_pure))
                        self.assertEqual(
                            coverage["covered_ops"], [pure.name] if include_pure else []
                        )
                        self.assertEqual(
                            report["parity"], {pure.name: True} if include_pure else {}
                        )
                        self.assertEqual(report["valid"], include_pure)
                        if include_pure:
                            isolate.assert_called_once()
                            self.assertEqual(isolate.call_args.args[2], pure.name)
                            self.assertEqual(isolate.call_args.kwargs["tier"], impl)
                        else:
                            isolate.assert_not_called()
                            self.assertIn("side-effect-free", report["invalid_reason"])
                            self.assertIsNone(report["e2e_speedup"])
                            self.assertEqual(
                                report["e2e"]["candidate"]["median"], traj.e2e
                            )

    def test_the_projection_scales_the_recorded_op_time_and_rejects_impossible_ones(
        self,
    ):
        class Op(PaceAgentTool):
            name = "legacy_replay_projected"
            bucket = "custom"

            def naive(self, value):
                return value

            def optimized(self, value):
                return value

        op = Op()
        # 8s of model work and 2s of the op recorded; the replay host is slower, timing the
        # op at 20s naive and 10s optimized: half the recorded 2s is saved
        traj = Trajectory(
            tools=[ToolCall(op.name, "custom", False, (1,), {}, 1, 2.0)],
            e2e=10.0,
            meta={"replay_mode": "otel-dump"},
        )
        iso = {
            "n_calls": 1,
            "naive_time": 20.0,
            "candidate_time": 10.0,
            "recoverable": 10.0,
        }
        with (
            patch.dict(TOOLS, {op.name: op}),
            patch.object(Player, "isolate", return_value=iso),
        ):
            report = _otel_dump_replay(traj, "", {"impl": "optimized", "num_runs": 1})
            self.assertEqual(report["e2e"]["candidate"]["median"], 9.0)
            self.assertTrue(report["valid"])
            self.assertEqual(report["coverage"]["covered_time_fraction"], 1.0)

            traj.e2e = 1.0  # an op recorded as longer than the whole run
            report = _otel_dump_replay(traj, "", {"impl": "optimized", "num_runs": 1})
            self.assertFalse(report["valid"])
            self.assertIn("impossible projection", report["invalid_reason"])


if __name__ == "__main__":
    unittest.main()
