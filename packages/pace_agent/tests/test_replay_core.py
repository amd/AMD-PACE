# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

import copy
import io
import json
import os
import pickle
import shutil
import stat
import tempfile
import time
import unittest
import warnings
from contextlib import redirect_stderr, redirect_stdout
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from pace_agent.capture import active_capture, capturing
from pace_agent.config import SCHEMA_VERSION
from pace_agent.errors import ReplayDivergence, UnsupportedType
from pace_agent.optimize import optimize
from pace_agent.profile.profiler import import_agent
from pace_agent.replay import codec
from pace_agent.replay.modes import get_replay_mode, replay_modes
from pace_agent.replay.trajectory import ToolCall, Trajectory, register_redactor
from pace_agent.replay import Player, Recorder
from pace_agent.rundir import RunDir


class _StubLLM:
    def __init__(self):
        self._tape = None
        self._rec = False
        self._pos = 0
        self.calls = []

    def record_into(self, tape):
        self._tape, self._rec, self._pos = tape, True, 0

    def replay_from(self, tape):
        self._tape, self._rec, self._pos = list(tape), False, 0

    def complete(self, m):
        if self._tape is not None and not self._rec:
            r = self._tape[self._pos]
            self._pos += 1
            return r
        self.calls.append(0.01)
        if self._rec:
            self._tape.append("ANSWER")
        return "ANSWER"


_AGENT_SRC = """
from pace_agent import get_tool
def run(llm):
    op = get_tool("vector_search")
    args, kw = op.bench_inputs({"N": 200, "dim": 16, "top_k": 5})
    op.run("naive", *args, **kw)
    return llm.complete([{"role": "user", "content": "hi"}])
"""


class TestCodec(unittest.TestCase):
    def test_roundtrip_native_and_numpy(self):
        obj = {
            "a": np.arange(6, dtype="float32").reshape(2, 3),
            "b": b"raw",
            "c": [1, 2.5, "s", None, True],
            "d": {"n": np.float64(3.5)},
        }
        r = codec.loads(codec.dumps(obj))
        self.assertTrue(np.array_equal(r["a"], obj["a"]))
        self.assertEqual(r["a"].dtype, obj["a"].dtype)
        self.assertEqual(r["b"], b"raw")
        self.assertEqual(r["c"], [1, 2.5, "s", None, True])
        self.assertEqual(r["d"]["n"], 3.5)

    def test_dataclass_roundtrip(self):
        tc = ToolCall(
            "vector_search",
            "retrieval",
            False,
            (np.ones(3),),
            {"k": 1},
            np.zeros(2),
            0.01,
        )
        traj = Trajectory(
            tools=[tc], llm_tape=["ANSWER"], llm_time=0.1, e2e=0.2, meta={"agent": "x"}
        )
        r = codec.loads(codec.dumps(traj))
        self.assertIsInstance(r, Trajectory)
        self.assertEqual(r.tools[0].op, "vector_search")
        self.assertTrue(np.array_equal(r.tools[0].output, np.zeros(2)))
        self.assertEqual(r.llm_tape, ["ANSWER"])

    def test_unsupported_type_is_loud(self):
        class Weird:
            pass

        with self.assertRaises(UnsupportedType):
            codec.dumps(Weird())

    def test_descriptor(self):
        d = codec.descriptor(np.zeros((2, 3), dtype="float64"))
        self.assertEqual(d["shape"], [2, 3])
        self.assertEqual(d["dtype"], "float64")
        self.assertIn("digest", d)


class TestCapture(unittest.TestCase):
    def test_nested_isolation(self):
        self.assertIsNone(active_capture())
        with capturing() as c1:
            c1.record_node("n", 0.1)
            with capturing() as c2:
                c2.record_node("m", 0.2)
                self.assertIs(active_capture(), c2)
            self.assertIs(active_capture(), c1)
            self.assertEqual(c1.node_count(), 1)
        self.assertIsNone(active_capture())


class TestReplayModes(unittest.TestCase):
    def test_deterministic_registered(self):
        self.assertIn("deterministic", replay_modes())
        self.assertTrue(callable(get_replay_mode("deterministic")))

    def test_unknown_mode_raises(self):
        with self.assertRaises(KeyError):
            get_replay_mode("no_such_mode")

    def test_multi_replay_defaults_missing_mode_to_deterministic(self):
        import pace_agent.optimize as optimize_module

        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        path = Trajectory(meta={}).save(tmp)
        with patch.object(
            optimize_module,
            "get_replay_mode",
            return_value=lambda traj, run_dir, opts: {
                "replay_mode": "deterministic",
                "valid": True,
            },
        ) as get_mode:
            optimize_module._replay_one((path, {}))
        get_mode.assert_called_once_with("deterministic")

    def test_mixed_multi_report_has_no_browser_aggregate(self):
        import pace_agent.optimize as optimize_module

        build = getattr(optimize_module, "_multi_report", None)
        self.assertIsNotNone(build)
        report = build(
            [
                {"replay_mode": "deterministic", "valid": True},
                {
                    "replay_mode": "browser-snapshot",
                    "n_snapshots": 1,
                    "observe_parity_all": True,
                    "e2e": {},
                },
            ]
        )
        self.assertEqual(report["mode"], "multi")
        self.assertNotIn("observe_speedup_median", report["aggregate"])

    def test_browser_tasks_without_pages_are_not_errors(self):
        import pace_agent.optimize as optimize_module

        e2e = {
            "reference": {"median": 2.0},
            "candidate": {"median": 1.0},
            "breakdown_s": {},
        }
        report = optimize_module._multi_report(
            [
                {
                    "replay_mode": "browser-snapshot",
                    "n_snapshots": 2,
                    "observe_parity_all": True,
                    "observe_speedup": 4.0,
                    "e2e": e2e,
                },
                {"replay_mode": "llm-only", "valid": False},
            ]
        )
        agg = report["aggregate"]
        self.assertEqual(report["mode"], "browser-snapshot")
        self.assertEqual(agg["n_tasks"], 2)
        self.assertEqual(agg["n_scored"], 1)
        self.assertEqual(agg["n_failed"], 0)
        self.assertEqual(agg["n_no_browser"], 1)
        self.assertTrue(agg["valid"])

    def test_a_suite_with_no_browsing_has_nothing_to_optimize(self):
        import pace_agent.optimize as optimize_module

        report = optimize_module._multi_report(
            [{"replay_mode": "llm-only", "valid": False}] * 2
        )
        agg = report["aggregate"]
        self.assertEqual(agg["n_invalid"], 0)
        self.assertEqual(agg["n_no_browser"], 2)
        self.assertTrue(agg["valid"])

    def test_a_single_task_with_no_browsing_exits_cleanly(self):
        import io
        from argparse import Namespace
        from contextlib import redirect_stdout
        from unittest.mock import patch

        from pace_agent.cli import cmd_optimize

        report = {"replay_mode": "llm-only", "valid": False, "invalid_reason": "no ops"}
        out = io.StringIO()
        with (
            patch("pace_agent.optimize.optimize", return_value=report),
            redirect_stdout(out),
        ):
            rc = cmd_optimize(
                Namespace(run_dir="run", impl="pace", num_runs=1, replay=None)
            )
        self.assertEqual(rc, 0)
        self.assertIn("nothing to optimize", out.getvalue())

    def test_browser_snapshot_without_pages_replays_as_llm_only(self):
        import pace_agent.optimize as optimize_module

        traj = Trajectory(meta={"replay_mode": "browser-snapshot", "snapshots": []})
        self.assertEqual(optimize_module._resolve_replay_mode(traj), "llm-only")

    def test_a_run_that_called_no_op_has_nothing_to_optimize(self):
        # e.g. a TAU episode the model answered without calling a tool
        import pace_agent.optimize as optimize_module

        report = optimize_module._deterministic_replay(
            Trajectory(llm_tape=["done"]), "run", {"impl": "optimized"}
        )
        self.assertEqual(report["replay_mode"], "llm-only")
        self.assertIn("no @pace_agent.op tool calls", report["invalid_reason"])

    def test_snapshots_force_browser_snapshot_replay(self):
        import pace_agent.optimize as optimize_module

        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        traj = Trajectory(
            tools=[
                ToolCall("dedup", "cpu", False, ("x",), {}, "x", 0.01),
            ],
            meta={
                "replay_mode": "deterministic",
                "snapshots": ["<html><body>snap</body></html>"],
            },
        )
        traj.save(tmp)
        RunDir(tmp).write_result({"cmd": "profile"})
        requested = []

        def _fake_get_mode(name):
            requested.append(name)
            return lambda traj, run_dir, opts: {
                "replay_mode": "browser-snapshot",
                "n_snapshots": len(traj.meta.get("snapshots") or []),
                "observe_parity_all": True,
                "e2e": {"reference": {"median": 1.0}, "candidate": {"median": 0.5}},
            }

        with (
            patch.object(
                optimize_module, "get_replay_mode", side_effect=_fake_get_mode
            ),
            patch("pace_agent.report.render.render"),
        ):
            optimize_module.optimize(tmp, impl="pace", num_runs=1)
        self.assertEqual(requested, ["browser-snapshot"])

    def test_replay_path_on_a_browser_trajectory_selects_the_e2e_replay(self):
        from pace_agent.optimize import _mode_for

        browser = Trajectory(meta={"snapshots": ["<html></html>"]})
        ops = Trajectory(meta={"replay_mode": "deterministic"})
        self.assertEqual(_mode_for(browser, {}), "browser-snapshot")
        self.assertEqual(_mode_for(browser, {"replay": None}), "browser-snapshot")
        for path in ("naive", "optimized", "both"):
            self.assertEqual(_mode_for(browser, {"replay": path}), "browser-e2e")
            self.assertEqual(_mode_for(ops, {"replay": path}), "deterministic")
        self.assertTrue(callable(get_replay_mode("browser-e2e")))

    def test_browser_e2e_aggregate_counts_only_clean_replays(self):
        import pace_agent.optimize as optimize_module

        def row(ref, cand, parity=True):
            return {
                "replay_mode": "browser-e2e",
                "n_snapshots": 3,
                "observe_parity_all": parity,
                "e2e": {"reference": {"median": ref}, "candidate": {"median": cand}},
                "e2e_speedup": ref / cand,
                "e2e_source": {"reference": "measured", "candidate": "measured"},
                "live_equivalent": {"reference_s": ref * 2, "candidate_s": ref * 2 - 1},
            }

        diverged = {"replay_mode": "browser-e2e", "valid": False, "e2e_speedup": None}
        report = optimize_module._multi_report(
            [row(10.0, 8.0), row(5.0, 4.0), row(9.0, 1.0, parity=False), diverged]
        )
        self.assertEqual(report["mode"], "browser-e2e")
        agg = report["aggregate"]
        self.assertEqual((agg["n_tasks"], agg["n_scored"]), (4, 2))
        self.assertEqual((agg["n_parity_fail"], agg["n_failed"]), (1, 1))
        self.assertFalse(agg["valid"])
        # the times cover the valid subset, shown for context, but an invalid aggregate
        # claims no speedup
        self.assertEqual(agg["e2e"]["reference_total_s"], 15.0)
        self.assertEqual(agg["e2e"]["candidate_total_s"], 12.0)
        self.assertIsNone(agg["e2e"]["speedup"])
        self.assertIsNone(agg["e2e"]["pct_faster"])
        self.assertIsNone(agg["e2e"]["speedup_median"])
        self.assertIsNone(agg["live_equivalent"]["pct_faster"])
        self.assertEqual(agg["live_equivalent"]["reference_total_s"], 30.0)
        self.assertEqual(agg["e2e_source"]["candidate"], "measured")
        self.assertEqual(agg["total_snapshots"], 6)

    def test_invalid_browser_e2e_run_prints_and_reports_no_speedup(self):
        import io
        from contextlib import redirect_stderr, redirect_stdout
        from types import SimpleNamespace

        import pace_agent.cli as cli
        import pace_agent.optimize as optimize_module
        from pace_agent.report.render import _render_multi

        def row(ref, cand):
            return {
                "replay_mode": "browser-e2e",
                "n_snapshots": 3,
                "observe_parity_all": True,
                "parity_all_pass": True,
                "e2e": {"reference": {"median": ref}, "candidate": {"median": cand}},
                "e2e_speedup": ref / cand,
                "e2e_source": {"reference": "measured", "candidate": "measured"},
                "live_equivalent": {"reference_s": ref * 2, "candidate_s": ref * 2 - 1},
            }

        failed = {"replay_mode": "browser-e2e", "error": "IndexError: boom"}
        report = optimize_module._multi_report([row(10.0, 8.0), failed])
        self.assertFalse(report["aggregate"]["valid"])
        self.assertIsNone(report["aggregate"]["e2e"]["speedup"])

        out, err = io.StringIO(), io.StringIO()
        args = SimpleNamespace(run_dir="x", impl="pace", num_runs=1, replay="both")
        with (
            patch("pace_agent.optimize.optimize", return_value=report),
            redirect_stdout(out),
            redirect_stderr(err),
        ):
            rc = cli.cmd_optimize(args)
        self.assertEqual(rc, 1)
        self.assertIn("no speedup claimed", out.getvalue())
        self.assertNotIn("None", out.getvalue())
        self.assertIn("INVALID", err.getvalue())

        L = []
        _render_multi(L, {"cmd": "profile_multi"}, report)
        text = "\n".join(L)
        self.assertIn("speedup not claimed", text)
        self.assertNotIn("None%", text)
        self.assertNotIn("None x", text)

    def test_browser_e2e_suite_with_a_no_browser_task_keeps_its_aggregate(self):
        import pace_agent.optimize as optimize_module

        browsed = {
            "replay_mode": "browser-e2e",
            "n_snapshots": 3,
            "observe_parity_all": True,
            "e2e": {"reference": {"median": 10.0}, "candidate": {"median": 8.0}},
            "e2e_speedup": 1.25,
            "e2e_source": {"reference": "measured", "candidate": "measured"},
            "live_equivalent": {"reference_s": 20.0, "candidate_s": 18.0},
        }
        report = optimize_module._multi_report(
            [browsed, {"replay_mode": "llm-only", "valid": False}]
        )
        agg = report["aggregate"]
        self.assertEqual(report["mode"], "browser-e2e")
        self.assertEqual((agg["n_tasks"], agg["n_scored"]), (2, 1))
        self.assertEqual((agg["n_failed"], agg["n_no_browser"]), (0, 1))
        self.assertTrue(agg["valid"])
        self.assertEqual(agg["e2e"]["pct_faster"], 20.0)

    def test_browser_e2e_aggregate_uses_op_parity_too(self):
        import pace_agent.optimize as optimize_module

        row = {
            "replay_mode": "browser-e2e",
            "n_snapshots": 1,
            "observe_parity_all": True,
            "parity_all_pass": False,  # an op differed, though the observe matched
            "valid": False,
            "e2e": {"reference": {"median": 4.0}, "candidate": {"median": 2.0}},
            "e2e_source": {"reference": "measured", "candidate": "measured"},
            "live_equivalent": {"reference_s": 8.0, "candidate_s": 6.0},
        }
        agg = optimize_module._multi_report([row])["aggregate"]
        self.assertEqual((agg["n_scored"], agg["n_parity_fail"]), (0, 1))
        self.assertFalse(agg["valid"])

    def test_flat_layout_uses_mode_aware_multi_report(self):
        import pace_agent.optimize as optimize_module

        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        path = os.path.join(tmp, "trajectory_task.msgpack")
        with open(path, "wb") as f:
            f.write(codec.dumps(Trajectory(meta={"replay_mode": "deterministic"})))
        RunDir(tmp).write_result({"cmd": "profile"})
        expected = {
            "cmd": "optimize",
            "mode": "multi",
            "aggregate": {"valid": True},
            "tasks": [],
        }
        with (
            patch.object(
                optimize_module,
                "get_replay_mode",
                return_value=lambda traj, run_dir, opts: {
                    "replay_mode": "deterministic",
                    "valid": True,
                },
            ),
            patch.object(
                optimize_module, "_multi_report", return_value=expected
            ) as multi_report,
            patch("pace_agent.report.render.render"),
        ):
            result = optimize_module.optimize(tmp, impl="optimized", num_runs=1)
        multi_report.assert_called_once()
        self.assertIs(result, expected)


class TestTrajectoryFormat(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)

    def test_save_msgpack_0600_and_load(self):
        traj = Trajectory(
            tools=[ToolCall("bm25", "retrieval", False, (), {}, "o", 0.01)],
            llm_tape=["A"],
            e2e=0.1,
            meta={"agent": "x"},
        )
        path = traj.save(self.tmp)
        self.assertTrue(path.endswith("trajectory.msgpack"))
        self.assertEqual(stat.S_IMODE(os.stat(path).st_mode), 0o600)
        r = Trajectory.load(self.tmp)
        self.assertEqual(r.tools[0].op, "bm25")
        self.assertEqual(r.meta["schema_version"], SCHEMA_VERSION)

    def test_refuses_legacy_pickle_without_optin(self):
        with open(os.path.join(self.tmp, "trajectory.pkl"), "wb") as f:
            pickle.dump(Trajectory(meta={"agent": "x"}), f)
        with self.assertRaises(ValueError):
            Trajectory.load(self.tmp)
        r = Trajectory.load(self.tmp, trust_pickle=True)
        self.assertIsInstance(r, Trajectory)

    def test_redactor_applied_before_persist(self):
        register_redactor(lambda v: "[REDACTED]" if v == "SECRET" else v)
        try:
            traj = Trajectory(llm_tape=["SECRET", "ok"], meta={"agent": "x"})
            traj.save(self.tmp)
            r = Trajectory.load(self.tmp)
            self.assertEqual(r.llm_tape, ["[REDACTED]", "ok"])
        finally:
            from pace_agent.replay import trajectory as _t

            _t._REDACTORS.clear()


class TestBrowserReplayOpTier(unittest.TestCase):
    def test_optimized_path_dispatches_builtin_candidates_under_default_impl(self):
        from pace_agent.replay.browser_replay import _op_tier

        # the default --impl is "pace": its optimized path must use the optimized tier for
        # every op that has one, and naive everywhere on the naive path
        tier = _op_tier("optimized", "pace")
        self.assertEqual(tier("vector_search"), "optimized")
        self.assertEqual(_op_tier("naive", "pace")("vector_search"), "naive")


class TestOptimizeCoverage(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)
        p = os.path.join(self.tmp, "agent.py")
        with open(p, "w") as f:
            f.write(_AGENT_SRC)
        traj = Recorder().record(import_agent(p), _StubLLM(), os.path.abspath(p))
        self.run_dir = os.path.join(self.tmp, "run")
        RunDir(self.run_dir).write_result({"cmd": "profile"})
        traj.save(self.run_dir)

    def test_candidate_dispatch_and_parity(self):
        r = optimize(self.run_dir, impl="optimized", num_runs=2)
        self.assertEqual(r["candidate_impl"], "optimized")
        self.assertEqual(r["coverage"]["candidate_calls"], 1)
        self.assertTrue(r["valid"])
        self.assertTrue(r["parity_all_pass"])

    def test_default_impl_pace_covers_the_builtin_optimized_ops(self):
        # `pace` is the default --impl and names the built-in optimized tier: an op with one
        # must be a candidate under it, not silently naive (the observe-only bug)
        from pace_agent.optimize import _candidate_available, _tier

        self.assertEqual(_tier("pace"), "optimized")
        self.assertEqual(_tier("naive"), "naive")
        self.assertEqual(_tier("provider_x"), "provider_x")
        from pace_agent.registry import get_tool

        search = get_tool("vector_search")
        self.assertEqual(
            _candidate_available(search, "pace"),
            _candidate_available(search, "optimized"),
        )
        self.assertTrue(_candidate_available(search, "pace"))
        r = optimize(self.run_dir, num_runs=2)
        self.assertEqual(r["candidate_impl"], "pace")
        self.assertEqual(r["coverage"]["candidate_calls"], 1)
        self.assertTrue(r["valid"])

    def test_parity_checks_every_recorded_call(self):
        import pace_agent.optimize as optimize_module

        class Tool:
            name = "multi_call_parity"

            def implementations(self):
                return {"optimized": SimpleNamespace(is_fallback=False)}

            def parity(self, args, kw, **tiers):
                return args[0] == 1

        traj = Trajectory(
            tools=[
                ToolCall("multi_call_parity", "retrieval", False, (1,), {}, 1, 0.1),
                ToolCall("multi_call_parity", "retrieval", False, (2,), {}, 2, 0.1),
            ],
            e2e=1.0,
            meta={"agent": "unused"},
        )
        player = Mock()
        player.replay.return_value = {
            "per_tool": {"multi_call_parity": [0.1, 0.1]},
            "e2e": [1.0, 1.0],
            "contract": {
                "validated": True,
                "tool_calls_expected": 2,
                "tool_calls_consumed": 2,
                "llm_calls_expected": 0,
            },
        }
        player.isolate.return_value = {
            "n_calls": 2,
            "naive_time": 0.2,
            "candidate_time": 0.1,
            "recoverable": 0.1,
        }
        with (
            patch.object(optimize_module, "import_agent", return_value=object()),
            patch.object(optimize_module, "get_tool", return_value=Tool()),
            patch.object(optimize_module, "Player", return_value=player),
        ):
            result = optimize_module._deterministic_replay(
                traj, self.tmp, {"impl": "optimized", "num_runs": 2}
            )
        self.assertFalse(result["parity"]["multi_call_parity"])
        self.assertFalse(result["parity_all_pass"])
        self.assertFalse(result["valid"])
        self.assertIsNone(result["e2e_speedup"])

    def test_honest_e2e_projection(self):
        r = optimize(self.run_dir, impl="optimized", num_runs=2)
        ref = r["e2e"]["reference"]["median"]
        cand = r["e2e"]["candidate"]["median"]
        self.assertLessEqual(cand, ref)
        self.assertGreater(r["coverage"]["covered_time_fraction"], 0.0)

    def test_replay_naive_path_projects_candidate(self):
        r = optimize(self.run_dir, impl="optimized", num_runs=2)
        self.assertEqual(r["replay"], "naive")
        self.assertEqual(r["replay_contract"]["paths"], ["naive"])
        self.assertEqual(
            r["e2e_source"], {"reference": "measured", "candidate": "projected"}
        )
        self.assertNotIn("e2e_projected_candidate", r)

    def test_replay_optimized_path_dispatches_candidate_end_to_end(self):
        from pace_agent import get_tool

        tool = get_tool("vector_search")
        seen = []
        real = tool.dispatch

        def spy(tier, *a, **k):
            seen.append(tier)
            return real(tier, *a, **k)

        with patch.object(tool, "dispatch", side_effect=spy):
            r = optimize(self.run_dir, impl="optimized", num_runs=2, replay="optimized")
        self.assertTrue(r["valid"])
        self.assertEqual(r["replay_contract"]["paths"], ["optimized"])
        self.assertEqual(
            r["e2e_source"], {"reference": "projected", "candidate": "measured"}
        )
        self.assertEqual(seen[:2], ["optimized", "optimized"])
        self.assertGreaterEqual(
            r["e2e"]["reference"]["median"], r["e2e"]["candidate"]["median"]
        )

    def test_replay_both_paths_measures_both(self):
        r = optimize(self.run_dir, impl="optimized", num_runs=2, replay="both")
        self.assertTrue(r["valid"])
        self.assertEqual(r["replay_contract"]["paths"], ["naive", "optimized"])
        self.assertEqual(
            r["e2e_source"], {"reference": "measured", "candidate": "measured"}
        )
        self.assertIn("e2e_projected_candidate", r)
        self.assertIsNotNone(r["e2e_speedup"])

    def test_replay_unknown_path_rejected(self):
        from pace_agent.errors import ConfigError

        with self.assertRaises(ConfigError):
            optimize(self.run_dir, impl="optimized", num_runs=1, replay="fast")

    def test_replay_divergence_names_the_path(self):
        import pace_agent.optimize as optimize_module

        player = Mock()
        player.replay.side_effect = ReplayDivergence("expected bm25, got vector_search")
        with patch.object(optimize_module, "Player", return_value=player):
            r = optimize(self.run_dir, impl="optimized", num_runs=1, replay="optimized")
        self.assertFalse(r["valid"])
        self.assertEqual(r["replay_contract"]["path"], "optimized")
        self.assertIn("optimized replay diverged", r["invalid_reason"])

    def test_registered_pace_provider_wins_over_the_builtin_alias(self):
        from pace_agent import get_tool
        from pace_agent.optimize import _tier
        from pace_agent.providers import _PROVIDER_META, _PROVIDERS, register_provider

        # nothing registered under that name: the built-in tier
        self.assertEqual(_tier("pace"), "optimized")
        register_provider(
            "pace",
            "vector_search",
            lambda *a, **k: get_tool("vector_search").naive(*a, **k),
            source="pace-pkg",
            version="1.2",
        )
        try:
            self.assertEqual(_tier("pace"), "pace")
            r = optimize(self.run_dir, impl="pace", num_runs=1)
            self.assertEqual(r["provider"]["source"], "pace-pkg")
            self.assertEqual(r["coverage"]["candidate_calls"], 1)
        finally:
            _PROVIDERS.pop(("pace", "vector_search"), None)
            _PROVIDER_META.pop("pace", None)
        self.assertEqual(_tier("pace"), "optimized")

    def test_an_implausible_projected_baseline_is_invalid(self):
        # the isolated timings claim the candidate is far slower than naive, so the projected
        # naive E2E (replayed optimized path + recoverable) is not a positive time
        slow = {
            "n_calls": 1,
            "naive_time": 0.0,
            "candidate_time": 5.0,
            "recoverable": -5.0,
        }
        with patch.object(Player, "isolate", return_value=slow):
            r = optimize(self.run_dir, impl="optimized", num_runs=1, replay="optimized")
        self.assertFalse(r["valid"])
        self.assertIsNone(r["e2e_speedup"])
        self.assertIn("not positive", r["invalid_reason"])

    def test_headline_says_which_side_was_measured(self):
        optimize(self.run_dir, impl="optimized", num_runs=1, replay="both")
        with open(os.path.join(self.run_dir, "report.md")) as f:
            headline = [ln for ln in f if "verdict" in ln]
        self.assertTrue(headline)
        self.assertIn("replayed E2E", headline[0])
        self.assertIn("measured", headline[0])
        self.assertNotIn("observe A/B", headline[0])

    def test_zero_coverage_is_invalid_not_a_speedup(self):
        # no provider named "nosuchprov" is registered, and it is not the built-in tier alias
        r = optimize(self.run_dir, impl="nosuchprov", num_runs=2)
        self.assertEqual(r["coverage"]["candidate_calls"], 0)
        self.assertFalse(r["valid"])
        self.assertIsNone(r["e2e_speedup"])

    def test_available_provider_dispatches(self):
        from pace_agent import get_tool
        from pace_agent.providers import _PROVIDERS, register_provider

        # a fake provider that returns exactly the naive output (parity holds)
        register_provider(
            "fakeprov",
            "vector_search",
            lambda *a, **k: get_tool("vector_search").naive(*a, **k),
            source="fake-pkg",
            version="9.9",
        )
        try:
            r = optimize(self.run_dir, impl="fakeprov", num_runs=2)
            self.assertEqual(r["candidate_impl"], "fakeprov")
            self.assertEqual(r["coverage"]["candidate_calls"], 1)
            self.assertTrue(r["valid"])
            self.assertTrue(r["parity_all_pass"])
            self.assertEqual(r["provider"]["source"], "fake-pkg")
        finally:
            _PROVIDERS.pop(("fakeprov", "vector_search"), None)

    def test_config_match_integrity(self):
        import hashlib
        import json

        from pace_agent.optimize import _config_match

        cfg = {"llm": {"model": "m"}, "num_runs": 10}
        digest = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[
            :16
        ]
        self.assertIs(
            _config_match(
                Trajectory(meta={"identity": {"config": cfg, "config_digest": digest}})
            ),
            True,
        )
        self.assertIs(
            _config_match(
                Trajectory(meta={"identity": {"config": cfg, "config_digest": "bad"}})
            ),
            False,
        )
        self.assertIsNone(_config_match(Trajectory(meta={"identity": {}})))


class TestReplayContract(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)
        p = os.path.join(self.tmp, "agent.py")
        with open(p, "w") as f:
            f.write(_AGENT_SRC)  # one vector_search tool call + one llm.complete
        self.agent = import_agent(p)
        self.traj = Recorder().record(self.agent, _StubLLM(), os.path.abspath(p))

    def _replay(self, traj):
        return Player().replay(traj, self.agent, _StubLLM(), "naive", 1)

    def test_valid_contract(self):
        out = self._replay(self.traj)
        self.assertEqual(out["contract"]["tool_calls_expected"], 1)
        self.assertTrue(out["contract"]["validated"])

    def test_extra_call_beyond_recorded_raises(self):
        short = Trajectory(tools=[], llm_tape=self.traj.llm_tape, meta=self.traj.meta)
        with self.assertRaises(ReplayDivergence):
            self._replay(short)

    def test_missing_recorded_call_raises(self):
        dup = Trajectory(
            tools=self.traj.tools + [self.traj.tools[0]],
            llm_tape=self.traj.llm_tape,
            meta=self.traj.meta,
        )
        with self.assertRaises(ReplayDivergence):
            self._replay(dup)

    def test_op_mismatch_raises(self):
        t = copy.deepcopy(self.traj)
        t.tools[0].op = "bm25"
        with self.assertRaises(ReplayDivergence):
            self._replay(t)

    def test_unconsumed_llm_tape_raises(self):
        t = Trajectory(
            tools=self.traj.tools,
            llm_tape=self.traj.llm_tape + ["leftover"],
            meta=self.traj.meta,
        )
        with self.assertRaises(ReplayDivergence):
            self._replay(t)

    def test_source_drift_invalidates_under_strict(self):
        run_dir = os.path.join(self.tmp, "run")
        RunDir(run_dir).write_result({"cmd": "profile"})
        self.traj.save(run_dir)
        with open(self.traj.meta["agent"], "a") as f:
            f.write("\n# changed after recording\n")
        r = optimize(run_dir, impl="optimized", num_runs=2)
        self.assertIs(r["replay_contract"]["source_match"], False)

    def test_side_effecting_op_not_reexecuted_on_replay(self):
        from pace_agent import op
        from pace_agent.registry import TOOLS

        state = {"runs": 0}

        @op("sideeffect_probe", bucket="custom", side_effect_free=False)
        def _probe(x):
            state["runs"] += 1
            return x + 1

        try:
            src = (
                "from pace_agent import get_tool\n"
                "def run(llm):\n"
                "    get_tool('sideeffect_probe').run('naive', 41)\n"
                "    return llm.complete([{'role': 'user', 'content': 'hi'}])\n"
            )
            p = os.path.join(self.tmp, "sfx_agent.py")
            with open(p, "w") as f:
                f.write(src)
            agent = import_agent(p)
            traj = Recorder().record(agent, _StubLLM(), os.path.abspath(p))
            after_record = state["runs"]
            Player().replay(traj, agent, _StubLLM(), "naive", 3)
            self.assertEqual(state["runs"], after_record)
            self.assertGreaterEqual(after_record, 1)
        finally:
            TOOLS.pop("sideeffect_probe", None)

    def test_side_effecting_op_keeps_its_recorded_time_in_the_e2e(self):
        from pace_agent import op
        from pace_agent.registry import TOOLS

        @op("slow_sideeffect_probe", bucket="custom", side_effect_free=False)
        def _probe(x):
            time.sleep(0.05)
            return x

        try:
            src = (
                "from pace_agent import get_tool\n"
                "def run(llm):\n"
                "    get_tool('slow_sideeffect_probe').run('naive', 1)\n"
                "    return llm.complete([{'role': 'user', 'content': 'hi'}])\n"
            )
            p = os.path.join(self.tmp, "slow_sfx_agent.py")
            with open(p, "w") as f:
                f.write(src)
            agent = import_agent(p)
            traj = Recorder().record(agent, _StubLLM(), os.path.abspath(p))
            recorded = traj.tools[0].naive_time
            self.assertGreaterEqual(recorded, 0.05)
            out = Player().replay(traj, agent, _StubLLM(), "naive", 3)
            # the replay did not run the op, yet the run still took its recorded time
            self.assertGreaterEqual(min(out["e2e"]), recorded)
        finally:
            TOOLS.pop("slow_sideeffect_probe", None)

    def test_concurrent_side_effecting_calls_overlap_in_the_replayed_e2e(self):
        from pace_agent import op
        from pace_agent.registry import TOOLS

        @op("parallel_sideeffect_probe", bucket="custom", side_effect_free=False)
        def _probe(x):
            time.sleep(0.3)
            return x

        try:
            src = (
                "from concurrent.futures import ThreadPoolExecutor\n"
                "from pace_agent import get_tool\n"
                "def call(x):\n"
                "    return get_tool('parallel_sideeffect_probe').run('naive', x)\n"
                "def run(llm):\n"
                "    with ThreadPoolExecutor(2) as pool:\n"
                "        list(pool.map(call, [1, 1]))\n"
                "    return llm.complete([{'role': 'user', 'content': 'hi'}])\n"
            )
            p = os.path.join(self.tmp, "parallel_sfx_agent.py")
            with open(p, "w") as f:
                f.write(src)
            agent = import_agent(p)
            traj = Recorder().record(agent, _StubLLM(), os.path.abspath(p))
            self.assertEqual(len(traj.tools), 2)
            out = Player().replay(traj, agent, _StubLLM(), "naive", 1)
            # two concurrent 0.3 s calls took about 0.3 s live, and do in the replay
            self.assertGreaterEqual(out["e2e"][0], 0.3)
            self.assertLess(out["e2e"][0], 0.55)
        finally:
            TOOLS.pop("parallel_sideeffect_probe", None)


class TestBrowserReplayPageStream(unittest.TestCase):
    """Every browser a browser-e2e replay opens shares one page cursor: a run with several
    browse_web calls observes its recorded pages in order, not from the first page again.
    """

    def _browsers(self, files):
        from pace_agent.replay import browser_replay as br

        stream = br._PageStream(files)
        served = []

        class FakeSelenium:
            def __init__(self, headless=True):
                self.driver = None

            def observe_ax(self, impl):
                return ("obs", impl)

            def quit(self):
                pass

        def fake_load(_browser, path):
            served.append(path)

        patches = [
            patch("pace_agent.bench.workloads.browser.SeleniumBrowser", FakeSelenium),
            patch.object(br, "load_frozen", fake_load),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        return stream, served, br.SnapshotBrowser

    def test_successive_browsers_continue_the_recording(self):
        stream, served, SnapshotBrowser = self._browsers(["p0", "p1", "p2", "p3"])
        first = SnapshotBrowser(stream, "naive")
        first.observe_ax("naive")
        first.observe_ax("naive")
        second = SnapshotBrowser(stream, "naive")
        second.observe_ax("naive")
        self.assertEqual(served, ["p0", "p1", "p2"])
        self.assertEqual((first.observed, second.observed), (2, 1))
        self.assertEqual(stream.pos, 3)

    def test_observing_past_the_recording_diverges(self):
        stream, _, SnapshotBrowser = self._browsers(["p0"])
        browser = SnapshotBrowser(stream, "naive")
        browser.observe_ax("naive")
        with self.assertRaises(ReplayDivergence):
            SnapshotBrowser(stream, "naive").observe_ax("naive")


class TestProfileFailureRecord(unittest.TestCase):
    def test_a_failed_task_keeps_its_traceback(self):
        from pace_agent.profile.profiler import write_failure

        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)

        def boom():
            raise IndexError("list index out of range")

        try:
            boom()
        except IndexError as exc:
            result = write_failure("agent.py", None, {"query": "q"}, tmp, exc)
        self.assertEqual(result["error"], "IndexError: list index out of range")
        self.assertIn("in boom", result["traceback"])
        self.assertIn("IndexError", result["traceback"])
        with open(os.path.join(tmp, "result.json")) as f:
            self.assertIn("in boom", json.load(f)["traceback"])
        with open(os.path.join(tmp, "trace.json")) as f:
            self.assertIn("in boom", json.load(f)["traceback"])


class TestBrowserReplayContract(unittest.TestCase):
    def test_a_changed_action_argument_is_a_divergence(self):
        from pace_agent.replay.browser_replay import _check_actions

        recorded = [
            {"action": "type", "action_arg": ["3", "secret text"]},
            {"action": "answer", "action_arg": "42"},
        ]
        # msgpack hands back lists where the agent has tuples: not a difference
        _check_actions(
            recorded,
            [
                {"action": "type", "action_arg": ("3", "secret text")},
                {"action": "answer", "action_arg": "42"},
            ],
        )
        for changed, what in (
            ({"action": "type", "action_arg": ("4", "secret text")}, "argument"),
            ({"action": "type", "action_arg": ("3", "other")}, "argument"),
            ({"action": "click", "action_arg": "3"}, "action"),
        ):
            with self.assertRaises(ReplayDivergence) as ctx:
                _check_actions(recorded, [changed, recorded[1]])
            self.assertIn("step 1", str(ctx.exception))
            self.assertIn(what, str(ctx.exception))
            # typed text can be sensitive: it never reaches the message
            self.assertNotIn("secret", str(ctx.exception))
            self.assertNotIn("other", str(ctx.exception))
        with self.assertRaises(ReplayDivergence):
            _check_actions(recorded, [{"action": "type", "action_arg": ("3", "x")}])
        with self.assertRaises(ReplayDivergence):
            _check_actions(
                recorded, [recorded[0], {"action": "answer", "action_arg": "43"}]
            )

    def test_browser_start_up_and_waits_stay_off_the_e2e_clock(self):
        import time

        from pace_agent.replay import browser_replay as br

        class SlowSelenium:
            def __init__(self, headless=True):
                time.sleep(0.05)
                self.driver = None

            def quit(self):
                time.sleep(0.05)

        with patch("pace_agent.bench.workloads.browser.SeleniumBrowser", SlowSelenium):
            browser = br.SnapshotBrowser(br._PageStream([]), "naive")
            with patch.object(br.time, "sleep", side_effect=AssertionError("slept")):
                browser.wait(5)  # the agent's Wait action: not reproduced
            browser.quit()
        self.assertGreaterEqual(browser.harness_s, 0.09)

    def test_repetitions_alternate_between_the_two_paths(self):
        from pace_agent.replay import browser_replay as br

        calls = []

        def fake_once(
            traj, agent, files, path, impl, isolate_observe, isolate_ops, sandbox=False
        ):
            calls.append((path, isolate_observe, isolate_ops))
            page = {"naive_ms": 2.0, "pace_ms": 1.0, "parity": True}
            return {
                "e2e": 1.0 if path == "naive" else 0.5,
                "observe_s": [],
                "isolated": [page] if isolate_observe else [],
                "ops": [],
            }

        traj = Trajectory(meta={"snapshots": ["<html></html>"]}, llm_time=0.0, e2e=3.0)
        with (
            patch.object(br, "_replay_once", fake_once),
            patch("pace_agent.profile.profiler.import_agent", return_value=object()),
        ):
            r = br._browser_e2e_replay(traj, "", {"num_runs": 4, "replay": "both"})
        self.assertEqual(
            [c[0] for c in calls],
            ["naive", "optimized", "optimized", "naive"] * 2,
        )
        # the isolated A/B follows the first path; the ops are isolated once
        self.assertEqual(
            [c[1:] for c in calls if c[0] == "naive"],
            [(True, True), (True, False), (True, False), (True, False)],
        )
        self.assertFalse(any(c[1] or c[2] for c in calls if c[0] == "optimized"))
        self.assertTrue(r["valid"])
        self.assertEqual(r["e2e"]["speedup"], 2.0)


class TestParityNormalization(unittest.TestCase):
    def test_list_bullets_and_duplicated_text_are_not_compared(self):
        from pace_agent.replay.browser_snapshot import _content_tree

        naive = "\n".join(
            [
                "[9] RootWebArea 'Results'",
                "\t[79] StaticText 'Suggestions:'",
                "\t[82] StaticText 'Check spelling'",
                "\t[83] StaticText 'Check spelling'",
            ]
        )
        pace = "\n".join(
            [
                "[9] RootWebArea 'Results'",
                "\t[79] StaticText 'Suggestions:'",
                "\t[425] ListMarker '\u2022 '",
                "\t[82] StaticText 'Check spelling'",
                "\t[83] StaticText 'Check spelling'",
            ]
        )
        self.assertEqual(_content_tree(naive), _content_tree(pace))

    def test_a_real_difference_is_still_compared(self):
        from pace_agent.replay.browser_snapshot import _content_tree

        self.assertNotEqual(
            _content_tree("[1] button 'Search'"),
            _content_tree("[1] button 'Submit'"),
        )


class TestOutcomeLineNamesFailures(unittest.TestCase):
    """A per-task line must say which check failed and why, never 'observe parity ok' alone."""

    def _line(self, **rep):
        from pace_agent.optimize import _outcome_line

        base = {
            "replay_mode": "browser-e2e",
            "n_snapshots": 25,
            "observe_parity_all": True,
            "e2e_source": {"reference": "measured", "candidate": "measured"},
        }
        base.update(rep)
        return _outcome_line(base)

    def test_op_failure_names_the_op_and_its_exception(self):
        line = self._line(
            e2e=None,
            invalid_reason="output differs between naive and the candidate for op html_parse",
            ops={
                "html_parse": {"parity": False, "error": "ValueError: bad input"},
                "dedup": {"parity": True},
            },
            op_parity_all=False,
        )
        self.assertIn("op parity FAILED: html_parse (ValueError: bad input)", line)
        self.assertNotIn("dedup", line)
        self.assertTrue(line.startswith("E2E n/a ("))

    def test_op_failure_without_exception_names_only_the_op(self):
        line = self._line(
            ops={"html_parse": {"parity": False}},
            e2e={"median": 1.0},
            e2e_speedup=1.2,
            op_parity_all=False,
        )
        self.assertIn("op parity FAILED: html_parse, ", line + ", ")
        self.assertNotIn("html_parse (", line)

    def test_clean_run_reports_both_checks_ok(self):
        line = self._line(
            ops={"html_parse": {"parity": True}},
            e2e={"median": 1.0},
            e2e_speedup=1.2,
            op_parity_all=True,
        )
        self.assertIn("observe parity ok", line)
        self.assertNotIn("FAILED", line)

    def test_failed_observe_names_the_pages_and_claims_no_speedup(self):
        line = self._line(
            observe_parity_all=False,
            per_step=[
                {"step": 1, "parity": True},
                {"step": 2, "parity": False},
                {"step": 3, "parity": False},
            ],
            ops={"html_parse": {"parity": True}},
            e2e={"median": 1.0},
            e2e_speedup=None,
            valid=False,
        )
        self.assertIn("observe parity FAILED on 2 of 3 page(s): 2, 3", line)
        self.assertTrue(line.endswith("; no speedup claimed"))


class TestLoadFrozen(unittest.TestCase):
    """A frozen snapshot must not move: scripts off and CSS animations paused, or say why not."""

    def _browser(self, fail_on=()):
        calls = []

        class Driver:
            def execute_cdp_cmd(self, method, params):
                calls.append((method, params))
                if method in fail_on:
                    raise RuntimeError(f"{method} unsupported")
                return {}

        class Browser:
            driver = Driver()

            def navigate(self, url):
                calls.append(("navigate", url))

            def await_ready(self):
                pass

        return Browser(), calls

    def _load(self, br):
        from pace_agent.replay import browser_snapshot as bs

        with patch.object(bs, "SETTLE_S", 0):
            bs.load_frozen(br, "/tmp/snap_0.html")

    def test_animations_are_paused_after_the_page_loads(self):
        br, calls = self._browser()
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            self._load(br)
        names = [c[0] for c in calls]
        self.assertLess(
            names.index("navigate"), names.index("Animation.setPlaybackRate")
        )
        self.assertIn(("Animation.setPlaybackRate", {"playbackRate": 0}), calls)
        self.assertIn("Emulation.setScriptExecutionDisabled", names)

    def test_a_page_whose_animations_cannot_be_paused_warns(self):
        br, _ = self._browser(fail_on=("Animation.enable",))
        with self.assertWarnsRegex(
            RuntimeWarning, "could not pause the page's animations"
        ):
            self._load(br)


class TestOptimizedToolsOff(unittest.TestCase):
    """Replays with the optimized tools off (`optimized_tools=False`): the original tools only,
    so a baseline E2E with no candidate, parity or speedup, in every replay mode."""

    def test_an_optimized_path_needs_the_optimized_tools(self):
        from pace_agent.errors import ConfigError

        for path in ("optimized", "both"):
            with self.assertRaises(ConfigError):
                optimize("unused", replay=path, optimized_tools=False)

    def test_the_agent_override_points_the_replay_at_this_hosts_copy(self):
        import pace_agent.optimize as optimize_module

        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        traj = Trajectory(meta={"agent": "/capture-host/agent.py"})
        traj.save(tmp)
        RunDir(tmp).write_result({"cmd": "profile"})
        seen = []

        def handler(traj, run_dir, opts):
            seen.append((traj.meta["agent"], dict(opts)))
            return {"replay_mode": "deterministic", "valid": True, "e2e": {}}

        with (
            patch.object(optimize_module, "get_replay_mode", return_value=handler),
            patch("pace_agent.report.render.render"),
        ):
            optimize_module.optimize(tmp, num_runs=1, agent="/here/agent.py")
            optimize_module.optimize(tmp, num_runs=1)
        self.assertEqual(seen[0][0], "/here/agent.py")
        self.assertEqual(seen[1][0], "/capture-host/agent.py")
        # an unchanged call passes the replay mode exactly the options it always did
        self.assertEqual(set(seen[1][1]), {"impl", "num_runs", "replay"})

    def test_a_suite_pools_the_original_tool_times(self):
        import pace_agent.cli as cli
        import pace_agent.optimize as optimize_module
        from pace_agent.report.render import _render_multi

        def row(mode, median):
            return {
                "replay_mode": mode,
                "optimized_tools": False,
                "valid": True,
                "e2e": {"reference": {"median": median}, "candidate": None},
            }

        rows = [
            row("deterministic", 1.5),
            row("browser-e2e", 2.0),
            {"replay_mode": "llm-only", "valid": False},
            {"task": "query_3", "error": "nothing to replay — no trajectory"},
        ]
        report = optimize_module._multi_report(rows, optimized_tools=False)
        self.assertEqual(report["mode"], "baseline")
        agg = report["aggregate"]
        self.assertEqual(
            (agg["n_tasks"], agg["n_scored"], agg["n_failed"], agg["n_no_browser"]),
            (4, 2, 1, 1),
        )
        self.assertEqual(agg["e2e"]["reference_total_s"], 3.5)
        self.assertFalse(agg["valid"])
        self.assertIn("1 of 3 task(s) failed", agg["invalid_reason"])

        L = []
        _render_multi(L, {"cmd": "profile_multi"}, report)
        text = "\n".join(L)
        self.assertIn("original tools only", text)
        self.assertIn("INVALID", text)
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            self.assertEqual(cli._print_optimize(report, "pace"), 1)
        self.assertIn("total E2E 3.500s", out.getvalue())
        self.assertIn("INVALID", err.getvalue())
        clean = optimize_module._multi_report(rows[:3], optimized_tools=False)
        self.assertTrue(clean["aggregate"]["valid"])

    def test_the_browser_replay_runs_only_the_naive_path(self):
        from pace_agent.replay import browser_replay as br

        calls = []

        def fake_once(
            traj, agent, files, path, impl, isolate_observe, isolate_ops, sandbox=False
        ):
            calls.append((path, isolate_observe, isolate_ops))
            return {"e2e": 1.0, "observe_s": [0.2], "isolated": [], "ops": []}

        traj = Trajectory(meta={"snapshots": ["<html></html>"]}, llm_time=0.0, e2e=3.0)
        with (
            patch.object(br, "_replay_once", fake_once),
            patch("pace_agent.profile.profiler.import_agent", return_value=object()),
        ):
            r = br._browser_e2e_replay(
                traj, "", {"num_runs": 3, "replay": "both", "optimized_tools": False}
            )
        self.assertEqual(calls, [("naive", False, False)] * 3)
        self.assertIs(r["optimized_tools"], False)
        self.assertTrue(r["valid"])
        self.assertEqual(r["e2e"]["reference"]["median"], 1.0)
        self.assertIsNone(r["e2e"]["candidate"])
        self.assertIsNone(r["e2e_speedup"])
        self.assertIsNone(r["candidate_impl"])
        self.assertEqual(r["live_equivalent"]["not_replayed_s"], 2.0)

    def test_the_observe_replay_times_only_the_naive_observe(self):
        from pace_agent.replay import browser_snapshot as bs

        ab = {
            "n_snapshots": 2,
            "reps": 2,
            "observe_naive_ms": {"median": 500.0},
            "observe_pace_ms": None,
            "observe_parity_all": None,
        }
        traj = Trajectory(meta={"snapshots": ["a", "b"]}, llm_time=1.0, e2e=5.0)
        with patch.object(bs, "replay_observe", return_value=ab) as observe:
            r = bs._browser_snapshot_replay(
                traj, "", {"num_runs": 2, "optimized_tools": False}
            )
        self.assertFalse(observe.call_args.kwargs["pace"])
        self.assertIs(r["optimized_tools"], False)
        self.assertEqual(r["e2e"]["reference"]["median"], 5.0)
        self.assertIsNone(r["e2e"]["candidate"])
        self.assertEqual(r["e2e"]["breakdown_s"]["observe_naive"], 1.0)

    def test_replay_observe_without_pace_never_observes_with_pace(self):
        from pace_agent.replay import browser_snapshot as bs

        impls = []

        class FakeBrowser:
            def __init__(self, headless=True):
                pass

            def observe_ax(self, impl):
                impls.append(impl)
                return "[1] RootWebArea 'x'", None

            def quit(self):
                pass

        with (
            patch("pace_agent.bench.workloads.browser.SeleniumBrowser", FakeBrowser),
            patch.object(bs, "load_frozen"),
        ):
            r = bs.replay_observe(["<html></html>"] * 2, reps=2, pace=False)
        self.assertEqual(impls, ["naive"] * 4)
        self.assertIsNone(r["observe_pace_ms"])
        self.assertIsNone(r["observe_parity_all"])
        self.assertIsNone(r["observe_speedup"])
        self.assertEqual(r["observe_naive_ms"]["n"], 4)
        self.assertNotIn("observe_pace_ms", r["per_snapshot"][0])
