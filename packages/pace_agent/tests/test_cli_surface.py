# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""The command surface: profile / report / replay, plus check and bench. `bench workload` was
folded into `profile`; `trace-generate`, `optimize` and `trace-replay` into `profile --trace`
and `replay`, and still work as deprecated spellings."""

import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from argparse import Namespace
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

from pace_agent.replay import Trajectory
from pace_agent.rundir import RunDir

# `--agent` itself, not a longer flag such as `--otel`
_AGENT_FLAG = r"--agent(?![\w-])"


def _cli(*argv):
    return subprocess.run(
        [sys.executable, "-m", "pace_agent.cli", *argv], capture_output=True, text=True
    )


class TestCliSurface(unittest.TestCase):
    def test_examples_are_listed_by_profile(self):
        proc = _cli("profile", "--list")
        self.assertEqual(proc.returncode, 0)
        self.assertIn("webvoyager", proc.stdout)
        self.assertIn("gaia", proc.stdout)
        self.assertIn("pace-agent profile --benchmark", proc.stdout)

    def test_profile_help_names_bundled_agents(self):
        proc = _cli("profile", "--help")
        self.assertEqual(proc.returncode, 0)
        self.assertIn("--benchmark", proc.stdout)
        for name in (
            "webvoyager",
            "large_corpus_rag",
            "testgen",
            "gaia",
            "basic_example",
            "customer_support",
            "tool_agent",
            "sandbox_tool_agent",
        ):
            self.assertIn(name, proc.stdout)

    def test_profile_needs_an_agent_and_a_config(self):
        missing = _cli("profile")
        self.assertEqual(missing.returncode, 2)
        self.assertIn("--benchmark NAME is required", missing.stdout)
        self.assertIn("gaia", missing.stdout)
        self.assertIn(
            "requires --config", _cli("profile", "--benchmark", "webvoyager").stdout
        )
        self.assertIn("requires --config", _cli("profile", "webvoyager").stdout)

    def test_profile_rejects_benchmark_and_positional_together(self):
        proc = _cli(
            "profile", "--benchmark", "gaia", "webvoyager", "--config", "run.json"
        )
        self.assertEqual(proc.returncode, 2)
        self.assertIn("not both", proc.stdout)
        self.assertNotRegex(proc.stdout, _AGENT_FLAG)  # no flag that does not exist yet

    def test_profile_help_does_not_mention_a_future_agent_flag(self):
        self.assertNotRegex(_cli("profile", "--help").stdout, _AGENT_FLAG)

    def test_benchmark_maps_straight_to_the_bundled_module(self):
        from pace_agent.cli import _profile_agent_spec

        spec = _profile_agent_spec(Namespace(benchmark="gaia", agent=None))
        self.assertEqual(spec, "pace_agent.benchmarks.gaia.adapter")
        # the positional bundled name resolves to the same module
        self.assertEqual(
            spec, _profile_agent_spec(Namespace(benchmark=None, agent="gaia"))
        )

    def test_every_benchmark_maps_to_its_own_runnable_agent(self):
        from pace_agent.bench.registry import resolve
        from pace_agent.cli import _benchmark_names, _profile_agent_spec
        from pace_agent.profile.profiler import import_agent

        for name in _benchmark_names():
            with self.subTest(benchmark=name):
                spec = _profile_agent_spec(Namespace(benchmark=name, agent=None))
                self.assertEqual(spec, resolve(name) or f"pace_agent.examples.{name}")
                # the profiler loads the agent the listing and the docs name: a benchmark
                # resolves to its adapter, a plain example to its module
                agent = import_agent(spec)
                self.assertEqual(agent.NAME, name)
                self.assertTrue(callable(agent.run))

    def test_benchmark_is_not_replaced_by_a_file_of_the_same_name(self):
        from pace_agent.cli import _profile_agent_spec

        cwd = os.getcwd()
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        open(os.path.join(tmp, "gaia"), "w").close()
        os.chdir(tmp)
        self.addCleanup(os.chdir, cwd)
        # the positional form treats an existing file as a custom agent; --benchmark must not
        self.assertEqual(
            _profile_agent_spec(Namespace(benchmark="gaia", agent=None)),
            "pace_agent.benchmarks.gaia.adapter",
        )
        self.assertEqual(
            _profile_agent_spec(Namespace(benchmark=None, agent="gaia")),
            os.path.abspath("gaia"),
        )

    def test_profile_without_benchmark_or_agent_has_no_spec(self):
        from pace_agent.cli import _profile_agent_spec

        self.assertIsNone(_profile_agent_spec(Namespace(benchmark=None, agent=None)))

    def test_profile_benchmark_unknown_is_an_argparse_error(self):
        proc = _cli("profile", "--benchmark", "not-a-suite")
        self.assertEqual(proc.returncode, 2)
        self.assertIn("--benchmark", proc.stderr)


class TestRunDirRecordsWhatRan(unittest.TestCase):
    """The copied config says what ran, except when --query replaced its tasks."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)

    def _profile(self, cfg_payload, query=None):
        from pace_agent.cli import cmd_profile

        cfg_path = os.path.join(self.tmp, "run.json")
        with open(cfg_path, "w") as f:
            json.dump(cfg_payload, f)
        out = os.path.join(self.tmp, "out")
        args = Namespace(
            agent="pace_agent.examples.basic_example",
            config=cfg_path,
            out=out,
            query=query,
            list=False,
        )
        with (
            patch("pace_agent.cli._profile_multi", return_value=0),
            patch("pace_agent.profile.profiler.profile"),
        ):
            cmd_profile(args)
        return out

    def test_query_overrides_are_recorded(self):
        out = self._profile({"tasks": [{"query": "from config"}]}, query=["a", "b"])
        with open(os.path.join(out, "tasks.json")) as f:
            self.assertEqual([t["query"] for t in json.load(f)["tasks"]], ["a", "b"])
        with open(os.path.join(out, "config.json")) as f:
            self.assertEqual(json.load(f)["tasks"], [{"query": "from config"}])

    def test_an_inline_config_needs_no_extra_file(self):
        out = self._profile({"tasks": [{"query": "q1"}, {"query": "q2"}]})
        self.assertFalse(os.path.exists(os.path.join(out, "tasks.json")))
        self.assertTrue(os.path.exists(os.path.join(out, "config.json")))


def _main(*argv):
    from pace_agent import cli

    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        rc = cli.main(list(argv))
    return rc, out.getvalue(), err.getvalue()


# what trace.replay returns, as far as the CLI prints it
_REPLAY = {
    "platform": {"label": "gpu"},
    "path": "/trace/replay_gpu_20260101_000000.json",
    "optimized_tools": True,
    "aggregate": {
        "response_match": {"identical": 1, "n": 1},
        "llm_recorded_s": 1.0,
        "llm_platform_s": 0.5,
        "llm_calls": 1,
        "ttft_median_s": 0.1,
        "decode_tok_s_median": 50.0,
        "e2e_reference_s": 2.0,
        "e2e_candidate_s": 1.5,
        "model_share": 0.25,
        "e2e_recorded_s": 3.0,
        "workload_digest": "abc",
        "valid": True,
    },
}

_BASELINE = {
    "replay_mode": "deterministic",
    "optimized_tools": False,
    "valid": True,
    "e2e": {"reference": {"median": 0.25}, "candidate": None, "speedup": None},
}


class TestHelp(unittest.TestCase):
    def test_help_lists_the_new_commands_only(self):
        proc = _cli("--help")
        self.assertEqual(proc.returncode, 0)
        self.assertIn("{profile,report,replay,studio-import,check,bench}", proc.stdout)
        for old in ("trace-generate", "trace-replay", "\n    optimize"):
            self.assertNotIn(old, proc.stdout)
        self.assertIn("--scope llm,tools --llm platform.json", proc.stdout)

    def test_every_replay_option_explains_itself(self):
        proc = _cli("replay", "--help")
        for flag in ("--scope", "--llm", "--optimized-tools", "--platform", "--repeat"):
            self.assertIn(flag, proc.stdout)
        self.assertIn("default: tools", proc.stdout)


class TestReplayCommand(unittest.TestCase):
    """`replay --scope` dispatches onto the tools replay (optimize) and the model replay
    (trace); `--optimized-tools` picks the replayed tool paths for both."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)
        self.platform = os.path.join(self.tmp, "platform.json")
        with open(self.platform, "w") as f:
            json.dump({"llm": {"endpoint": "http://gpu-host:8000", "model": "m"}}, f)

    def test_tools_scope_replays_both_tool_paths_by_default(self):
        for argv in (("replay", "run"), ("replay", "run", "--scope", "tools")):
            with self.subTest(argv=argv):
                with patch(
                    "pace_agent.optimize.optimize", return_value=_BASELINE
                ) as opt:
                    rc, _, _ = _main(*argv)
                self.assertEqual(rc, 0)
                opt.assert_called_once_with(
                    "run",
                    impl="optimized",
                    num_runs=10,
                    replay="both",
                    optimized_tools=True,
                    agent=None,
                    sandbox=False,
                )

    def test_optimized_tools_off_replays_the_original_tools_only(self):
        with patch("pace_agent.optimize.optimize", return_value=_BASELINE) as opt:
            rc, out, _ = _main(
                "replay",
                "run",
                "--scope",
                "tools",
                "--optimized-tools",
                "off",
                "--repeat",
                "3",
                "--provider",
                "acme",
                "--agent",
                "agent.py",
            )
        self.assertEqual(rc, 0)
        opt.assert_called_once_with(
            "run",
            impl="acme",
            num_runs=3,
            replay="naive",
            optimized_tools=False,
            agent="agent.py",
            sandbox=False,
        )
        self.assertIn("250.00 ms [measured] with the original tools", out)

    def test_llm_scopes_replay_the_model_on_the_platform(self):
        for scope, cpu in (("llm,tools", True), ("tools,llm", True), ("llm", False)):
            with self.subTest(scope=scope):
                with patch("pace_agent.trace.replay", return_value=_REPLAY) as rep:
                    rc, out, _ = _main(
                        "replay", "t", "--scope", scope, "--llm", self.platform
                    )
                self.assertEqual(rc, 0)
                self.assertEqual(rep.call_args.args[0], "t")
                self.assertEqual(
                    rep.call_args.args[1].llm["endpoint"], "http://gpu-host:8000"
                )
                kw = rep.call_args.kwargs
                self.assertEqual(kw["cpu"], cpu)
                self.assertEqual(kw["num_runs"], 10)
                # unset, the model options keep trace.replay's own defaults
                self.assertNotIn("decode", kw)
                self.assertNotIn("warmup", kw)
                self.assertEqual(
                    (kw["tools_replay"], kw["optimized_tools"]), ("both", True)
                )
                self.assertIn("with the 'optimized' CPU tier", out)

    def test_llm_tools_with_the_optimized_tools_off(self):
        with patch("pace_agent.trace.replay", return_value=_REPLAY) as rep:
            rc, _, _ = _main(
                "replay",
                "t",
                "--scope",
                "llm,tools",
                "--llm",
                self.platform,
                "--optimized-tools",
                "off",
                "--platform",
                "mi300x",
                "--llm-warmup",
                "0",
                "--decode",
                "capped",
            )
        self.assertEqual(rc, 0)
        kw = rep.call_args.kwargs
        self.assertEqual((kw["tools_replay"], kw["optimized_tools"]), ("naive", False))
        self.assertEqual(
            (kw["platform"], kw["warmup"], kw["decode"]), ("mi300x", 0, "capped")
        )

    def test_the_scope_and_llm_must_agree(self):
        rc, out, _ = _main("replay", "t", "--scope", "llm")
        self.assertEqual(rc, 2)
        self.assertIn("needs --llm", out)
        rc, out, _ = _main("replay", "t", "--scope", "tools", "--llm", self.platform)
        self.assertEqual(rc, 2)
        self.assertIn("--scope llm,tools", out)

    def test_a_bad_scope_or_repeat_is_a_usage_error(self):
        self.assertEqual(_cli("replay", "t", "--scope", "gpu").returncode, 2)
        rc, out, _ = _main("replay", "t", "--repeat", "0")
        self.assertEqual(rc, 2)

    def test_optimized_tools_on_an_llm_only_scope_is_ignored_with_a_warning(self):
        with patch("pace_agent.trace.replay", return_value=_REPLAY):
            rc, _, err = _main(
                "replay",
                "t",
                "--scope",
                "llm",
                "--llm",
                self.platform,
                "--optimized-tools",
                "off",
            )
        self.assertEqual(rc, 0)
        self.assertIn("ignored", err)

    def test_model_options_without_an_llm_scope_are_ignored_with_a_warning(self):
        with patch("pace_agent.optimize.optimize", return_value=_BASELINE) as opt:
            rc, _, err = _main(
                "replay",
                "run",
                "--platform",
                "mi300x",
                "--decode",
                "capped",
                "--llm-warmup",
                "0",
            )
        self.assertEqual(rc, 0)
        opt.assert_called_once()
        self.assertIn("--platform, --decode, --llm-warmup only apply", err)


class TestSandboxScope(unittest.TestCase):
    """`sandbox` in `--scope` runs the recorded sandbox calls again. Without `tools` the agent
    runs on the original tools only; with `llm` the CPU half is replayed for it."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)
        self.platform = os.path.join(self.tmp, "platform.json")
        with open(self.platform, "w") as f:
            json.dump({"llm": {"endpoint": "http://gpu-host:8000", "model": "m"}}, f)

    def test_the_tools_replay_runs_the_sandbox_again(self):
        cases = (
            (("--scope", "sandbox"), "naive", False),
            (("--scope", "tools,sandbox"), "both", True),
            (("--scope", "sandbox,tools", "--optimized-tools", "off"), "naive", False),
        )
        for flags, paths, optimized in cases:
            with self.subTest(flags=flags):
                with patch(
                    "pace_agent.optimize.optimize", return_value=_BASELINE
                ) as opt:
                    rc, _, _ = _main("replay", "run", *flags)
                self.assertEqual(rc, 0)
                opt.assert_called_once_with(
                    "run",
                    impl="optimized",
                    num_runs=10,
                    replay=paths,
                    optimized_tools=optimized,
                    agent=None,
                    sandbox=True,
                )

    def test_with_llm_the_cpu_half_runs_for_the_sandbox(self):
        cases = (
            ("llm,sandbox", "naive", False),
            ("llm,tools,sandbox", "both", True),
        )
        for scope, paths, optimized in cases:
            with self.subTest(scope=scope):
                with patch("pace_agent.trace.replay", return_value=_REPLAY) as rep:
                    rc, _, _ = _main(
                        "replay", "t", "--scope", scope, "--llm", self.platform
                    )
                self.assertEqual(rc, 0)
                kw = rep.call_args.kwargs
                self.assertEqual(
                    (
                        kw["cpu"],
                        kw["tools_replay"],
                        kw["optimized_tools"],
                        kw["sandbox"],
                    ),
                    (True, paths, optimized, True),
                )

    def test_optimized_tools_without_tools_is_ignored_with_a_warning(self):
        with patch("pace_agent.optimize.optimize", return_value=_BASELINE) as opt:
            rc, _, err = _main(
                "replay", "run", "--scope", "sandbox", "--optimized-tools", "on"
            )
        self.assertEqual(rc, 0)
        self.assertIs(opt.call_args.kwargs["optimized_tools"], False)
        self.assertIn("--scope sandbox does not; ignored", err)

    def test_the_replay_says_what_it_did_with_the_sandbox(self):
        rerun = {
            "rerun": True,
            "recorded_s": 1.25,
            "calls": 2,
            "replayed_s": {"median": 1.5},
            "reproduced": 19,
            "compared": 20,
        }
        with patch(
            "pace_agent.optimize.optimize",
            return_value={**_BASELINE, "sandbox": rerun},
        ):
            _, out, _ = _main("replay", "run", "--scope", "sandbox")
        self.assertIn(
            "2 sandbox call(s) run again: recorded 1.25s -> 1.50s here; 19/20", out
        )
        kept = {"rerun": False, "recorded_s": 1.25, "calls": 2}
        with patch(
            "pace_agent.optimize.optimize",
            return_value={**_BASELINE, "sandbox": kept},
        ):
            _, out, _ = _main("replay", "run")
        self.assertIn("kept from the recording (add sandbox to --scope", out)

    def test_a_bad_scope_names_the_three_parts(self):
        proc = _cli("replay", "t", "--scope", "gpu")
        self.assertEqual(proc.returncode, 2)
        self.assertIn("combine tools, llm and sandbox", proc.stderr)
        self.assertIn("--scope tools,sandbox", _cli("--help").stdout)


class TestDeprecatedCommands(unittest.TestCase):
    """The replaced commands keep their behaviour and say what replaces them."""

    def test_old_commands_name_their_replacement(self):
        proc = _cli("trace-replay", "somewhere")
        self.assertEqual(proc.returncode, 2)
        self.assertIn("requires --config", proc.stdout)
        self.assertIn("pace-agent replay <run_dir> --scope llm,tools", proc.stderr)
        proc = _cli("trace-generate")
        self.assertEqual(proc.returncode, 2)
        self.assertIn(
            "pace-agent profile --benchmark <name> --config <run.json> --trace",
            proc.stderr,
        )

    def test_optimize_keeps_its_defaults(self):
        with patch("pace_agent.optimize.optimize", return_value=_BASELINE) as opt:
            rc, _, err = _main("optimize", "run")
        self.assertEqual(rc, 0)
        opt.assert_called_once_with("run", impl="pace", num_runs=10, replay=None)
        self.assertIn("--scope tools", err)

    def test_trace_replay_keeps_its_call(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        platform = os.path.join(tmp, "platform.json")
        with open(platform, "w") as f:
            json.dump({"llm": {"endpoint": "http://gpu-host:8000", "model": "m"}}, f)
        with patch("pace_agent.trace.replay", return_value=_REPLAY) as rep:
            rc, _, err = _main("trace-replay", "t", "--config", platform, "--no-cpu")
        self.assertEqual(rc, 0)
        self.assertEqual(
            set(rep.call_args.kwargs),
            {"platform", "num_runs", "impl", "decode", "cpu", "warmup", "agent"},
        )
        self.assertFalse(rep.call_args.kwargs["cpu"])
        # the hint follows the flags: --no-cpu replays the model alone
        self.assertIn("pace-agent replay <run_dir> --scope llm --llm", err)


class TestCheckAndBench(unittest.TestCase):
    def test_check_takes_llm_after_the_command_and_before_it(self):
        from pace_agent import cli

        for argv, want in (
            (["check", "--llm", "http://a:8000"], "http://a:8000"),
            (["--llm", "http://b:8000", "check"], "http://b:8000"),
        ):
            with self.subTest(argv=argv):
                with patch.object(cli, "run_checks", return_value=[]) as checks:
                    with redirect_stdout(io.StringIO()):
                        self.assertEqual(cli.main(argv), 0)
                self.assertEqual(checks.call_args.kwargs["llm_endpoint"], want)

    def test_bench_and_its_old_spelling_list_the_same_tools(self):
        new, old = _cli("bench", "--list"), _cli("bench", "tools", "--list")
        self.assertEqual((new.returncode, old.returncode), (0, 0))
        self.assertEqual(new.stdout, old.stdout)
        self.assertIn("dedup", new.stdout)

    def test_the_llm_probe_takes_the_endpoint_with_or_without_v1(self):
        from pace_agent.check import _llm_up

        for endpoint in (
            "http://a:8080",
            "http://a:8080/",
            "http://a:8080/v1",
            "http://a:8080/v1/",
        ):
            with self.subTest(endpoint=endpoint):
                with patch("urllib.request.urlopen") as urlopen:
                    self.assertTrue(_llm_up(endpoint))
                self.assertEqual(urlopen.call_args.args[0], "http://a:8080/v1/models")


class TestEndpointErrors(unittest.TestCase):
    """An HTTP error from the model endpoint ends the command with one line, not a traceback."""

    def _replay_raising(self, error):
        platform = os.path.join(tempfile.mkdtemp(), "platform.json")
        self.addCleanup(shutil.rmtree, os.path.dirname(platform))
        with open(platform, "w") as f:
            json.dump({"llm": {"endpoint": "http://gw:9000", "model": "m"}}, f)
        with patch("pace_agent.trace.replay", side_effect=error):
            return _main("replay", "t", "--scope", "llm", "--llm", platform)

    def test_a_rejected_key_names_what_to_check(self):
        import httpx
        import openai

        response = httpx.Response(401, request=httpx.Request("POST", "http://gw:9000"))
        rc, _, err = self._replay_raising(
            openai.AuthenticationError(
                "gateway: wrong key", response=response, body=None
            )
        )
        self.assertEqual(rc, 1)
        self.assertIn(
            "error: the model endpoint answered HTTP 401: gateway: wrong key", err
        )
        self.assertIn("api_key_env", err)
        self.assertNotIn("Traceback", err)

    def test_other_errors_still_raise(self):
        with self.assertRaises(RuntimeError):
            self._replay_raising(RuntimeError("a bug"))


class TestProfileTrace(unittest.TestCase):
    """`profile --trace` is the former `trace-generate`: the same recording, plus every model
    request and a manifest."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)

    def _profile(self, trace, extra=None):
        from pace_agent.cli import cmd_profile

        cfg_path = os.path.join(self.tmp, "run.json")
        with open(cfg_path, "w") as f:
            json.dump({"tasks": [{"query": "q"}], **(extra or {})}, f)
        seen = {}

        def fake_profile(agent_path, cfg, out):
            seen["record_llm_requests"] = cfg.record_llm_requests

        args = Namespace(
            agent="pace_agent.examples.basic_example",
            config=cfg_path,
            out=os.path.join(self.tmp, "out"),
            query=None,
            list=False,
            trace=trace,
        )
        with (
            patch("pace_agent.profile.profiler.profile", side_effect=fake_profile),
            patch("pace_agent.cli._finish_trace") as finish_trace,
            redirect_stdout(io.StringIO()),
        ):
            rc = cmd_profile(args)
        return rc, seen, finish_trace

    def test_trace_records_the_requests_and_writes_the_manifest(self):
        rc, seen, finish_trace = self._profile(trace=True)
        self.assertEqual(rc, 0)
        self.assertTrue(seen["record_llm_requests"])
        finish_trace.assert_called_once_with(os.path.join(self.tmp, "out"))

    def test_a_plain_profile_is_not_traced(self):
        rc, seen, finish_trace = self._profile(trace=False)
        self.assertEqual(rc, 0)
        self.assertFalse(seen["record_llm_requests"])
        finish_trace.assert_not_called()

    def test_the_config_key_traces_like_the_flag(self):
        _, seen, finish_trace = self._profile(
            trace=False, extra={"record_llm_requests": True}
        )
        self.assertTrue(seen["record_llm_requests"])
        finish_trace.assert_called_once()

    def test_a_traced_run_gets_a_replayable_manifest(self):
        from pace_agent import cli

        d = os.path.join(self.tmp, "trace")
        os.makedirs(d)
        usage = {"prompt": 10, "completion": 2, "cached": None, "reasoning": None}
        Trajectory(
            llm_tape=["a"],
            llm_requests=[
                {
                    "kind": "complete",
                    "messages": [{"role": "user", "content": "q"}],
                    "usage": usage,
                    "latency_s": 0.1,
                    "params": {"max_tokens": 64},
                }
            ],
            llm_time=0.1,
            e2e=0.5,
            meta={"task": {"query": "q"}},
        ).save(d)
        RunDir(d).write_result({"cmd": "profile", "agent": "a", "query": "q"})
        out = io.StringIO()
        with redirect_stdout(out):
            cli._finish_trace(d)
        with open(os.path.join(d, "trace_manifest.json")) as f:
            self.assertTrue(json.load(f)["replayable"])
        self.assertIn(f"pace-agent replay {d} --scope llm,tools", out.getvalue())

    def test_a_run_without_trajectories_gets_no_manifest(self):
        from pace_agent import cli

        cli._finish_trace(self.tmp)
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "trace_manifest.json")))


if __name__ == "__main__":
    unittest.main()
