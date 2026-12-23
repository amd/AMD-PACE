# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

import importlib
import io
import json
import shutil
import sys
import tempfile
import textwrap
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from pace_agent.bench import registry
from pace_agent.cli import _resolve_agent
from tests.stubs import StubLLM

_BUNDLED = ("gaia", "tau_bench_airline", "tau_bench_retail", "webvoyager")


class TestBenchmarkRegistry(unittest.TestCase):
    def setUp(self):
        registry._PATHS = None

    def tearDown(self):
        registry._PATHS = None

    def test_each_benchmark_is_a_package_with_an_adapter(self):
        found = registry.discover()
        for name in _BUNDLED:
            self.assertEqual(found[name], f"pace_agent.benchmarks.{name}.adapter")
        again = registry.discover()
        self.assertEqual(again, found)

    def test_profile_uses_the_adapter_and_leaves_other_examples(self):
        for name in _BUNDLED:
            path = f"pace_agent.benchmarks.{name}.adapter"
            for spec in (
                name,
                path,
                f"pace_agent.benchmarks.{name}",
                # where older traces recorded the adapter
                f"pace_agent.examples.{name}",
                f"pace_agent.examples.benchmarks.{name}",
            ):
                self.assertEqual(_resolve_agent(spec), path, spec)
        self.assertEqual(
            _resolve_agent("basic_example"), "pace_agent.examples.basic_example"
        )
        self.assertEqual(
            _resolve_agent("pace_agent.examples.basic_example"),
            "pace_agent.examples.basic_example",
        )

    def test_replay_loads_the_adapter_for_the_old_module_path(self):
        from pace_agent.bench.adapter import BaseAdapter
        from pace_agent.profile.profiler import import_agent

        loaded = import_agent("pace_agent.examples.webvoyager")
        self.assertIsInstance(loaded, BaseAdapter)
        self.assertEqual(loaded.NAME, "webvoyager")
        self.assertEqual(import_agent("pace_agent.examples.gaia").NAME, "gaia")
        self.assertEqual(
            import_agent("pace_agent.examples.benchmarks.tau_bench_retail").NAME,
            "tau_bench_retail",
        )
        # a plain example (no adapter) still loads as its module
        self.assertEqual(
            import_agent("pace_agent.examples.basic_example").__name__,
            "pace_agent.examples.basic_example",
        )

    def test_a_module_without_an_adapter_is_not_one(self):
        self.assertIsNone(registry.adapter_from_module(SimpleNamespace(__name__="x")))

    def test_listing_names_does_not_import_the_adapters(self):
        from pace_agent.cli import _benchmark_names

        gone = tuple(f"pace_agent.benchmarks.{name}.adapter" for name in _BUNDLED)
        saved = {name: sys.modules.pop(name) for name in gone if name in sys.modules}
        try:
            names = _benchmark_names()
            self.assertIn("gaia", names)
            self.assertIn("webvoyager", names)
            self.assertIn("tau_bench_retail", names)
            self.assertIn("tau_bench_airline", names)
            for name in gone:
                self.assertNotIn(name, sys.modules)
        finally:
            sys.modules.update(saved)

    def test_a_dropped_in_module_runs_through_profile(self):
        from argparse import Namespace

        from pace_agent.cli import _EXAMPLES, _benchmark_names, cmd_profile
        from pace_agent.rundir import RunDir

        pkg = importlib.import_module("pace_agent.benchmarks")
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        name = "dropped_bench"
        Path(tmp, f"{name}.py").write_text(textwrap.dedent("""
                from pace_agent.bench.adapter import BaseAdapter

                class Dropped(BaseAdapter):
                    NAME = "dropped_bench"

                    def run(self, llm, task):
                        return {
                            "answer": "ok",
                            "reached_answer": True,
                            "iterations": 1,
                        }
                """))
        pkg.__path__.append(tmp)
        self.addCleanup(pkg.__path__.remove, tmp)
        self.addCleanup(lambda: sys.modules.pop(f"{pkg.__name__}.{name}", None))
        importlib.invalidate_caches()
        registry._PATHS = None
        self.assertNotIn(name, _EXAMPLES)
        self.assertIn(name, _benchmark_names())
        self.assertNotIn(f"{pkg.__name__}.{name}", sys.modules)

        cfg_path = Path(tmp, "run.json")
        cfg_path.write_text(
            json.dumps(
                {
                    "llm": {"endpoint": "http://127.0.0.1:9", "model": "dummy"},
                    "tasks": [{"query": "ping", "gold": "ok"}],
                    "scoring": {"gold_key": "gold"},
                    "num_runs": 1,
                    "warmup_runs": 0,
                    "telemetry": "off",
                }
            )
        )
        out = Path(tmp, "out")
        ns = Namespace(
            benchmark=name,
            agent=None,
            config=str(cfg_path),
            out=str(out),
            query=None,
            characterize_runs=None,
            characterize_strategy=None,
            trace=False,
        )
        with (
            patch("pace_agent.profile.profiler._llm", return_value=StubLLM()),
            redirect_stdout(io.StringIO()),
            redirect_stderr(io.StringIO()),
        ):
            rc = cmd_profile(ns)
        self.assertEqual(rc, 0)
        result = RunDir(out).read_result()
        self.assertEqual(result["answer"], "ok")
        self.assertTrue(result["match_strict"])
        self.assertEqual(result["agent"], f"{pkg.__name__}.{name}")

    def test_name_must_match_the_file_name(self):
        pkg = importlib.import_module("pace_agent.benchmarks")
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        Path(tmp, "bad_name.py").write_text(textwrap.dedent("""
                from pace_agent.bench.adapter import BaseAdapter

                class Bad(BaseAdapter):
                    NAME = "other"

                    def run(self, llm, task):
                        return None
                """))
        pkg.__path__.append(tmp)
        self.addCleanup(pkg.__path__.remove, tmp)
        self.addCleanup(lambda: sys.modules.pop("pace_agent.benchmarks.bad_name", None))
        importlib.invalidate_caches()
        registry._PATHS = None
        with self.assertRaises(TypeError):
            registry.load("bad_name")

    def _drop_in_package(self, name, adapter_source):
        pkg = importlib.import_module("pace_agent.benchmarks")
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        Path(tmp, name).mkdir()
        Path(tmp, name, "__init__.py").write_text("")
        Path(tmp, name, "adapter.py").write_text(textwrap.dedent(adapter_source))
        pkg.__path__.append(tmp)
        self.addCleanup(pkg.__path__.remove, tmp)
        for mod in (f"{pkg.__name__}.{name}", f"{pkg.__name__}.{name}.adapter"):
            self.addCleanup(lambda mod=mod: sys.modules.pop(mod, None))
        importlib.invalidate_caches()
        registry._PATHS = None

    def test_a_dropped_in_package_is_found_by_its_adapter_module(self):
        self._drop_in_package(
            "pkg_bench",
            """
            from pace_agent.bench.adapter import BaseAdapter

            class PkgBench(BaseAdapter):
                NAME = "pkg_bench"

                def run(self, llm, task):
                    return {"answer": "ok"}
            """,
        )
        self.assertEqual(
            registry.discover()["pkg_bench"], "pace_agent.benchmarks.pkg_bench.adapter"
        )
        self.assertEqual(registry.load("pkg_bench").NAME, "pkg_bench")
        self.assertEqual(
            registry.name_of("pace_agent.benchmarks.pkg_bench"), "pkg_bench"
        )

    def test_an_unknown_tool_kind_is_rejected_when_loaded(self):
        self._drop_in_package(
            "kind_bench",
            """
            from pace_agent.bench.adapter import BaseAdapter

            class KindBench(BaseAdapter):
                NAME = "kind_bench"
                TOOLS = {"search": "internet"}

                def run(self, llm, task):
                    return {}
            """,
        )
        with self.assertRaisesRegex(TypeError, "internet"):
            registry.load("kind_bench")

    def test_a_replay_safe_adapter_cannot_declare_non_pure_tools(self):
        # a replay re-runs a replay-safe agent and serves only ops, so a network or sandbox
        # callback that is not an op would run again in every replay
        body = """
            from pace_agent.bench.adapter import BaseAdapter

            class NetBench(BaseAdapter):
                NAME = "{name}"
                REPLAY_SAFE = {safe}
                TOOLS = {{"fetch": "network", "parse": "pure"}}

                def run(self, llm, task):
                    return {{}}
            """
        self._drop_in_package("net_safe", body.format(name="net_safe", safe=True))
        with self.assertRaisesRegex(
            TypeError, r"REPLAY_SAFE.*\['fetch'\].*REPLAY_SAFE = False"
        ):
            registry.load("net_safe")
        # a browser-replayed adapter declares them: that replay serves the recording
        self._drop_in_package(
            "net_browser", body.format(name="net_browser", safe=False)
        )
        self.assertEqual(registry.load("net_browser").TOOLS["fetch"], "network")

    def test_a_replay_safe_adapter_whose_tools_are_not_ops_is_warned(self):
        from argparse import Namespace

        from pace_agent.cli import cmd_profile

        self._drop_in_package(
            "no_ops_bench",
            """
            from pace_agent.bench.adapter import BaseAdapter

            class NoOps(BaseAdapter):
                NAME = "no_ops_bench"

                def run(self, llm, task):
                    out, _ = self.call_tool("lookup", "{}", lambda: "found", llm=llm)
                    return {"answer": out, "reached_answer": True}
            """,
        )
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        cfg_path = Path(tmp, "run.json")
        cfg_path.write_text(
            json.dumps(
                {
                    "llm": {"endpoint": "http://127.0.0.1:9", "model": "dummy"},
                    "tasks": [{"query": "q"}],
                    "num_runs": 1,
                    "warmup_runs": 0,
                }
            )
        )
        ns = Namespace(
            benchmark="no_ops_bench",
            agent=None,
            config=str(cfg_path),
            out=str(Path(tmp, "out")),
            query=None,
            characterize_runs=None,
            characterize_strategy=None,
            trace=False,
        )
        err = io.StringIO()
        with (
            patch("pace_agent.profile.profiler._llm", return_value=StubLLM()),
            redirect_stdout(io.StringIO()),
            redirect_stderr(err),
        ):
            self.assertEqual(cmd_profile(ns), 0)
        self.assertIn("made 1 tool call(s) but recorded no op", err.getvalue())

    def test_an_installed_distribution_adds_a_benchmark_by_entry_point(self):
        from importlib.metadata import EntryPoint

        ep = EntryPoint(
            "outside", "tests.test_benchmark_adapters", registry.ENTRY_POINT_GROUP
        )
        shadow = EntryPoint("gaia", "elsewhere", registry.ENTRY_POINT_GROUP)
        with patch.object(registry, "entry_points", return_value=[ep, shadow]) as eps:
            found = registry.discover()
        eps.assert_called_once_with(group="pace_agent.benchmarks")
        self.assertEqual(found["outside"], "tests.test_benchmark_adapters")
        # a bundled benchmark is not replaced from outside
        self.assertEqual(found["gaia"], "pace_agent.benchmarks.gaia.adapter")


class TestAdapterContract(unittest.TestCase):
    """What BaseAdapter gives every benchmark: hook defaults, checked settings, tool kinds."""

    def _adapter(self, **attrs):
        from pace_agent.bench.adapter import BaseAdapter

        cls = type(
            "Bench",
            (BaseAdapter,),
            {"NAME": "bench", "run": lambda s, l, t: {}, **attrs},
        )
        return cls()

    def test_the_hooks_default_to_no_suite(self):
        adapter = self._adapter()
        self.assertIsNone(adapter.expand_tasks(SimpleNamespace()))
        self.assertEqual(
            adapter.apply_suite_settings(None, ({"query": "q"},)), [{"query": "q"}]
        )

    def test_settings_are_checked_against_the_schema(self):
        from pace_agent.config import RunConfig
        from pace_agent.errors import ConfigError

        adapter = self._adapter(SETTINGS={"max_tasks": int, "level": (int, str)})
        cfg = RunConfig(benchmark={"max_tasks": 2, "level": "all", "workers": 3})
        self.assertEqual(
            adapter.settings(cfg), {"max_tasks": 2, "level": "all", "workers": 3}
        )
        self.assertEqual(adapter.settings(RunConfig()), {})
        with self.assertRaisesRegex(
            ConfigError, "benchmark.max_task is not a bench setting"
        ):
            adapter.settings(RunConfig(benchmark={"max_task": 2}))
        with self.assertRaisesRegex(ConfigError, "benchmark.max_tasks must be int"):
            adapter.settings(RunConfig(benchmark={"max_tasks": "2"}))

    def test_a_config_block_named_after_the_benchmark_still_loads(self):
        from pace_agent.config import load_config

        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        path = Path(tmp, "old.json")
        path.write_text(
            json.dumps({"tau_bench_retail": {"max_tasks": 1, "workers": 2}})
        )
        cfg = load_config(str(path))
        self.assertEqual(cfg.benchmark, {"max_tasks": 1, "workers": 2})
        self.assertEqual(cfg.parallel, 2)

    def test_the_old_import_paths_are_the_same_modules(self):
        # importing from where the code used to live must not load a second copy of it
        pre_move = ("gaia", "tau_bench_retail", "webvoyager")
        old_new = {
            f"pace_agent.examples.benchmarks.{name}": f"pace_agent.benchmarks.{name}.adapter"
            for name in pre_move
        }
        old_new.update(
            {
                f"pace_agent.bench.tau_retail.{m}": f"pace_agent.benchmarks.tau_bench_retail.{m}"
                for m in ("env", "policy", "tools")
            }
        )
        for old, new in old_new.items():
            self.assertIs(
                importlib.import_module(old), importlib.import_module(new), old
            )
        from pace_agent.bench import tau_retail
        from pace_agent.benchmarks import tau_bench_retail

        self.assertEqual(tau_retail.__all__, tau_bench_retail.__all__)
        self.assertIs(tau_retail.data_hash, tau_bench_retail.data_hash)

    def test_an_old_path_loads_as_a_file_too(self):
        from pace_agent.profile.profiler import import_agent

        examples = Path(
            importlib.import_module("pace_agent.examples.benchmarks").__file__
        ).parent
        for name in ("gaia", "tau_bench_retail", "webvoyager"):
            adapter = import_agent(str(examples / f"{name}.py"))
            self.assertEqual(adapter.NAME, name)
            self.assertTrue(callable(adapter.run))

    def test_a_legacy_block_with_numeric_string_workers_still_loads(self):
        from pace_agent.config import load_config
        from pace_agent.errors import ConfigError

        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        path = Path(tmp, "old.json")
        path.write_text(
            json.dumps(
                {"tau_bench_retail": {"workers": "3", "parallel": "2", "max_tasks": 1}}
            )
        )
        cfg = load_config(str(path))
        self.assertEqual((cfg.benchmark["workers"], cfg.benchmark["parallel"]), (3, 2))
        self.assertEqual(cfg.parallel, 3)
        registry.load("tau_bench_retail").settings(cfg)
        path.write_text(json.dumps({"benchmark": {"workers": "many"}}))
        with self.assertRaisesRegex(
            ConfigError, "benchmark.workers must be an integer"
        ):
            load_config(str(path))

    def test_the_bundled_tau_tasks_load_when_the_adapter_is_imported_from_its_file(
        self,
    ):
        # a file-path import gives the module a synthetic name and an empty __package__
        from pace_agent.config import RunConfig
        from pace_agent.benchmarks.tau_bench_retail import adapter as tau_module
        from pace_agent.profile.profiler import import_agent

        adapter = import_agent(tau_module.__file__)
        self.assertEqual(adapter.__module__.count("."), 0)
        rows = adapter.expand_tasks(RunConfig(benchmark={"max_tasks": 1}))
        self.assertEqual(len(rows), 1)

    def test_every_shipped_config_passes_its_benchmark_schema(self):
        from pace_agent.config import load_config

        configs = Path(__file__).resolve().parents[1] / "configs"
        checked = []
        for path in sorted(configs.glob("*.json")):
            raw = json.loads(path.read_text())
            if isinstance(raw, dict) and raw.get("workload") in _BUNDLED:
                cfg = load_config(str(path), resolve_env=False)
                registry.load(cfg.workload).settings(cfg)
                checked.append(cfg.workload)
        self.assertIn("gaia", checked)
        self.assertIn("tau_bench_retail", checked)

    def test_an_op_declares_its_kind(self):
        from pace_agent.registry import SANDBOX, TOOLS, op

        names = (
            "kind_pure_op",
            "kind_network_op",
            "kind_sandbox_op",
            "kind_workspace_op",
        )
        self.addCleanup(lambda: [TOOLS.pop(n, None) for n in names])
        for name, kind in zip(names, ("pure", "network", "sandbox", "workspace")):
            op(name, kind=kind)(lambda: None)
        pure, network, sandbox, workspace = (TOOLS[n] for n in names)
        self.assertTrue(pure.side_effect_free)
        self.assertFalse(network.side_effect_free)
        self.assertTrue(sandbox.sandbox)
        self.assertEqual(sandbox.bucket, SANDBOX)
        # a workspace op is not a network op: a sandbox replay runs it again
        self.assertTrue(workspace.workspace)
        self.assertFalse(workspace.side_effect_free or workspace.sandbox)
        self.assertFalse(network.workspace or pure.workspace or sandbox.workspace)
        with self.assertRaises(TypeError):
            op("kind_bad_op", kind="internet")


class TestBenchmarkAdapters(unittest.TestCase):
    def test_gaia_adapter(self):
        from pace_agent.bench.adapter import BaseAdapter
        from pace_agent.benchmarks.gaia.adapter import GaiaAdapter

        agent = GaiaAdapter()
        self.assertIsInstance(agent, BaseAdapter)
        self.assertEqual(agent.NAME, "gaia")
        self.assertTrue(callable(agent.run))
        self.assertTrue(callable(agent.expand_tasks))
        self.assertTrue(callable(agent.apply_suite_settings))
        self.assertEqual(agent.KIND, "benchmark")
        self.assertEqual(agent.SCORING, {"gold_key": "expected"})
        self.assertFalse(agent.REPLAY_SAFE)

    def test_webvoyager_adapter(self):
        from pace_agent.bench.adapter import BaseAdapter
        from pace_agent.benchmarks.webvoyager.adapter import WebVoyagerAdapter

        agent = WebVoyagerAdapter()
        self.assertIsInstance(agent, BaseAdapter)
        self.assertEqual(agent.NAME, "webvoyager")
        self.assertTrue(callable(agent.run))
        self.assertEqual(agent.KIND, "benchmark")
        self.assertFalse(agent.REPLAY_SAFE)
        # WebVoyager builds no task list, so it keeps the default hooks
        self.assertIsNone(agent.expand_tasks(SimpleNamespace()))
        self.assertEqual(
            agent.apply_suite_settings(None, [{"query": "q"}]), [{"query": "q"}]
        )

    def test_base_adapter_requires_run(self):
        from pace_agent.bench.adapter import BaseAdapter

        class NoRun(BaseAdapter):
            NAME = "no_run"

        with self.assertRaises(TypeError):
            NoRun()


if __name__ == "__main__":
    unittest.main()
