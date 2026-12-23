# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""Offline tests for the TAU-Bench retail adapter.

A tiny synthetic retail database is written to a temp dir and selected with
``PACE_AGENT_TAU_DATA_DIR`` so nothing is downloaded. This exercises the real tools,
the state-hash reward, and the profile scoring path.
"""

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from importlib import resources
from pathlib import Path

from pace_agent import score
from pace_agent.benchmarks import tau_bench_retail as env
from pace_agent.bench.adapter import BaseAdapter
from pace_agent.config import RunConfig
from pace_agent.errors import ConfigError
from pace_agent.benchmarks.tau_bench_retail.adapter import TauBenchRetailAdapter
from tests.stubs import StubLLM

_CANCEL = {
    "name": "cancel_pending_order",
    "kwargs": {"order_id": "#W1", "reason": "no longer needed"},
}
_LOOKUP = {"name": "get_order_details", "kwargs": {"order_id": "#W1"}}
_USER = ["Please cancel order #W1.", "###STOP###"]


def _write_db(path: Path):
    users = {
        "u1": {
            "name": {"first_name": "Ann", "last_name": "Lee"},
            "email": "ann@example.com",
            "address": {
                "address1": "1 St",
                "address2": "",
                "city": "LA",
                "state": "CA",
                "country": "USA",
                "zip": "90001",
            },
            "payment_methods": {
                "gift_card_1": {"source": "gift_card", "balance": 100.0}
            },
        }
    }
    orders = {
        "#W1": {
            "user_id": "u1",
            "status": "pending",
            "items": [
                {"item_id": "i1", "product_id": "p1", "price": 50.0, "options": {}}
            ],
            "payment_history": [
                {
                    "transaction_type": "payment",
                    "amount": 50.0,
                    "payment_method_id": "gift_card_1",
                }
            ],
        }
    }
    products = {"p1": {"name": "thing", "product_id": "p1", "variants": {}}}
    (path / "users.json").write_text(json.dumps(users))
    (path / "orders.json").write_text(json.dumps(orders))
    (path / "products.json").write_text(json.dumps(products))


def _tool_call(action):
    return {
        "content": None,
        "tool_calls": [
            {
                "id": "a1",
                "name": action["name"],
                "arguments": json.dumps(action["kwargs"]),
            }
        ],
    }


_CANCEL_SCRIPT = [_tool_call(_CANCEL), {"content": "Cancelled.", "tool_calls": []}]


def _scripted(script, replies=None):
    return StubLLM(replies=replies or list(_USER), tool_script=script)


class _TauDataCase(unittest.TestCase):
    """A synthetic retail database selected through ``PACE_AGENT_TAU_DATA_DIR``."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        _write_db(self.tmp)
        prev = os.environ.get("PACE_AGENT_TAU_DATA_DIR")
        os.environ["PACE_AGENT_TAU_DATA_DIR"] = str(self.tmp)

        def _restore():
            if prev is None:
                os.environ.pop("PACE_AGENT_TAU_DATA_DIR", None)
            else:
                os.environ["PACE_AGENT_TAU_DATA_DIR"] = prev

        self.addCleanup(_restore)

    def _profile(self, script, name="out", trace=False, agent=None, tasks=1):
        """``profile`` cancel-my-order episodes with a scripted model; returns the run dir.

        ``agent`` is a source file to profile instead of the bundled benchmark."""
        from argparse import Namespace
        from unittest.mock import patch

        from pace_agent.cli import cmd_profile

        task_file = self.tmp / f"{name}_tasks.json"
        task_file.write_text(
            json.dumps(
                [
                    {
                        "user_id": "u1",
                        "instruction": "Cancel my order #W1.",
                        "actions": [_CANCEL],
                        "outputs": [],
                    }
                ]
                * tasks
            )
        )
        cfg_path = self.tmp / f"{name}_run.json"
        cfg_path.write_text(
            json.dumps(
                {
                    "llm": {"endpoint": "http://127.0.0.1:9", "model": "dummy"},
                    "benchmark": {"task_file": str(task_file)},
                    "num_runs": 1,
                    "warmup_runs": 0,
                    "telemetry": "off",
                }
            )
        )
        out = self.tmp / name
        ns = Namespace(
            benchmark=None if agent else "tau_bench_retail",
            agent=agent,
            config=str(cfg_path),
            out=str(out),
            query=None,
            characterize_runs=None,
            characterize_strategy=None,
            trace=trace,
            otel=False,
            list=False,
        )
        llm = _scripted(script * tasks, replies=list(_USER) * tasks)
        err = io.StringIO()
        with (
            patch("pace_agent.profile.profiler._llm", return_value=llm),
            redirect_stdout(io.StringIO()),
            redirect_stderr(err),
        ):
            self.assertEqual(cmd_profile(ns), 0)
        self.profile_stderr = err.getvalue()
        return out


class TauRetailEnvTest(_TauDataCase):
    def test_cancel_mutates_state_and_refunds(self):
        data = env.load_data()
        before = env.data_hash(data)
        out = env.apply_action(data, "cancel_pending_order", _CANCEL["kwargs"])
        self.assertIn("cancelled", out)
        self.assertEqual(data["orders"]["#W1"]["status"], "cancelled")
        balance = data["users"]["u1"]["payment_methods"]["gift_card_1"]["balance"]
        self.assertEqual(balance, 150.0)
        self.assertNotEqual(env.data_hash(data), before)

    def test_non_pending_order_cannot_be_cancelled(self):
        data = env.load_data()
        data["orders"]["#W1"]["status"] = "delivered"
        out = env.apply_action(data, "cancel_pending_order", _CANCEL["kwargs"])
        self.assertTrue(out.startswith("Error"))

    def test_gold_hash_is_deterministic(self):
        self.assertEqual(env.gold_data_hash([_CANCEL]), env.gold_data_hash([_CANCEL]))

    def test_failed_read_does_not_reject_the_gold_hash(self):
        missing = {"name": "get_order_details", "kwargs": {"order_id": "#missing"}}
        self.assertEqual(env.gold_data_hash([missing]), env.gold_data_hash([]))

    def test_failed_gold_action_is_a_config_error(self):
        missing = {
            "name": "cancel_pending_order",
            "kwargs": {"order_id": "#missing", "reason": "no longer needed"},
        }
        with self.assertRaises(ConfigError) as caught:
            env.gold_data_hash([missing])
        self.assertIn("order not found", str(caught.exception))

    def test_unknown_gold_tool_is_a_config_error(self):
        with self.assertRaises(ConfigError) as caught:
            env.gold_data_hash(
                [{"name": "cancel_pending_orders", "kwargs": {}}], strict=False
            )
        self.assertIn("unknown tool", str(caught.exception))

    def test_bundled_replay_keeps_a_failed_write(self):
        missing = {
            "name": "cancel_pending_order",
            "kwargs": {"order_id": "#missing", "reason": "no longer needed"},
        }
        self.assertEqual(
            env.gold_data_hash([missing], strict=False), env.gold_data_hash([])
        )


class TauBenchRetailAdapterTest(_TauDataCase):
    def setUp(self):
        super().setUp()
        self.adapter = TauBenchRetailAdapter()
        self.gold = env.gold_data_hash([_CANCEL])

    def test_adapter_contract(self):
        self.assertIsInstance(self.adapter, BaseAdapter)
        self.assertEqual(self.adapter.NAME, "tau_bench_retail")
        self.assertEqual(self.adapter.KIND, "benchmark")
        self.assertEqual(
            self.adapter.SCORING, {"gold_key": "expected", "method": "hash"}
        )
        self.assertTrue(self.adapter.REPLAY_SAFE)
        self.assertTrue(callable(self.adapter.expand_tasks))
        self.assertTrue(callable(self.adapter.apply_suite_settings))

    def test_bundled_file_is_the_first_twenty_tasks(self):
        text = (
            resources.files("pace_agent.benchmarks.tau_bench_retail")
            .joinpath("data", "tau_retail_tasks_test.json")
            .read_text(encoding="utf-8")
        )
        raw = json.loads(text)
        self.assertEqual(len(raw), 20)
        self.assertIn("instruction", raw[0])
        self.assertIn("actions", raw[0])

    def test_expand_tasks_hashes_actions_and_drops_them(self):
        path = self.tmp / "tasks.json"
        path.write_text(
            json.dumps(
                [
                    {
                        "user_id": "u1",
                        "instruction": "Cancel my order #W1.",
                        "actions": [_CANCEL],
                        "outputs": [],
                    }
                ]
            )
        )
        rows = self.adapter.expand_tasks(
            RunConfig(benchmark={"task_file": str(path), "max_turns": 4})
        )
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["expected"], self.gold)
        self.assertNotIn("actions", rows[0])
        self.assertEqual(rows[0]["query"], "Cancel my order #W1.")
        self.assertEqual(rows[0]["max_turns"], 4)
        self.assertEqual(rows[0]["id"], "tau_retail_000")
        self.assertEqual(rows[0]["task_id"], "tau_retail_000")
        self.assertEqual(rows[0]["trial"], 0)

    def test_trials_repeat_one_task_under_one_id(self):
        path = self.tmp / "tasks.json"
        path.write_text(
            json.dumps(
                [
                    {
                        "user_id": "u1",
                        "instruction": "Cancel my order #W1.",
                        "actions": [_CANCEL],
                        "outputs": [],
                    }
                ]
            )
        )
        rows = self.adapter.expand_tasks(
            RunConfig(benchmark={"task_file": str(path), "trials": 2})
        )
        self.assertEqual([row["task_id"] for row in rows], ["tau_retail_000"] * 2)
        self.assertEqual([row["trial"] for row in rows], [0, 1])
        self.assertEqual(rows[0]["expected"], rows[1]["expected"])
        self.assertEqual(rows[1]["id"], "tau_retail_000_t1")

    def test_missing_task_file_is_a_config_error(self):
        with self.assertRaises(ConfigError):
            self.adapter.expand_tasks(
                RunConfig(benchmark={"task_file": str(self.tmp / "nope.json")})
            )

    def test_apply_suite_settings_hides_actions(self):
        rows = self.adapter.apply_suite_settings(
            RunConfig(benchmark={"max_turns": 5}),
            [{"query": "Cancel it.", "actions": [_CANCEL], "outputs": []}],
        )
        self.assertEqual(rows[0]["expected"], self.gold)
        self.assertNotIn("actions", rows[0])
        self.assertEqual(rows[0]["max_turns"], 5)

    def test_reward_full_when_agent_matches_gold(self):
        result = self.adapter.run(
            _scripted(_CANCEL_SCRIPT),
            {"query": "Cancel my order #W1.", "outputs": []},
        )
        graded = score.grade(
            result["answer"], self.gold, self.adapter.SCORING, result["outputs_ok"]
        )
        self.assertTrue(result["reached_answer"])
        self.assertTrue(result["outputs_ok"])
        self.assertEqual(result["answer"], self.gold)
        self.assertIs(graded["match_strict"], True)
        self.assertIs(graded["match_loose"], True)

    def test_an_empty_agent_reply_is_not_sent_to_the_customer(self):
        customer = []
        agent = []

        class _Capture(StubLLM):
            def complete(self, messages):
                customer.append([dict(message) for message in messages])
                return super().complete(messages)

            def chat(
                self, messages, tools=None, tool_choice="auto", model=None, target=None
            ):
                agent.append([dict(message) for message in messages])
                return super().chat(
                    messages,
                    tools=tools,
                    tool_choice=tool_choice,
                    model=model,
                    target=target,
                )

        llm = _Capture(
            replies=list(_USER),
            tool_script=[
                {"content": None, "tool_calls": []},
                {"content": "   ", "tool_calls": []},
                *_CANCEL_SCRIPT,
            ],
        )
        result = self.adapter.run(llm, {"query": "Cancel my order #W1.", "outputs": []})
        self.assertTrue(result["reached_answer"])
        self.assertEqual(result["iterations"], 4)
        self.assertEqual(len(customer), 2)
        self.assertEqual(agent[0], agent[1])
        self.assertEqual(agent[1], agent[2])
        for messages in customer + agent:
            for message in messages:
                if message.get("role") == "user":
                    self.assertTrue(str(message.get("content") or "").strip())

    def test_hitting_max_turns_is_not_a_strict_pass(self):
        result = self.adapter.run(
            _scripted(
                [{"content": "still working", "tool_calls": []}],
                replies=["not done yet"],
            ),
            {"query": "Cancel my order #W1.", "outputs": [], "max_turns": 1},
        )
        graded = score.grade(
            result["answer"],
            env.data_hash(env.load_data()),
            self.adapter.SCORING,
            result["outputs_ok"],
        )
        self.assertFalse(result["reached_answer"])
        self.assertFalse(result["outputs_ok"])
        self.assertIs(graded["match_strict"], False)

    def test_trials_sample_the_customer_apart_from_the_agent(self):
        from pace_agent.bench.tau_run import trial_seeds
        from pace_agent.llm.client import _SAMPLING

        seen = []

        class _Capture(StubLLM):
            def complete(self, messages):
                seen.append(_SAMPLING.get())
                return super().complete(messages)

            def chat(
                self, messages, tools=None, tool_choice="auto", model=None, target=None
            ):
                seen.append(_SAMPLING.get())
                return super().chat(
                    messages,
                    tools=tools,
                    tool_choice=tool_choice,
                    model=model,
                    target=target,
                )

        llm = _Capture(replies=list(_USER), tool_script=list(_CANCEL_SCRIPT))
        llm.seed = 4
        self.adapter.run(
            llm, {"query": "Cancel my order #W1.", "outputs": [], "trial": 1}
        )
        agent, customer = trial_seeds(4, 1)
        self.assertEqual(seen[0], (customer, 1.0))
        self.assertEqual(seen[1], (agent, None))
        self.assertNotEqual(agent, customer)
        self.assertNotEqual(trial_seeds(4, 0)[0], agent)
        self.assertEqual(llm.seed, 4)

        seen.clear()
        self.adapter.run(
            llm, {"query": "Cancel my order #W1.", "outputs": [], "trial": 1}
        )
        self.assertEqual(seen[0], (customer, 1.0))
        self.assertEqual(seen[1], (agent, None))
        self.assertEqual(llm.seed, 4)

    def test_bundled_retail_split_expands(self):
        rows = self.adapter.expand_tasks(RunConfig(benchmark={"max_tasks": 20}))
        self.assertEqual(len(rows), 20)
        self.assertEqual(rows[0]["user_temperature"], 1.0)
        self.assertTrue(all(row["expected"] for row in rows))

    def test_custom_task_file_rejects_a_failed_gold_write(self):
        path = self.tmp / "bad.json"
        path.write_text(
            json.dumps(
                [
                    {
                        "instruction": "Cancel it.",
                        "actions": [
                            {
                                "name": "cancel_pending_order",
                                "kwargs": {
                                    "order_id": "#missing",
                                    "reason": "no longer needed",
                                },
                            }
                        ],
                        "outputs": [],
                    }
                ]
            )
        )
        with self.assertRaises(ConfigError):
            self.adapter.expand_tasks(RunConfig(benchmark={"task_file": str(path)}))

    def test_reward_zero_when_agent_does_nothing(self):
        result = self.adapter.run(
            _scripted([{"content": "nothing to do", "tool_calls": []}]),
            {"query": "Cancel my order #W1.", "outputs": []},
        )
        graded = score.grade(
            result["answer"], self.gold, self.adapter.SCORING, result["outputs_ok"]
        )
        self.assertNotEqual(result["answer"], self.gold)
        self.assertIs(graded["match_strict"], False)
        self.assertIs(graded["match_loose"], False)

    def test_right_state_with_a_missed_output_is_loose_only(self):
        result = self.adapter.run(
            _scripted(
                [
                    _tool_call(_CANCEL),
                    {"content": "done", "tool_calls": []},
                ]
            ),
            {"query": "Cancel my order #W1.", "outputs": ["refund posted"]},
        )
        graded = score.grade(
            result["answer"], self.gold, self.adapter.SCORING, result["outputs_ok"]
        )
        self.assertEqual(result["answer"], self.gold)
        self.assertFalse(result["outputs_ok"])
        self.assertIs(graded["match_strict"], False)
        self.assertIs(graded["match_loose"], True)

    def test_the_instruction_stays_with_the_customer(self):
        seen = {"agent": [], "user": []}

        class _Capture(StubLLM):
            def complete(self, messages):
                seen["user"].append(messages)
                return super().complete(messages)

            def chat(
                self, messages, tools=None, tool_choice="auto", model=None, target=None
            ):
                seen["agent"].append(messages)
                return super().chat(
                    messages,
                    tools=tools,
                    tool_choice=tool_choice,
                    model=model,
                    target=target,
                )

        self.adapter.run(
            _Capture(
                replies=["I need help with my order.", "###STOP###"],
                tool_script=[{"content": "ok", "tool_calls": []}],
            ),
            {
                "query": "Cancel my order #W1. secret-instruction",
                "outputs": ["secret-phrase"],
                "expected": self.gold,
            },
        )
        agent_blob = json.dumps(seen["agent"])
        user_blob = json.dumps(seen["user"])
        self.assertNotIn(self.gold, agent_blob)
        self.assertNotIn("secret-phrase", agent_blob)
        self.assertNotIn("secret-instruction", agent_blob)
        self.assertNotIn("already authorizes", agent_blob)
        self.assertIn("Retail agent policy", agent_blob)
        self.assertIn("secret-instruction", user_blob)
        self.assertIn("I need help with my order.", agent_blob)

    def test_the_customer_reply_is_the_next_user_turn(self):
        seen = []

        class _Capture(StubLLM):
            def chat(
                self, messages, tools=None, tool_choice="auto", model=None, target=None
            ):
                seen.append([dict(m) for m in messages])
                return super().chat(
                    messages,
                    tools=tools,
                    tool_choice=tool_choice,
                    model=model,
                    target=target,
                )

        result = self.adapter.run(
            _Capture(
                replies=["Cancel it.", "Yes, cancel it.", "###STOP###"],
                tool_script=[
                    _tool_call(_LOOKUP),
                    {
                        "content": "Please confirm you want me to cancel order #W1.",
                        "tool_calls": [],
                    },
                    _tool_call(_CANCEL),
                    {"content": "Cancelled.", "tool_calls": []},
                ],
            ),
            {"query": "Cancel my order #W1.", "outputs": []},
        )
        self.assertEqual(result["answer"], self.gold)
        self.assertTrue(result["reached_answer"])
        self.assertEqual(seen[0][1]["content"], "Cancel it.")
        self.assertEqual(seen[2][-1]["content"], "Yes, cancel it.")

    def test_only_the_first_tool_call_in_a_turn_runs(self):
        seen = []

        class _Capture(StubLLM):
            def chat(
                self, messages, tools=None, tool_choice="auto", model=None, target=None
            ):
                seen.append(messages)
                return super().chat(
                    messages,
                    tools=tools,
                    tool_choice=tool_choice,
                    model=model,
                    target=target,
                )

        both = _tool_call(_CANCEL)
        both["tool_calls"].append(
            {
                "id": "a2",
                "name": "get_order_details",
                "arguments": json.dumps(_LOOKUP["kwargs"]),
            }
        )
        result = self.adapter.run(
            _Capture(
                replies=list(_USER),
                tool_script=[both, {"content": "Cancelled.", "tool_calls": []}],
            ),
            {"query": "Cancel my order #W1.", "outputs": []},
        )
        self.assertEqual(result["answer"], self.gold)
        tool_msgs = [m for m in seen[-1] if m.get("role") == "tool"]
        self.assertEqual(len(tool_msgs), 1)
        self.assertEqual(len(seen[-1][2]["tool_calls"]), 1)

    def test_a_separate_user_model_is_called_without_tools(self):
        calls = []

        class _LLM:
            def complete(self, messages):
                raise AssertionError("the customer model should use chat")

            def chat(
                self, messages, tools=None, tool_choice="auto", model=None, target=None
            ):
                calls.append((tool_choice, model, bool(tools)))
                if tool_choice == "none":
                    text = "hello" if len(calls) == 1 else "###STOP###"
                    return {"content": text, "tool_calls": []}
                return {"content": "done", "tool_calls": []}

        result = self.adapter.run(
            _LLM(),
            {
                "query": "Cancel my order #W1.",
                "outputs": [],
                "user_model": "customer-model",
            },
        )
        self.assertTrue(result["reached_answer"])
        self.assertEqual(calls[0], ("none", "customer-model", False))
        self.assertEqual(calls[1][0], "auto")
        self.assertTrue(calls[1][2])

    def test_profile_grades_a_matching_episode(self):
        from pace_agent.rundir import RunDir

        result = RunDir(self._profile(_CANCEL_SCRIPT)).read_result()
        self.assertTrue(result["match_strict"])
        self.assertTrue(result["match_loose"])
        self.assertEqual(result["answer"], self.gold)
        self.assertEqual(result["gold"], self.gold)
        self.assertEqual(result["scoring"]["method"], "hash")

    def test_explicit_tasks_are_graded_without_a_scoring_block(self):
        from argparse import Namespace
        from unittest.mock import patch

        from pace_agent.cli import cmd_profile
        from pace_agent.rundir import RunDir

        cfg_path = self.tmp / "run.json"
        cfg_path.write_text(
            json.dumps(
                {
                    "llm": {"endpoint": "http://127.0.0.1:9", "model": "dummy"},
                    "tasks": [
                        {
                            "query": "Cancel my order #W1.",
                            "expected": self.gold,
                            "outputs": [],
                        }
                    ],
                    "num_runs": 1,
                    "warmup_runs": 0,
                    "telemetry": "off",
                }
            )
        )
        out = self.tmp / "explicit"
        ns = Namespace(
            benchmark="tau_bench_retail",
            agent=None,
            config=str(cfg_path),
            out=str(out),
            query=None,
            characterize_runs=None,
            characterize_strategy=None,
            trace=False,
            otel=False,
            list=False,
        )
        llm = _scripted(_CANCEL_SCRIPT)
        with (
            patch("pace_agent.profile.profiler._llm", return_value=llm),
            redirect_stdout(io.StringIO()),
            redirect_stderr(io.StringIO()),
        ):
            rc = cmd_profile(ns)
        self.assertEqual(rc, 0)
        result = RunDir(out).read_result()
        self.assertTrue(result["match_strict"])
        self.assertEqual(result["answer"], self.gold)
        saved = json.loads((out / "config.json").read_text())
        self.assertEqual(saved["scoring"]["method"], "hash")


class TauBenchRetailReplayTest(_TauDataCase):
    """The retail tool calls are recorded as ops, so ``replay --scope tools`` has work to time."""

    def _replay(self, out, *args):
        from pace_agent.cli import main

        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            rc = main(["replay", str(out), "--repeat", "1", *args])
        return rc, stdout.getvalue(), stderr.getvalue()

    def _optimize_report(self, out):
        files = sorted(Path(out).glob("optimize_*.json"))
        self.assertTrue(files, "no optimize report was written")
        return json.loads(files[-1].read_text())

    def test_profile_records_each_retail_call_as_an_op(self):
        from pace_agent.replay import Trajectory

        script = [_tool_call(_LOOKUP), *_CANCEL_SCRIPT]
        tools = Trajectory.load(str(self._profile(script))).tools
        self.assertEqual([t.op for t in tools], ["tau_retail_tool"] * 2)
        self.assertEqual([t.bucket for t in tools], ["tau_retail"] * 2)
        self.assertEqual(
            [t.args[0] for t in tools], ["get_order_details", "cancel_pending_order"]
        )
        # its tools are ops, so the replay-safe check has nothing to say
        self.assertNotIn("recorded no op", self.profile_stderr)

    def test_the_episode_database_is_not_kept_after_a_run(self):
        from pace_agent.benchmarks.tau_bench_retail import adapter as mod

        self._profile(_CANCEL_SCRIPT)
        self.assertIsNone(mod._EPISODE.get())

    def test_scope_tools_times_the_original_tools_when_nothing_is_optimized(self):
        out = self._profile(_CANCEL_SCRIPT)
        rc, _, err = self._replay(out, "--scope", "tools")
        self.assertEqual(rc, 0, err)
        self.assertIn("no optimized tools for this run", err)
        report = self._optimize_report(out)
        self.assertTrue(report["valid"])
        self.assertIs(report["optimized_tools"], False)
        self.assertEqual(report["replay_contract"]["tool_calls_consumed"], 1)
        self.assertIn("tau_retail_tool", report["per_tool"])
        self.assertIsNone(report["e2e_speedup"])

    def test_on_stays_strict_and_off_replays_the_recorded_calls(self):
        out = self._profile(_CANCEL_SCRIPT)
        rc, stdout, _ = self._replay(out, "--scope", "tools", "--optimized-tools", "on")
        self.assertEqual(rc, 1)
        self.assertIn("zero candidate coverage", stdout)
        rc, _, err = self._replay(out, "--scope", "tools", "--optimized-tools", "off")
        self.assertEqual(rc, 0, err)
        self.assertNotIn("no optimized tools for this run", err)
        self.assertEqual(
            self._optimize_report(out)["replay_contract"]["tool_calls_consumed"], 1
        )

    _ADAPTER_IMPORT = "pace_agent.benchmarks.tau_bench_retail.adapter"

    def _carried_run(self, tasks=1):
        """A traced run of a file-based agent whose source file is then gone from this host."""
        agent = self.tmp / "my_tau_agent.py"
        agent.write_text(
            f"from {self._ADAPTER_IMPORT} import TauBenchRetailAdapter\n\n\n"
            "class MyTau(TauBenchRetailAdapter):\n    NAME = 'my_tau'\n"
        )
        out = self._profile(_CANCEL_SCRIPT, trace=True, agent=str(agent), tasks=tasks)
        self.assertTrue((out / "agent" / agent.name).is_file())
        agent.rename(self.tmp / "gone.py")
        return out

    def test_scope_tools_uses_the_agent_copy_carried_in_the_run(self):
        out = self._carried_run()
        rc, _, err = self._replay(out, "--scope", "tools")
        self.assertEqual(rc, 0, err)
        report = self._optimize_report(out)
        self.assertTrue(report["valid"])
        self.assertEqual(report["replay_contract"]["tool_calls_consumed"], 1)

    def test_an_unchanged_agent_from_before_the_move_still_replays(self):
        # a carried copy that imports the bundled adapter from its former path
        self._ADAPTER_IMPORT = "pace_agent.examples.benchmarks.tau_bench_retail"
        out = self._carried_run()
        rc, _, err = self._replay(out, "--scope", "tools")
        self.assertEqual(rc, 0, err)
        self.assertEqual(
            self._optimize_report(out)["replay_contract"]["tool_calls_consumed"], 1
        )

    def test_scope_tools_uses_the_carried_agent_in_a_multi_task_run(self):
        out = self._carried_run(tasks=2)
        rc, _, err = self._replay(out, "--scope", "tools")
        self.assertEqual(rc, 0, err)
        self.assertEqual(self._optimize_report(out)["aggregate"]["n_tasks"], 2)

    def test_an_agent_override_still_beats_the_carried_copy(self):
        out = self._carried_run()
        missing = str(self.tmp / "no_such_agent.py")
        with self.assertRaises(FileNotFoundError):
            self._replay(out, "--scope", "tools", "--agent", missing)

    def test_auto_keeps_the_comparison_when_an_op_has_an_optimized_version(self):
        from unittest.mock import patch

        from pace_agent.optimize import resolve_optimized_tools

        out = str(self._profile(_CANCEL_SCRIPT))
        self.assertFalse(resolve_optimized_tools(out))
        with patch("pace_agent.optimize._candidate_available", return_value=True):
            self.assertTrue(resolve_optimized_tools(out))

    def test_auto_reads_a_duckdb_dump_like_the_run_it_came_from(self):
        from unittest.mock import patch

        from pace_agent.optimize import resolve_optimized_tools
        from pace_agent.replay import Trajectory

        traj = Trajectory.load(str(self._profile(_CANCEL_SCRIPT)))
        dump_dir = self.tmp / "dump_only"
        dump_dir.mkdir()
        dump = dump_dir / "otel_traces.duckdb"
        dump.touch()
        with patch("pace_agent.tracing.dump.trajectory_from_duckdb", return_value=traj):
            self.assertFalse(resolve_optimized_tools(str(dump)))
            self.assertFalse(resolve_optimized_tools(str(dump_dir)))

    def test_auto_finds_the_agent_copy_carried_in_the_run(self):
        from pace_agent.optimize import resolve_optimized_tools
        from pace_agent.replay import Trajectory

        out = self._profile(_CANCEL_SCRIPT)
        carried = out / "agent"
        carried.mkdir()
        (carried / "tau_agent.py").write_text(
            "from pace_agent.benchmarks.tau_bench_retail.adapter import *\n"
        )
        traj = Trajectory.load(str(out))
        traj.meta["agent"] = "/gone/from/this/host/tau_agent.py"
        traj.save(str(out))
        self.assertFalse(resolve_optimized_tools(str(out)))

    def test_auto_finds_the_carried_agent_next_to_a_dump_file(self):
        from unittest.mock import patch

        from pace_agent.optimize import resolve_optimized_tools
        from pace_agent.replay import Trajectory
        from pace_agent.trace import agent_on_this_host

        traj = Trajectory.load(str(self._profile(_CANCEL_SCRIPT)))
        traj.meta["agent"] = "/gone/from/this/host/tau_agent.py"
        carried = self.tmp / "dump_carried" / "agent" / "tau_agent.py"
        carried.parent.mkdir(parents=True)
        carried.write_text(
            "from pace_agent.benchmarks.tau_bench_retail.adapter import *\n"
        )
        dump = carried.parent.parent / "otel_traces.duckdb"
        dump.touch()
        self.assertEqual(agent_on_this_host(traj, str(dump)), str(carried))
        with patch("pace_agent.tracing.dump.trajectory_from_duckdb", return_value=traj):
            self.assertFalse(resolve_optimized_tools(str(dump)))

    def test_auto_loads_one_trajectory_at_a_time_and_stops_at_a_browser_run(self):
        from unittest.mock import patch

        from pace_agent.optimize import resolve_optimized_tools
        from pace_agent.replay import Trajectory

        out = self._profile(_CANCEL_SCRIPT, tasks=2)
        loaded, real = [], Trajectory.load

        def counting(d, *args, **kwargs):
            loaded.append(d)
            return real(d, *args, **kwargs)

        with (
            patch("pace_agent.optimize.Trajectory.load", side_effect=counting),
            patch(
                "pace_agent.optimize._resolve_replay_mode",
                return_value="browser-snapshot",
            ),
        ):
            self.assertTrue(resolve_optimized_tools(str(out)))
        self.assertEqual(len(loaded), 1)

    def test_auto_leaves_a_run_with_no_recorded_tools_alone(self):
        from pace_agent.optimize import resolve_optimized_tools

        out = self._profile([{"content": "nothing to do", "tool_calls": []}])
        self.assertTrue(resolve_optimized_tools(str(out)))


class TauBenchPassKTest(_TauDataCase):
    def test_two_trials_report_pass_k(self):
        from argparse import Namespace
        from unittest.mock import patch

        from pace_agent.cli import cmd_profile
        from pace_agent.rundir import RunDir

        tasks = self.tmp / "tasks.json"
        tasks.write_text(
            json.dumps(
                [
                    {
                        "user_id": "u1",
                        "instruction": "Cancel my order #W1.",
                        "actions": [_CANCEL],
                        "outputs": [],
                    }
                ]
            )
        )
        cfg_path = self.tmp / "run.json"
        cfg_path.write_text(
            json.dumps(
                {
                    "llm": {"endpoint": "http://127.0.0.1:9", "model": "dummy"},
                    "benchmark": {
                        "task_file": str(tasks),
                        "trials": 2,
                        "max_turns": 4,
                    },
                    "parallel": 1,
                    "num_runs": 1,
                    "warmup_runs": 0,
                    "telemetry": "off",
                }
            )
        )
        out = self.tmp / "passk"
        ns = Namespace(
            benchmark="tau_bench_retail",
            agent=None,
            config=str(cfg_path),
            out=str(out),
            query=None,
            characterize_runs=None,
            characterize_strategy=None,
            trace=False,
            otel=False,
            list=False,
        )
        llm = _scripted(
            [
                *_CANCEL_SCRIPT,
                {"content": "I will not cancel it.", "tool_calls": []},
            ],
            replies=["go", "###STOP###", "go", "###STOP###"],
        )
        with (
            patch("pace_agent.profile.profiler._llm", return_value=llm),
            redirect_stdout(io.StringIO()),
            redirect_stderr(io.StringIO()),
        ):
            self.assertEqual(cmd_profile(ns), 0)
        agg = RunDir(out).read_result()["aggregate"]
        self.assertEqual(agg["auto_match_strict"], 1)
        self.assertEqual(agg["n_scored"], 2)
        self.assertAlmostEqual(agg["pass_k"]["1"], 0.5)
        self.assertAlmostEqual(agg["pass_k"]["2"], 0.0)


def _write_airline_db(path: Path):
    (path / "flights.json").write_text("{}")
    (path / "users.json").write_text(json.dumps({"u1": {"name": "Ann"}}))
    (path / "reservations.json").write_text(
        json.dumps(
            {
                "R1": {
                    "reservation_id": "R1",
                    "user_id": "u1",
                    "status": "confirmed",
                    "payment_history": [{"payment_id": "card", "amount": 50}],
                }
            }
        )
    )


class TauAirlineTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        _write_airline_db(self.tmp)
        prev = os.environ.get("PACE_AGENT_TAU_AIRLINE_DATA_DIR")
        os.environ["PACE_AGENT_TAU_AIRLINE_DATA_DIR"] = str(self.tmp)

        def _restore():
            if prev is None:
                os.environ.pop("PACE_AGENT_TAU_AIRLINE_DATA_DIR", None)
            else:
                os.environ["PACE_AGENT_TAU_AIRLINE_DATA_DIR"] = prev

        self.addCleanup(_restore)

    def test_cancel_matches_the_gold_hash(self):
        from pace_agent.benchmarks import tau_bench_airline as airline
        from pace_agent.benchmarks.tau_bench_airline.adapter import (
            TauBenchAirlineAdapter,
        )

        action = {"name": "cancel_reservation", "kwargs": {"reservation_id": "R1"}}
        gold = airline.gold_data_hash([action])
        data = airline.load_data()
        out = airline.apply_action(data, "cancel_reservation", action["kwargs"])
        self.assertIn("cancelled", out)
        self.assertEqual(airline.data_hash(data), gold)
        adapter = TauBenchAirlineAdapter()
        self.assertEqual(adapter.NAME, "tau_bench_airline")
        result = adapter.run(
            _scripted(
                [
                    _tool_call(action),
                    {"content": "Cancelled.", "tool_calls": []},
                ]
            ),
            {"query": "Cancel reservation R1.", "outputs": []},
        )
        self.assertEqual(result["answer"], gold)
        self.assertTrue(result["reached_answer"])

    def test_a_failed_gold_action_is_a_config_error(self):
        from pace_agent.benchmarks import tau_bench_airline as airline

        with self.assertRaises(ConfigError):
            airline.gold_data_hash(
                [
                    {
                        "name": "cancel_reservation",
                        "kwargs": {"reservation_id": "missing"},
                    }
                ]
            )

    def test_bundled_file_is_the_first_twenty_tasks(self):
        text = (
            resources.files("pace_agent.benchmarks.tau_bench_airline")
            .joinpath("data", "tau_airline_tasks_test.json")
            .read_text(encoding="utf-8")
        )
        raw = json.loads(text)
        self.assertEqual(len(raw), 20)
        self.assertIn("instruction", raw[0])
        self.assertIn("actions", raw[0])


if __name__ == "__main__":
    unittest.main()
