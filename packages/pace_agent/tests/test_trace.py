# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""Capture once, re-time anywhere: request capture (trace-generate) and the model + CPU
re-timing of a recorded trace on another platform (trace-replay). Offline throughout."""

import glob
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch

from pace_agent import trace
from pace_agent.config import load_config
from pace_agent.errors import TraceNotReplayable
from pace_agent.llm.client import LLMClient, _ChatApi
from pace_agent.replay import Recorder, Trajectory, codec
from pace_agent.replay.trajectory import _trajectory_from_dict, _trajectory_to_dict
from pace_agent.rundir import RunDir


def _usage(prompt, completion):
    return {
        "prompt": prompt,
        "completion": completion,
        "cached": None,
        "reasoning": None,
    }


class _FakeApi:
    """The chat surface as LLMClient sees it: canned replies with usage."""

    kind = "chat"

    def __init__(self, replies):
        self.replies, self.seen = list(replies), []

    def call(self, messages):
        self.seen.append(messages)
        return self.replies[len(self.seen) - 1], _usage(10 * len(self.seen), 3)


def _client(replies, capture=False):
    c = LLMClient(endpoint="", model="m", max_tokens=64)
    c._api = _FakeApi(replies)
    if capture:
        c.capture_requests()
    return c


def _agent(prompts):
    def run(llm, task):
        return [llm.complete([{"role": "user", "content": p}]) for p in prompts]

    return SimpleNamespace(run=run)


class TestRequestCapture(unittest.TestCase):
    def test_profile_recording_keeps_only_responses(self):
        c = _client(["a", "b"])
        tape = []
        c.record_into(tape)
        c.complete([{"role": "user", "content": "q1"}])
        c.complete([{"role": "user", "content": "q2"}])
        self.assertEqual(tape, ["a", "b"])
        self.assertIsNone(c.requests_for(tape))
        self.assertNotIn("llm_requests", _trajectory_to_dict(Trajectory(llm_tape=tape)))

    def test_captured_requests_align_with_the_tape(self):
        c = _client(["a", "b"], capture=True)
        c.extra_body = {"chat_template_kwargs": {"enable_thinking": False}}
        tape = []
        c.record_into(tape)
        msgs = [{"role": "user", "content": "q1"}]
        c.complete(msgs)
        msgs.append({"role": "assistant", "content": "a"})  # must not leak into the log
        c.complete(msgs + [{"role": "user", "content": "q2"}])
        reqs = c.requests_for(tape)
        self.assertEqual(len(reqs), len(tape))
        self.assertEqual(reqs[0]["messages"], [{"role": "user", "content": "q1"}])
        self.assertEqual(reqs[1]["messages"][-1]["content"], "q2")
        self.assertEqual(reqs[0]["kind"], "complete")
        self.assertEqual(reqs[0]["usage"]["completion"], 3)
        self.assertEqual(reqs[0]["params"]["max_tokens"], 64)
        self.assertEqual(
            reqs[0]["params"]["extra_body"],
            {"chat_template_kwargs": {"enable_thinking": False}},
        )
        self.assertGreaterEqual(reqs[0]["latency_s"], 0.0)

    def test_every_recorded_run_gets_its_own_log(self):
        c = _client(["a", "b", "c"], capture=True)
        first, second = [], []
        c.record_into(first)
        c.complete([{"role": "user", "content": "1"}])
        c.record_into(second)
        c.complete([{"role": "user", "content": "2"}])
        c.complete([{"role": "user", "content": "3"}])
        self.assertEqual(len(c.requests_for(first)), 1)
        self.assertEqual(len(c.requests_for(second)), 2)

    def test_replay_logs_nothing(self):
        c = _client(["a"], capture=True)
        tape = []
        c.record_into(tape)
        c.complete([{"role": "user", "content": "1"}])
        c.replay_from(tape)
        self.assertEqual(c.complete([{"role": "user", "content": "1"}]), "a")
        self.assertEqual(len(c.requests_for(tape)), 1)

    def test_turning_capture_off_does_not_append_to_the_previous_log(self):
        c = _client(["a", "b"], capture=True)
        first, second = [], []
        c.record_into(first)
        c.complete([{"role": "user", "content": "1"}])
        c.capture_requests(False)
        c.record_into(second)
        c.complete([{"role": "user", "content": "2"}])
        self.assertEqual(len(c.requests_for(first)), 1)
        self.assertIsNone(c.requests_for(second))

    def test_recorder_attaches_requests_only_when_captured(self):
        agent = _agent(["x", "y"])
        plain = Recorder().record(agent, _client(["a", "b"]), task={})
        self.assertEqual(plain.llm_requests, [])
        traced = Recorder().record(agent, _client(["a", "b"], capture=True), task={})
        self.assertEqual(
            [r["messages"][0]["content"] for r in traced.llm_requests], ["x", "y"]
        )

    def test_requests_roundtrip_and_legacy_trajectories_load(self):
        req = {"kind": "complete", "messages": [{"role": "user", "content": "q"}]}
        back = codec.loads(codec.dumps(Trajectory(llm_tape=["a"], llm_requests=[req])))
        self.assertEqual(back.llm_requests, [req])
        self.assertEqual(_trajectory_from_dict({"llm_tape": ["a"]}).llm_requests, [])

    def test_config_carries_extra_body_to_the_client(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        path = os.path.join(tmp, "run.json")
        body = {"chat_template_kwargs": {"enable_thinking": False}}
        with open(path, "w") as f:
            json.dump(
                {"llm_backend": {"base_url": "http://x:8000/v1", "extra_body": body}}, f
            )
        cfg = load_config(path)
        self.assertEqual(LLMClient.from_config(cfg.llm).extra_body, body)
        self.assertFalse(cfg.record_llm_requests)


def _chunk(content=None, usage=None):
    delta = SimpleNamespace(content=content, reasoning_content=None, tool_calls=None)
    choices = [] if content is None else [SimpleNamespace(delta=delta)]
    return SimpleNamespace(choices=choices, usage=usage)


def _tool_chunk(index, id=None, name=None, arguments=None):
    fn = SimpleNamespace(name=name, arguments=arguments)
    call = SimpleNamespace(index=index, id=id, function=fn)
    delta = SimpleNamespace(content=None, reasoning_content=None, tool_calls=[call])
    return SimpleNamespace(choices=[SimpleNamespace(delta=delta)], usage=None)


class _ToolStreamCompletions:
    """Streams two tool calls the way OpenAI-compatible servers do: id and name once, the
    arguments in fragments."""

    def __init__(self):
        self.kw = []

    def create(self, **kw):
        self.kw.append(kw)
        usage = SimpleNamespace(
            prompt_tokens=40,
            completion_tokens=9,
            prompt_tokens_details=None,
            completion_tokens_details=None,
        )
        return iter(
            [
                _tool_chunk(0, id="call_1", name="search", arguments='{"q": '),
                _tool_chunk(0, arguments='"x"}'),
                _tool_chunk(1, id="call_2", name="open", arguments="{}"),
                _chunk(usage=usage),
            ]
        )


class _StreamingCompletions:
    def __init__(self, errors=()):
        self.kw, self.errors = [], list(errors)

    def create(self, **kw):
        self.kw.append(kw)
        if self.errors:
            raise self.errors.pop(0)
        usage = SimpleNamespace(
            prompt_tokens=50,
            completion_tokens=2,
            prompt_tokens_details=None,
            completion_tokens_details=None,
        )
        return iter(
            [_chunk("Thought: x\n"), _chunk("Action: ANSWER; 4"), _chunk(usage=usage)]
        )


class _BadRequest(Exception):
    def __init__(self, msg):
        super().__init__(msg)
        self.status_code, self.message = 400, msg


def _chat(completions):
    api = object.__new__(_ChatApi)
    api.client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    api._max_key, api.model, api.temperature = "max_tokens", "m", 0.0
    api.seed, api.max_tokens, api._send_temp = 0, 16, True
    return api


class TestStreamedTiming(unittest.TestCase):
    def test_stream_reports_text_usage_and_first_token_time(self):
        comp = _StreamingCompletions()
        body = {"chat_template_kwargs": {"enable_thinking": False}}
        out = _chat(comp).stream(
            [{"role": "user", "content": "hi"}],
            max_tokens=2,
            min_tokens=2,
            extra_body=body,
        )
        self.assertEqual(out["text"], "Thought: x\nAction: ANSWER; 4")
        self.assertEqual((out["usage"]["prompt"], out["usage"]["completion"]), (50, 2))
        self.assertLessEqual(out["ttft_s"], out["latency_s"])
        kw = comp.kw[0]
        self.assertTrue(kw["stream"])
        self.assertEqual(kw["stream_options"], {"include_usage": True})
        self.assertEqual(kw["max_tokens"], 2)
        self.assertEqual(kw["extra_body"], {**body, "min_tokens": 2})

    def test_stream_drops_params_a_server_rejects(self):
        comp = _StreamingCompletions(
            [
                _BadRequest("unknown field stream_options"),
                _BadRequest("min_tokens is not supported"),
            ]
        )
        out = _chat(comp).stream([{"role": "user", "content": "hi"}], min_tokens=2)
        self.assertEqual(out["usage"]["completion"], 2)
        self.assertNotIn("stream_options", comp.kw[-1])
        self.assertNotIn("extra_body", comp.kw[-1])

    def test_stream_raises_a_cap_below_the_servers_minimum(self):
        comp = _StreamingCompletions(
            [
                _BadRequest(
                    "Invalid 'max_output_tokens': integer below minimum value. "
                    "Expected a value >= 16, but got 12 instead."
                )
            ]
        )
        api = _chat(comp)
        api.stream([{"role": "user", "content": "hi"}], max_tokens=12, min_tokens=11)
        self.assertEqual([kw["max_tokens"] for kw in comp.kw], [12, 16])
        api.stream([{"role": "user", "content": "hi"}], max_tokens=40)
        self.assertEqual(comp.kw[-1]["max_tokens"], 40)

    def test_retime_reuses_the_recorded_sampling_and_template(self):
        comp = _StreamingCompletions()
        c = LLMClient(endpoint="http://x:8000", model="m")
        c._chat_apis[(None, "m")] = _chat(comp)
        req = {
            "messages": [{"role": "user", "content": "q"}],
            "params": {"temperature": 0.3, "seed": 7, "extra_body": {"k": 1}},
        }
        c.retime(req, max_tokens=4)
        kw = comp.kw[0]
        self.assertEqual((kw["temperature"], kw["seed"]), (0.3, 7))
        self.assertEqual(kw["extra_body"], {"k": 1})
        c.extra_body = {"k": 2}  # the platform config wins over the recording
        c.retime(req, max_tokens=4)
        self.assertEqual(comp.kw[-1]["extra_body"], {"k": 2})

    def test_routed_calls_are_recorded_with_their_model_and_target(self):
        class _Chat:
            kind = "chat"

            def call_tools(self, messages, tools, tool_choice):
                return {"content": "ok", "tool_calls": []}, _usage(5, 1)

        c = LLMClient(endpoint="http://x:8000", model="planner-m")
        c.extra_body = {"chat_template_kwargs": {"enable_thinking": False}}
        c.capture_requests()
        c.add_target("local", "http://local:8001/v1")
        c._chat_apis[(None, "planner-m")] = _Chat()
        c._chat_apis[(None, "vl-m")] = _Chat()
        c._chat_apis[("local", "vl-m")] = _Chat()
        tape = []
        c.record_into(tape)
        msgs = [{"role": "user", "content": "q"}]
        c.chat(msgs)
        c.chat(msgs, model="vl-m")
        c.chat(msgs, model="vl-m", target="local")
        plain, other_model, routed = c.requests_for(tape)
        self.assertEqual(plain["params"]["model"], "planner-m")
        self.assertNotIn("target", plain)
        self.assertNotIn("model_override", plain)
        self.assertEqual(other_model["params"]["model"], "vl-m")
        self.assertEqual(other_model["model_override"], "vl-m")
        self.assertEqual(routed["target"], "local")
        self.assertEqual(routed["params"]["model"], "vl-m")
        self.assertIsNone(routed["params"]["extra_body"])  # the planner's, not its own

    def test_retime_sends_a_routed_request_to_its_target(self):
        planner, local = _StreamingCompletions(), _StreamingCompletions()
        c = LLMClient(endpoint="http://x:8000", model="m")
        c.extra_body = {"k": 2}
        c.add_target("local", "http://local:8001/v1")
        c._chat_apis[(None, "m")] = _chat(planner)
        c._chat_apis[("local", "vl-m")] = _chat(local)
        req = {
            "messages": [{"role": "user", "content": "q"}],
            "target": "local",
            "model_override": "vl-m",
            "params": {"temperature": 0.0, "extra_body": None},
        }
        c.retime(req, max_tokens=4)
        self.assertEqual((len(planner.kw), len(local.kw)), (0, 1))
        self.assertNotIn("extra_body", local.kw[0])  # not the planner's template

    def test_retime_rejects_a_target_this_client_lacks(self):
        c = LLMClient(endpoint="http://x:8000", model="m")
        req = {"messages": [], "target": "local", "params": {}}
        with self.assertRaisesRegex(ValueError, "local"):
            c.retime(req)

    def test_replay_rejects_a_split_model_trace_before_any_request(self):
        traj = SimpleNamespace(llm_requests=[{"target": "local"}, {}])
        with self.assertRaisesRegex(TraceNotReplayable, "local"):
            trace._require_routable("task_0", traj, LLMClient("http://x:8000", "m"))
        plat = LLMClient("http://x:8000", "m")
        plat.add_target("local", "http://l:1/v1")
        trace._require_routable("task_0", traj, plat)

    def test_stream_assembles_the_tool_calls_of_a_tool_turn(self):
        comp = _ToolStreamCompletions()
        tools = [{"type": "function", "function": {"name": "search"}}]
        out = _chat(comp).stream(
            [{"role": "user", "content": "q"}], tools=tools, tool_choice="auto"
        )
        self.assertEqual(
            out["tool_calls"],
            [
                {"id": "call_1", "name": "search", "arguments": '{"q": "x"}'},
                {"id": "call_2", "name": "open", "arguments": "{}"},
            ],
        )
        self.assertEqual(out["text"], "")
        self.assertEqual(
            (comp.kw[0]["tools"], comp.kw[0]["tool_choice"]), (tools, "auto")
        )

    def test_retime_without_streaming_sends_the_recorded_tools(self):
        class _NoStream:
            seen = None

            def call_tools(self, messages, tools, tool_choice):
                self.seen = (tools, tool_choice)
                msg = {
                    "content": None,
                    "tool_calls": [{"id": "t", "name": "search", "arguments": "{}"}],
                }
                return msg, _usage(5, 2)

        api = _NoStream()
        c = LLMClient(endpoint="http://x:8000", model="m")
        c._chat_apis[(None, "m")] = api
        tools = [{"type": "function", "function": {"name": "search"}}]
        req = {
            "messages": [{"role": "user", "content": "q"}],
            "tools": tools,
            "tool_choice": "auto",
        }
        out = c.retime(req)
        self.assertEqual(api.seen, (tools, "auto"))
        self.assertEqual(out["tool_calls"][0]["name"], "search")
        self.assertIsNone(out["ttft_s"])


class _FakePlatform:
    """A target endpoint: answers every request with ``text`` (and ``tool_calls``, when
    given) after a fixed TTFT and latency, generating ``out_tokens`` (default: exactly what
    was asked for); with ``report_out=False`` its usage leaves the output token count out, as
    some servers do."""

    model, endpoint, extra_body = "m", "http://gpu-host:8000", None

    def __init__(self, text="a", out_tokens=None, report_out=True, tool_calls=None):
        self.text, self.out_tokens, self.report_out = text, out_tokens, report_out
        self.tool_calls, self.sent = tool_calls, []

    def retime(self, request, max_tokens=None, min_tokens=None):
        self.sent.append((request["messages"], max_tokens, min_tokens))
        out = self.out_tokens or max_tokens
        live = {
            "text": self.text,
            "usage": _usage(100, out if self.report_out else None),
            "ttft_s": 0.1,
            "latency_s": 0.5,
            "chunks": out,
        }
        if self.tool_calls is not None:
            live["tool_calls"] = self.tool_calls
        return live


def _traced(outputs=(5, 9), responses=("a", "b"), llm_s=2.0):
    reqs = [
        {
            "kind": "complete",
            "messages": [{"role": "user", "content": f"step {i}"}],
            "usage": _usage(100, out),
            "latency_s": llm_s,
            "params": {"max_tokens": 64},
        }
        for i, out in enumerate(outputs)
    ]
    return Trajectory(
        llm_tape=list(responses),
        llm_requests=reqs,
        llm_time=llm_s * len(outputs),
        e2e=10.0,
        meta={"task": {"query": "q"}},
    )


# the capture host's page observation of _browser_trace's 3 snapshots: 0.9 s in all
_BASELINE = {"n_snapshots": 3, "naive_ms_median": 300.0, "pace_ms_median": 30.0}


def _observe_ab(naive_ms, pace_ms, n=3):
    """What replay_observe returns for n snapshots at these per-observe medians."""
    return {
        "n_snapshots": n,
        "reps": 10,
        "observe_naive_ms": {"median": naive_ms},
        "observe_pace_ms": {"median": pace_ms},
        "observe_parity_all": True,
    }


def _browser_rep(naive_ms, pace_ms, n=3):
    """A browser-snapshot CPU half replayed at these per-observe medians."""
    return {
        **_observe_ab(naive_ms, pace_ms, n),
        "replay_mode": "browser-snapshot",
        "e2e": {"reference": {"median": 10.0}, "candidate": {"median": 9.0}},
    }


class TestRetime(unittest.TestCase):
    def test_fixed_decode_asks_for_the_recorded_length(self):
        plat = _FakePlatform()
        model = trace.retime_llm(_traced(), plat, decode="fixed")
        # the recorded outputs stopped on their own (5 and 9 < max_tokens 64), so the stop
        # token is still allowed at the recorded position
        self.assertEqual([s[1:] for s in plat.sent], [(5, 4), (9, 8)])
        self.assertEqual(model["n_calls"], 2)
        self.assertAlmostEqual(model["recorded_s"], 4.0)
        self.assertAlmostEqual(model["normalized_s"], 1.0)
        self.assertEqual(
            model["response_match"], {"identical": 1, "n": 2, "unavailable": 0}
        )
        self.assertEqual(model["n_token_mismatch"], 0)

    def test_fixed_decode_of_a_truncated_recording_pins_the_full_length(self):
        traj = _traced(outputs=(64,), responses=("a",))  # ran into max_tokens=64
        plat = _FakePlatform()
        trace.retime_llm(traj, plat, decode="fixed")
        self.assertEqual(plat.sent[0][1:], (64, 64))

    def test_capped_decode_only_caps(self):
        plat = _FakePlatform()
        trace.retime_llm(_traced(), plat, decode="capped")
        self.assertEqual([s[1:] for s in plat.sent], [(5, None), (9, None)])

    def test_agreement_measures_how_far_the_platform_followed_the_recording(self):
        traj = _traced(outputs=(5,), responses=("Thought: x. Action: Click [3]",))
        model = trace.retime_llm(
            traj, _FakePlatform(text="Thought: x. Action: Click [4]")
        )
        self.assertFalse(model["calls"][0]["response_match"])
        self.assertAlmostEqual(model["calls"][0]["response_agreement"], 27 / 29)

    def test_a_shorter_answer_is_projected_to_the_recorded_length(self):
        traj = _traced(outputs=(100,), responses=("a",))
        model = trace.retime_llm(traj, _FakePlatform(out_tokens=40))
        call = model["calls"][0]
        # ttft 0.1 + its own decode rate (0.4 s over 39 tokens) x (100 - 1)
        self.assertAlmostEqual(call["normalized_s"], 0.1 + 0.4 / 39 * 99)
        self.assertEqual(call["normalization"], "projected")
        self.assertEqual(model["n_projected"], 1)
        self.assertTrue(model["valid"])
        self.assertEqual(model["n_token_mismatch"], 1)

    def test_too_few_tokens_leave_the_call_without_a_normalized_time(self):
        traj = _traced(outputs=(100, 9), responses=("a", "b"))
        model = trace.retime_llm(traj, _FakePlatform(out_tokens=1), decode="capped")
        call = model["calls"][0]
        self.assertIsNone(call["normalized_s"])
        self.assertEqual(call["normalization"], "unavailable")
        self.assertIn("too few to measure a decode rate", call["normalization_note"])
        # the task's model time is unknown, not the one-token latency
        self.assertIsNone(model["normalized_s"])
        self.assertIsNone(model["speedup_vs_recorded"])
        self.assertFalse(model["valid"])
        self.assertEqual([u["call"] for u in model["unnormalized"]], [0, 1])

    def test_an_unreported_output_length_is_not_normalized(self):
        model = trace.retime_llm(_traced(), _FakePlatform(report_out=False))
        self.assertIsNone(model["normalized_s"])
        self.assertEqual(
            {c["normalization_note"] for c in model["calls"]},
            {"the server reported no output token count"},
        )
        # the streamed chunk count is kept, but never stands in for the token count
        self.assertEqual(model["calls"][0]["platform"]["chunks"], 5)
        self.assertIsNone(model["calls"][0]["platform"]["completion_tokens"])

    def test_a_recording_without_an_output_length_is_not_normalized(self):
        traj = _traced(outputs=(5,), responses=("a",))
        traj.llm_requests[0]["usage"]["completion"] = None
        model = trace.retime_llm(traj, _FakePlatform(out_tokens=5))
        self.assertEqual(
            model["calls"][0]["normalization_note"],
            "the recording has no output token count",
        )
        self.assertFalse(model["valid"])

    def test_an_unnormalized_model_time_leaves_no_end_to_end(self):
        traj = _traced()
        model = trace.retime_llm(traj, _FakePlatform(out_tokens=1), decode="capped")
        e2e = trace.compose_e2e(traj, model)
        for key in ("llm_s", "reference_s", "candidate_s", "model_share", "speedup"):
            self.assertIsNone(e2e[key], key)
        self.assertFalse(e2e["valid"])
        self.assertIn("2 of 2 model call(s)", e2e["invalid_reason"])
        self.assertEqual(e2e["recorded_s"], 10.0)  # the recording is still reported

    def test_a_diverged_cpu_replay_leaves_no_end_to_end(self):
        # the reference replay never finished: no e2e, failed contract. Falling back to the
        # capture's traj.e2e would report a successful measurement on this host.
        traj = _traced()
        model = trace.retime_llm(traj, _FakePlatform())
        cpu = {
            "replay_mode": "deterministic",
            "valid": False,
            "invalid_reason": "replay diverged from the recorded trajectory: expected x, got y",
            "replay_contract": {
                "mode": "op-replay",
                "valid": False,
                "divergence": "expected x, got y",
            },
        }
        e2e = trace.compose_e2e(traj, model, cpu)
        self.assertFalse(e2e["valid"])
        self.assertEqual(e2e["llm_s"], 1.0)  # the model half still timed
        for key in (
            "reference_s",
            "candidate_s",
            "breakdown_s",
            "model_share",
            "speedup",
        ):
            self.assertIsNone(e2e[key], key)
        self.assertIn("diverged", e2e["invalid_reason"])
        self.assertEqual(e2e["recorded_s"], 10.0)

    def test_zero_candidate_coverage_still_reports_the_reference(self):
        traj = _traced()
        model = trace.retime_llm(traj, _FakePlatform())
        cpu = {
            "replay_mode": "deterministic",
            "valid": False,
            "invalid_reason": "zero candidate coverage for impl 'pace'",
            "replay_contract": {"mode": "op-replay", "valid": True},
            "e2e": {"reference": {"median": 10.0}, "candidate": {"median": 10.0}},
        }
        e2e = trace.compose_e2e(traj, model, cpu)
        self.assertTrue(e2e["valid"])
        self.assertAlmostEqual(e2e["reference_s"], 7.0)
        self.assertIsNone(e2e["candidate_s"])

    def test_e2e_swaps_the_recorded_model_time_for_the_platforms(self):
        traj = _traced()
        e2e = trace.compose_e2e(traj, trace.retime_llm(traj, _FakePlatform()))
        self.assertAlmostEqual(e2e["reference_s"], 10.0 - 4.0 + 1.0)
        self.assertEqual(e2e["breakdown_s"], {"llm_model": 1.0, "non_model": 6.0})
        self.assertIsNone(e2e["candidate_s"])

    def test_e2e_keeps_the_replayed_cpu_breakdown(self):
        traj = _traced()
        model = trace.retime_llm(traj, _FakePlatform())
        cpu = {
            "replay_mode": "browser-snapshot",
            "observe_parity_all": True,
            "e2e": {
                "reference": {"median": 10.0},
                "candidate": {"median": 8.0},
                "breakdown_s": {
                    "llm_model": 4.0,
                    "observe_naive": 2.5,
                    "observe_pace": 0.5,
                    "other_browser": 3.5,
                },
            },
        }
        e2e = trace.compose_e2e(traj, model, cpu)
        self.assertAlmostEqual(e2e["reference_s"], 7.0)
        self.assertAlmostEqual(e2e["candidate_s"], 5.0)
        self.assertEqual(e2e["breakdown_s"]["llm_model"], 1.0)
        self.assertEqual(e2e["breakdown_s"]["observe_naive"], 2.5)
        self.assertAlmostEqual(e2e["speedup"], 1.4)
        cpu["observe_parity_all"] = False  # a changed output never claims a speedup
        self.assertIsNone(trace.compose_e2e(traj, model, cpu)["candidate_s"])
        # without the capture host's observation baseline, the replay says it kept that cost
        basis = trace.compose_e2e(traj, model, cpu)["basis"]
        self.assertEqual(basis["observe"], "capture host")

    def test_a_slower_host_observation_raises_the_end_to_end(self):
        # recorded: 10 s end to end, 4 s model, so 6 s non-model, of which the capture host's
        # page observation (3 snapshots x 300 ms) is 0.9 s and other browser work 5.1 s
        traj = _traced()
        model = trace.retime_llm(traj, _FakePlatform())  # 1.0 s on this platform
        slow = trace.compose_e2e(traj, model, _browser_rep(600.0, 60.0), _BASELINE)
        self.assertAlmostEqual(slow["reference_s"], 1.0 + 1.8 + 5.1)
        self.assertAlmostEqual(slow["candidate_s"], 1.0 + 0.18 + 5.1)
        expected = {
            "llm_model": 1.0,
            "observe_naive": 1.8,
            "observe_pace": 0.18,
            "other_browser": 5.1,
        }
        self.assertEqual(slow["breakdown_s"].keys(), expected.keys())
        for part, seconds in expected.items():
            self.assertAlmostEqual(slow["breakdown_s"][part], seconds, msg=part)
        self.assertEqual(slow["basis"]["observe"], "this host")
        self.assertIn("other_browser", slow["basis"]["estimates"])
        same = trace.compose_e2e(traj, model, _browser_rep(300.0, 30.0), _BASELINE)
        self.assertAlmostEqual(same["reference_s"], 7.0)  # same host: the recorded 6 s
        self.assertGreater(slow["reference_s"], same["reference_s"])
        self.assertGreater(slow["candidate_s"], same["candidate_s"])

    def _tool_turn(self):
        """One recorded tool-calling turn: no content, one search call."""
        req = {
            "kind": "chat",
            "messages": [{"role": "user", "content": "find it"}],
            "tools": [{"type": "function", "function": {"name": "search"}}],
            "tool_choice": "auto",
            "usage": _usage(100, 12),
            "latency_s": 1.0,
            "params": {"max_tokens": 64},
        }
        recorded = {
            "content": None,
            "tool_calls": [
                {"id": "call_rec", "name": "search", "arguments": '{"q": "x", "k": 3}'}
            ],
        }
        return Trajectory(
            llm_tape=[recorded], llm_requests=[req], llm_time=1.0, e2e=2.0
        )

    def _replay_tool_turn(self, tool_calls):
        model = trace.retime_llm(
            self._tool_turn(), _FakePlatform(text="", tool_calls=tool_calls)
        )
        return model["calls"][0], model

    def test_a_tool_call_matches_on_name_and_arguments_not_on_its_id(self):
        call, _ = self._replay_tool_turn(
            [
                {
                    "id": "chatcmpl-tool-99",
                    "name": "search",
                    "arguments": '{"k":3,"q":"x"}',
                }
            ]
        )
        self.assertTrue(call["response_match"])
        self.assertEqual(
            call["platform_response_digest"], call["recorded_response_digest"]
        )

    def test_a_different_tool_or_argument_is_a_different_response(self):
        for calls in (
            [{"id": "a", "name": "browse", "arguments": '{"q": "x", "k": 3}'}],
            [{"id": "a", "name": "search", "arguments": '{"q": "y", "k": 3}'}],
            [],
        ):
            call, _ = self._replay_tool_turn(calls)
            self.assertFalse(call["response_match"], calls)
            self.assertNotEqual(
                call["platform_response_digest"], call["recorded_response_digest"]
            )

    def test_tool_calls_the_platform_did_not_return_are_not_comparable(self):
        call, model = self._replay_tool_turn(None)
        self.assertIsNone(call["response_match"])
        self.assertIsNone(call["platform_response_digest"])
        self.assertIsNone(call["response_agreement"])
        self.assertEqual(
            model["response_match"], {"identical": 0, "n": 1, "unavailable": 1}
        )

    def test_workload_digest_ignores_the_platform_and_tracks_the_requests(self):
        a, b = _traced(), _traced()
        self.assertEqual(trace.workload_digest(a), trace.workload_digest(b))
        b.llm_requests[1]["messages"][0]["content"] = "something else"
        self.assertNotEqual(trace.workload_digest(a), trace.workload_digest(b))


class TestTraceReplay(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)
        path = os.path.join(self.tmp, "platform.json")
        with open(path, "w") as f:
            json.dump({"llm": {"endpoint": "http://gpu-host:8000", "model": "m"}}, f)
        self.cfg = load_config(path)

    def _trace_dir(self, traj):
        d = os.path.join(self.tmp, "trace")
        os.makedirs(d, exist_ok=True)
        traj.save(d)
        RunDir(d).write_result({"cmd": "profile", "agent": "a", "query": "q"})
        return d

    def _agent_file(
        self, name="my_agent.py", src="def run(llm, task):\n    return None\n"
    ):
        checkout = os.path.join(self.tmp, "checkout")
        os.makedirs(checkout, exist_ok=True)
        path = os.path.join(checkout, name)
        with open(path, "w") as f:
            f.write(src)
        return path

    def _gone(self):
        """An op-replayed trace whose file agent was recorded at a path this host lacks."""
        traj = _traced()
        traj.meta["agent"] = os.path.join(self.tmp, "capture-host", "agent.py")
        return traj

    def _browser_trace(self):
        traj = _traced()
        traj.meta.update(
            replay_mode="browser-snapshot", snapshots=["<html>1</html>"] * 3
        )
        return traj

    def test_trace_generate_times_the_capture_observation_into_the_manifest(self):
        d = self._trace_dir(self._browser_trace())
        with patch(
            "pace_agent.replay.browser_snapshot.replay_observe",
            return_value=_observe_ab(300.0, 30.0),
        ) as observe:
            baselines = trace.measure_capture_observation(d)
        self.assertEqual(observe.call_args.kwargs["reps"], trace.CAPTURE_OBSERVE_REPS)
        trace.write_manifest(d, capture_observe=baselines)
        rewritten = trace.write_manifest(d)  # a later rewrite keeps the baseline
        self.assertEqual(
            rewritten["tasks"][0]["capture_observe"],
            {
                "n_snapshots": 3,
                "reps": 10,
                "naive_ms_median": 300.0,
                "pace_ms_median": 30.0,
                "parity_all": True,
            },
        )

    def test_a_tool_trace_has_no_observation_to_time(self):
        d = self._trace_dir(_traced())
        with patch("pace_agent.replay.browser_snapshot.replay_observe") as observe:
            self.assertEqual(trace.measure_capture_observation(d), {})
        observe.assert_not_called()

    def test_replay_substitutes_this_hosts_observation_for_the_captured_one(self):
        d = self._trace_dir(self._browser_trace())
        trace.write_manifest(d, capture_observe={"trace": _BASELINE})
        with (
            patch.object(LLMClient, "from_config", return_value=_FakePlatform()),
            patch.object(trace, "_cpu_replay", return_value=_browser_rep(600.0, 60.0)),
        ):
            r = trace.replay(d, self.cfg, warmup=0)
        self.assertAlmostEqual(r["aggregate"]["e2e_reference_s"], 1.0 + 1.8 + 5.1)
        with open(os.path.join(d, "report.md")) as f:
            self.assertIn("other browser work recorded on the capture host", f.read())

    def test_a_missing_agent_fails_before_any_model_request(self):
        d = self._trace_dir(self._gone())
        with patch.object(LLMClient, "from_config") as from_config:
            with self.assertRaises(TraceNotReplayable) as e:
                trace.replay(d, self.cfg, cpu=True)
        from_config.assert_not_called()  # no client: no warm-up, no recorded request sent
        self.assertIn("--agent", str(e.exception))
        self.assertIn("--no-cpu", str(e.exception))

    def test_the_model_half_alone_does_not_need_the_agent(self):
        d = self._trace_dir(self._gone())
        with patch.object(LLMClient, "from_config", return_value=_FakePlatform()):
            r = trace.replay(d, self.cfg, cpu=False, warmup=0)
        self.assertTrue(r["aggregate"]["valid"])

    def test_a_file_agent_travels_with_the_trace(self):
        src = self._agent_file()
        traj = _traced()
        traj.meta["agent"] = src
        d = self._trace_dir(traj)
        m = trace.write_manifest(d)
        self.assertEqual(m["agent_copies"], {src: os.path.join("agent", "my_agent.py")})
        os.remove(src)  # replayed on a host without the capture's checkout
        self.assertEqual(
            trace.resolve_agent(traj, d), os.path.join(d, "agent", "my_agent.py")
        )

    def test_agent_points_the_cpu_half_at_this_hosts_copy(self):
        traj = self._gone()
        d = self._trace_dir(traj)
        here = self._agent_file("moved_agent.py")
        self.assertEqual(trace.resolve_agent(traj, d, override=here), here)
        module = "pace_agent.examples.basic_example"
        self.assertEqual(trace.resolve_agent(traj, d, override=module), module)
        with self.assertRaises(TraceNotReplayable):
            trace.resolve_agent(traj, d, override="no_such_module_for_pace_agent_tests")

    def test_a_moved_op_replayed_trace_replays_its_cpu_half_from_the_carried_agent(
        self,
    ):
        from pace_agent.profile.profiler import import_agent

        src = self._agent_file(
            "tool_agent_x.py",
            "from pace_agent import get_tool\n"
            "def run(llm, task):\n"
            "    op = get_tool('vector_search')\n"
            "    args, kw = op.bench_inputs({'N': 200, 'dim': 16, 'top_k': 5})\n"
            "    op.run('naive', *args, **kw)\n"
            "    return llm.complete([{'role': 'user', 'content': 'hi'}])\n",
        )
        traj = Recorder().record(
            import_agent(src), _client(["a"], capture=True), agent_path=src, task={}
        )
        d = self._trace_dir(traj)
        trace.write_manifest(d)
        os.remove(src)  # the capture host's checkout is not on the replay host
        with patch.object(LLMClient, "from_config", return_value=_FakePlatform()):
            r = trace.replay(d, self.cfg, num_runs=1, impl="optimized", warmup=0)
        task = r["tasks"][0]
        self.assertEqual(task["agent"], os.path.join(d, "agent", "tool_agent_x.py"))
        self.assertTrue(task["cpu"]["replay_contract"]["validated"])
        self.assertTrue(task["cpu"]["replay_contract"]["source_match"])
        self.assertTrue(r["aggregate"]["valid"])

    def test_an_agent_that_does_not_import_is_rejected_up_front(self):
        broken = self._agent_file(
            "broken_agent.py", "import not_installed_anywhere_xyz\n"
        )
        traj = _traced()
        traj.meta["agent"] = broken
        d = self._trace_dir(traj)
        with self.assertRaises(TraceNotReplayable) as e:
            trace.resolve_agent(traj, d)
        self.assertIn("does not import on this host", str(e.exception))

    def test_replay_writes_a_platform_report_and_a_report_row(self):
        d = self._trace_dir(_traced())
        trace.write_manifest(d)
        with patch.object(LLMClient, "from_config", return_value=_FakePlatform()):
            first = trace.replay(d, self.cfg, platform="mi300x", cpu=False)
            again = trace.replay(d, self.cfg, platform="mi300x", cpu=False, warmup=0)
        self.assertEqual(first["platform"]["label"], "mi300x")
        self.assertAlmostEqual(first["aggregate"]["llm_platform_s"], 1.0)
        self.assertEqual(
            first["aggregate"]["workload_digest"], again["aggregate"]["workload_digest"]
        )
        self.assertTrue(glob.glob(os.path.join(d, "replay_mi300x_*.json")))
        with open(os.path.join(d, "report.md")) as f:
            md = f.read()
        self.assertIn("Platform replays", md)
        self.assertIn("ran workload", md)

    def test_two_replays_in_the_same_second_write_two_files(self):
        d = self._trace_dir(_traced())
        trace.write_manifest(d)
        with (
            patch.object(LLMClient, "from_config", return_value=_FakePlatform()),
            patch("pace_agent.trace.time.strftime", return_value="20261125_120000"),
        ):
            first = trace.replay(d, self.cfg, platform="mi300x", cpu=False, warmup=0)
            again = trace.replay(d, self.cfg, platform="mi300x", cpu=False, warmup=0)
        self.assertNotEqual(first["path"], again["path"])
        self.assertTrue(os.path.isfile(first["path"]))
        self.assertTrue(os.path.isfile(again["path"]))
        with open(os.path.join(d, "report.md")) as f:
            self.assertEqual(f.read().count("| mi300x |"), 2)

    def test_a_profile_recording_is_rejected_with_the_fix(self):
        d = self._trace_dir(Trajectory(llm_tape=["a"], e2e=1.0))
        with self.assertRaises(TraceNotReplayable) as e:
            trace.replay(d, self.cfg, cpu=False)
        self.assertIn("trace-generate", str(e.exception))

    def test_a_replay_without_normalized_times_is_reported_invalid(self):
        d = self._trace_dir(_traced())
        cfg_path = os.path.join(self.tmp, "platform.json")
        args = SimpleNamespace(
            trace_dir=d,
            config=cfg_path,
            platform="short",
            num_runs=1,
            impl="pace",
            decode="capped",
            no_cpu=True,
            warmup=0,
            agent=None,
        )
        from pace_agent.cli import cmd_trace_replay

        short = _FakePlatform(out_tokens=1)
        with patch.object(LLMClient, "from_config", return_value=short):
            self.assertEqual(cmd_trace_replay(args), 1)
        (path,) = glob.glob(os.path.join(d, "replay_short_*.json"))
        with open(path) as f:
            agg = json.load(f)["aggregate"]
        self.assertFalse(agg["valid"])
        for key in (
            "llm_platform_s",
            "e2e_reference_s",
            "e2e_candidate_s",
            "model_share",
        ):
            self.assertIsNone(agg[key], key)
        self.assertIn("too few to measure a decode rate", agg["invalid_reason"])
        with open(os.path.join(d, "report.md")) as f:
            md = f.read()
        self.assertIn("short **(invalid)**", md)
        self.assertIn("its model and end-to-end times are not reported", md)

    def test_a_diverged_cpu_replay_is_reported_invalid(self):
        d = self._trace_dir(_traced())
        cfg_path = os.path.join(self.tmp, "platform.json")
        args = SimpleNamespace(
            trace_dir=d,
            config=cfg_path,
            platform="diverged",
            num_runs=1,
            impl="pace",
            decode="fixed",
            no_cpu=False,
            warmup=0,
            agent=None,
        )
        cpu = {
            "replay_mode": "deterministic",
            "valid": False,
            "invalid_reason": "replay diverged from the recorded trajectory: expected x, got y",
            "replay_contract": {
                "mode": "op-replay",
                "valid": False,
                "divergence": "expected x, got y",
            },
        }
        from pace_agent.cli import cmd_trace_replay

        with (
            patch.object(LLMClient, "from_config", return_value=_FakePlatform()),
            patch.object(trace, "_needs_agent", return_value=False),
            patch.object(trace, "_cpu_replay", return_value=cpu),
        ):
            self.assertEqual(cmd_trace_replay(args), 1)
        (path,) = glob.glob(os.path.join(d, "replay_diverged_*.json"))
        with open(path) as f:
            agg = json.load(f)["aggregate"]
        self.assertFalse(agg["valid"])
        for key in (
            "llm_platform_s",
            "e2e_reference_s",
            "e2e_candidate_s",
            "model_share",
        ):
            self.assertIsNone(agg[key], key)
        self.assertIn("diverged", agg["invalid_reason"])
        with open(os.path.join(d, "report.md")) as f:
            md = f.read()
        self.assertIn("diverged **(invalid)**", md)

    def test_manifest_says_whether_the_trace_is_replayable(self):
        d = self._trace_dir(_traced())
        m = trace.write_manifest(d)
        self.assertTrue(m["replayable"])
        self.assertEqual(m["tasks"][0]["llm_requests"], 2)
        with patch.object(LLMClient, "from_config", return_value=_FakePlatform()):
            r = trace.replay(d, self.cfg, cpu=False, warmup=0)
        # the digest a replay prints is the one the manifest promised
        self.assertEqual(r["aggregate"]["workload_digest"], m["workload_digest"])

    def test_the_tool_paths_reach_the_cpu_half(self):
        d = self._trace_dir(_traced())
        seen = []

        def handler(traj, run_dir, opts):
            seen.append(dict(opts))
            return {
                "replay_mode": "deterministic",
                "valid": True,
                "replay_contract": {"valid": True},
                "e2e": {"reference": {"median": 10.0}, "candidate": {"median": 9.0}},
            }

        with (
            patch.object(LLMClient, "from_config", return_value=_FakePlatform()),
            patch.object(trace, "_needs_agent", return_value=False),
            patch.object(trace, "get_replay_mode", return_value=handler),
        ):
            old = trace.replay(d, self.cfg, warmup=0, num_runs=2)
            trace.replay(d, self.cfg, warmup=0, num_runs=2, tools_replay="both")
            off = trace.replay(
                d,
                self.cfg,
                warmup=0,
                num_runs=2,
                tools_replay="naive",
                optimized_tools=False,
            )
        # a call without the new options hands the replay mode what it always did
        self.assertEqual(set(seen[0]), {"impl", "num_runs", "label"})
        self.assertEqual(seen[1]["replay"], "both")
        self.assertEqual(
            (seen[2]["replay"], seen[2]["optimized_tools"]), ("naive", False)
        )
        self.assertEqual((old["scope"], old["optimized_tools"]), ("llm,tools", True))
        self.assertIs(off["optimized_tools"], False)

    def test_the_sandbox_reaches_the_cpu_half(self):
        d = self._trace_dir(_traced())
        seen = []

        def handler(traj, run_dir, opts):
            seen.append(dict(opts))
            return {
                "replay_mode": "deterministic",
                "valid": True,
                "replay_contract": {"valid": True},
                "e2e": {"reference": {"median": 10.0}, "candidate": None},
                "sandbox": {"rerun": True, "recorded_s": 1.0},
            }

        with (
            patch.object(LLMClient, "from_config", return_value=_FakePlatform()),
            patch.object(trace, "_needs_agent", return_value=False),
            patch.object(trace, "get_replay_mode", return_value=handler),
        ):
            on = trace.replay(d, self.cfg, warmup=0, num_runs=2, sandbox=True)
            off = trace.replay(
                d, self.cfg, warmup=0, num_runs=2, optimized_tools=False, sandbox=True
            )
        self.assertTrue(seen[0]["sandbox"])
        self.assertEqual(on["scope"], "llm,tools,sandbox")
        self.assertEqual(off["scope"], "llm,sandbox")
        note = on["tasks"][0]["e2e"]["basis"]["note"]
        self.assertIn("sandbox calls, run again on this host", note)

    def test_a_failed_sandbox_rerun_leaves_no_end_to_end(self):
        d = self._trace_dir(_traced())

        def handler(traj, run_dir, opts):
            return {
                "replay_mode": "deterministic",
                "valid": False,
                "invalid_reason": "a sandbox call failed when run again (boom)",
                "replay_contract": {"valid": True},
                "e2e": {"reference": {"median": 1.0}, "candidate": None},
                "sandbox": {"rerun": True, "recorded_s": 1.0, "error": "boom"},
            }

        with (
            patch.object(LLMClient, "from_config", return_value=_FakePlatform()),
            patch.object(trace, "_needs_agent", return_value=False),
            patch.object(trace, "get_replay_mode", return_value=handler),
        ):
            r = trace.replay(d, self.cfg, warmup=0, num_runs=1, sandbox=True)
        e2e = r["tasks"][0]["e2e"]
        self.assertFalse(e2e["valid"])
        self.assertIsNone(e2e["reference_s"])
        self.assertIn("sandbox call failed", e2e["invalid_reason"])
        self.assertFalse(r["aggregate"]["valid"])

    def test_a_browser_cpu_half_keeps_the_recorded_sandbox_time(self):
        traj = Trajectory(meta={"snapshots": ["<html></html>"]})
        seen = []

        def handler(traj, run_dir, opts):
            seen.append(opts)
            return {"replay_mode": "browser-snapshot"}

        buf = io.StringIO()
        with (
            patch.object(trace, "get_replay_mode", return_value=handler),
            redirect_stderr(buf),
            redirect_stdout(buf),
        ):
            trace._cpu_replay(traj, "", "pace", 1, None, sandbox=True)
        self.assertIn("keeps the recorded sandbox time", buf.getvalue())

    def test_the_model_half_alone_records_its_scope(self):
        d = self._trace_dir(_traced())
        with patch.object(LLMClient, "from_config", return_value=_FakePlatform()):
            r = trace.replay(d, self.cfg, cpu=False, warmup=0)
        self.assertEqual(r["scope"], "llm")
        self.assertIsNone(r["optimized_tools"])

    def test_the_original_tools_alone_give_a_reference_and_no_candidate(self):
        d = self._trace_dir(_traced())
        baseline = {
            "replay_mode": "deterministic",
            "optimized_tools": False,
            "valid": True,
            "replay_contract": {"valid": True},
            "e2e": {"reference": {"median": 10.0}, "candidate": None, "speedup": None},
        }
        with (
            patch.object(LLMClient, "from_config", return_value=_FakePlatform()),
            patch.object(trace, "_needs_agent", return_value=False),
            patch.object(trace, "_cpu_replay", return_value=baseline),
        ):
            r = trace.replay(
                d, self.cfg, warmup=0, tools_replay="naive", optimized_tools=False
            )
        agg = r["aggregate"]
        self.assertTrue(agg["valid"])
        # the platform's model time (2 calls at 0.5 s) replaces the recorded 4 s
        self.assertAlmostEqual(agg["e2e_reference_s"], 10.0 - 4.0 + 1.0)
        self.assertIsNone(agg["e2e_candidate_s"])
        # the report tells a candidate that was not asked for from one that failed
        with open(os.path.join(d, "report.md")) as f:
            self.assertIn("| 7.0 | off |", f.read())

    def test_a_sandbox_replay_shows_in_the_platform_table(self):
        d = self._trace_dir(_traced())
        rep = {
            "replay_mode": "deterministic",
            "optimized_tools": False,
            "valid": True,
            "replay_contract": {"valid": True},
            "e2e": {"reference": {"median": 10.0}, "candidate": None, "speedup": None},
            "sandbox": {
                "rerun": True,
                "recorded_s": 2.0,
                "calls": 1,
                "replayed_s": {"median": 1.5},
                "reproduced": 3,
                "compared": 3,
            },
        }
        with (
            patch.object(LLMClient, "from_config", return_value=_FakePlatform()),
            patch.object(trace, "_needs_agent", return_value=False),
            patch.object(trace, "_cpu_replay", return_value=rep),
        ):
            r = trace.replay(
                d,
                self.cfg,
                warmup=0,
                tools_replay="naive",
                optimized_tools=False,
                sandbox=True,
            )
        self.assertEqual(r["sandbox"]["reproduced"], 3)
        with open(os.path.join(d, "report.md")) as f:
            md = f.read()
        self.assertIn("| 7.0 | off | 1.5 |", md)
        self.assertIn("1 sandbox call(s) run again: recorded 2.00s -> 1.50s here", md)

    def test_a_model_only_replay_says_the_sandbox_time_was_kept(self):
        traj = _traced()
        traj.shim_buckets = {"sandbox": 0.5}
        d = self._trace_dir(traj)
        with patch.object(LLMClient, "from_config", return_value=_FakePlatform()):
            r = trace.replay(d, self.cfg, cpu=False, warmup=0)
        self.assertEqual(r["sandbox"], {"rerun": False, "recorded_s": 0.5})
        with open(os.path.join(d, "report.md")) as f:
            self.assertIn("| - | recorded |", f.read())

    def test_contradictory_tool_paths_fail_before_any_model_request(self):
        from pace_agent.errors import ConfigError

        d = self._trace_dir(_traced())
        with patch.object(LLMClient, "from_config") as from_config:
            with self.assertRaises(ConfigError):
                trace.replay(d, self.cfg, tools_replay="both", optimized_tools=False)
        from_config.assert_not_called()

    def test_a_browser_trace_with_the_tools_off_claims_no_candidate(self):
        d = self._trace_dir(self._browser_trace())
        trace.write_manifest(d, capture_observe={"trace": _BASELINE})
        rep = {
            "replay_mode": "browser-snapshot",
            "optimized_tools": False,
            "n_snapshots": 3,
            "observe_naive_ms": {"median": 600.0},
            "observe_pace_ms": None,
            "observe_parity_all": None,
            "e2e": {"reference": {"median": 10.0}, "candidate": None},
        }
        with (
            patch.object(LLMClient, "from_config", return_value=_FakePlatform()),
            patch.object(trace, "_cpu_replay", return_value=rep),
        ):
            r = trace.replay(d, self.cfg, warmup=0, optimized_tools=False)
        agg = r["aggregate"]
        self.assertTrue(agg["valid"])
        self.assertAlmostEqual(agg["e2e_reference_s"], 1.0 + 1.8 + 5.1)
        self.assertIsNone(agg["e2e_candidate_s"])


def _cli(*argv):
    return subprocess.run(
        [sys.executable, "-m", "pace_agent.cli", *argv], capture_output=True, text=True
    )


class TestTraceCli(unittest.TestCase):
    def test_a_capture_that_recorded_nothing_writes_no_manifest(self):
        from pace_agent import cli

        out = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, out)
        args = SimpleNamespace(agent="a.py", config="run.json", out=out)
        with patch.object(cli, "cmd_profile", return_value=9):  # every live run failed
            self.assertEqual(cli.cmd_trace_generate(args), 9)
        self.assertFalse(os.path.exists(os.path.join(out, trace.MANIFEST)))

    def test_trace_commands_need_their_inputs(self):
        self.assertEqual(_cli("trace-generate").returncode, 2)
        proc = _cli("trace-replay", "somewhere")
        self.assertEqual(proc.returncode, 2)
        self.assertIn("requires --config", proc.stdout)


if __name__ == "__main__":
    unittest.main()
