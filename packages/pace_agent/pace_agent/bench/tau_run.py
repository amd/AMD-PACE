# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************
#
# Copyright (c) 2024 Sierra
#
# The customer prompt below is the TAU-Bench user-simulator text from
# https://github.com/sierra-research/tau-bench (MIT). The full license is in
# packages/pace_agent/TAU-BENCH-LICENSE.

"""One TAU-Bench episode: an LLM customer, one tool call at a time, database-hash reward.

The customer prompt is the published user-simulator text, including its spelling, so the
customer model sees the same instructions as upstream. The agent sees the retail or airline
policy and the customer's turns. The hidden instruction stays in the customer prompt.
"""

from __future__ import annotations

import contextvars
import json
import os
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Callable

from pace_agent.bench.adapter import BaseAdapter
from pace_agent.bench.tau_state import outputs_satisfied
from pace_agent.llm.client import sampling
from pace_agent.tracing.session import traced_tool
from pace_agent.watchdog import beat

# Published prompt. "satisified" is upstream's spelling; do not correct it.
_USER_PROMPT = """You are a user interacting with an agent.{instruction}
Rules:
- Just generate one line at a time to simulate the user's message.
- Do not give away all the instruction at once. Only provide the information that is necessary for the current step.
- Do not hallucinate information that is not provided in the instruction. For example, if the agent asks for the order id but it is not mentioned in the instruction, do not make up an order id, just say you do not remember or have it.
- If the instruction goal is satisified, generate '###STOP###' as a standalone message without anything else to end the conversation.
- Do not repeat the exact instruction in the conversation. Instead, use your own words to convey the same information.
- Try to make the conversation as natural as possible, and stick to the personalities in the instruction."""

_STOP = "###STOP###"
_GREETING = "Hi! How can I help you today?"
_MAX_TURNS_ENV = "PACE_AGENT_TAU_MAX_TURNS"
_DEFAULT_MAX_TURNS = 30
_DEFAULT_USER_TEMPERATURE = 1.0
# Far enough from any trial index that a customer seed never equals an agent seed.
_USER_SEED_GAP = 1_000_003
_SCORING = {"gold_key": "expected", "method": "hash"}


@dataclass(frozen=True)
class TauSpec:
    """What one domain (retail or airline) contributes to the shared episode."""

    prefix: str
    package: str
    bundled: str
    wiki: str
    schemas: list
    terminate: frozenset
    load_data: Callable
    gold: Callable
    invoke: Callable
    episode: contextvars.ContextVar
    data_hash: Callable


def _parse_args(raw):
    if isinstance(raw, dict):
        return raw
    try:
        parsed = json.loads(raw or "{}")
    except (ValueError, TypeError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _bounded_turns(raw, default):
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return default
    try:
        return max(1, int(raw))
    except (TypeError, ValueError):
        return default


def _max_turns(task):
    raw = task.get("max_turns")
    if raw is None:
        raw = os.environ.get(_MAX_TURNS_ENV)
    return _bounded_turns(raw, _DEFAULT_MAX_TURNS)


def _int_option(block, key, name, *, minimum, default=None):
    from pace_agent.errors import ConfigError

    if key not in block or block[key] is None:
        return default
    raw = block[key]
    try:
        value = int(raw)
    except (TypeError, ValueError):
        raise ConfigError(f"{name}.{key} must be an integer, got {raw!r}") from None
    if value < minimum:
        raise ConfigError(f"{name}.{key} must be >= {minimum}, got {value}")
    return value


def _user_model(block, name):
    from pace_agent.errors import ConfigError

    raw = block.get("user_model")
    if raw is None or raw == "":
        return None
    if not isinstance(raw, str):
        raise ConfigError(f"{name}.user_model must be a string, got {raw!r}")
    return raw


def _user_temperature(block, name):
    from pace_agent.errors import ConfigError

    if "user_temperature" not in block or block["user_temperature"] is None:
        return _DEFAULT_USER_TEMPERATURE
    raw = block["user_temperature"]
    try:
        value = float(raw)
    except (TypeError, ValueError):
        raise ConfigError(
            f"{name}.user_temperature must be a number, got {raw!r}"
        ) from None
    if value < 0:
        raise ConfigError(f"{name}.user_temperature must be >= 0, got {value}")
    return value


def trial_seeds(base, trial) -> tuple[int, int]:
    """Agent and customer seeds for one trial. They differ, and so do trials."""
    agent = int(base or 0) + int(trial or 0)
    return agent, agent + _USER_SEED_GAP


def _read_tasks(block, spec: TauSpec):
    from pace_agent.errors import ConfigError

    path = block.get("task_file")
    if path:
        file = Path(path).expanduser()
        if not file.is_file():
            raise ConfigError(
                f"TAU-Bench task file not found: {file}. Set "
                "benchmark.task_file, or omit it to use the bundled test split."
            )
        text = file.read_text(encoding="utf-8")
        where = str(file)
    else:
        text = (
            resources.files(spec.package)
            .joinpath("data", spec.bundled)
            .read_text(encoding="utf-8")
        )
        where = spec.bundled
    try:
        raw = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ConfigError(
            f"TAU-Bench task file {where} is not valid JSON: {exc}"
        ) from exc
    if not isinstance(raw, list):
        raise ConfigError(f"TAU-Bench task file {where} must be a JSON list.")
    return raw


def _repeat(base: dict, trials: int) -> list[dict]:
    rows = []
    task_id = base["task_id"]
    for trial in range(trials):
        row = dict(base)
        row["outputs"] = list(base.get("outputs") or [])
        row["trial"] = trial
        if trials > 1:
            row["id"] = f"{task_id}_t{trial}"
        elif not row.get("id"):
            row["id"] = task_id
        rows.append(row)
    return rows


def expand_tasks(block, spec: TauSpec):
    """Load the bundled or configured test split and repeat each task ``trials`` times.

    Ground-truth actions are hashed here and then dropped. ``expected`` is that hash.
    ``trial`` is what pass^k groups on.
    """
    from pace_agent.errors import ConfigError

    raw_tasks = _read_tasks(block, spec)
    limit = _int_option(block, "max_tasks", "benchmark", minimum=0)
    if limit is not None:
        raw_tasks = raw_tasks[:limit]
    if not raw_tasks:
        raise ConfigError(f"No TAU-Bench tasks selected for {spec.prefix}.")
    trials = _int_option(block, "trials", "benchmark", minimum=1, default=1)
    user_model = _user_model(block, "benchmark")
    user_temperature = _user_temperature(block, "benchmark")
    max_turns = block.get("max_turns")
    # A custom task file keeps the strict gold check. The bundled split hashes
    # the state upstream would hash, including a gold write that returns an error.
    strict_gold = bool(block.get("task_file"))
    rows = []
    for i, raw in enumerate(raw_tasks):
        if not isinstance(raw, dict) or "instruction" not in raw:
            raise ConfigError(f"TAU-Bench task {i} needs an instruction string.")
        base = {
            "task_id": f"{spec.prefix}_{i:03d}",
            "query": raw["instruction"],
            "outputs": list(raw.get("outputs") or []),
            "expected": spec.gold(raw.get("actions") or [], strict=strict_gold),
            "user_temperature": user_temperature,
        }
        if max_turns is not None:
            base["max_turns"] = max_turns
        if user_model:
            base["user_model"] = user_model
        rows.extend(_repeat(base, trials))
    return rows


def apply_suite_settings(block, tasks, spec: TauSpec):
    """Hide ground-truth actions on explicit tasks and repeat each one ``trials`` times."""
    trials = _int_option(block, "trials", "benchmark", minimum=1, default=1)
    user_model = _user_model(block, "benchmark")
    user_temperature = _user_temperature(block, "benchmark")
    max_turns = block.get("max_turns")
    rows = []
    for i, task in enumerate(tasks):
        row = dict(task)
        if "actions" in row and "expected" not in row:
            row["expected"] = spec.gold(row.get("actions") or [], strict=True)
        row.pop("actions", None)
        if max_turns is not None:
            row.setdefault("max_turns", max_turns)
        if user_model:
            row.setdefault("user_model", user_model)
        row.setdefault("user_temperature", user_temperature)
        if "trial" in row:
            row.setdefault("task_id", row.get("id") or f"{spec.prefix}_{i:03d}")
            rows.append(row)
            continue
        row["task_id"] = row.get("task_id") or row.get("id") or f"{spec.prefix}_{i:03d}"
        rows.extend(_repeat(row, trials))
    return rows


class _UserSim:
    """The upstream LLM customer. The agent is the 'user' in this conversation."""

    def __init__(self, llm, instruction, model, seed, temperature):
        shown = ("\n\nInstruction: " + instruction + "\n") if instruction else ""
        self.llm = llm
        self.model = model or None
        self.seed = seed
        self.temperature = temperature
        self.messages = [
            {
                "role": "system",
                "content": _USER_PROMPT.replace("{instruction}", shown),
            },
            {"role": "user", "content": _GREETING},
        ]

    def reset(self) -> str:
        return self._next()

    def step(self, content: str) -> str:
        self.messages.append({"role": "user", "content": content or ""})
        return self._next()

    def _next(self) -> str:
        with sampling(seed=self.seed, temperature=self.temperature):
            if self.model:
                msg = self.llm.chat(
                    self.messages, tools=None, tool_choice="none", model=self.model
                )
                text = msg.get("content") if isinstance(msg, dict) else msg
            else:
                text = self.llm.complete(self.messages)
                if isinstance(text, dict):
                    text = text.get("content")
        text = "" if text is None else str(text)
        self.messages.append({"role": "assistant", "content": text})
        return text


def _assistant_turn(msg, calls, turns):
    content = msg.get("content")
    turn = {"role": "assistant", "content": content, "tool_calls": []}
    for j, call in enumerate(calls):
        arguments = call.get("arguments") or "{}"
        if isinstance(arguments, dict):
            arguments = json.dumps(arguments)
        turn["tool_calls"].append(
            {
                "id": call.get("id") or f"call_{turns}_{j}",
                "type": "function",
                "function": {
                    "name": call.get("name") or "",
                    "arguments": arguments,
                },
            }
        )
    return turn


def run_episode(llm, task, data, spec: TauSpec, call_tool=None):
    """Tool-calling episode. The answer is the final database hash."""
    task = dict(task or {})
    agent_seed, user_seed = trial_seeds(getattr(llm, "seed", 0), task.get("trial"))
    user_temperature = task.get("user_temperature", _DEFAULT_USER_TEMPERATURE)
    user = _UserSim(
        llm,
        task.get("query") or "",
        task.get("user_model"),
        user_seed,
        user_temperature,
    )
    messages = [
        {"role": "system", "content": spec.wiki},
        {"role": "user", "content": user.reset()},
    ]
    responses = []
    turns = 0
    finished = False
    for _ in range(_max_turns(task)):
        turns += 1
        with sampling(seed=agent_seed):
            msg = llm.chat(messages, tools=spec.schemas, tool_choice="auto")
        beat("tau model turn")
        calls = (msg.get("tool_calls") or [])[:1]
        if not calls:
            text = msg.get("content") or ""
            # An empty user message is rejected by the Anthropic endpoint.
            if not str(text).strip():
                continue
            text = str(text)
            responses.append(text)
            messages.append({"role": "assistant", "content": text})
            reply = user.step(text)
            messages.append({"role": "user", "content": reply})
            if _STOP in reply:
                finished = True
                break
            continue
        messages.append(_assistant_turn(msg, calls, turns))
        call = calls[0]
        name = call.get("name") or ""
        arguments = call.get("arguments") or "{}"
        if isinstance(arguments, dict):
            arguments = json.dumps(arguments)
        kwargs = _parse_args(arguments)
        call_id = call.get("id") or f"call_{turns}_0"
        if call_tool is not None:
            output, _ = call_tool(
                name,
                arguments,
                lambda name=name, kwargs=kwargs: spec.invoke(name, kwargs),
                llm=llm,
                tool_call_id=call_id,
            )
        else:
            output = traced_tool(
                name,
                arguments,
                lambda name=name, kwargs=kwargs: spec.invoke(name, kwargs),
                llm=llm,
                tool_call_id=call_id,
            )
        beat(f"tau tool {name}")
        messages.append({"role": "tool", "tool_call_id": call_id, "content": output})
        if name in spec.terminate:
            finished = True
            break
    return {
        "answer": spec.data_hash(data),
        "outputs_ok": finished and outputs_satisfied(task.get("outputs"), responses),
        "reached_answer": finished,
        "iterations": turns,
    }


class TauDomainAdapter(BaseAdapter):
    """Shared profile adapter. Subclasses set ``NAME`` and ``SPEC``."""

    SCORING = _SCORING
    SETTINGS = {
        "task_file": str,
        "max_tasks": int,
        "max_turns": int,
        "trials": int,
        "user_model": str,
        "user_temperature": (int, float),
    }
    SPEC: TauSpec

    def expand_tasks(self, cfg):
        return expand_tasks(self.settings(cfg), self.SPEC)

    def apply_suite_settings(self, cfg, tasks):
        return apply_suite_settings(self.settings(cfg), tasks, self.SPEC)

    def run(self, llm, task=None):
        spec = self.SPEC
        data = spec.load_data()
        token = spec.episode.set(data)
        try:
            return run_episode(llm, task, data, spec, call_tool=self.call_tool)
        finally:
            spec.episode.reset(token)
