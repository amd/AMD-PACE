# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

"""GAIA planner as a ``pace-agent profile`` agent.

Each profile task is one GAIA question. Planner LLM turns and in-process WebVoyager
go through the profile ``LLMClient``, so trajectories record them the same way as
other profile agents.

Usage::

    pace-agent profile --benchmark gaia --config packages/pace_agent/configs/gaia_run.example.json
"""

from __future__ import annotations

import contextlib
import contextvars
import functools
import json
import os
import re
import time
from pathlib import Path

from pace_agent.bench.adapter import BaseAdapter
from pace_agent.bench.tool_kinds import NETWORK, SANDBOX, WORKSPACE
from pace_agent.benchmarks.gaia.web import InProcessWebVoyager

_COMPONENT = contextvars.ContextVar("gaia_component", default="planner")


@contextlib.contextmanager
def _after_each_call(llm, hook):
    """Call ``hook(messages)`` after every ``llm.chat`` / ``llm.complete`` for the duration."""

    def _wrap(fn):
        def wrapped(messages, *args, **kwargs):
            out = fn(messages, *args, **kwargs)
            hook(messages)
            return out

        return wrapped

    patched = {}
    for attr in ("chat", "complete"):
        fn = getattr(llm, attr, None)
        if callable(fn):
            patched[attr] = vars(llm).get(attr)
            setattr(llm, attr, _wrap(fn))
    try:
        yield
    finally:
        for attr, own in patched.items():
            if own is None:
                delattr(llm, attr)
            else:
                setattr(llm, attr, own)


def _recorded_iterations(tool_call):
    """The ``iterations`` a recorded browse_web call took, or None outside a replay. The
    recorded output may carry a trailing hint after its JSON, so only the leading JSON is read.
    """
    from pace_agent.bench.workloads.browser import recorded_tool_output

    output = recorded_tool_output(getattr(tool_call, "id", None))
    if not isinstance(output, str):
        return None
    try:
        data, _ = json.JSONDecoder().raw_decode(output.lstrip())
    except ValueError:
        return None
    n = data.get("iterations") if isinstance(data, dict) else None
    return n if isinstance(n, int) and n > 0 else None


def _sequence_line(steps):
    """``planner -> browse_web -> planner x2 -> answer``: repeated planner turns collapse."""
    parts = []
    for step in steps:
        if step == "planner" and parts and parts[-1][0] == "planner":
            parts[-1][1] += 1
        else:
            parts.append([step, 1])
    labels = [f"{name} x{n}" if n > 1 else name for name, n in parts]
    return " -> ".join([*labels, "answer"])


@contextlib.contextmanager
def _context_log(llm, task_id):
    """Print one ``[gaia ctx]`` line per live model call: who made it and its token sizes.

    Off with ``GAIA_CONTEXT_LOG=0``. Replayed calls add no usage entry, so they print nothing.
    """
    if os.getenv("GAIA_CONTEXT_LOG", "1") == "0" or not hasattr(llm, "prompt_tokens"):
        yield
        return
    totals = {"n": 0, "prompt": 0, "output": 0, "cached": 0}
    seen = {"n": len(llm.prompt_tokens)}

    def _on_call(messages):
        if len(llm.prompt_tokens) > seen["n"]:
            seen["n"] = len(llm.prompt_tokens)
            _print_call(messages)

    def _print_call(messages):
        prompt = llm.prompt_tokens[-1]
        output = (llm.completion_tokens or [None])[-1]
        cached = (llm.cached_tokens or [None])[-1]
        totals["n"] += 1
        for key, val in (("prompt", prompt), ("output", output), ("cached", cached)):
            totals[key] += val or 0
        chars = sum(
            len(str(m.get("content") or "")) for m in messages if isinstance(m, dict)
        )
        print(
            f"[gaia ctx] {task_id} call={totals['n']} {_COMPONENT.get()} "
            f"msgs={len(messages)} chars={chars} prompt={_tok(prompt)} "
            f"output={_tok(output)} cached={_tok(cached)} "
            f"| total prompt={totals['prompt']} output={totals['output']}",
            flush=True,
        )

    with _after_each_call(llm, _on_call):
        yield


def _tok(value):
    return "n/a" if value is None else value


def _tool_status(output):
    """``success`` / ``error`` / … from a tool's output, or ``exception`` when it raised."""
    if output is None:
        return "exception"
    text = str(output)
    match = re.search(r'"status"\s*:\s*"([^"]+)"|\[status:\s*([^\]\s]+)\]', text)
    if match:
        return match.group(1) or match.group(2)
    return "ok"


def _short(value, limit=400):
    """One whitespace-collapsed, truncated line for a trace field."""
    text = " ".join(str(value if value is not None else "").split())
    return text if len(text) <= limit else text[: limit - 1] + "\u2026"


def _per_step(tool_events):
    """One readable trace record per planner tool call.

    Page HTML stays on ``result['snapshots']`` (and the trajectory), not here:
    ``trace.json`` strips ``html``, which used to leave empty ``page_snapshot``
    stubs after every browse.
    """
    return [
        {
            "step": i + 1,
            "tool": e.get("name"),
            "arguments": _short(e.get("arguments")),
            "output": _short(e.get("output")),
        }
        for i, e in enumerate(tool_events)
        if isinstance(e, dict)
    ]


_SANDBOX_LIMITS = {
    "sandbox_memory_mb": "memory_mb",
    "sandbox_cpu_seconds": "cpu_seconds",
    "sandbox_wall_seconds": "wall_seconds",
}

_VIDEO_KNOBS = {
    "video_max_frames": ("max_frames", int),
    "video_max_height": ("max_height", int),
    "video_download_timeout": ("download_timeout_seconds", int),
}

_AUDIO_KNOBS = {
    "audio_whisper_size": ("whisper_model_size", str),
    "audio_download_timeout": ("download_timeout_seconds", int),
}


@functools.cache
def _mount_sandbox_extras():
    """User-site packages and Stockfish for ``execute_code``, as gaia-planner's CLI mounts them."""
    from pace_agent.gaia_planner import cli as gcli

    gcli._mount_sandbox_user_site()
    gcli._mount_stockfish()


class GaiaAdapter(BaseAdapter):
    """GAIA as a ``pace-agent profile`` benchmark (sandboxed tools, offline replay).

    The suite surface (``expand_tasks``/``apply_suite_settings``) and ``run`` are real
    methods; the ``_*`` helpers are ``@staticmethod`` because they carry no adapter
    state. Cross-cutting hooks the profiler/tests reach for (e.g. ``_context_log``,
    ``_mount_sandbox_extras``) stay module-level. How each tool is recorded and replayed
    is its kind in ``TOOLS``.
    """

    NAME = "gaia"
    REPLAY_SAFE = False
    SCORING = {"gold_key": "expected"}
    # browse_web is pure: it drives the browser, which a replay serves from recorded pages
    TOOLS = {
        "fetch_url": WORKSPACE,  # downloads into the sandbox workspace execute_code reads
        "analyze_video": NETWORK,  # downloads the video
        "analyze_audio": NETWORK,
        "analyze_image": NETWORK,
        "execute_code": SANDBOX,
        "provision": SANDBOX,  # installs packages and files into the sandbox
    }
    SETTINGS = {
        **dict.fromkeys(
            ("engine", "split", "hf_config", "hf_token", "task_file", "source"), str
        ),
        **dict.fromkeys(("video_model", "image_model", "audio_model"), str),
        **dict.fromkeys(("local_base_url", "local_api_key_env"), str),
        **dict.fromkeys(("huggingface", "no_tools", "allow_local_executor"), bool),
        **dict.fromkeys(("max_tasks", "max_turns", "web_max_iterations"), int),
        **dict.fromkeys((*_SANDBOX_LIMITS, *_VIDEO_KNOBS, *_AUDIO_KNOBS), (int, str)),
        "level": (int, str),
        "task_id": (str, int),
        "task_ids": (list, str),
        "sandbox": dict,
        # read only by the legacy runner (python -m pace_agent.examples.run_gaia)
        "model": str,
        "out": str,
        "skip_preflight": bool,
    }

    def expand_tasks(self, cfg):
        """Load HuggingFace / local GAIA rows into profile ``cfg.tasks`` dicts."""
        from pace_agent.errors import ConfigError
        from pace_agent.gaia_planner import cli as gcli, datasets

        self._reject_external_webvoyager()
        block = self.settings(cfg)
        sandbox = (
            block.get("sandbox") if isinstance(block.get("sandbox"), dict) else None
        )
        if sandbox is None and isinstance(getattr(cfg, "sandbox", None), dict):
            sandbox = cfg.sandbox
        if sandbox:
            from nsjail_agent.config import configure_sandbox_paths

            configure_sandbox_paths(overrides=sandbox)

        use_hf = bool(block.get("huggingface")) or (
            block.get("level") not in (None, "", "all") and not block.get("task_file")
        )
        if use_hf:
            level = block.get("level")
            level = None if level in (None, "", "all") else int(level)
            try:
                all_tasks = datasets.load_gaia_from_hf(
                    level=level,
                    split=block.get("split") or "validation",
                    config=block.get("hf_config"),
                    token=block.get("hf_token")
                    or os.getenv("HF_TOKEN")
                    or os.getenv("HUGGINGFACE_HUB_TOKEN"),
                )
            except Exception as exc:  # noqa: BLE001
                raise ConfigError(
                    f"Failed to load GAIA from HuggingFace: {exc}"
                ) from exc
        elif block.get("task_file"):
            path = Path(block["task_file"])
            if not path.is_file():
                raise ConfigError(f"GAIA task_file not found: {path}")
            all_tasks = datasets.load_tasks(path)
        else:
            raise ConfigError(
                "gaia config needs huggingface/level or task_file "
                "(see packages/pace_agent/configs/gaia_run.example.json)"
            )

        ids = self._normalize_ids(block.get("task_ids"), block.get("task_id"))
        max_tasks = block.get("max_tasks")
        source = block.get("source")
        if ids:
            wanted = set(ids)
            pool = [
                t for t in all_tasks if not source or t.metadata.get("source") == source
            ]
            by_id = {t.task_id: t for t in pool if t.task_id in wanted}
            selected = [by_id[i] for i in ids if i in by_id]
            if max_tasks is not None:
                selected = selected[:max_tasks]
        else:
            selected = gcli._select_tasks(all_tasks, None, max_tasks, source=source)
        if not selected:
            raise ConfigError("No GAIA tasks selected.")

        knobs = self._run_knobs(block)
        rows = []
        for t in selected:
            row = self._gaia_task_to_profile(t)
            if knobs:
                row["gaia"] = dict(knobs)
            rows.append(row)
        return rows

    def apply_suite_settings(self, cfg, tasks):
        """Give explicit tasks the config's suite-level ``gaia`` knobs.

        ``run`` reads only a task's own ``gaia`` block, so a config that lists its tasks (or a
        ``--query`` override) would otherwise drop e.g. ``no_tools`` or the local endpoint.
        A task's own settings win over the suite's.
        """
        knobs = self._run_knobs(self.settings(cfg))
        if not knobs:
            return list(tasks)
        return [
            {
                **t,
                "gaia": {
                    **knobs,
                    **(t.get("gaia") if isinstance(t.get("gaia"), dict) else {}),
                },
            }
            for t in tasks
        ]

    def run(self, llm, task=None):
        """Run one GAIA task through gaia-planner, using ``llm`` for planner and browse_web."""
        from pace_agent.gaia_planner import (
            adapters as ad,
            cli as gcli,
            models,
            planner as gplanner,
        )
        from pace_agent.llm.openai_compat import as_openai_client

        self._reject_external_webvoyager()
        task = dict(task or {})
        gaia_task = self._profile_to_gaia_task(task)
        block = task.get("gaia") if isinstance(task.get("gaia"), dict) else {}
        engine = (
            block.get("engine") or os.getenv("GAIA_ENGINE") or "langgraph"
        ).lower()
        no_tools = bool(
            block.get("no_tools")
            or os.getenv("GAIA_NO_TOOLS") == "1"
            or getattr(llm, "no_tools", False)
        )

        client = as_openai_client(llm)
        # this run, as browse_web sees it: the model it drives and the pages it saw
        state = {"llm": llm, "snapshots": []}
        # only max_iterations is read by the in-process adapter; browse_web uses ``llm``
        web_adapter = InProcessWebVoyager(
            ad.WebVoyagerConfig(
                root=Path("."),
                output_root=Path("."),
                max_iterations=int(block.get("web_max_iterations") or 15),
                headless=True,
                text_only=True,
                model=getattr(llm, "model", None) or "",
                base_url=getattr(llm, "endpoint", None) or "",
                api_key=getattr(llm, "api_key", None) or "",
            ),
            state,
        )

        _mount_sandbox_extras()
        resources = ad.SandboxResources(
            **{
                field: int(block[key])
                for key, field in _SANDBOX_LIMITS.items()
                if block.get(key) is not None
            }
        )
        allow_local = bool(block.get("allow_local_executor"))
        tools_client, video_model, image_model, audio_model = self._tool_routing(
            llm, block, gcli
        )
        gateway_headers = bool(os.getenv("LLM_GATEWAY_KEY")) and tools_client is None
        tools_client = tools_client or client

        if engine == "langgraph":
            from pace_agent.gaia_planner import langgraph_planner

            PlannerCls = langgraph_planner.LangGraphGaiaPlanner
        else:
            PlannerCls = gplanner.GaiaPlanner

        planner = PlannerCls(
            client=client,
            web_adapter=web_adapter,
            execution_factory=lambda t: ad.ExecutionAdapter(
                t,
                allow_local_executor=allow_local,
                resources=resources,
            ),
            config=models.PlannerConfig(
                model=getattr(llm, "model", None) or "",
                max_turns=int(block.get("max_turns") or 16),
                no_tools=no_tools,
            ),
            video_adapter=ad.VideoAnalysisAdapter(
                client=tools_client,
                config=ad.VideoAnalysisConfig(
                    model=video_model,
                    use_gateway_headers=gateway_headers,
                    **self._knob_kwargs(block, _VIDEO_KNOBS),
                ),
            ),
            audio_adapter=ad.AudioAnalysisAdapter(
                client=tools_client,
                config=ad.AudioTranscriptionConfig(
                    model=audio_model,
                    use_gateway_headers=gateway_headers,
                    **self._knob_kwargs(block, _AUDIO_KNOBS),
                ),
            ),
            image_adapter=ad.ImageAnalysisAdapter(
                client=tools_client,
                config=ad.ImageAnalysisConfig(
                    model=image_model,
                    use_gateway_headers=gateway_headers,
                ),
            ),
        )
        orig_call = planner._call_tool

        tool_log = os.getenv("GAIA_TOOL_LOG", "1") != "0"
        # Planner model turns and tool calls in the order they happened: the planner is
        # called again after every tool result, so its turns interleave with the tools.
        steps = []
        n_tools = 0
        # what the planner keeps of a tool output: a re-run is compared after the same cut
        output_limit = getattr(
            getattr(planner, "config", None), "max_tool_output_chars", 0
        )

        def as_recorded(out):
            return (
                gplanner._truncate_text(out, output_limit)
                if isinstance(out, str)
                else out
            )

        def _labelled_call(tool_call, *args, **kwargs):
            # WebVoyager and the vision/audio adapters share ``llm`` with the planner, so tag
            # their model calls with the tool that made them.
            nonlocal n_tools
            fn = getattr(tool_call, "function", None)
            name = getattr(fn, "name", None) or "tool"
            n_tools += 1
            idx = n_tools
            steps.append(name)
            if tool_log:
                print(
                    f"[gaia tool] {gaia_task.task_id} #{idx} {name} "
                    f"args={_short(getattr(fn, 'arguments', None), 160)}",
                    flush=True,
                )
            if name == "browse_web":
                # in an offline replay, the step count the recorded call took (else None)
                state["replay_web_iterations"] = _recorded_iterations(tool_call)
            token = _COMPONENT.set(name)
            t0 = time.perf_counter()
            output = None
            replayed = ""
            try:
                output, note = self.call_tool(
                    name,
                    getattr(fn, "arguments", None),
                    lambda: orig_call(tool_call, *args, **kwargs),
                    llm=llm,
                    tool_call_id=getattr(tool_call, "id", None),
                    normalize=as_recorded,
                )
                # a recorded failure must not read as a failure of this run
                replayed = f" [{note}]" if note else ""
                return output
            finally:
                _COMPONENT.reset(token)
                if tool_log:
                    print(
                        f"[gaia tool] {gaia_task.task_id} #{idx} {name} "
                        f"done in {time.perf_counter() - t0:.1f}s "
                        f"status={_tool_status(output)}{replayed}",
                        flush=True,
                    )

        def _note_planner_turn(_messages):
            if _COMPONENT.get() == "planner":
                steps.append("planner")

        planner._call_tool = _labelled_call
        with (
            _after_each_call(llm, _note_planner_turn),
            _context_log(llm, gaia_task.task_id),
        ):
            result = planner.run(gaia_task)
        if tool_log:
            print(
                f"[gaia tools] {gaia_task.task_id} sequence: {_sequence_line(steps)}",
                flush=True,
            )
        return {
            "answer": result.answer,
            "raw_answer": result.raw_answer,
            "reached_answer": bool(result.answer),
            "iterations": len(result.tool_events or []),
            "tool_events": result.tool_events,
            "agent_sequence": gcli._agent_sequence(result.tool_events or []),
            "per_node": result.per_node,
            "per_step": _per_step(result.tool_events or []),
            "snapshots": state["snapshots"],
            "task_id": gaia_task.task_id,
            "query": gaia_task.question,
        }

    @staticmethod
    def _knob_kwargs(block, knobs):
        """Adapter-config kwargs for the knobs set in ``block``; unset ones keep the defaults."""
        return {
            field: cast(block[key])
            for key, (field, cast) in knobs.items()
            if block.get(key) is not None
        }

    @staticmethod
    def _reject_external_webvoyager():
        from pace_agent.errors import ConfigError

        if os.getenv("GAIA_USE_EXTERNAL_WEBVOYAGER") == "1":
            raise ConfigError(
                "GAIA_USE_EXTERNAL_WEBVOYAGER=1 runs WebVoyager in a subprocess whose model "
                "calls pace-agent profile cannot record; unset it, or use the legacy runner "
                "(PACE_AGENT_GAIA_LEGACY=1 python -m pace_agent.examples.run_gaia ...)"
            )

    @staticmethod
    def _tool_routing(llm, block, gcli):
        """Client and models for the vision/audio tools: ``(client or None, video, image, audio)``.

        Models resolve as in gaia-planner's CLI: the per-tool setting, then GAIA_VISION_MODEL,
        then the single model a local endpoint serves, else the planner model. A local
        endpoint (``local_base_url`` / GAIA_LOCAL_BASE_URL) becomes an ``llm`` target, so those
        calls stay on the recorded tape; ``None`` means the tools share the planner client.
        """
        from pace_agent.errors import ConfigError
        from pace_agent.llm.openai_compat import as_openai_client

        base_url = block.get("local_base_url") or os.getenv("GAIA_LOCAL_BASE_URL")
        api_key = (
            os.getenv(block.get("local_api_key_env") or "GAIA_LOCAL_KEY") or "none"
        )
        default = os.getenv("GAIA_VISION_MODEL")
        if base_url and not default:
            default = gcli._discover_local_model(api_key, base_url)
        if not base_url and not default:
            default = getattr(llm, "model", None) or ""
        models = [
            block.get(f"{m}_model") or default for m in ("video", "image", "audio")
        ]
        if not base_url:
            return (None, *models)
        if not all(models):
            raise ConfigError(
                f"gaia local_base_url {base_url} is set, but no model was given for the local "
                "tools (video_model/image_model/audio_model or GAIA_VISION_MODEL) and the "
                "endpoint does not serve exactly one"
            )
        llm.add_target("local", base_url, api_key=api_key)
        return (as_openai_client(llm, target="local"), *models)

    @staticmethod
    def _run_knobs(block):
        return {
            k: block[k]
            for k in (
                "engine",
                "no_tools",
                "max_turns",
                "web_max_iterations",
                "allow_local_executor",
                "video_model",
                "image_model",
                "audio_model",
                "local_base_url",
                "local_api_key_env",
                *_SANDBOX_LIMITS,
                *_VIDEO_KNOBS,
                *_AUDIO_KNOBS,
            )
            if block.get(k) is not None
        }

    @staticmethod
    def _normalize_ids(task_ids, task_id):
        ids = []
        if isinstance(task_ids, str) and task_ids.strip():
            ids.append(task_ids.strip())
        elif isinstance(task_ids, list):
            for item in task_ids:
                if item is None or item == "":
                    continue
                ids.append(str(item))
        if task_id is not None and task_id != "":
            tid = str(task_id)
            if tid not in ids:
                ids.append(tid)
        return ids

    @staticmethod
    def _gaia_task_to_profile(task):
        row = {
            "query": task.question,
            "task_id": task.task_id,
            "start_url": task.start_url,
            "files": [str(p) for p in (task.files or ())],
            "metadata": {
                k: str(v) if isinstance(v, Path) else v
                for k, v in dict(task.metadata or {}).items()
            },
        }
        if task.expected is not None:
            row["expected"] = task.expected
        if task.source is not None:
            row["source"] = str(task.source)
        return row

    @staticmethod
    def _profile_to_gaia_task(task):
        from pace_agent.gaia_planner import models

        files = tuple(Path(p) for p in (task.get("files") or []) if p)
        source = task.get("source")
        return models.GaiaTask(
            task_id=str(task.get("task_id") or task.get("id") or "task"),
            question=task.get("query") or task.get("question") or "",
            expected=task.get("expected"),
            start_url=task.get("start_url") or "https://duckduckgo.com/",
            files=files,
            source=Path(source) if source else None,
            metadata=dict(task.get("metadata") or {}),
        )
