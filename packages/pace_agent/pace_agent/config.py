# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

import json
from dataclasses import dataclass, field

from pace_agent import score

# Result/trajectory schema version. Stamped into result.json and trajectories so
# consumers reject unknown major versions instead of mis-reading renamed fields.
SCHEMA_VERSION = 1


@dataclass
class RunConfig:
    workload: str = ""
    impl: str = "pace"
    plugins: list = field(default_factory=list)
    llm: dict = field(default_factory=dict)
    tasks: list = field(default_factory=list)  # [{query, start_url?, max_iter?}, ...]
    max_iter: int = 80
    max_llm_calls: int = 200
    num_runs: int = 10  # deterministic replays of the recorded trajectory
    warmup: int = 1
    # characterization: LIVE runs sampled to pick what to record. 1 records the first run as before.
    characterize_runs: int = 1
    # {strategy: auto|mode|medoid|first, granularity: action|action_arg|coarse,
    #  min_success: int, keep_trajectories: bool}
    characterize: dict = field(default_factory=dict)
    pinning: dict = field(default_factory=dict)
    telemetry: str = "off"
    out: str | None = None
    parallel: int = 1  # multi-task run: run this many tasks concurrently (process pool)
    cores_per_worker: int = 1  # CPU cores pinned to each parallel worker (no overlap)
    # {gold_key} — grade answers against the expected answer carried by each task, reporting
    # both a strict and a loose verdict. Absent (or empty) means the suite is ungraded.
    scoring: dict = field(default_factory=dict)
    # per-task settings applied to every task that does not set them itself, so a knob like
    # capture_snapshots can be flipped for a whole suite without editing every task
    task_defaults: dict = field(default_factory=dict)
    # Closed-book mode: the LLMClient advertises no tools, so agents' tool schemas are
    # dropped and the model must answer from its own reasoning. Set at the top level or as
    # `no_tools` inside the `llm`/`llm_backend` block; either place flows to the client.
    no_tools: bool = False
    # also record every model request next to its response, so the trace can re-time the
    # model on another platform (`pace-agent replay --scope llm`). `profile --trace` turns it on.
    record_llm_requests: bool = False
    # Tracing of LLM and tool calls as OpenTelemetry GenAI spans, alongside
    # the msgpack trajectory. ``{"duckdb": true}`` writes the spans to
    # ``<out>/otel_traces.jsonl`` (OTLP JSON) and the tables derived from them to
    # ``<out>/otel_traces.duckdb`` (or a path); OTLP export is opt-in via
    # ``{"otlp_endpoint": "http://127.0.0.1:4318"}`` or OTEL_EXPORTER_OTLP_ENDPOINT /
    # PACE_AGENT_OTLP_ENDPOINT, without message content unless ``{"otlp_content": true}``.
    # ``{"enabled": false}`` turns all of them off. ``profile --otel`` turns tracing on and
    # stores the run in the dump alone, with no msgpack trajectory or ``trace.json``.
    otel: dict = field(default_factory=dict)
    # the selected benchmark's own settings (task source, limits, …), read by its adapter
    # through ``settings(cfg)`` and checked against the adapter's ``SETTINGS``
    benchmark: dict = field(default_factory=dict)
    sandbox: dict = field(default_factory=dict)


@dataclass
class BenchConfig:
    tools: dict = field(default_factory=dict)


def _tasks_from_graphs(d):
    tasks = []
    for g in d.get("graphs", []):
        kw = dict(g.get("kwargs", {}))
        kw.setdefault("workload", g.get("spec"))
        tasks.append(kw)
    return tasks


def _expand_env_str(text, missing):
    """Expand ``${VAR}`` and ``${VAR:-fallback}`` in one string.

    The fallback may itself be a reference, so a config can accept either of two
    env-var spellings: ``${LLM_GATEWAY_MODEL:-${OPENAI_MODEL}}``. Only the names
    that were actually needed (every alternative empty) are collected in *missing*.
    """
    import os

    out = []
    i = 0
    while i < len(text):
        if text[i] != "$" or i + 1 >= len(text) or text[i + 1] != "{":
            out.append(text[i])
            i += 1
            continue
        depth, j = 1, i + 2
        while j < len(text) and depth:
            if text[j] == "{":
                depth += 1
            elif text[j] == "}":
                depth -= 1
            j += 1
        if depth:  # unbalanced "${" — leave it verbatim
            out.append(text[i:])
            break
        body = text[i + 2 : j - 1]
        name, sep, fallback = body.partition(":-")
        name = name.strip()
        val = os.getenv(name) if name else None
        if val:
            out.append(val)
        elif sep:
            # Name the whole chain when every alternative is empty, so the error says
            # which of the accepted spellings to export — not just the last one tried.
            unresolved = set()
            expanded = _expand_env_str(fallback, unresolved)
            if unresolved:
                missing.add(name)
                missing.update(unresolved)
                out.append(text[i:j])
            else:
                out.append(expanded)
        else:
            missing.add(name)
            out.append(text[i:j])
        i = j
    return "".join(out)


def _expand_env_refs(obj, missing):
    """Substitute ``${VAR}`` / ``${VAR:-fallback}`` throughout a loaded config."""
    if isinstance(obj, dict):
        return {k: _expand_env_refs(v, missing) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_expand_env_refs(v, missing) for v in obj]
    if isinstance(obj, str):
        return _expand_env_str(obj, missing)
    return obj


def apply_task_defaults(tasks, defaults):
    """Each task over ``defaults``; dict-valued settings (e.g. ``gaia``) merge one level."""
    if not defaults:
        return list(tasks)
    out = []
    for t in tasks:
        row = {**defaults, **t}
        for k, v in defaults.items():
            if isinstance(v, dict) and isinstance(t.get(k), dict):
                row[k] = {**v, **t[k]}
        out.append(row)
    return out


def load_config(path, resolve_env=True):
    """Load a run config. ``resolve_env=False`` leaves unset ``${VAR}`` references in place
    instead of failing, for readers (e.g. offline optimize) that never call the LLM."""
    with open(path) as f:
        d = json.load(f)
    if "tools" in d and isinstance(d["tools"], dict):
        return BenchConfig(tools=d["tools"])
    d = dict(d)
    missing = set()
    d = _expand_env_refs(d, missing)
    if missing and resolve_env:
        from pace_agent.errors import ConfigError

        names = ", ".join(sorted(missing))
        raise ConfigError(
            f"{path} references environment variable(s) that are unset or empty: {names}\n"
            "Export them, or replace the ${...} reference in the config with a literal value."
        )
    # back-compat: old {graphs:[{spec,kwargs}], llm_backend:{...}} shape. Each mapping is
    # independent — a config may carry llm_backend without graphs (e.g. profiling a single
    # agent), so mapping it must NOT be gated on graphs (else llm silently falls back to
    # localhost:8000).
    if "graphs" in d and "tasks" not in d:
        d["tasks"] = _tasks_from_graphs(d)
    lb = d.get("llm_backend") or {}
    if lb and "llm" not in d:
        base_url = lb.get("base_url") or ""
        clean_url = base_url.rstrip("/")
        # A versioned gateway keeps the URL it was given. Stripping /v1 here would drop it
        # for good: the client does not add /v1 back when api_version is set.
        if lb.get("api_version"):
            endpoint = clean_url
        else:
            endpoint = clean_url[:-3] if clean_url.endswith("/v1") else base_url
        d["llm"] = {
            "endpoint": endpoint,
            "model": lb.get("model", ""),
            "temperature": lb.get("temperature", 0.0),
            "seed": lb.get("seed", 0),
            "max_tokens": lb.get("max_tokens", 1024),
            # gateway auth: key resolved from env at call time (never stored in config)
            "api_key_env": lb.get("api_key_env"),
            "subscription_header": lb.get("subscription_header"),
            "api_key": lb.get("api_key"),
            # "chat" | "responses" pins the API surface; None infers it (/responses first)
            "api": lb.get("api"),
            # Azure-style gateway api-version (e.g. an Azure OpenAI deployment); None for plain OpenAI
            "api_version": lb.get("api_version"),
            "vision": lb.get("vision", False),  # backend accepts images (opt-in)
            "image_format": lb.get("image_format", "openai"),  # "anthropic" for Claude
            "reasoning": lb.get("reasoning"),
            "no_tools": lb.get("no_tools", False),  # closed-book mode (opt-in)
            # extra request-body fields, e.g. {"chat_template_kwargs": {...}} (opt-in)
            "extra_body": lb.get("extra_body"),
        }  # gpt-oss reasoning effort (opt-in)
    if "warmup_runs" in d:
        d["warmup"] = d["warmup_runs"]
    # older configs name the benchmark block after the benchmark ("gaia": {...})
    if "benchmark" not in d:
        from pace_agent.bench.registry import discover

        named = next((n for n in discover() if isinstance(d.get(n), dict)), None)
        if named:
            d["benchmark"] = d[named]
    # some suites predate `parallel` and set the worker count as `workers`, top level or in
    # the benchmark block; same precedence as the legacy run_gaia runner
    bench = d.get("benchmark") if isinstance(d.get("benchmark"), dict) else {}

    def count(raw, where):
        try:
            return int(raw)
        except (TypeError, ValueError):
            from pace_agent.errors import ConfigError

            raise ConfigError(
                f"{path}: {where} must be an integer, got {raw!r}"
            ) from None

    for key in ("workers", "parallel"):  # "3" in a legacy block, as it always was
        if isinstance(bench.get(key), str):
            bench[key] = count(bench[key], f"benchmark.{key}")
    if d.get("parallel") is None:
        for raw in (bench.get("workers"), d.get("workers"), bench.get("parallel")):
            if raw is not None:
                d["parallel"] = raw
                break
    if d.get("parallel") is not None:
        d["parallel"] = max(1, count(d["parallel"], "parallel/workers"))
    # A top-level `no_tools` is a convenience shortcut; mirror it into the llm block so the
    # LLMClient (built from cfg.llm) honors it regardless of where the user set it.
    if d.get("no_tools") and isinstance(d.get("llm"), dict):
        d["llm"].setdefault("no_tools", True)
    known = RunConfig.__dataclass_fields__
    cfg = RunConfig(**{k: v for k, v in d.items() if k in known})
    cfg.tasks = apply_task_defaults(cfg.tasks, cfg.task_defaults)
    # fail on a malformed scoring block now, not 90 tasks later
    score.resolve(cfg.scoring)
    # likewise for characterization. Local import: characterize reaches back into replay.
    from pace_agent.characterize import options as characterize_options

    characterize_options.resolve(cfg.characterize)
    return cfg


def load_bench_config(path):
    with open(path) as f:
        return BenchConfig(tools=json.load(f))
