# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

import argparse
import json
import os
import shutil
import statistics
import sys
import time
from collections import Counter

from pace_agent import score
from pace_agent.bench.tools import DEFAULT_TOOLS, bench_tools
from pace_agent.check import run_checks
from pace_agent.config import (
    BenchConfig,
    apply_task_defaults,
    load_bench_config,
    load_config,
)
from pace_agent.providers import providers_for
from pace_agent.registry import PaceAgentTool, list_tools, load_plugins

_REQUIRED = {"pace_agent", "numpy", "tools registered"}

# Commands the profile / report / replay interface replaced, and what replaces each. They keep
# working, hidden from the help, and say what to use instead.
_DEPRECATED = {
    "trace-generate": "pace-agent profile --benchmark <name> --config <run.json> --trace",
    "optimize": "pace-agent replay <run_dir> --scope tools",
    "trace-replay": "pace-agent replay <run_dir> --scope llm,tools --llm <platform.json>",
}

# `replay` options that only shape the model replay, so they need an llm scope
_MODEL_OPTIONS = {
    "platform": "--platform",
    "decode": "--decode",
    "llm_warmup": "--llm-warmup",
}

_EPILOG = """\
use cases:
  1. profile  pace-agent profile --benchmark NAME --config run.json [--characterize N] [--trace]
  2. report   pace-agent report <run_dir>
  3. replay   pace-agent replay <run_dir> --scope tools [--optimized-tools auto|on|off]
              pace-agent replay <run_dir> --scope llm,tools --llm platform.json [--optimized-tools auto|on|off]
              pace-agent replay <run_dir> --scope llm --llm platform.json
              add sandbox to a scope to run the recorded sandbox calls again, e.g.
              pace-agent replay <run_dir> --scope tools,sandbox

run `pace-agent <command> --help` for a command's options.
"""

# what `replay --scope` can re-time, in the order a scope is written
_SCOPE_PARTS = ("llm", "tools", "sandbox")


def _replacement(args):
    """The command that replaces a deprecated one, as called with these flags."""
    if args.cmd == "trace-replay" and args.no_cpu:
        return "pace-agent replay <run_dir> --scope llm --llm <platform.json>"
    return _DEPRECATED[args.cmd]


def _default_bench_config():
    return BenchConfig(tools=DEFAULT_TOOLS)


def cmd_check(args):
    # `check --llm`, or the old `pace-agent --llm URL check` (also $PACE_AGENT_LLM_ENDPOINT)
    endpoint = getattr(args, "check_llm", None) or getattr(args, "llm", None)
    checks = run_checks(llm_endpoint=endpoint)
    failed_required = 0
    for c in checks:
        mark = "ok " if c["ok"] else "MISS"
        req = " (required)" if c["name"] in _REQUIRED else ""
        line = f"[{mark}] {c['name']}{req}: {c['detail']}"
        if not c["ok"] and c["doc"]:
            line += f"  -> see {c['doc']}"
        print(line)
        if not c["ok"] and c["name"] in _REQUIRED:
            failed_required += 1
    return 1 if failed_required else 0


def _tiers(op):
    tiers = ["naive"]
    # "optimized" only when the tool overrides the naive-fallback stub.
    if type(op).optimized is not PaceAgentTool.optimized:
        tiers.append("optimized")
    # Provider tiers (e.g. "pace") that advertise an impl for this op.
    tiers.extend(providers_for(op.name))
    return tiers


def _tier_label(tier, op=None):
    if tier == "naive":
        return "reference"
    if tier == "optimized":
        # honest: an optional-lib optimized tier whose lib is absent is a naive fallback
        if op is not None:
            info = op.implementations().get("optimized")
            if info is not None and info.is_fallback:
                return "reference (accelerator not installed)"
        return "candidate"
    from pace_agent.providers import provider_meta

    m = provider_meta(tier)
    ver = f" {m['version']}" if m.get("version") else ""
    return f"provider: {m.get('source') or tier}{ver}"


def cmd_tools_list(args):
    bucket = None
    for op in list_tools():
        if op.bucket != bucket:
            bucket = op.bucket
            print(f"\n{bucket}")
        cls = "io-pattern" if op.io_pattern else "cpu-compute"
        tiers = ", ".join(f"{t} ({_tier_label(t, op)})" for t in _tiers(op))
        print(f"  {op.name:20s} [{cls}] tiers={tiers}")
    return 0


_EXAMPLES = [
    "basic_example",
    "customer_support",
    "tool_agent",
    "large_corpus_rag",
    "testgen",
    "sandbox_tool_agent",
]


def _benchmark_names():
    """Bundled examples, plus every benchmark the registry finds."""
    from pace_agent.bench.registry import discover

    names = list(_EXAMPLES)
    seen = set(names)
    for name in sorted(discover()):
        if name not in seen:
            names.append(name)
            seen.add(name)
    return names


def cmd_examples_list(args):
    import importlib

    from pace_agent.bench.registry import discover, load

    adapters = discover()
    print("benchmarks (pace-agent profile --benchmark <name> --config <cfg>):")
    for name in _benchmark_names():
        m = (
            load(name)
            if name in adapters
            else importlib.import_module(f"pace_agent.examples.{name}")
        )
        # KIND is a --list label: showcase, standard, or benchmark. See pace-agent-commands.md.
        print(f"  {name:20s} [{getattr(m, 'KIND', 'standard')}]")
    return 0


def _resolve_agent(spec):
    if spec.endswith(".py") or "/" in spec or "\\" in spec or os.path.isfile(spec):
        return os.path.abspath(
            spec
        )  # persisted in trajectory; re-imported by absolute path
    from pace_agent.bench.registry import resolve

    registered = resolve(spec)
    if registered:
        return registered
    if "." in spec:
        return spec
    return f"pace_agent.examples.{spec}"


def _profile_agent_spec(args):
    """Which agent ``profile`` loads, or None when none was given.

    ``--benchmark`` is limited to the known names, so a file of that name in the cwd
    cannot replace the suite. A registered name loads its adapter. Any other bundled
    name loads ``pace_agent.examples.<name>``. Only the positional agent goes through
    ``_resolve_agent``. The caller rejects passing both.
    """
    bench = getattr(args, "benchmark", None)
    if bench:
        from pace_agent.bench.registry import resolve

        return resolve(bench) or f"pace_agent.examples.{bench}"
    agent = getattr(args, "agent", None)
    return _resolve_agent(agent) if agent else None


def _out_dir(args, workload, cfg=None):
    if args.out:
        return args.out
    if cfg is not None and getattr(cfg, "out", None):
        return cfg.out
    ts = time.strftime("%Y%m%d_%H%M%S")
    return os.path.join("pace_agent_results", f"{ts}_{workload}")


def _apply_characterize_overrides(cfg, args):
    """CLI flags win over the config's characterize block, like --query wins over its tasks."""
    if getattr(args, "characterize_runs", None) is not None:
        cfg.characterize_runs = args.characterize_runs
    if getattr(args, "characterize_strategy", None):
        cfg.characterize = {
            **(cfg.characterize or {}),
            "strategy": args.characterize_strategy,
        }
    from pace_agent.characterize import options

    options.resolve(cfg.characterize)  # a bad override must fail before any live run
    return cfg


def _apply_otel_overrides(cfg, args):
    """``--otel`` turns tracing on over the config's ``otel`` block. Returns
    whether it was given."""
    from pace_agent.tracing.session import apply_otel_cli

    if not getattr(args, "otel", False):
        return False
    apply_otel_cli(cfg)
    return True


def _print_tracing(cfg, out, multi=False):
    from pace_agent.tracing.session import resolve_duckdb_path
    from pace_agent.otel import resolve_otlp_endpoint

    duckdb = resolve_duckdb_path(cfg, os.path.join(out, "query_<i>") if multi else out)
    otlp = resolve_otlp_endpoint(cfg)
    if not duckdb and not otlp:
        return
    where = [p for p in (duckdb, otlp and f"OTLP {otlp}") if p]
    print(f"OpenTelemetry tracing: {', '.join(where)}", flush=True)


def cmd_profile(args, record_requests=False):
    if getattr(args, "benchmark", None) and getattr(args, "agent", None):
        print("error: pass --benchmark NAME or a positional agent, not both")
        return 2
    agent_path = _profile_agent_spec(args)
    if not agent_path:
        print(
            "error: --benchmark NAME is required unless --list is used "
            f"(bundled: {', '.join(_benchmark_names())}); a positional module or Python file "
            "still selects a custom agent"
        )
        return 2
    if not args.config:
        print(
            "error: profile requires --config "
            "(provide a run config JSON; see packages/pace_agent/configs/ for examples)"
        )
        return 2
    from pace_agent.pinning import apply_pinning
    from pace_agent.profile.profiler import import_agent, profile

    cfg = load_config(args.config)
    # a traced run also keeps every model request, so `replay --scope llm` can re-time it
    trace = record_requests or getattr(args, "trace", False) or cfg.record_llm_requests
    if trace:
        cfg.record_llm_requests = True
    if args.query:
        cfg.tasks = [{"query": q} for q in args.query]
    _apply_characterize_overrides(cfg, args)
    tracing_override = _apply_otel_overrides(cfg, args)
    load_plugins(cfg.plugins)
    apply_pinning(cfg.pinning)
    from pace_agent.bench.adapter import BaseAdapter

    agent_mod = import_agent(agent_path)
    expanded = False
    if isinstance(agent_mod, BaseAdapter):
        agent_mod.settings(cfg)  # a bad benchmark block fails before any task runs
        if cfg.tasks:
            # explicit tasks (in the file or from --query) still run under the suite's settings
            cfg.tasks = agent_mod.apply_suite_settings(cfg, cfg.tasks)
        else:
            rows = agent_mod.expand_tasks(cfg)
            if rows is not None:
                cfg.tasks = apply_task_defaults(rows, cfg.task_defaults)
                expanded = True
    # Hand-written tasks never reach expand_tasks, so the adapter default has to be
    # applied here too. Otherwise those tasks are ungraded and the gold field stays visible.
    filled_scoring = False
    if not cfg.scoring and getattr(agent_mod, "SCORING", None):
        cfg.scoring = dict(agent_mod.SCORING)
        filled_scoring = True
    tasks = cfg.tasks or [{}]
    dropped = None
    if len(tasks) > 1:
        from pace_agent.tracing.session import per_task_dumps

        dropped = per_task_dumps(cfg)
    out = _out_dir(args, cfg.workload or "profile", cfg)
    os.makedirs(out, exist_ok=True)
    # persist the exact run config for reference + so optimize can read its parallelism
    copied = os.path.join(out, "config.json")
    shutil.copyfile(args.config, copied)
    if expanded or tracing_override or dropped or filled_scoring:
        # tasks came from the agent (e.g. a GAIA dataset), not the file, or tracing was
        # switched on the command line: record what actually ran for optimize and report
        with open(copied) as f:
            dumped = json.load(f)
        if expanded:
            dumped["tasks"] = cfg.tasks
        if (expanded or filled_scoring) and cfg.scoring:
            dumped["scoring"] = cfg.scoring
        if tracing_override or dropped:
            dumped["otel"] = cfg.otel
        with open(copied, "w") as f:
            json.dump(dumped, f, indent=2, default=str)
    if dropped:
        print(
            f"note: shared trace dump path {dropped!r} ignored for a multi-task run; "
            "each task writes its own query_<i>/otel_traces.duckdb",
            file=sys.stderr,
        )
    _print_tracing(cfg, out, multi=len(tasks) > 1)
    # the copied config still holds the tasks it shipped with, so only a --query override needs
    # recording separately: without this the run dir would claim tasks that never ran
    if args.query:
        with open(os.path.join(out, "tasks.json"), "w") as f:
            json.dump({"tasks": tasks}, f, indent=2, default=str)
    if len(tasks) <= 1:
        from pace_agent.errors import PaceAgentError
        from pace_agent.profile.profiler import write_failure

        try:
            profile(agent_path, cfg, out)
        except Exception as e:  # noqa: BLE001 - a failure is recorded, not just printed
            write_failure(agent_path, cfg, tasks[0], out, e)
            print(
                f"error: {e}" if isinstance(e, PaceAgentError) else f"error: {e!r}",
                file=sys.stderr,
            )
            # the typed exit codes (stalled, browser, provider, config) must survive being recorded
            rc = e.exit_code if isinstance(e, PaceAgentError) else 1
        else:
            print(f"wrote {out}  (run `pace-agent report {out}` for the report)")
            rc = 0
    else:
        rc = _profile_multi(agent_path, cfg, tasks, out)
    if trace:
        _finish_trace(out)
    return rc


def _finish_trace(out):
    """Finish a traced profile: time page observation on this (the capture) host for every
    browser task, and write the manifest that says what the trace can replay. A run in which
    no task recorded a trajectory gets no manifest."""
    from pace_agent.trace import measure_capture_observation, task_dirs, write_manifest

    if not (os.path.isdir(out) and task_dirs(out)):
        return
    # the capture host's page observation, timed as `replay` times a target host's, so a
    # replay elsewhere can substitute its own observation cost for the captured one
    try:
        baselines = measure_capture_observation(out)
    except Exception as e:  # noqa: BLE001 - the trace replays without it
        print(
            f"warning: could not time page observation on the capture host "
            f"({type(e).__name__}: {e}); browser replays of this trace will keep the "
            "capture host's observation cost in their end to end",
            file=sys.stderr,
        )
        baselines = {}
    m = write_manifest(out, capture_observe=baselines)
    n_req = sum(t["llm_requests"] for t in m["tasks"])
    print(
        f"trace: {m['n_tasks']} task(s), {n_req} model request(s) recorded"
        + (
            f", workload {m['workload_digest']}; re-time it on a platform with "
            f"`pace-agent replay {out} --scope llm,tools --llm <platform.json>`"
            if m["replayable"]
            else "; NOT replayable: a recorded response has no request"
        )
    )


def _profile_multi(agent_path, cfg, tasks, out):
    from pace_agent.env import capture_env
    from pace_agent.parallel import run_parallel, worker_cpu_plan
    from pace_agent.pinning import cpu_spec
    from pace_agent.profile.profiler import profile_task, task_identity
    from pace_agent.rundir import RunDir

    # each query is independent -> run them across pinned-core worker processes (or sequentially
    # when parallel<=1). Per-query replay timing still runs sequentially inside each profile.
    # clamped because a pool never starts more workers than tasks, and env.json has to describe
    # the run that happened
    workers = min(getattr(cfg, "parallel", 1) or 1, len(tasks))
    cores = getattr(cfg, "cores_per_worker", 1)

    # env is identical across workers (same host) -> capture once at the run root, not per query,
    # extended with the worker layout the pool will apply (workers pin themselves, and they do
    # not write their own env.json)
    cfg.write_env = False
    env = capture_env()
    if workers > 1:
        env["pinning"] = {
            **(env.get("pinning") or {}),
            "parallel": workers,
            "cores_per_worker": cores,
            "worker_cpus": [cpu_spec(c) for c in worker_cpu_plan(workers, cores)],
        }
    RunDir(out).write_env(env)

    from pace_agent.watchdog import stall_limit_s

    stall = stall_limit_s()
    print(
        f"[profile] starting {len(tasks)} task(s): workers={workers} cores/worker={cores} "
        f"stall limit={f'{stall:g}s with no progress' if stall else 'off'}",
        flush=True,
    )
    args = [
        (agent_path, cfg, task, os.path.join(out, f"query_{i}"), i, len(tasks))
        for i, task in enumerate(tasks)
    ]
    per = run_parallel(profile_task, args, workers=workers, cores_per_worker=cores)

    gold_key = score.resolve(getattr(cfg, "scoring", None))
    # a worker killed outright never reached its own failure path, so the parent's placeholder row
    # arrives unnamed and ungraded; finish it here so every task is named, graded like any other
    # failure, and has a result.json of its own
    for i, (row, task) in enumerate(zip(per, tasks)):
        # any row a worker produced, success or failure, carries its timings
        if "e2e" in row:
            continue
        row.update(
            {
                "cmd": "profile",
                "agent": agent_path,
                "query": (task or {}).get("query"),
                "completed": False,
                "steps": 0,
                "answer": None,
                "e2e": {"n": 0},
                "per_node": {},
                "run_metrics": {},
            }
        )
        row.update(task_identity(task))
        if gold_key:
            row.update(
                score.grade(
                    None, (task or {}).get(gold_key), getattr(cfg, "scoring", None)
                )
            )
        RunDir(os.path.join(out, f"query_{i}")).write_result(row)

    def _s(r, *path):
        for k in path:
            r = (r or {}).get(k, {})
        return r or 0

    observe_speedups = [
        (r.get("observe_ab") or {}).get("speedup")
        for r in per
        if (r.get("observe_ab") or {}).get("speedup")
    ]
    agg = {
        "n_queries": len(per),
        "answered": sum(bool(r.get("completed")) for r in per),
        "n_errors": sum(bool(r.get("error")) for r in per),
        "e2e_median_total_s": sum(_s(r, "e2e", "median") for r in per),
        "total_llm_calls": sum(_s(r, "run_metrics", "llm_calls") for r in per),
        "total_nodes_traversed": sum(
            _s(r, "run_metrics", "nodes_traversed") for r in per
        ),
        "total_context_tokens": sum(
            _s(r, "run_metrics", "context_tokens_total") for r in per
        ),
        "total_cached_tokens": sum(
            _s(r, "run_metrics", "cached_tokens_total") for r in per
        ),
        "total_output_tokens": sum(
            _s(r, "run_metrics", "output_tokens_total") for r in per
        ),
        "total_reasoning_tokens": sum(
            _s(r, "run_metrics", "reasoning_tokens_total") for r in per
        ),
        "total_non_model_cpu_s": sum(
            _s(r, "attribution", "non_model_cpu") for r in per
        ),
        # in-run observe A/B (browser agents); the projected E2E speedup comes from `pace-agent replay`
        "observe_speedup_median": (
            statistics.median(observe_speedups) if observe_speedups else None
        ),
        "per_node_total_ms": {
            n: sum(
                ((r.get("per_node") or {}).get(n) or {}).get("total_ms", 0) for r in per
            )
            for n in sorted({n for r in per for n in (r.get("per_node") or {})})
        },
    }
    char = _characterization_rollup(per)
    if char:
        agg["characterization"] = char
    if gold_key:
        agg.update(score.aggregate(per))
        agg["scoring"] = {"gold_key": gold_key}
    RunDir(out).write_result(
        {
            "cmd": "profile_multi",
            "agent": agent_path,
            "impl": getattr(cfg, "impl", "pace"),
            "per_query": [
                {
                    "query": r.get("query"),
                    "answer": r.get("answer"),
                    "completed": r.get("completed"),
                    # browser agents make no PaceAgentTool calls; steps = iterations
                    "steps": r.get("steps"),
                    "error": r.get("error"),
                    **{
                        k: r[k]
                        for k in (
                            "gold",
                            "match_strict",
                            "match_loose",
                            "task_id",
                            "trial",
                        )
                        if k in r
                    },
                    **r.get("run_metrics", {}),
                    # per-task e2e is at r["e2e"], not r["stats"]
                    "e2e_median": _s(r, "e2e", "median"),
                }
                for r in per
            ],
            "aggregate": agg,
        }
    )
    graded_line = (
        f" match=strict:{agg.get('auto_match_strict')} "
        f"loose:{agg.get('auto_match_loose')}/{agg.get('n_scored')}"
        + (f" (+{agg['n_unscored']} ungraded)" if agg.get("n_unscored") else "")
        if gold_key
        else ""
    )
    hats = agg.get("pass_k")
    if hats:
        graded_line += " " + " ".join(
            f"pass^{k}={hats[k]:.3f}" for k in sorted(hats, key=int)
        )
    print(
        f"[profile] finished: completed={agg['answered']}/{len(per)} "
        f"errors={agg['n_errors']}{graded_line}",
        flush=True,
    )
    # reprint the failures here: in a 90-task log the originals have long scrolled off
    for i, r in enumerate(per):
        if r.get("error"):
            print(
                f"[profile {i + 1}/{len(per)}] failed: {str(r.get('query'))[:60]!r}: {r['error']}",
                file=sys.stderr,
                flush=True,
            )
    print(
        f"wrote {out} ({len(per)} queries)  (run `pace-agent report {out}` for the report)"
    )
    print(json.dumps(agg, indent=2, default=str))
    if agg["n_errors"] == len(per):
        # a task failing is expected (live sites, stalls) and never aborts the batch, but a run in
        # which nothing succeeded produced no measurement and must not look like a good run
        print(
            f"error: every task failed ({len(per)}/{len(per)}); see the failures above",
            file=sys.stderr,
        )
        return 1
    return 0


def _characterization_rollup(per):
    """Characterization across a suite, including how many tasks still had to record an
    outlier because no better run was available."""
    chars = [r["characterization"] for r in per if r.get("characterization")]
    if not chars:
        return None

    def tally(key):
        labels = [c[key] for c in chars if c.get(key) is not None]
        return dict(sorted(Counter(labels).items()))

    def median(key):
        return round(statistics.median(c.get(key, 0) for c in chars), 4)

    return {
        "n_tasks": len(chars),
        "live_runs_total": sum(c.get("n_runs", 0) for c in chars),
        "modal_share_median": median("modal_share"),
        "normalized_entropy_median": median("normalized_entropy"),
        "stability": tally("stability"),
        "work_stability": tally("work_stability"),
        "verdict": tally("verdict"),
        "n_recorded_outliers": sum(bool(c.get("selected_is_outlier")) for c in chars),
    }


def cmd_trace_generate(args):
    """Deprecated: `profile --trace` (the default output directory is named after "trace")."""
    if not args.out and args.agent and args.config:
        args.out = _out_dir(args, load_config(args.config).workload or "trace")
    return cmd_profile(args, record_requests=True)


def _scope(value):
    """`replay --scope`: what is re-timed, any of the tools, the model (llm) and the sandbox,
    in any order."""
    parts = frozenset(p.strip() for p in value.split(",") if p.strip())
    if not parts or not parts <= set(_SCOPE_PARTS):
        raise argparse.ArgumentTypeError(
            f"{value!r} is not a scope; combine tools, llm and sandbox, e.g. llm,tools"
        )
    return parts


def _scope_text(scope):
    return ",".join(p for p in _SCOPE_PARTS if p in scope)


def cmd_replay(args):
    """Re-time a recorded run: its tools on this host (`--scope tools`), its model on the
    platform in `--llm` (`--scope llm`), its sandbox calls run again on this host
    (`--scope sandbox`), or any combination (`--scope llm,tools,sandbox`)."""
    if args.repeat < 1:
        print("error: --repeat must be >= 1")
        return 2
    # the built-in tier unless --provider names one ("pace" would select a provider
    # registered under that name)
    scope, impl = args.scope, args.provider or "optimized"
    tools, sandbox = "tools" in scope, "sandbox" in scope
    if args.optimized_tools is not None and not tools:
        print(
            f"warning: --optimized-tools compares the tools, which --scope "
            f"{_scope_text(scope)} does not; ignored",
            file=sys.stderr,
        )
    optimized_tools = args.optimized_tools != "off"
    if tools and args.optimized_tools in (None, "auto"):
        from pace_agent.optimize import resolve_optimized_tools

        if not resolve_optimized_tools(args.run_dir, impl, args.agent):
            optimized_tools = False
            print(
                "no optimized tools for this run; timing the original tools only",
                file=sys.stderr,
            )
    if sandbox and not tools:
        # the agent runs again to reach its sandbox calls, on the original tools only
        optimized_tools = False
    paths = "both" if optimized_tools else "naive"
    if "llm" not in scope:
        if args.llm_config:
            print(
                f"error: --llm re-times the model, which --scope {_scope_text(scope)} "
                f"does not; use --scope {_scope_text(scope | {'llm'})} to re-time it too"
            )
            return 2
        ignored = [
            flag
            for dest, flag in _MODEL_OPTIONS.items()
            if getattr(args, dest) is not None
        ]
        if ignored:
            print(
                f"warning: {', '.join(ignored)} only apply when --scope includes llm; "
                "ignored",
                file=sys.stderr,
            )
        from pace_agent.optimize import optimize

        r = optimize(
            args.run_dir,
            impl=impl,
            num_runs=args.repeat,
            replay=paths,
            optimized_tools=optimized_tools,
            agent=args.agent,
            sandbox=sandbox,
        )
        rc = _print_optimize(r, impl)
        _print_sandbox(r)
        return rc
    if args.run_dir.endswith(".duckdb"):
        if os.path.basename(args.run_dir) != "otel_traces.duckdb":
            print(
                "error: --scope llm replays a run directory; pass the directory holding "
                "this dump as otel_traces.duckdb"
            )
            return 2
        args.run_dir = os.path.dirname(os.path.abspath(args.run_dir))
    if not args.llm_config:
        print(
            f"error: --scope {_scope_text(scope)} re-times the model, so it "
            "needs --llm <platform.json> (the platform's endpoint: the `llm` block of a "
            "run config)"
        )
        return 2
    from pace_agent import trace

    # unset model options keep trace.replay's own defaults
    model_options = {
        k: v
        for k, v in (("decode", args.decode), ("warmup", args.llm_warmup))
        if v is not None
    }
    r = trace.replay(
        args.run_dir,
        load_config(args.llm_config),
        platform=args.platform,
        num_runs=args.repeat,
        impl=impl,
        cpu=tools or sandbox,
        agent=args.agent,
        tools_replay=paths,
        optimized_tools=optimized_tools,
        sandbox=sandbox,
        **model_options,
    )
    rc = _print_trace_replay(r, impl)
    _print_sandbox(r)
    return rc


def _print_sandbox(r):
    """The replay's sandbox calls, when the run has any."""
    from pace_agent.sandbox import describe

    if r.get("sandbox"):
        print(describe(r["sandbox"]))


def cmd_trace_replay(args):
    """Deprecated: `replay --scope llm,tools` (`--no-cpu`: `--scope llm`)."""
    from pace_agent import trace

    if not args.config:
        print(
            "error: trace-replay requires --config (the target platform's llm endpoint, "
            "same `llm`/`llm_backend` block as a profile config)"
        )
        return 2
    r = trace.replay(
        args.trace_dir,
        load_config(args.config),
        platform=args.platform,
        num_runs=args.num_runs,
        impl=args.impl,
        decode=args.decode,
        cpu=not args.no_cpu,
        warmup=args.warmup,
        agent=args.agent,
    )
    return _print_trace_replay(r, args.impl)


def _print_trace_replay(r, impl):
    agg = r["aggregate"]
    same = agg["response_match"]

    def sec(x):
        return f"{x:.1f}s" if isinstance(x, (int, float)) else "n/a"

    def num(x, fmt):
        return format(x, fmt) if isinstance(x, (int, float)) else "n/a"

    print(
        f"model: {sec(agg['llm_recorded_s'])} recorded -> {sec(agg['llm_platform_s'])} on "
        f"'{r['platform']['label']}' over {agg['llm_calls']} call(s)  "
        f"(TTFT p50 {num(agg['ttft_median_s'], '.3f')}s, decode p50 "
        f"{num(agg['decode_tok_s_median'], '.1f')} tok/s; "
        f"{same['identical']}/{same['n']} responses identical to the recording"
        + (f", {same['unavailable']} not comparable" if same.get("unavailable") else "")
        + ")"
    )
    cand = agg.get("e2e_candidate_s")
    print(
        f"E2E on this platform: {sec(agg['e2e_reference_s'])}"
        + (f" -> {sec(cand)} with the '{impl}' CPU tier" if cand else "")
        + (" with the original tools" if r.get("optimized_tools") is False else "")
        + f"  (model share {num(agg['model_share'], '.0%')}; recorded "
        f"{sec(agg['e2e_recorded_s'])})"
    )
    print(
        f"workload {agg['workload_digest']}  ·  wrote {os.path.basename(r['path'])} "
        "and report.md"
    )
    if not agg["valid"]:
        print(f"INVALID: {agg['invalid_reason']}", file=sys.stderr)
        return 1
    return 0


def cmd_optimize(args):
    """Deprecated: `replay --scope tools`."""
    from pace_agent.optimize import optimize

    r = optimize(
        args.run_dir, impl=args.impl, num_runs=args.num_runs, replay=args.replay
    )
    return _print_optimize(r, args.impl)


def _print_baseline(r):
    """What a tools replay with the optimized tools off measured: the original tools' E2E."""
    agg = r.get("aggregate")
    if agg is not None:
        e = agg.get("e2e") or {}
        print(
            f"replayed with the original tools: {agg.get('n_scored')}/{agg.get('n_tasks')} "
            f"task(s), total E2E {e.get('reference_total_s', 0):.3f}s, "
            f"{agg.get('n_failed', 0)} failed"
            + (
                f", {agg['n_no_browser']} with nothing to replay"
                if agg.get("n_no_browser")
                else ""
            )
        )
        if not agg.get("valid", True):
            print(f"INVALID: {agg.get('invalid_reason')}", file=sys.stderr)
            return 1
        return 0
    if not r.get("valid", True):
        print(f"replay INVALID: {r.get('invalid_reason')}")
        return 1
    ref = (r.get("e2e") or {}).get("reference") or {}
    if r.get("replay_mode") == "browser-e2e":
        print(
            f"replayed E2E with the original tools: {ref.get('median', 0):.2f}s "
            f"[measured]  [{r.get('n_snapshots')} pages x{r.get('reps')}]"
        )
    else:
        source = (r.get("e2e_source") or {}).get("reference", "measured")
        print(
            f"E2E naive {ref.get('median', 0) * 1e3:.2f} ms [{source}] "
            "with the original tools"
        )
    return 0


def _print_optimize(r, impl):
    if r.get("optimized_tools") is False:
        return _print_baseline(r)
    agg = r.get("aggregate")
    if agg and r.get("mode") == "browser-snapshot":
        e = agg.get("e2e") or {}
        print(
            f"observe: naive {agg.get('observe_naive_ms_median', 0):.1f} -> "
            f"pace {agg.get('observe_pace_ms_median', 0):.1f} ms/observe "
            f"({agg.get('observe_speedup_median')}x median)  "
            f"[{agg.get('n_scored')}/{agg.get('n_tasks')} valid, "
            f"{agg.get('n_parity_fail', 0)} parity-fail, {agg.get('n_failed', 0)} error"
            + (
                f", {agg['n_no_browser']} without browser (nothing to optimize)"
                if agg.get("n_no_browser")
                else ""
            )
            + f"; {agg.get('total_snapshots')} snapshots]"
        )
        print(
            f"E2E: {e.get('reference_total_s', 0):.0f}s -> "
            f"{e.get('candidate_total_s', 0):.0f}s  "
            f"({e.get('speedup')}x, {e.get('pct_faster')}% faster)"
        )
        bd = e.get("breakdown_total_s") or {}
        print("  breakdown (s): " + "  ".join(f"{k}={v}" for k, v in bd.items()))
        if not agg.get("valid", True):
            print(f"INVALID: {agg.get('invalid_reason')}", file=sys.stderr)
            return 1
        return 0
    if agg and r.get("mode") == "browser-e2e":
        e, live = agg.get("e2e") or {}, agg.get("live_equivalent") or {}
        src = agg.get("e2e_source") or {}
        # an invalid aggregate claims no speedup: the times are the valid subset's, for context
        if agg.get("valid", True) and e.get("speedup") is not None:
            claim = (
                f"{e['speedup']}x, {e.get('pct_faster')}% faster; "
                f"per-task median {e.get('speedup_median')}x"
            )
        else:
            claim = "no speedup claimed"
        print(
            f"replayed E2E: naive {e.get('reference_total_s', 0):.1f}s "
            f"[{src.get('reference')}] -> pace {e.get('candidate_total_s', 0):.1f}s "
            f"[{src.get('candidate')}]  ({claim})  "
            f"[{agg.get('n_scored')}/{agg.get('n_tasks')} valid, "
            f"{agg.get('n_parity_fail', 0)} parity-fail, {agg.get('n_failed', 0)} "
            f"diverged/error; {agg.get('total_snapshots')} pages]"
        )
        if live.get("pct_faster") is not None:
            print(
                f"live-equivalent E2E: {live.get('reference_total_s', 0):.0f}s -> "
                f"{live.get('candidate_total_s', 0):.0f}s "
                f"({live.get('pct_faster')}% faster)"
            )
        if not agg.get("valid", True):
            print(f"INVALID: {agg.get('invalid_reason')}", file=sys.stderr)
            return 1
        return 0
    if r.get("replay_mode") == "browser-e2e" and not agg:
        if not r.get("e2e"):
            print(f"replay INVALID: {r.get('invalid_reason')}")
            return 1
        if r["e2e"].get("candidate") is None:
            print(
                f"replayed E2E: naive {r['e2e']['reference']['median']:.2f}s [measured]  "
                f"[{r.get('n_snapshots')} pages x{r.get('reps')}]"
            )
            print(f"replay INVALID: {r.get('invalid_reason')}")
            return 1
        e, live = r["e2e"], r.get("live_equivalent") or {}
        src = r.get("e2e_source") or {}
        sp = r.get("e2e_speedup")
        # an invalid run claims no speedup: its times are shown, its comparison is not
        faster = f", {e.get('pct_faster')}% faster" if sp else ""
        print(
            f"replayed E2E: naive {e['reference']['median']:.2f}s [{src.get('reference')}]"
            f" -> pace {e['candidate']['median']:.2f}s [{src.get('candidate')}]  "
            f"({f'{sp:.2f}x' if sp else 'n/a'}{faster})  "
            f"[{r.get('n_snapshots')} pages x{r.get('reps')}]"
        )
        if live.get("pct_faster") is not None:
            print(
                f"live-equivalent E2E: {live.get('reference_s', 0):.1f}s -> "
                f"{live.get('candidate_s', 0):.1f}s ({live.get('pct_faster')}% faster)"
            )
        print(f"observe and op parity all pass: {r.get('parity_all_pass')}")
        if not r.get("valid", True):
            print(f"replay INVALID: {r.get('invalid_reason')}")
            return 1
        return 0
    if agg:
        print(
            f"multi-task replay: {agg.get('n_tasks')} tasks, "
            f"{agg.get('n_failed', 0)} failed, {agg.get('n_invalid', 0)} invalid, "
            + (
                f"{agg['n_no_browser']} with nothing to optimize, "
                if agg.get("n_no_browser")
                else ""
            )
            + f"modes={agg.get('replay_modes', {})}"
        )
        return 0 if agg.get("valid", False) else 1
    tasks = r.get("tasks")
    snapshot_modes = ("html-replay", "browser-snapshot")
    if (
        tasks is not None
        or r.get("mode") in snapshot_modes
        or r.get("replay_mode") in snapshot_modes
    ):
        for t in tasks or [r]:
            on, op = t.get("observe_naive_ms", {}), t.get("observe_pace_ms", {})
            sp = t.get("observe_speedup")
            line = (
                f"[{t.get('task') or t.get('trajectory') or 'trace'}] "
                f"observe naive {on.get('median', 0):.2f} -> pace {op.get('median', 0):.3f} ms"
                + (f" ({sp:.1f}x)" if sp else "")
                + f"  [{t.get('n_snapshots', '?')} snapshots x{t.get('reps', '?')}]"
            )
            e = t.get("e2e") or {}
            if e:
                line += (
                    f"  | E2E {e['reference']['median']:.1f}s -> "
                    f"{e['candidate']['median']:.1f}s ({e.get('pct_faster')}% faster)"
                )
            print(line)
        return 0
    if r.get("replay_mode") == "llm-only":
        print(f"replay: nothing to optimize ({r.get('invalid_reason')})")
        return 0
    if not r.get("valid", True):
        print(f"replay INVALID: {r.get('invalid_reason', 'zero candidate coverage')}")
        return 1
    ref, cand = r.get("reference_impl", "naive"), r.get("candidate_impl", impl)
    e2e = r.get("e2e") or {"reference": r["e2e_naive"], "candidate": r["e2e_pace"]}
    sp = r.get("e2e_speedup")
    tail = f" ({sp:.2f}x)" if sp else ""
    src = r.get("e2e_source") or {}
    ref_src = f" [{src['reference']}]" if src else ""
    cand_src = f" [{src['candidate']}]" if src else ""
    print(
        f"E2E {ref} {e2e['reference']['median'] * 1e3:.2f}{ref_src} -> "
        f"{cand} {e2e['candidate']['median'] * 1e3:.2f}{cand_src} ms{tail}"
    )
    proj = r.get("e2e_projected_candidate")
    if proj:
        print(f"projected {cand} E2E: {proj['median'] * 1e3:.2f} ms")
    cov = r.get("coverage")
    if cov:
        print(
            f"candidate coverage: {cov.get('candidate_calls', 0)}/"
            f"{cov.get('total_calls', 0)} calls"
        )
    print(f"parity all pass: {r['parity_all_pass']}")
    return 0 if r["parity_all_pass"] else 1


def cmd_report(args):
    from pace_agent.report.render import render

    path = render(args.run_dir)
    print(open(path).read())
    return 0


def cmd_bench_tools(args):
    if args.repeat is not None and args.repeat < 1:
        print("error: --repeat must be >= 1")
        return 2
    cfg = load_bench_config(args.config) if args.config else _default_bench_config()
    tiers = tuple(t.strip() for t in args.tiers.split(",") if t.strip())
    if not tiers:
        print("error: --tiers must name at least one tier")
        return 2
    rows = bench_tools(cfg, tiers=tiers, repeat=args.repeat)
    _print_bench(rows, tiers)
    return 0


def _print_bench(rows, tiers):
    has_cmp = {"naive", "optimized"} <= set(tiers)
    print(
        f"{'op':22s}{'bucket':16s}{'status':8s}"
        + "".join(f"{t + ' med(ms)':18s}" for t in tiers)
        + ("speedup [95% CI]         n     CV     parity" if has_cmp else "")
    )
    for r in rows:
        if r["status"] == "skip":
            print(f"{r['op']:22s}{r['bucket']:16s}{'skip':8s}{r.get('reason', '')}")
            continue
        line = f"{r['op']:22s}{r['bucket']:16s}{'ok':8s}"
        for t in tiers:
            cell = r["tiers"].get(t)
            if cell is None:
                line += f"{'skip':18s}"
            elif "fallback" in cell:
                line += f"{'=naive':18s}"
            else:
                line += f"{cell['median'] * 1e3:<18.3f}"
        if "speedup" in r:
            sp, ci = r["speedup"], r.get("speedup_ci")
            cand = r["tiers"].get("optimized", {})
            n = cand.get("n") or r["tiers"]["naive"].get("n") or 0
            cv = cand.get("cv")
            ci_s = f"[{ci[0]:.1f}, {ci[1]:.1f}]" if ci else ""
            # a fast candidate is noise-prone; flag runs the user should repeat pinned
            cv_s = (
                (f"{cv * 100:.0f}%" + ("!" if cv > 0.10 else ""))
                if cv is not None
                else "-"
            )
            line += (
                f"{(f'{sp:.2f}x' if sp else '-'):9s}{ci_s:16s}"
                f"{n:<6d}{cv_s:>6s}  {'PASS' if r['parity'] else 'FAIL'}"
            )
        print(line)


def main(argv=None):
    # local import: characterize reaches back into replay, which imports pace_agent.config
    from pace_agent.tracing.session import add_otel_args
    from pace_agent.characterize.select import STRATEGIES
    from pace_agent.optimize import REPLAY_PATHS
    from pace_agent.trace import DECODE_POLICIES

    p = argparse.ArgumentParser(
        prog="pace-agent",
        description="PACE Agent: profile an agent run, report on it, and replay it.",
        epilog=_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    # where `check --llm` used to go (`pace-agent --llm URL check`); still accepted
    p.add_argument(
        "--llm",
        default=os.environ.get("PACE_AGENT_LLM_ENDPOINT"),
        help=argparse.SUPPRESS,
    )
    # the deprecated commands are left out of the metavar and have no help, so they stay hidden
    sub = p.add_subparsers(
        dest="cmd", metavar="{profile,report,replay,studio-import,check,bench}"
    )

    def add_profile_args(parser):
        parser.add_argument(
            "--benchmark",
            metavar="NAME",
            choices=_benchmark_names(),
            help="bundled benchmark; runs its default agent. "
            "Names: %s. --list prints the same names." % ", ".join(_benchmark_names()),
        )
        parser.add_argument(
            "agent",
            nargs="?",
            help="custom agent: an importable module or a Python file. "
            "A bundled name still works; prefer --benchmark NAME",
        )
        parser.add_argument(
            "--config",
            help="run config JSON: LLM endpoint, tasks and run settings (required)",
        )
        parser.add_argument(
            "--out",
            metavar="DIR",
            help="output directory (default: pace_agent_results/<timestamp>_<workload>)",
        )
        parser.add_argument(
            "--query",
            action="append",
            metavar="Q",
            help="run this query instead of the config's tasks (repeatable)",
        )
        # LIVE runs sampled before recording; distinct from num_runs, which replays.
        parser.add_argument(
            "--characterize",
            "--characterize-runs",
            dest="characterize_runs",
            type=int,
            default=None,
            metavar="N",
            help="run the agent N times live and record the most representative run "
            "(default 1: record the first run)",
        )
        parser.add_argument(
            "--characterize-strategy",
            dest="characterize_strategy",
            choices=STRATEGIES,
            default=None,
            help="how the representative run is picked (default: auto)",
        )
        add_otel_args(parser)

    pp = sub.add_parser(
        "profile",
        help="record an agent run (--trace: also replayable on other platforms)",
        description="Record an agent run, re-time it, and attribute where its time went.",
    )
    add_profile_args(pp)
    pp.add_argument(
        "--trace",
        action="store_true",
        help="also store every model request, so the run can be replayed with "
        "--scope llm or llm,tools",
    )
    pp.add_argument(
        "--list",
        action="store_true",
        help="list the bundled benchmarks: " + ", ".join(_benchmark_names()),
    )

    prep = sub.add_parser(
        "report",
        help="render report.md for a run and print it",
        description="Render report.md from a run's profile and replays, and print it.",
    )
    prep.add_argument("run_dir", help="a profile output directory")

    prp = sub.add_parser(
        "replay",
        help="re-time a recorded run: its tools, its model on a platform, or both",
        description="Re-time a recorded run. The agent's path always comes from the "
        "recording, so every replay runs the same workload.",
    )
    prp.add_argument(
        "run_dir",
        help="a profile output directory, or its otel_traces.duckdb dump (--scope tools)",
    )
    prp.add_argument(
        "--scope",
        type=_scope,
        default="tools",
        metavar="SCOPE",
        help="what is re-timed, any combination of: tools (on this host), llm (the model "
        "on the --llm platform), sandbox (the recorded sandbox calls run again on this "
        "host); the rest keeps its recorded time (default: tools)",
    )
    prp.add_argument(
        "--llm",
        dest="llm_config",
        metavar="PLATFORM.json",
        help="the platform the recorded model requests are sent to (the `llm` block of a "
        "run config); required when the scope includes llm",
    )
    prp.add_argument(
        "--optimized-tools",
        dest="optimized_tools",
        choices=("auto", "on", "off"),
        default=None,
        help="on: replay with the original and the optimized tools and compare them "
        "(speedup, parity); off: the original tools only; auto: on, unless the run has no "
        "optimized tool to compare, then the original tools only. Needs tools in --scope "
        "(default: auto)",
    )
    prp.add_argument(
        "--platform",
        metavar="NAME",
        help="label for an llm replay in the report (default: the endpoint's host)",
    )
    prp.add_argument(
        "--repeat",
        type=int,
        default=10,
        metavar="N",
        help="timed repetitions (default: 10)",
    )
    adv = prp.add_argument_group("advanced")
    adv.add_argument(
        "--provider",
        metavar="NAME",
        help="use this registered provider's implementations as the optimized tools "
        "(default: the built-in optimized tier)",
    )
    adv.add_argument(
        "--decode",
        choices=DECODE_POLICIES,
        help="fixed: ask the platform for exactly the recorded output length; "
        "capped: only cap it (default: fixed)",
    )
    adv.add_argument(
        "--llm-warmup",
        dest="llm_warmup",
        type=int,
        metavar="N",
        help="unrelated model calls sent before timing (default: 1)",
    )
    adv.add_argument(
        "--agent",
        metavar="SPEC",
        help="this host's copy of the agent, when the recorded one is not importable here",
    )

    from pace_agent.tracing.studio import DEFAULT_STUDIO_URL

    psi = sub.add_parser(
        "studio-import", help="send saved OpenTelemetry traces to AgentScope Studio"
    )
    psi.add_argument(
        "source", help="a profile directory, task directory, or OTLP JSONL file"
    )
    psi.add_argument(
        "--url",
        default=DEFAULT_STUDIO_URL,
        help=f"Studio URL (default: {DEFAULT_STUDIO_URL})",
    )
    psi.add_argument(
        "--include-content",
        action="store_true",
        help="also send recorded model/tool content and raw exception details",
    )
    psi.add_argument(
        "--task-status",
        action="store_true",
        help="fill unset task spans in older recordings from adjacent profile result.json files",
    )

    pc = sub.add_parser(
        "check",
        help="verify the install and optional capabilities",
        description="Verify the install and the optional capabilities PACE Agent can use.",
    )
    pc.add_argument(
        "--llm",
        dest="check_llm",
        metavar="URL",
        help="also probe this OpenAI-compatible endpoint "
        "(default: $PACE_AGENT_LLM_ENDPOINT)",
    )

    pb = sub.add_parser(
        "bench",
        help="micro-benchmark the built-in tool implementations",
        description="Time the built-in tool implementations (naive vs optimized) in "
        "isolation, with parity.",
    )
    # `bench tools ...`, the old spelling, still parses
    pb.add_argument("bench_cmd", nargs="?", choices=["tools"], help=argparse.SUPPRESS)
    pb.add_argument(
        "--list",
        action="store_true",
        help="list the registered tools and their tiers, grouped by bucket",
    )
    pb.add_argument(
        "--config",
        metavar="FILE",
        help="tool sizes to benchmark (default: the built-in set, as in "
        "configs/bench_tools.json)",
    )
    pb.add_argument(
        "--tiers",
        default="naive,optimized",
        help="comma-separated tiers to time (default: naive,optimized)",
    )
    pb.add_argument(
        "--repeat",
        type=int,
        default=None,
        metavar="N",
        help="timed samples per tier (default: 20)",
    )

    # deprecated spellings: hidden, still working, each naming what replaces it
    add_profile_args(sub.add_parser("trace-generate"))

    ptr = sub.add_parser("trace-replay")
    ptr.add_argument("trace_dir")
    ptr.add_argument("--config")
    ptr.add_argument("--platform")
    ptr.add_argument("--num-runs", dest="num_runs", type=int, default=10)
    ptr.add_argument("--impl", default="pace")
    ptr.add_argument("--decode", choices=DECODE_POLICIES, default="fixed")
    ptr.add_argument("--warmup", type=int, default=1)
    ptr.add_argument("--no-cpu", dest="no_cpu", action="store_true")
    # this host's copy of the trace's agent, for a CPU half that re-imports it
    ptr.add_argument("--agent")

    popt = sub.add_parser("optimize")
    popt.add_argument(
        "run_dir", help="profile run directory, or its otel_traces.duckdb dump"
    )
    popt.add_argument("--impl", default="pace")
    popt.add_argument("--num-runs", dest="num_runs", type=int, default=10)
    # unset: deterministic runs replay the naive path; browser runs only time the observe A/B
    popt.add_argument(
        "--replay",
        choices=REPLAY_PATHS,
        default=None,
        help="replay the naive path, the optimized path, or both end to end, and project "
        "the path not replayed (default: a deterministic run replays naive; a browser run "
        "only times the observe A/B and projects the E2E)",
    )

    args = p.parse_args(argv)
    from pace_agent.errors import PaceAgentError

    if args.cmd in _DEPRECATED:
        print(
            f"warning: `pace-agent {args.cmd}` is deprecated; use `{_replacement(args)}`",
            file=sys.stderr,
        )
    try:
        if args.cmd == "check":
            return cmd_check(args)
        if args.cmd == "bench":
            return cmd_tools_list(args) if args.list else cmd_bench_tools(args)
        if args.cmd == "profile":
            return cmd_examples_list(args) if args.list else cmd_profile(args)
        if args.cmd == "report":
            return cmd_report(args)
        if args.cmd == "replay":
            return cmd_replay(args)
        if args.cmd == "studio-import":
            from pace_agent.tracing.studio import import_traces

            spans, files = import_traces(
                args.source,
                args.url,
                include_content=args.include_content,
                task_status=args.task_status,
            )
            print(
                f"Sent {spans} spans from {files} trace file(s). Open Studio → Trace."
            )
            return 0
        if args.cmd == "trace-generate":
            return cmd_trace_generate(args)
        if args.cmd == "trace-replay":
            return cmd_trace_replay(args)
        if args.cmd == "optimize":
            return cmd_optimize(args)
    except PaceAgentError as e:
        print(f"error: {e}", file=sys.stderr)
        return e.exit_code
    except Exception as e:
        status = _endpoint_status(e)
        if status is None:
            raise
        hint = (
            "; check the key named by api_key_env (and subscription_header) in the "
            "--llm platform file"
            if status in (401, 403)
            else ""
        )
        print(
            f"error: the model endpoint answered HTTP {status}: "
            f"{getattr(e, 'message', e)}{hint}",
            file=sys.stderr,
        )
        return 1
    p.print_help()
    return 0


def _endpoint_status(error):
    """The HTTP status of an error the model endpoint answered with, else None."""
    import openai

    return error.status_code if isinstance(error, openai.APIStatusError) else None


if __name__ == "__main__":
    sys.exit(main())
