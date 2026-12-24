# AMD PACE-Agent

**AMD PACE-Agent** profiles the entire end-to-end heterogeneous agentic AI inference across
different compute units like CPU, GPU and accelerators.

- **Orchestration and tools** run on the host CPU (AMD EPYC™ Server CPUs, AMD Ryzen™ Processors).
- **LLM inference** may run on that same CPU (AMD PACE inference, ZenDNN, vLLM), on AMD Instinct™
  GPUs or AMD Radeon™ GPUs (ROCm™ Software + vLLM), or behind a remote OpenAI-compatible gateway.

> ✅ Real inference | ✅ Real tool execution | ✅ Real performance measurements | No synthetic delays | No dummy performance counters

As agentic AI systems move toward production, reproducible, end-to-end performance benchmarking is becoming a critical systems challenge. Unlike traditional LLM inference, agentic workloads involve dynamic execution paths, tool calls, orchestration, and heterogeneous CPU/GPU execution. Conventional LLM benchmarks fail to capture this complexity, making reliable performance comparisons, optimization, and deployment decisions increasingly difficult.

## What it does

An agent is a loop — `plan → act → observe` — whose execution path varies from run to run.
PACE-Agent profiles a real agent as-is, captures a statistically representative trajectory as a
portable trace, and deterministically replays selected components on any target platform so
hardware comparisons are isolated from path variance.

1. **End-to-end performance characterization** of the `plan → act → observe` loop across
   heterogeneous CPU + GPU/accelerator deployments.
2. **Bottleneck attribution** — separates LLM time, host-CPU tool time, and sandbox execution time.
3. **Representative-path capture (`--characterize`)** — samples N live runs and records the modal
   (most probable) execution path instead of an arbitrary outlier.
4. **Capture once, replay anywhere (`--scope`)** — re-times `llm`, `tools`, `sandbox`, or any
   combination across CPU-only, CPU+GPU, multi-GPU, or remote-gateway setups.
5. **Parity-gated CPU tool optimization** — compares `naive` reference tools against `optimized`
   and external `provider` implementations on recorded inputs and gates speedup claims on parity.
6. **OpenTelemetry trace visualization** — exports GenAI spans (`otel_traces.jsonl`,
   `otel_traces.duckdb`, or OTLP) for interactive exploration in AgentScope Studio and Jaeger UI.

## Install

The package is not published on PyPI; install it from this repository. Run every command from the
repository root:

```bash
pip install -e ./packages/pace_agent
```

This pulls the runtime dependencies (`numpy`, `msgpack`, `openai`, `langgraph`, `selenium`, GAIA /
nsjail helpers, and attachment readers such as `openpyxl` and `pdfminer.six`). Optional extras:

```bash
pip install -e "./packages/pace_agent[pdf]"    # host-side PDF text extraction (pdf_text_extract)
pip install -e "./packages/pace_agent[otel]"   # OpenTelemetry export (JSONL, DuckDB, OTLP)
```

Verify:

```bash
pace-agent check   # core imports, tools, and optional capability prerequisites
```

For GAIA, nsjail sandbox, or browser setup (`ffmpeg`, `NSJAIL_BIN`, Chrome, HF token, gateway env
vars), see **[docs/gaia-planner.md](docs/gaia-planner.md)**,
**[docs/nsjail-agent.md](docs/nsjail-agent.md)**, and
**[docs/browser-setup.md](docs/browser-setup.md)**.

## Usage

Deterministic evaluation is two commands — **profile** once to capture a representative trace,
then **replay** to re-time chosen components on any platform. `pace-agent report` renders the
latest results into `report.md`.

### 1. Profile — capture a representative trace

```bash
# List bundled benchmarks and example agents
pace-agent profile --list

# Capture a representative path (--characterize N) with model requests (--trace)
pace-agent profile --benchmark NAME --config run.json --characterize 10 --trace --out run/

# Render report.md from the recorded run
pace-agent report run/
```

- `--characterize N` runs the agent `N` times live, models the path distribution, and records the
  statistical mode (off by default, `characterize_runs: 1`).
- `--trace` also records every model request so `--scope llm` can re-time the model on other
  endpoints.
- `--otel` writes OpenTelemetry traces (`otel_traces.jsonl` + `otel_traces.duckdb`) instead of
  `trajectory.msgpack`; view them offline with `pace-agent studio-import run/`.
- You can also profile any custom agent (import spec, Python file, or compiled LangGraph) via
  `pace-agent profile <agent> --config run.json --out run/`, or
  [in one line from Python](#profile-your-own-agent-in-one-line).

### 2. Replay — re-time by `--scope`

`replay` re-times only the components named in `--scope` while keeping everything else from the
recording:

### Profile Model only:
```bash
# Model only — re-time recorded LLM requests on a target endpoint (requires --trace)
pace-agent replay run/ --scope llm --llm platform.json --platform NAME
```

### Profile Tools only:
```bash
# Tools only — re-time host-CPU tools here (model time kept from recording)
pace-agent replay run/ --scope tools --optimized-tools on     # original vs optimized tools
pace-agent replay run/ --scope tools --optimized-tools off    # original tools baseline only
```

### Profile Sandbox only:
```bash
# Sandbox only — re-run recorded sandbox calls (execute_code, provision, nsjail) on this host
pace-agent replay run/ --scope sandbox
```

### Profile combinations of LLM, Tools, Sanbox:
```bash
# Any combination — e.g. split CPU + GPU or full-host replay
pace-agent replay run/ --scope llm,tools --llm mi300x.json --platform mi300x --optimized-tools on
pace-agent replay run/ --scope tools,sandbox --optimized-tools on
pace-agent replay run/ --scope llm,tools,sandbox --llm mi300x.json --platform mi300x --optimized-tools on
```


Use `--provider NAME` to evaluate an installed external provider instead of the built-in
`optimized` tier. Every command, option, and default is listed in
[docs/pace-agent-commands.md](docs/pace-agent-commands.md).

### 3. Benchmark CPU tool tiers directly

```bash
pace-agent bench --list   # list registered tools and their tiers, grouped by bucket
pace-agent bench          # benchmark naive vs optimized candidates
```

## Benchmarks & datasets

All bundled benchmarks and reference agents share the same `profile → replay` adapter contract
(`pace-agent profile --benchmark <name>`):

```bash
pace-agent profile --list
```

| Benchmark / Agent | What it exercises |
|---|---|
| `webvoyager` | Live-web `observe → plan → act`; headless Chrome page observation and browser tool I/O |
| `gaia` | Multi-step GAIA planner + web browse + sandboxed `execute_code` / `provision` |
| `tau_bench_airline` | Multi-turn tool-calling and policy compliance in the airline reservation domain |
| `tau_bench_retail` | Multi-turn tool-calling and policy compliance in the retail support domain |
| `basic_example` | Minimal reference agent — smallest end-to-end retrieval + reasoning loop |
| `large_corpus_rag` | Retrieval-augmented generation over a large corpus (vector search, rerank, dedup heavy) |
| `testgen` | Cyclic unit-test author that generates and executes Python tests in a sandbox |
| `customer_support` | Multi-step support workflow combining retrieval and orchestration |
| `tool_agent` | Tool-calling agent that looks up and processes structured records |
| `sandbox_tool_agent` | Code-execution agent running model-generated code in a sandbox |

Ready-to-edit configs live in `packages/pace_agent/configs/` (including `gaia_run.example.json`,
`tau_bench_retail.example.json`, `tau_bench_airline.example.json`, `gaia_web_90.json`, and
cross-platform trace capture/replay configs for EPYC + AMD PACE and MI300X + vLLM).

## Profile your own agent in one line

Any compiled LangGraph — including one you already have — can be profiled with no
PACE Agent-specific code in the agent:

```python
from pace_agent import profile_invoke
run = profile_invoke(graph, inputs, return_run=True)
run["node_timings"]   # per-node CPU time; unattributed work stays visible
```

See **[docs/agent-integration.md](docs/agent-integration.md)** for `instrument()`, `@pace_agent.op`,
and running `pace-agent profile` on any graph.

## Configuration

`profile` takes a JSON run config:

```json
{
  "workload": "tau_bench_retail",
  "benchmark": {
    "max_tasks": 20,
    "max_turns": 30,
    "trials": 1
  },
  "llm": {
    "endpoint": "http://localhost:8000/v1",
    "model": "your-model-id",
    "api_key_env": "MY_LLM_KEY",
    "temperature": 0.0,
    "seed": 0,
    "max_tokens": 2048
  },
  "num_runs": 1,
  "warmup": 0,
  "parallel": 1,
  "telemetry": "off"
}
```

- **`benchmark`**: adapter-specific settings (validated against each adapter's schema).
- **`tasks` / `task_defaults`**: run a multi-task suite from one config; tasks are stored under
  `query_N/` with an aggregate summary at the root, and `pace-agent replay <run_dir>` replays the
  whole suite or a single `query_N/`.
- **`parallel` / `cores_per_worker`**: run independent tasks across pinned-core worker processes.
- **`scoring`**: optional `{"gold_key": "expected"}` block to grade answers (strict + loose).
- **Stall timeout**: tasks abort only when no observable step occurs for `600s` (override with
  `PACE_AGENT_MAX_TIMEOUT`, `0` disables).
- **`otel`**: enable OpenTelemetry export in config (`{"duckdb": true, "otlp_endpoint": "..."}`).
- **`telemetry`**: opt-in hardware counters — `"perf"` (cycles, IPC, cache) or `"uprof"`
  ([AMD uProf](https://www.amd.com/en/developer/uprof.html)).

### LLM endpoint and authentication

`llm` points at any OpenAI-compatible endpoint (auto-probes `/responses`, falls back to
`/chat/completions`, and supports Anthropic-compatible endpoints):

| Field | Meaning |
|---|---|
| `endpoint` | OpenAI-compatible endpoint, with or without trailing `/v1` |
| `model` | Model ID exactly as the endpoint expects it |
| `api_key_env` | Preferred: env var name (or list of names) holding the API key |
| `subscription_header` | Optional gateway header (e.g. `Ocp-Apim-Subscription-Key`) |
| `vision` / `image_format` | Enable multimodal input (`openai` data-URI or `anthropic` image block) |
| `temperature`, `max_tokens`, `seed` | Standard sampling controls (`seed` is sent to `/chat/completions`) |

## What does this enable?

- **Enterprise leaders**: Make confident deployment — hardware, infrastructure, and scaling decisions backed by reproducible performance insights.
- **Performance engineering teams**: Identify end-to-end system-level and ops-level bottlenecks and quantify the impact of kernel and runtime optimizations.
- **Researchers and students**: Develop, evaluate, and reproducibly demonstrate the performance gains of new agentic AI acceleration techniques.
- **Cross-platform benchmarking**: Consistently compare end-to-end agent performance across different hardware and deployment configurations.

Whether you're running inference on GPUs, CPUs, accelerators, or remote cloud endpoints, AMD PACE-Agent enables end-to-end profiling of agentic AI workloads across LLM inference, tool execution, and sandbox operations.

## Documentation

- **[docs/pace-agent-commands.md](docs/pace-agent-commands.md)** — `profile`, `report`, `replay`, `studio-import`, `check`, and `bench` with every option.
- **[docs/agent-integration.md](docs/agent-integration.md)** — profile any LangGraph agent in one line (`profile_invoke`, `instrument`, `@pace_agent.op`) and add new benchmark adapters.
- **[docs/deterministic-replay.md](docs/deterministic-replay.md)** — characterization (step 1), replay (step 2), and cross-platform re-timing (step 3).
- **[docs/providers.md](docs/providers.md)** — `naive` / `optimized` / `provider` tier model and registering external providers.
- **[docs/benchmark-methodology.md](docs/benchmark-methodology.md)** — measurement profiles, interleaving, bootstrap CIs, and tail-percentile gating.
- **[docs/trajectory-format.md](docs/trajectory-format.md)** — msgpack trajectory format and codec registry.
- **[docs/webvoyager.md](docs/webvoyager.md)** / **[docs/browser-setup.md](docs/browser-setup.md)** — browser runs and Chrome setup.
- **[docs/gaia-planner.md](docs/gaia-planner.md)** / **[docs/gaia-test-runbook.md](docs/gaia-test-runbook.md)** / **[docs/nsjail-agent.md](docs/nsjail-agent.md)** — GAIA planner and nsjail code sandbox.
- **[tests/testing.md](tests/testing.md)** — running the test suites (parity, coverage, E2E).
