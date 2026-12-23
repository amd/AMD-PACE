# PACE Agent commands

Three use cases: **profile** an agent run (optionally as a trace), **report** on it, and **replay** it.

```bash
pace-agent profile --benchmark webvoyager --config run.json --characterize 10 --trace --out run/     # 1. profile (+ trace)
pace-agent report run/                                                                              # 2. report
pace-agent replay run/ --scope tools --optimized-tools on                                           # 3. replay tools only
pace-agent replay run/ --scope llm,tools --llm mi300x.json --platform mi300x --optimized-tools on   # 3. replay model + tools
pace-agent replay run/ --scope tools,sandbox --optimized-tools on                                   # 3. replay tools + sandbox
```

## 1. Profile (and generate a trace)

```bash
pace-agent profile --benchmark NAME --config run.json [--characterize N] [--trace] [--out DIR]
pace-agent profile --list                     # bundled benchmarks
```

```
benchmarks (pace-agent profile --benchmark <name> --config <cfg>):
  basic_example        [showcase]
  customer_support     [standard]
  tool_agent           [standard]
  large_corpus_rag     [showcase]
  testgen              [showcase]
  sandbox_tool_agent   [standard]
  gaia                 [benchmark]
  tau_bench_airline    [benchmark]
  tau_bench_retail     [benchmark]
  webvoyager           [benchmark]
```

The word in brackets is `KIND`. `--list` prints it. The run does not change because of it.

- `showcase`: a demo agent, such as `basic_example` or `testgen`
- `standard`: an example agent to copy, such as `tool_agent`
- `benchmark`: a published suite, such as GAIA, WebVoyager, or TAU-Bench retail and airline

- `--benchmark NAME`: bundled suite; runs that suite's default agent. Required unless you pass a custom agent module or Python file.
- `--config run.json`: run config (LLM endpoint, tasks, ...). Required.
- `--characterize N`: run the agent N times live and record the most representative run. Default 1 (records the first run).
- `--characterize-strategy auto|mode|medoid|first`: how the representative run is picked. Default `auto`.
- `--trace`: also store every model request, so the run can be replayed with an `llm` scope. `"record_llm_requests": true` in the config does the same.
- `--out DIR`: output directory. Default `pace_agent_results/<timestamp>_<workload>`.
- `--query Q`: run this query instead of the config's tasks. Repeatable.
- `--otel`: record every LLM call, tool call and op as OpenTelemetry GenAI spans, written to `<out>/otel_traces.jsonl` (OTLP JSON) and to a DuckDB database derived from them (`<out>/otel_traces.duckdb`), and store the run there alone, with no `trajectory.msgpack` or `trace.json`: `replay` reads the dump; needs `pip install 'pace-agent[otel]'`. Everything else is set in the config's `"otel"` block: `"duckdb"` (a path; tracing from the config alone keeps the trajectory files too), `"enabled": false` (off), and OTLP export (message content only with `"otlp_content": true`).

`profile` times the original tools by default; comparing tool implementations is `replay`'s job.

## 2. Report

```bash
pace-agent report run/
```

Builds `report.md` from the profile plus every replay done so far, and prints it. `replay` also refreshes it.

## 3. Replay

```bash
# tools only: tools re-timed on this host, model time taken from the recording
pace-agent replay run/ --scope tools --optimized-tools on       # original vs optimized tools (strict)
pace-agent replay run/ --scope tools --optimized-tools off      # original tools only
pace-agent replay run/ --scope tools                            # auto (default): compare when there is something to compare

# model + tools: model re-timed on the endpoint, tools on this host (run profiled with --trace)
pace-agent replay run/ --scope llm,tools --llm mi300x.json --platform mi300x --optimized-tools on    # original vs optimized tools (strict)
pace-agent replay run/ --scope llm,tools --llm mi300x.json --platform mi300x --optimized-tools off   # original tools only

# model only (run profiled with --trace)
pace-agent replay run/ --scope llm --llm mi300x.json --platform mi300x

# sandbox: the recorded sandbox calls run again on this host (add it to any scope)
pace-agent replay run/ --scope sandbox                                     # sandbox only, original tools
pace-agent replay run/ --scope tools,sandbox --optimized-tools on          # original vs optimized tools + sandbox
pace-agent replay run/ --scope llm,tools,sandbox --llm mi300x.json --platform mi300x --optimized-tools on   # model + tools + sandbox
```

- `--scope`: what gets re-timed, any combination of `tools`, `llm` and `sandbox`, comma-separated, in any order. Default `tools`. What is not in the scope keeps its recorded time.
- `--llm platform.json`: endpoint the recorded model requests are sent to. Required when the scope includes `llm`; an error when it does not.
- `--optimized-tools auto|on|off`: applies when the scope includes `tools`.
  - `auto` (default): `on`, unless the run recorded tool calls and none of them has an optimized version; then `off`, with a note. The report is valid and claims no speedup.
  - `on`: replay with the original tools and with the optimized tools; report both totals, the speedup and parity. Strict: a run with no optimized tool is reported as invalid (zero candidate coverage).
  - `off`: replay with the original tools only.
- `--platform NAME`: label for an `llm` replay in the report. Default: the endpoint's host.
- `--repeat N`: timed repetitions. Default 10.
- Advanced:
  - `--provider NAME`: use a registered provider's implementations as the optimized tools.
  - `--decode fixed|capped`: `fixed` (default) asks the platform for exactly the recorded output length; `capped` only caps it.
  - `--llm-warmup N`: unrelated model calls sent before timing. Default 1.
  - `--agent SPEC`: this host's copy of the agent, when the recorded one is not importable here.

A run whose tools have no optimized implementation (for example `testgen` and `sandbox_tool_agent`,
whose work is model calls and sandbox code) has nothing to compare in a `--scope tools` replay: the
replay reports it invalid (exit 1) instead of claiming a speedup. Replay such a run with
`--scope llm`, `--scope sandbox`, or both.

Any scope that includes `llm` needs a run profiled with `--trace`; otherwise `replay` stops and says so.
`--platform`, `--decode` and `--llm-warmup` only shape the model replay: without `llm` in the scope
they are ignored, with a warning.

### Sandbox calls

A sandbox call is code the agent ran in a sandbox: an op registered with `op(name, sandbox=True)`,
an nsjail executor wrapped with `pace_agent.sandbox.recorded_executor`, a GAIA run's `execute_code`
and `provision`. The profile attributes their time to the `sandbox` bucket.

- Without `sandbox` in the scope, a replay hands the agent each call's recorded output and keeps its recorded time.
- With `sandbox`, each recorded call runs again on this host, timed inside the replay. The agent still gets the recorded output, so the replay follows the recorded path. The replay reports the sandbox time here against the recorded time, and how many re-runs reproduced the recorded output (wall and CPU times the sandbox reports are ignored in that comparison). A re-run that fails makes the replay invalid: no result is claimed for work it did not complete.
- `--scope sandbox` without `tools` runs the agent on the original tools only; add `tools` to compare the optimized tools as well.
- A GAIA sandbox replay also runs `fetch_url` live, since `execute_code` reads the files it downloads into the sandbox workspace.
- In an `llm` replay of a browser trace, the sandbox calls keep their recorded time; replay the run with `--scope sandbox` (no `llm`) to run them again.

`platform.json` is the `llm` block of a run config, for example
`packages/pace_agent/configs/pace_agent_trace_replay_mi300x_vllm.json`:

```json
{ "llm_backend": { "type": "openai", "base_url": "http://localhost:8000/v1", "model": "Qwen/Qwen3.5-9B", "api": "chat" } }
```

## Visualize traces in AgentScope Studio

From the repository root, start the local Studio UI and OTLP/HTTP receiver:

```bash
pip install -e './packages/pace_agent[otel]'
docker compose -f packages/pace_agent/configs/otel-studio.compose.yml up -d
```

Open [AgentScope Studio](http://127.0.0.1:3000) and choose **Trace** in the sidebar.

If Studio runs on another machine, the default loopback binding is not reachable
through that host's IP address. From your workstation, forward a local port:

```bash
ssh -N -L 127.0.0.1:3000:127.0.0.1:3000 user@studio-host
```

Keep the tunnel open and visit `http://127.0.0.1:3000` on your workstation. If the
local port is in use, change the first `3000` to `3001` and open port 3001 instead.
For intentional direct access on a restricted network, set
`PACE_AGENT_STUDIO_BIND=<host-ip>` when running `docker compose … up -d`. This publishes
both the UI and trace ingest on that interface without adding authentication.

First generate the local traces: profile with `--otel`, which writes
`otel_traces.jsonl` and `otel_traces.duckdb` in each task directory (`query_<i>/` for a
multi-task run):

```bash
pace-agent profile --benchmark gaia --config packages/pace_agent/configs/gaia_run.example.json \
  --otel --out runs/my-gaia-run
pace-agent profile --benchmark webvoyager \
  --config packages/pace_agent/configs/pace_agent_webvoyager_verify.json \
  --otel --out runs/my-webvoyager-run
```

Then view a run without invoking its model or tools again:

```bash
pace-agent studio-import runs/my-gaia-run
pace-agent studio-import runs/my-webvoyager-run/query_0/otel_traces.jsonl
```

Pass the run directory to import all of its `query_<i>/otel_traces.jsonl` files, a task
directory to import just that task, or the file itself for a custom trace path. The import
converts OTLP JSONL to OTLP/HTTP protobuf and preserves span IDs, parent relationships, and
timestamps. Adjust Studio's date filter if an older run isn't listed.
New captures mark the task span `OK` when the task completes or `ERROR` when it runs
without completing (`error.type=task_incomplete`). This is task completion, not answer
grading. For older captures, re-import with `--task-status` to fill unset task statuses
from the adjacent profile `result.json` files without changing the saved recordings.

`--url` accepts a Studio base URL or `/v1/traces` endpoint. If port 3000 is taken, start
Compose with `PACE_AGENT_STUDIO_PORT=3001` and use `--url http://127.0.0.1:3001`.

To send traces during a new profile while also writing the local trace dump that `replay`
reads (`otel_traces.jsonl` and `otel_traces.duckdb`; `--otel` writes no `trajectory.msgpack`):

```bash
OTEL_EXPORTER_OTLP_ENDPOINT=http://127.0.0.1:3000 OTEL_EXPORTER_OTLP_PROTOCOL=http/protobuf \
  pace-agent profile --benchmark webvoyager --config run.json --otel --out runs/my-webvoyager-run
```

An explicit `otel.otlp_endpoint` or `otel.otlp_protocol` in the run config takes
precedence over the corresponding environment variable. Both export paths omit standard
model/tool content and raw exception details by default. To send them to a trusted Studio
instance, use `studio-import --include-content` or set `otel.otlp_content` to `true`
for live export. With content enabled, model replies, final answers, and recorded tool
arguments/results appear in Studio's **Input** and **Output** panels. Some browser actions
(such as a successful scroll) return an empty string, shown as `""`; an absent result is `null`.
Studio stores the uploaded spans independently of the local replay files.

Stop Studio with `docker compose -f packages/pace_agent/configs/otel-studio.compose.yml down`;
the named volume retains its imported traces.

## Utilities (outside the main flow)

```bash
pace-agent check [--llm URL]     # verify the install and optional capabilities
pace-agent bench [--list]        # micro-benchmark the built-in tool implementations
```

`pace-agent <command> --help` lists every option of a command.

## More

- [deterministic-replay.md](deterministic-replay.md) — characterization, replay modes, the replay contract, and re-timing a trace on another platform.
- [webvoyager.md](webvoyager.md) and [gaia-planner.md](gaia-planner.md) — browser and GAIA runs.
- [providers.md](providers.md) — the naive / optimized / provider tiers behind `--provider`.
- [benchmark-methodology.md](benchmark-methodology.md) — how `bench` and `replay` time and gate results.
