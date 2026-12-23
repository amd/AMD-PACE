# GAIA Multi-Agent Planner

PACE Agent GAIA integration guide (`packages/pace_agent/docs/gaia-planner.md`). This is the
canonical documentation for running GAIA through `pace-agent profile --benchmark gaia` (and
`python -m pace_agent.examples.run_gaia`, which delegates to that profile) and the
vendored `gaia_planner` / `nsjail_agent` packages (formerly `gaia_planner/README.md`).

This package coordinates the existing WebVoyager browser agent and
`nsjail-agent-tool` executor. A planning model can answer directly, delegate
focused web research, run code against task attachments, or combine both tools
over several turns.

The runner reads tasks from either source:

- the official GAIA dataset on HuggingFace (`gaia-benchmark/GAIA`), selectable by
  difficulty level, or
- local sample tasks under `packages/pace_agent/configs/gaia_sample_tasks.json`
  (attachments in `pace_agent/examples/fixtures/gaia/`).

The local exact-match summary is not the official GAIA metric.

## Installation

Install PACE Agent from this repository (editable recommended so the vendored
`gaia_planner` / `nsjail_agent` packages import):

```bash
pip install -e ./packages/pace_agent
```

Run GAIA through the PACE Agent entry point (same flags as the former `gaia-planner` CLI):

```bash
python -m pace_agent.examples.run_gaia --help
```

Set up WebVoyager-capable browsing via the in-process PACE Agent browser (default) or an
external checkout. See also **[browser-setup.md](browser-setup.md)** (Chrome setup) and
**[webvoyager.md](webvoyager.md)** (browser agent details). For the nsjail binary and
sandbox mounts, see **[nsjail-agent.md](nsjail-agent.md)**.

```bash
export NSJAIL_BIN=/path/to/nsjail
```

Without nsjail, code-tool calls fail closed. `--allow-local-executor` enables
unsandboxed host execution for development only and must not be used with
untrusted model output.

## PACE Agent run config

`pace-agent profile --benchmark gaia` is the profile entry point. Planner turns and in-process
WebVoyager share that profile's LLM client, and the run directory gets the same
trajectory and trace files as other profile agents. `python -m pace_agent.examples.run_gaia`
delegates to the same path.

```bash
export LLM_GATEWAY_BASE_URL=https://api.openai.com/v1   # or OPENAI_BASE_URL
export LLM_GATEWAY_MODEL=gpt-4o                         # or OPENAI_MODEL
export LLM_GATEWAY_KEY=...                              # or OPENAI_API_KEY
export HF_TOKEN=hf_...   # the example config selects the HuggingFace dataset

pace-agent profile --benchmark gaia --config packages/pace_agent/configs/gaia_run.example.json
```

Each live model call prints one `[gaia ctx]` line naming the caller (`planner` or the
tool, e.g. `browse_web`) with its message count, characters sent, and prompt / output /
cached tokens, plus running totals for the task. Set `GAIA_CONTEXT_LOG=0` to silence it.

Each tool call prints a `[gaia tool]` line when it starts (name and arguments) and when it
finishes (wall time and status), and each task ends with the order of planner turns and
tool calls, e.g.
`[gaia tools] <task> sequence: planner -> browse_web -> planner -> execute_code -> planner -> answer`.
The planner is called again after every tool result; consecutive planner turns (nudges,
the forced final answer) collapse to `planner xN`, and tools requested together in one
turn appear back to back. Set `GAIA_TOOL_LOG=0` to silence these.

The example config accepts either `LLM_GATEWAY_*` or `OPENAI_*`. The gateway
subscription header is sent only when the key came from `LLM_GATEWAY_KEY`.

`${VAR}` and `${VAR:-fallback}` expand when the config loads. An unset name with no
fallback aborts the run and names every variable that was tried. The API key is never
stored in the config — `llm.api_key_env` names the variable (or a list of variables) to
read it from.

When `--config` is passed, task selection comes from the config's `benchmark` block
(`benchmark.task_id` / `benchmark.task_ids` / `benchmark.max_tasks`; older configs name the
block `gaia`, which still loads). Without `--config`, the usual gaia-planner flags
are translated into a profile run. `--workers` / `-j` are rejected; set `parallel` in
the config. `PACE_AGENT_GAIA_LEGACY=1` restores the previous runner, where remaining
CLI flags still override the config and `parallel` fans tasks across a shared queue.

### Run one (or a few) specific tasks

Set `benchmark.task_id` for a single id, or `benchmark.task_ids` for an ordered list. Those ids
are the selection; `benchmark.max_tasks`, when set, caps how many of them run:

```json
"benchmark": {
  "huggingface": true,
  "level": 1,
  "split": "validation",
  "task_id": "7707f3dd-1aa6-42f5-847a-b66f3eaf2ee4"
}
```

```json
"benchmark": {
  "task_file": "packages/pace_agent/configs/gaia_sample_tasks.json",
  "task_ids": ["gaia_015", "gaia_016"]
}
```

Set `benchmark.skip_preflight` (or `GAIA_SKIP_PREFLIGHT=1`) when the endpoint health
check is unnecessary (e.g. offline/local servers).

### Tool settings

These `gaia` keys apply to every task (put per-suite overrides in `task_defaults.gaia`):

| key | meaning |
|---|---|
| `video_model` / `image_model` / `audio_model` | model each vision/audio tool asks for; default `GAIA_VISION_MODEL`, then the planner model |
| `local_base_url` | send the vision/audio tools to this endpoint (default `GAIA_LOCAL_BASE_URL`); with no model set, the one model it serves is used |
| `local_api_key_env` | variable holding that endpoint's key (default `GAIA_LOCAL_KEY`); the gateway header is never sent to it |
| `sandbox_memory_mb` / `sandbox_cpu_seconds` / `sandbox_wall_seconds` | per-call `execute_code` limits |

Calls to the local endpoint are recorded with the planner's, so the trajectory still
replays offline. The profile attributes `execute_code` and `provision` time to the `sandbox`
bucket; a replay returns their recorded output unless `--scope` includes `sandbox` (see
[pace-agent-commands.md](pace-agent-commands.md#sandbox-calls)). `GAIA_USE_EXTERNAL_WEBVOYAGER=1` is rejected under profile, because the
subprocess's model calls cannot be recorded; use `PACE_AGENT_GAIA_LEGACY=1` for it.

## Model configuration

The planner and WebVoyager talk to any **OpenAI-compatible Chat Completions**
endpoint (`/v1/chat/completions`). Configure it with environment variables, CLI
flags, or the `llm` block in a run config:

```bash
export OPENAI_API_KEY=...
export OPENAI_BASE_URL=https://api.openai.com/v1
```

```bash
python -m pace_agent.examples.run_gaia ... \
  --model your-model-id \
  --base-url http://localhost:8000/v1 \
  --api-key your-key
```

The same endpoint is used for the planner and in-process WebVoyager. For a local
server (vLLM, llama.cpp server, PACE router, etc.), point `--base-url` /
`llm.endpoint` at that URL and skip the health check with `GAIA_SKIP_PREFLIGHT=1`
(or `benchmark.skip_preflight: true` in a run config) — there is no `--skip-preflight`
CLI flag. Many local servers accept any `--api-key` value (including `EMPTY`).
The planner model must support tool calling unless you use `--no-tools` /
`benchmark.no_tools`.

`--local-base-url` sends only the vision/audio tools (`analyze_video`,
`analyze_image`, `analyze_audio`) to a separate endpoint; omit it when everything
should use the same model server.

## Run the GAIA dataset from HuggingFace

`gaia-benchmark/GAIA` is a gated dataset. Accept its terms on the Hub, then
provide an access token via `HF_TOKEN` (or `--hf-token`):

```bash
export HF_TOKEN=hf_...

# All levels, validation split (scored against reference answers)
python -m pace_agent.examples.run_gaia --huggingface

# Only Level 1 tasks (implies --huggingface)
python -m pace_agent.examples.run_gaia --level 1

# Level 2, first 10 tasks
python -m pace_agent.examples.run_gaia --level 2 --max-tasks 10

# Test split (no reference answers; runs unscored)
python -m pace_agent.examples.run_gaia --huggingface --split test
```

Attachments (spreadsheets, PDFs, images, ...) referenced by each GAIA row are
resolved from the HuggingFace cache and mounted into the sandbox automatically.
The run summary reports overall accuracy plus a per-level breakdown
(`summary.json` → `by_level`).

## Run local tasks

Execution/file samples:

```bash
python -m pace_agent.examples.run_gaia \
  packages/pace_agent/configs/gaia_sample_tasks.json \
  --task-id gaia_015 \
  --model gpt-4o
```

Attachments for those local tasks live under `pace_agent/examples/fixtures/gaia/`.

Web samples (in-process PACE Agent WebVoyager by default):

```bash
python -m pace_agent.examples.run_gaia \
  --level 1 --split validation --max-tasks 5 \
  --model gpt-4o
```

Useful options include `--max-turns`, `--web-max-iterations`,
`--web-max-attached-imgs`, `--web-text-only`, `--task-id`, `--max-tasks`, and
`--output-dir`. Run `python -m pace_agent.examples.run_gaia --help` for the complete list.

WebVoyager attaches recent screenshots to each vision turn. If the model
endpoint returns HTTP 400 only after several successful browsing turns, the
accumulated multimodal payload is exceeding a per-request context limit; lower
`--web-max-attached-imgs` (for example to `1`) to shrink each request.

## Outputs

Each invocation creates a timestamped directory:

```text
gaia-results/<timestamp>/
├── results.jsonl
├── summary.json
└── web/
    └── call-<id>/<webvoyager timestamp>/taskplanner-web/
        ├── result.json
        ├── interact_messages.json
        └── screenshots and logs
```

`results.jsonl` includes the final answer, complete planner message trajectory,
tool events, expected local answer, and local exact-match result. A task record
is flushed immediately, so completed work survives a later task failure.

## Current limitations

- WebVoyager launches a fresh browser subprocess for every `browse_web` call.
- WebVoyager still uses its strict `Thought`/`Action` protocol internally.
- Browser access requires Chrome/Chromium and live network connectivity.
- Attachment analysis depends on libraries and command-line tools mounted into
  the nsjail environment.
- The local scorer only case-folds and normalizes whitespace.
