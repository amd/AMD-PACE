# Deterministic replay

`pace-agent profile` records a run — every tool call (inputs, output, timing) and every LLM
response — into a trajectory. `pace-agent replay` then **replays** that recording so the CPU work
can be re-measured under a different implementation tier **without re-hitting the model**.
Replay is driven entirely by the recorded data; PACE Agent core never imports a workload or example
to replay it.

A benchmark runs in two steps:

| step | command | what it does |
|---|---|---|
| **1. Profile with characterization** | `pace-agent profile --characterize N` | samples N live runs, records the representative one as a trajectory, and re-times it |
| **2. Replay** | `pace-agent replay --scope tools` | re-times that trajectory on the original tools and the optimized candidate |

Characterization makes the recording **representative**; replay makes it **reproducible**.
`--characterize` is off by default but recommended: without it, `profile` records whichever
live run went first.

`replay --scope tools` never calls the model: it re-times the CPU half and keeps the model time
the recording measured. To re-time the model as well, on another platform, record with
`pace-agent profile --trace` and replay with `pace-agent replay --scope llm,tools` — see
[Step 3](#step-3-re-time-on-another-platform).

## Step 1: Profile with characterization

An agent asked the same question twice does not do the same thing twice: one run answers in 3
LLM calls, the next loops for 15. Record the 15-call run and the benchmark replays perfectly while
measuring a workload that almost never happens. Runs differ even at `temperature: 0`: batching and
kernel reduction order on a served endpoint still move outputs, and one differing token early in a
loop changes every tool call after it. So `profile` characterizes first: it runs the agent N times
live and records a representative run instead of the first one.

```bash
pace-agent profile --benchmark webvoyager \
  --config packages/pace_agent/configs/pace_agent_wv_characterize.json \
  --characterize 10 \
  --characterize-strategy mode \
  --out pace_agent_results/wv/
```

For each task, `profile`:

1. **characterizes** — runs the agent N times live and picks the representative run (see
   [Strategies](#strategies));
2. **records** — saves that run as `trajectory.msgpack`, next to `characterization.json` (the
   report), `result.json` and `trace.json` (with `--otel`, in `otel_traces.duckdb` instead, with
   no `trajectory.msgpack` or `trace.json`). Every sampled run was already recorded, so this adds
   no live run;
3. **re-times** — replays the trajectory `num_runs` times (after `warmup_runs` warmups) for its E2E
   and per-tool timings. Browser agents (`REPLAY_SAFE = False`, e.g. WebVoyager) cannot be
   re-timed from a tape, so they keep the live timing.

Characterization runs once per task, so a suite costs `characterize_runs × tasks` live runs. With
`characterize_runs: 1` (the default), `profile` records the first live run, as before.

### Configuration

```json
{
  "characterize_runs": 10,
  "characterize": {
    "strategy": "auto",
    "granularity": "action",
    "min_success": 3,
    "keep_trajectories": false
  },
  "num_runs": 10
}
```

| key | default | meaning |
|---|---|---|
| `characterize_runs` | `1` | live runs per task; `1` turns characterization off and records the first run |
| `characterize.strategy` | `auto` | how the representative is picked (below) |
| `characterize.granularity` | `action` | what makes two paths differ: `action` (step names), `action_arg` (names plus a normalized argument, so `Click [12]` ≠ `Click [40]`), `coarse` (order-insensitive multiset) |
| `characterize.min_success` | `1` | live runs that must succeed; failed runs are logged and skipped, and too few raises `CharacterizationFailed` (exit code 9) |
| `characterize.keep_trajectories` | `false` | keep every sampled run under `raw/characterize/run_<i>/`, so another strategy can be tried without new live runs |

`--characterize` and `--characterize-strategy` override these keys; an invalid value is
rejected before any live run. `characterize_runs` counts **live** runs (deciding what to record);
`num_runs` counts **replays** (re-timing it).

### Strategies

| strategy | picks |
|---|---|
| `auto` (default) | `mode` when the modal path actually repeated; falls back to `medoid` when every path was distinct — a "most frequent" of one is a coin flip dressed up as a decision |
| `mode` | the most frequent path, then the most ordinary run within that cluster |
| `medoid` | the run closest to all others, blending path edit distance and numeric distance (call and token counts) half and half |
| `first` | run 0 — the behaviour without characterization, kept as an explicit opt-out rather than an accident |

Every strategy picks a run that actually happened (an averaged trajectory is not a tape any agent
produced), never selects on wall-clock time (that is what the benchmark measures), and breaks ties
on the lowest run index.

### What a path is

A path is the ordered list of steps one run took, read from what the trajectory already carries,
so it works for any agent. The first source present wins:

| `path_source` | read from | example path | shipped agents |
|---|---|---|---|
| `agent_steps` | the agent's step log, `meta["result"]["per_step"]` | `act:type act:click act:answer` | `webvoyager`, `testgen` |
| `tool_calls` | recorded tool calls | `tool:tokenize tool:bm25 tool:dedup tool:assemble` | `basic_example`, `customer_support`, `large_corpus_rag`, `tool_agent`, `sandbox_tool_agent` (GAIA-style tool loop) |
| `llm_calls` | the LLM tape (fallback) | `llm:call llm:call llm:call` | — |

A custom agent can supply its own with `pace_agent.characterize.register_step_extractor(fn, name, priority=200)`.

### Reading the result

Characterization judges the sample on two axes:

- **path** (`stability`) — did the runs do the same things in the same order? `deterministic`
  (all agreed), `dominant` (a strict majority took one path), `diverse` (no majority, but a path
  repeated), `divergent` (no path repeated).
- **work** (`work_stability`) — did they do the same amount of work? `uniform`; `dispersed` (a
  feature's `(max - min) / median` exceeds 0.5); `outlier` (a run's modified z-score exceeds 3.5).

Fixed-graph agents (`basic_example`, `customer_support`, `large_corpus_rag`, `tool_agent`) walk the
same path every run by construction, so `deterministic` there is not a finding:
`path_is_uninformative: true` flags it, and the work axis decides. The headline `verdict` takes the
weaker axis, so it never oversells:

| verdict | meaning |
|---|---|
| `representative` | the runs agreed on both what they did and what it cost |
| `wide` | the recorded run is the most central available, but the sample around it is broad |
| `no-majority` | the runs never converged on a path; the recording is one of several behaviours |
| `unrepresentative` | the recorded run is itself an outlier in its own sample |
| `unsampled` | fewer than two live runs — characterization has no opinion |

`characterization.json` holds the full record (path clusters, per-feature spread, outliers,
step-to-step transitions). Its summary is also written to `result.json` and the trajectory's
`meta["characterization"]`, and `pace-agent report` renders it above the timings. A
`customer_support` sample in which run 2 ran away:

```json
{
  "n_runs": 10, "n_distinct_paths": 1, "modal_share": 1.0,
  "stability": "deterministic", "path_is_uninformative": true,
  "work_stability": "outlier", "verdict": "wide",
  "selected_run": 0, "strategy": "mode", "applied": "mode",
  "reason": "most frequent path: 10 of 10 live runs (100%) took it",
  "typicality_max_abs_z": 0.0, "selected_is_outlier": false, "outlier_runs": [2]
}
```

Every run walked `tokenize → bm25 → dedup → assemble`, but run 2 spent 1262 output tokens against a
median of 9. The recorded run 0 is ordinary (`typicality_max_abs_z`, its largest modified z-score,
is 0), but the sample is not, so the verdict is `wide` rather than `representative`. Outlier runs
are reported, never silently dropped.

### Cost and limits

Characterization costs N live runs per task, run one after another so they do not contend for the
cores being measured. On the 90-task GAIA web suite, `--characterize 10` is 900 live browser
sessions, so try a few tasks first. Characterization does not make an unstable workload stable; it
makes the instability visible in the verdict instead of freezing it silently into the recording.

## Step 2: Replay

`replay --scope tools` replays the trajectory from step 1 on the original tools and the optimized
candidate, writing `optimize_<timestamp>.json` and refreshing `report.md`:

```bash
pace-agent replay pace_agent_results/wv/ --scope tools --optimized-tools on
```

For browser agents, it replays the whole recorded agent over its recorded page snapshots
(`browser-e2e` mode below).

### Replayed paths

`--optimized-tools` picks which paths a `deterministic` replay runs end to end:

| `--optimized-tools` | replayed end to end | naive E2E | optimized E2E |
|---|---|---|---|
| `on` | both paths, one after the other: the naive path, then the candidate on every covered op (naive on the rest) | measured | measured |
| `off` | the naive path only | measured | — (no candidate, parity or speedup) |
| `auto` (default) | as `on`; as `off` when the run recorded tool calls and none has an optimized version | measured | measured, or — |

`on` is strict: with no optimized tool the run is invalid (zero candidate coverage). `auto` times the
original tools instead and claims no speedup. Browser runs and runs with no recorded tools act as `on`.

Every replayed path is validated against the replay contract below. With the optimized tools
on, covered ops are also re-timed in isolation and parity-checked, and the Amdahl projection (the
naive E2E minus the isolated per-op difference) is written as `e2e_projected_candidate`, so
measured and projected can be compared. The result records `replay` and `e2e_source`
(`measured` or `projected` for each side).

```bash
pace-agent replay pace_agent_results/run/ --scope tools --optimized-tools off   # original tools only
```

On a browser trajectory (one that carries page snapshots), `replay --scope tools` runs an
end-to-end replay of the whole agent (`browser-e2e`, below): the naive path runs the naive
observe, the optimized path runs the pace observe. The observe-only A/B (`browser-snapshot`) is
what a browser trace's CPU half runs under `--scope llm,tools`. `--optimized-tools` has no
effect on `llm-only` trajectories.

```bash
pace-agent replay pace_agent_results/gaia/ --scope tools
```

### Sandbox calls (`--scope sandbox`)

Code an agent runs in a sandbox is recorded as a sandbox call: an op registered with
`op(name, sandbox=True)` (bucket `sandbox`, side-effecting), an nsjail executor wrapped with
`pace_agent.sandbox.recorded_executor(executor)` (each `ExecutionRequest` and its result are recorded
as the op `sandbox_execute`), or a GAIA run's `execute_code` and `provision`, whose time GAIA
attributes to the `sandbox` bucket itself. The bundled `sandbox_tool_agent` (`execute_code`) and
`testgen` (`run_generated_tests`) record theirs as sandbox ops.

A replay normally hands the agent each sandbox call's recorded output, and the replayed E2E keeps
the call's recorded time. With `sandbox` in `--scope`, each recorded call runs again on this host,
timed inside the replayed E2E. The agent still gets the recorded output, so the replay stays on
the recorded path. A re-run reproduces the recorded output when the two are equal once the wall and
CPU times the sandbox reports about itself are dropped. The result's `sandbox` entry has the
recorded and replayed sandbox time, the calls per run, and how many re-runs reproduced their
output. A re-run that raises is reported with its error and makes the replay invalid, on any
replayed path: a sandbox call that failed fast would otherwise read as a faster run. Without `tools` in the
scope the agent runs on the original tools only. A browser agent's run is replayed end to end
(`browser-e2e`) for its sandbox calls, including a run that opened no page. Such a run, replayed
with the optimized tools on, observes no page and dispatches no candidate, so its two paths run
the same code: the replay keeps the measured E2E as the reference and claims no speedup
(invalid, with the reason).

```bash
pace-agent replay pace_agent_results/run/ --scope sandbox                           # sandbox again, original tools
pace-agent replay pace_agent_results/run/ --scope tools,sandbox --optimized-tools on
```

### Replay modes

A trajectory records how it should be replayed in `meta["replay_mode"]`:

- **`deterministic`** (default) — op-replay: recorded tool calls are re-timed on their
  recorded inputs, tier by tier. Registered in core.
- **`browser-snapshot`** — for browser agents: recorded page snapshots are reloaded into a
  frozen `file://` DOM (page scripts disabled, CSS animations and transitions paused, so no
  element moves between observes) and the accessibility-tree observation is timed
  naive-vs-pace on the identical state (exact parity, reproducible timing). Registered by
  `pace_agent.replay.browser_snapshot`. Its E2E is projected: the recorded live E2E minus the
  per-snapshot observe difference.
- **`browser-e2e`** — selected by `replay --scope tools` on a browser trajectory: the recorded agent itself
  is re-run offline. The LLM tape fixes every decision, and each observe opens the page
  snapshot recorded at that step as a frozen `file://` DOM in a real headless Chrome and
  observes it with the path's implementation (naive, or pace on the optimized path). Every
  other agent step (tree dedup, MHTML capture, HTML parsing, step-record serialization, prompt
  building) runs as it did live, with registered ops dispatched at the path's tier. The
  replay is invalid if the agent observes a different number of pages than were recorded,
  leaves model responses unconsumed, or takes a different step (a different action, or the
  same action with a different target, typed text or answer). A side-effecting op is never
  re-run: it returns the output recorded for that call after its recorded time, on the calling
  thread, so concurrent calls overlap as they did live (a sandbox op runs again under
  `--scope sandbox`, see above, and still returns the recorded output). Navigation and actions are not
  replayed: they touched the live web, and the tape already fixes what followed them. The
  agent's `Wait` action is skipped too.
  The same holds for a GAIA run's `fetch_url`, `execute_code` and `provision` calls: during
  the replay they return a placeholder instead of using the network or the sandbox
  (`browse_web` still runs against the recorded pages). The `analyze_video`, `analyze_audio` and
  `analyze_image` tools are stubbed the same way, so a replay does not download media.
  Set `PACE_AGENT_REPLAY_LIVE_TOOLS=1` to run them live, nsjail sandbox included; the replayed
  E2E then includes their real time and is less repeatable. The sandbox tools (`execute_code`,
  `provision`) return their recorded output after the time each call took live, so their time
  stays in the replayed E2E. `--scope sandbox` runs them again instead, together with
  `fetch_url`, whose downloads `execute_code` reads from the sandbox workspace; the planner still
  gets the recorded outputs, and a re-run is compared after the planner's own truncation of tool
  outputs.
  So the replayed E2E (`e2e`) is the agent's measured offline wall time plus the recorded
  model time. `live_equivalent` applies the measured difference to the recorded live E2E,
  and its `not_replayed_s` is the live page-load and action-wait time the replay leaves out.
  Chrome start-up and shutdown, snapshot loading, and the isolated checks are kept off the
  E2E clock. The isolated checks are the per-page observe A/B and, for every candidate-covered
  op, both tiers timed and compared on the call's own input. They give the parity verdict and
  the projected E2E kept beside the measured one (observe and covered-op differences
  together). A candidate that changes the observe output or any covered op's output makes
  the run invalid, and no speedup is claimed. The repetitions alternate between the two
  paths. With the optimized tools off only the naive path runs, and nothing is isolated.
  Registered by `pace_agent.replay.browser_replay`.

New modes register via `pace_agent.replay.modes.register_replay_mode(name, handler)`; `replay`
looks the mode up rather than importing the workload that produced the trajectory.

### The replay contract (trust)

Replay is only trustworthy if it fails loudly when a trajectory no longer matches the agent.
On the first replay iteration the player validates a cursor over the recorded streams:

- tool-call **count**, and per position the op **name + bucket + argument signature**;
- no extra call (beyond what was recorded) and no missing call;
- the LLM tape is **fully consumed** (no leftover responses).

The first divergence raises a precise `ReplayDivergence` (e.g. *expected `vector_search`,
got `bm25`*) instead of a downstream `IndexError` or a silently-wrong number. `replay`
catches it and writes the result as **invalid** — an invalid replay can never produce a
speedup.

The result carries a `replay_contract` block:

```json
{ "validated": true, "tool_calls_expected": 3, "tool_calls_consumed": 3,
  "llm_calls_expected": 2, "source_match": true, "valid": true }
```

### Source / config identity

The recorder stamps `meta["identity"]` (PACE Agent + Python versions, agent source digest) so
replay can detect drift. The compatibility policy is `strict | warn | allow` (default `warn`):
under `strict`, a source mismatch marks the replay non-equivalent (`valid: false`).

### Coverage (honest end-to-end)

A candidate tier (e.g. `pace`) rarely covers every op. `replay` re-times **only** the
covered ops and projects the honest end-to-end: the un-covered ops keep their recorded naive
time (Amdahl-correct — a 100× win on 4% of the runtime is a ~4% end-to-end win, not "100×").

The result reports `coverage {total_calls, candidate_calls, covered_ops, covered_time_fraction}`
and a per-op table (reference vs candidate). **Zero candidate coverage is invalid, never a
phantom speedup**, and each covered op is parity-checked against the reference.

## Step 3: Re-time on another platform

`replay --scope tools` re-times the CPU half of a recording; the model half stays what the
recording measured, because a plain `profile` trajectory keeps the model's **responses** but not
the **requests** that produced them. To compare where the model runs — a CPU, a local GPU, a
datacenter accelerator, a remote gateway — on the same agent workflow, record the requests too
(`--trace`), then replay them on each platform:

| step | command | what it does |
|---|---|---|
| **1. Record the trace** | `pace-agent profile --benchmark NAME --config run.json --characterize N --trace` | `profile`, plus every model request (messages, sampling params, usage, latency) stored next to its response, and a `trace_manifest.json` |
| **2. Replay it on a platform** | `pace-agent replay <trace_dir> --scope llm,tools --llm platform.json --platform NAME` | re-sends every recorded request to that platform's endpoint and re-times the recorded CPU work on its host (`--scope llm`: the model alone; add `sandbox` to run the sandbox calls again) |

```bash
# once, on any platform
pace-agent profile --benchmark webvoyager \
  --config packages/pace_agent/configs/pace_agent_wv_characterize.json \
  --characterize 50 --characterize-strategy mode --trace \
  --out pace_agent_results/wv_trace/

# on every platform: the same trace, that platform's endpoint
pace-agent replay pace_agent_results/wv_trace/ --scope llm,tools --llm platform.json --platform epyc-cpu
pace-agent report pace_agent_results/wv_trace/
```

`--trace` changes nothing else about the recording; a `profile` run without it is written
exactly as before. (`"record_llm_requests": true` in the run config does the same as `--trace`.)

`platform.json` needs only the `llm` (or `llm_backend`) block of a run config, pointing at the
platform's OpenAI-compatible endpoint. The platform is assumed to serve the **same model,
tokenizer and chat template** as the capture, so the replay measures the platform rather than a
different workload:

```json
{ "llm_backend": { "type": "openai", "base_url": "http://localhost:8000/v1", "model": "Qwen/Qwen3.5-9B" } }
```

Per task, `replay --scope llm,tools` re-times:

- **the model half** — every recorded request is sent unchanged and in recorded order on
  `/chat/completions`, streamed so time-to-first-token is observable. `--decode fixed` (default)
  asks for exactly the recorded output length, so every platform decodes the same number of
  tokens: `max_tokens` = the recorded completion tokens, and `min_tokens` one less when the
  recording stopped on its own (its count includes the stop token, which must still be allowed at
  that position). `--decode capped` only caps the length. Each call's `normalized_s` is its time
  for the recorded output length: its latency when the server reports generating the recorded
  number of tokens (`exact`), or — when it generated a different number, but at least 8 — its time
  to first token plus its own decode rate over the recorded length (`projected`). With fewer
  tokens, or when the server or the recording reports no output token count, the call has no
  normalized time (`unavailable`): the platform's model and end-to-end times are then not reported,
  the replay is marked invalid with the reason, and `replay` exits with status 1, so a
  shorter or unknown workload is never presented as the recorded one. Each call
  also reports whether the platform's response is identical to the recorded one and how much of
  it agreed before the first difference (`response_agreement`). A tool-calling turn is compared on
  its content and on each tool call's name and arguments, in order (arguments as canonical JSON;
  server-assigned call ids are ignored), so a different tool or argument is a different response;
  when the platform's tool calls cannot be read back, the comparison is reported as unavailable
  rather than identical. The recorded sampling
  params and `extra_body` (e.g. a chat-template switch) are reused unless `platform.json` sets its
  own `extra_body`. `--llm-warmup N` (default 1)
  sends N unrelated prompts first, so a cold server is not timed and the prefix cache is not
  seeded with the first request.
- **the CPU half** — the trajectory's own replay mode re-times the recorded CPU work on this host,
  as `--scope tools` does (`--repeat`, `--provider`, `--optimized-tools`; `--scope llm` skips
  it). A tool trace replays both tool paths with the optimized tools on, and the original tools
  only with them off; a browser trace times the page-observation A/B (the naive observe alone with
  the optimized tools off). `sandbox` in the scope (`--scope llm,sandbox`, `llm,tools,sandbox`)
  runs a tool trace's sandbox calls again; a browser trace's CPU half does not run the agent, so
  its sandbox calls keep their recorded time and the replay says so. If that reference
  replay diverges from the recording, the replay is invalid (no fallback to the capture's
  end-to-end), the reason is reported, and `replay` exits with status 1. Candidate coverage
  or parity failures still leave a reference and do not invalidate it.
- **the end to end** — this platform's model time plus the run's non-model work, under the
  reference tier and, when parity holds, the candidate tier. For a tool agent the op work is
  re-timed here (side-effecting ops keep their recorded time, except sandbox calls under a
  `sandbox` scope, which run again here). For a browser agent it is this
  host's page observation on the recorded snapshots plus the other browser work — page loads,
  typing, scrolling, which a replay cannot repeat — estimated from the capture as its non-model
  time minus the capture host's page observation. `profile --trace` times that observation on the
  capture host, the same way `replay` times it here, and stores it in
  `trace_manifest.json` (`capture_observe`), so a slower or faster CPU on the replay host shows
  up in the end to end. A trace without that baseline keeps the capture host's observation cost
  in its end to end, and the replay says so. Each replay records the `basis` of its numbers:
  where each part was measured and which parts are capture estimates.

The agent's actions always come from the recording: the platform's own responses are compared
with the recorded ones (`identical responses`) but never acted on, so a platform that produces a
different token cannot send the replay down a different path. Each replay writes
`replay_<platform>_<timestamp>.json` into the trace, and `pace-agent report` renders every replay of
the trace as one row of a **Platform replays** table. Every row carries a `workload_digest` — a
fingerprint of the requests, recorded responses and CPU work — that no platform can change:
equal digests mean the rows replayed the same workload.

To move a trace to another host, copy its directory; `trace_manifest.json` says what it holds
and where it was captured. `trajectory.msgpack` now also carries the prompts and stays
**confidential**.

A trace whose CPU half is op-replayed (a tool agent; a browser agent replays page snapshots
instead) re-imports its agent on the replay host. A module spec such as
`pace_agent.examples.basic_example` must be importable there. A file agent is recorded by its
path on the capture host, so `profile --trace` also copies the file into the trace's `agent/`
directory (listed under `agent_copies` in `trace_manifest.json`), and `replay` imports that
copy when the recorded path is not on the host. For an agent split over several files, or kept
elsewhere, pass `--agent <file or module>`. `replay` imports the agent before it sends any
model request and refuses the replay (`TraceNotReplayable`, exit code 10) when it cannot, naming
both fixes; `--scope llm` re-times the model half alone, which needs no agent.

A trajectory recorded by `profile` without `--trace` has no requests, so `replay --scope llm`
(or `llm,tools`) refuses it (`TraceNotReplayable`, exit code 10) and names the flag that records
them.

### Template: capture on an EPYC (Turin) host, replay on Turin and on MI300X

Three ready-to-edit configs in `packages/pace_agent/configs/` cover a whole capture-once,
replay-anywhere run with Qwen3.5-9B:

| config | used by | points at |
|---|---|---|
| `pace_agent_trace_capture_turin_pace.json` | `profile --trace` on the EPYC host | AMD PACE at `localhost:8080`; one WebVoyager task, 25 characterization runs, greedy, Qwen3.5-9B with its thinking mode off |
| `pace_agent_trace_replay_turin_pace.json` | `replay --llm` on the EPYC host | AMD PACE at `localhost:8080` |
| `pace_agent_trace_replay_mi300x_vllm.json` | `replay --llm` on the MI300X host | vLLM at `localhost:8000` |

All three name the model `Qwen/Qwen3.5-9B`, and every platform must serve that model with the same
tokenizer and chat template: serve the same model revision on every platform, under the
configured name (`--served-model-name` on vLLM; `pace-server` only answers requests whose model
equals its `--server_model`, so serve the Hugging Face id or set `model` in both Turin configs to
the path `pace-server` was started with).

**1. On the EPYC host, serve the model with AMD PACE** (in its own terminal; socket 0 holds the
physical cores 0–127 of a 2 × 128-core EPYC 9005 part, so adjust the ranges to yours):

```bash
HTTP_TIMEOUT_SOCK_READ=1800 HTTP_TIMEOUT_TOTAL=3600 \
pace-server --server_model Qwen/Qwen3.5-9B --dtype bfloat16 \
  --kv_cache_type SLAB_POOL --kv_cache_memory_gb 64 \
  --op_config '{"gated_deltanet_backend":"AVX512","norm_backend":"AVX512","qkv_projection_backend":"AOCLDLP","out_projection_backend":"AOCLDLP","mlp_backend":"AOCLDLP","lm_head_backend":"AOCLDLP"}' \
  --numa_physcpubind 0-127 --numa_membind 0
```

The router listens on 8080, the `pace-server` default. `HTTP_TIMEOUT_SOCK_READ` raises the
router's 30 s engine read timeout, which a long agent prompt can exceed while it prefills on a CPU.
The `--op_config` is the backend set that measured fastest for Qwen3.5-9B on one EPYC 9755 socket
(AOCL-DLP GEMMs, the hand-written AVX512 Gated DeltaNet and norm kernels, named `JIT` in builds
before the backend rename); the [Performance Guide](../../../docs/PerformanceGuide.md) covers
tuning another model or part.

**2. Capture the trace once**, with the agent and its browser pinned to the other socket:

```bash
numactl --physcpubind=128-255 --membind=1 \
pace-agent profile --benchmark webvoyager \
  --config packages/pace_agent/configs/pace_agent_trace_capture_turin_pace.json \
  --characterize 25 --characterize-strategy mode --trace \
  --out pace_agent_results/wv_trace/
```

The trace's `trace_manifest.json` records the `workload_digest` that every later replay must
report.

**3. Replay on the EPYC host**, twice, to see the run-to-run spread:

```bash
for r in 1 2; do
  numactl --physcpubind=128-255 --membind=1 \
  pace-agent replay pace_agent_results/wv_trace/ --scope llm,tools \
    --llm packages/pace_agent/configs/pace_agent_trace_replay_turin_pace.json \
    --platform turin-pace-run$r
done
```

**4. Replay on the MI300X host.** Copy `pace_agent_results/wv_trace/` to the MI300X host, where
PACE-Agent ([Install](../README.md#install)) and a browser ([browser-setup.md](browser-setup.md))
are set up, then serve the model with vLLM on N GPUs (in its own terminal):

```bash
N=1                                             # 1, 2, 4 or 8 MI300X
HIP_VISIBLE_DEVICES=$(seq -s, 0 $((N - 1))) vllm serve Qwen/Qwen3.5-9B \
  --port 8000 --max-model-len 32768 --tensor-parallel-size $N \
  --no-enable-prefix-caching --enable-prompt-tokens-details
```

and replay against it:

```bash
cp -a pace_agent_results/wv_trace /tmp/wv_trace_warmup     # scratch copy for the warm-up
pace-agent replay /tmp/wv_trace_warmup --scope llm \
  --llm packages/pace_agent/configs/pace_agent_trace_replay_mi300x_vllm.json \
  --platform mi300x-vllm-${N}gpu-warmup

for r in 1 2; do
  pace-agent replay pace_agent_results/wv_trace/ --scope llm,tools \
    --llm packages/pace_agent/configs/pace_agent_trace_replay_mi300x_vllm.json \
    --platform mi300x-vllm-${N}gpu-run$r
done
```

`replay` is only a client of the endpoint in `--llm`, so the GPU count is set where the
server starts (`HIP_VISIBLE_DEVICES` and `--tensor-parallel-size`), and the `--platform` label is
the replay's only record of it: restart the server for each N and label the replays to match. The
warm-up replay into a scratch copy keeps a fresh server's first-use kernel compilation out of the
measured replays. Prefix caching is off so that every call prefills its whole prompt — as on
`pace-server`, which disables prefix caching for Qwen3.5's Gated DeltaNet layers — and a second
replay cannot reuse the first one's cache; `--enable-prompt-tokens-details` makes the cached-token
count visible in every replay (0 expected).

**5. Check and compare.** Copy the MI300X host's `replay_*.json` files into the trace directory on
the EPYC host, then:

```bash
pace-agent report pace_agent_results/wv_trace/
```

Every row of the **Platform replays** table must carry the `workload_digest` from
`trace_manifest.json`, and every replay must report the recording's prompt and output tokens per
call (`tasks[].llm.calls[]` in its `replay_<platform>_<timestamp>.json`). When they match, the rows
differ only by platform: model time, time to first token and decode rate from the endpoint, page
observation timed on that host's CPU.
