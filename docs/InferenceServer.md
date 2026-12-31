# AMD PACE Inference Server

The server requires [`numactl`](Installation.md#run-the-inference-server) for CPU and memory binding. Then follow the [README Quickstart](../README.md#quickstart) to serve `Qwen/Qwen3-8B` and send a chat request.

## Architecture Overview

The AMD PACE Inference Server uses a **router + engine** architecture:

```
Client Requests
      │
      ▼
┌─────────────┐      ┌──────────────┐
│   Router     │─────►│  Engine 0    │  (NUMA-bound, port 8000)
│  (port 8080) │─────►│  Engine 1    │  (NUMA-bound, port 8001)
│              │─────►│  Engine N    │  (NUMA-bound, port 8000 + N)
└─────────────┘      └──────────────┘
      │
      ▼
 /metrics (Prometheus)
```

`pace-server` starts the router and engine processes. The router accepts requests and schedules them on engines. Each engine loads the same `--server_model` checkpoint. Decoder engines hold the KV cache and generate tokens; encoder engines produce embeddings or classification outputs.

## Configuration Options

Run `pace-server --help` for the CLI options in your installed version.

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| **Server Configuration** | | | |
| `--server_host` | `str` | `"0.0.0.0"` | Host address to bind the engine server(s)<br>• `0.0.0.0` - Listen on all interfaces<br>• `127.0.0.1` - Local-only access |
| `--server_port` | `int` | `8000` | Base TCP port for engine instances. Instance *i* listens on `server_port + i` |
| `--server_uds` | `str` | `None` | Base path for per-engine Unix domain sockets (XOR: when set, engines listen on UDS only, no TCP). Instance *i* listens on `<path>.i` |
| `--fastapi_log_level` | `str` | `"Default"` | Controls uvicorn access logging. Set to `"None"` to disable uvicorn access logs; any other value (including the default) keeps standard logging. Does not currently map to specific log levels |
| **Router Configuration** | | | |
| `--router_host` | `str` | `"0.0.0.0"` | Host address for the request router component |
| `--router_port` | `int` | `8080` | Port for the router |
| `--router_uds` | `str` | `None` | Path to a Unix domain socket for the router (XOR: when set, the router listens on UDS only, no TCP) |
| `--serve_type` | `str` | `"iterative"` | Scheduling strategy<br>Options: `iterative`, `continuous_prefill_first`, `continuous_batch` |
| `--scheduler_metrics_enabled` | `str` | `"False"` | Enable scheduler-level session metrics<br>Values: `"True"`, `"False"` |
| `--token_budget` | `int` | `2048` | Maximum total prefill and decode tokens in one `continuous_batch` engine step |
| `--max_num_running_reqs` | `int` | `128` | Maximum active sequences per engine for `continuous_batch`; clamped to fit the token budget |
| `--max_prefill_chunk` | `int` | `0` | Maximum prefill chunk size for `continuous_batch`; `0` means no additional cap beyond the remaining token budget |
| **NUMA / Multi-Instance** | | | |
| `--numa_physcpubind` | `str` | `None` | Per-instance physical CPU binding. Semicolon-separated for multi-instance. One value broadcasts to all. Example (2 instances): `"0-127;128-255"` |
| `--numa_membind` | `str` | `None` | Per-instance NUMA memory binding. Semicolon-separated<br>Example: `"0;1"` |
| `--num_engine_instances` | `int` | `1` | Number of engine instances of `--server_model` (same model on each, encoder or decoder). Cores on socket 0 split evenly across instances if `numa_physcpubind` is omitted |
| `--encoder_pack` | flag | off | Encoder only: coalesce concurrent encode requests on each replica while a forward is in flight (idle requests still send immediately). Complementary to multi-instance |
| `--encoder_max_num_seqs` | `int` | `64` | Max sequences (rows) per packed encode forward when `--encoder_pack` is set |
| `--encoder_max_num_tokens` | `int` | `0` | Max total tokens (sum of sequence lengths) per packed encode forward when `--encoder_pack` is set; `0` means no token-sum cap |
| `--omp_wait_policy` | `str` | `"active"` | OpenMP wait policy passed to engine processes (`active` or `passive`) |
| **Model Configuration** | | | |
| `--server_model` | `str` | `"facebook/opt-6.7b"` | Hugging Face model ID or local checkpoint path. The model architecture determines which APIs are available |
| `--dtype` | `str` | `"bfloat16"` | Data type for model weights/compute<br>Options: `float32`, `bfloat16`, `auto` (bfloat16, keeping gpt-oss MXFP4 experts in MXFP4; see [Model dtype and MXFP4 Weights](PerformanceGuide.md#model-dtype-and-mxfp4-weights)) |
| `--kv_cache_type` | `str` | `SLAB_POOL` for BF16, `PAGED` for FP32 | KV cache implementation<br>Options: `BMC` (Balancing Memory & Compute), `dynamic`, `SLAB_POOL`, `PAGED` |
| `--kv_cache_memory_gb` | `float` | `None` | Optional per-engine `SLAB_POOL` or `PAGED` memory budget in GB. Providing it eagerly reserves the serving pool. Without it, SLAB defaults to `min(model max positions, 8192)` tokens and PAGED defaults to `PACE_MAX_CACHE_TOKENS` (`262144`) |
| `--op_config` | `str` | `"{}"` | Operator backend configuration (JSON string, see [Operator Backends](#operator-backend-configuration)) |
| `--spec_config` | `str` | `"{}"` | Speculative decoding configuration as JSON. See [Online Speculative Decoding](#online-speculative-decoding-pard) |
| `--generation_backend_config` | `str` | `"{}"` | Generation backend configuration (JSON string). Omit for the native backend<br>Example: `'{"type": "step", "vram_budget_gb": 80}'` selects [STeP](STeP.md) |
| **Monitoring** | | | |
| `--enable_prometheus` | flag | off | Start bundled Prometheus sidecar for metrics scraping. See [Monitoring](InferenceServerMonitoring.md) |

### Connection Options

Each component (the router, and every engine instance) listens on exactly one
transport:

- **TCP** (default): `host`/`port` (`--router_host`/`--router_port`,
  `--server_host`/`--server_port`). Remote clients, health checks and
  monitoring use this.
- **Unix domain sockets** (optional, same-host only): `--router_uds` /
  `--server_uds`. When set for a component, that component does not open a TCP
  listener.

`--enable_prometheus` requires a TCP router and cannot be used with `--router_uds`.

#### Multi-instance with custom ports

```bash
pace-server --server_model Qwen/Qwen3-8B \
  --num_engine_instances 2 \
  --server_port 9000 \
  --router_port 9080
```

Clients connect to the router at `http://localhost:9080`. The two engines listen on `9000` and `9001`.

### Scheduling Strategies

| Strategy | Description |
|----------|-------------|
| `iterative` | Base scheduler. Each request gets its own prefill+decode loop on the assigned engine. No concurrency. |
| `continuous_prefill_first` | Drains queued prefills before resuming a shared decode loop. Prefill and decode run in separate engine calls; prompts are not chunked. |
| `continuous_batch` | Combines active decodes with queued or in-progress chunked prefills in one mixed engine step. Supported with `SLAB_POOL` and `PAGED`; other cache types are overridden to `SLAB_POOL`. |

These `--serve_type` strategies apply when `--server_model` is a decoder.
When it is an encoder, the router exposes `/v1/embeddings` (and classify
endpoints when applicable): tokenize on the router, POST token ids to an
encode engine instance, return the result. With `--num_engine_instances` > 1,
encode requests round-robin across those instances. Optional `--encoder_pack`
coalesces concurrent requests **per replica** while a forward is in flight
(idle requests still send immediately), bounded by `--encoder_max_num_seqs`
and `--encoder_max_num_tokens`. A classifier encoder additionally serves
vLLM-SR's `http_classify` contract on `/classify` (see
[docs/vLLM-SR.md](vLLM-SR.md)).

### Operator Backend Configuration

Use `--op_config` to override operator backends as JSON. Omitted keys keep their defaults.

| Operator | Key | Backends | Default |
|----------|-----|----------|---------|
| Normalization | `norm_backend` | `NATIVE`, `AVX512` | `AVX512` |
| QKV Projection | `qkv_projection_backend` | `NATIVE`, `ONEDNN`, `TPP`, `AOCLDLP` | `TPP` |
| Attention | `attention_backend` | `ONEDNN`, `NATIVE`, `PAGED`, `SLAB` | Cache-dependent |
| Gated DeltaNet (linear attention, e.g. Qwen3.5) | `gated_deltanet_backend` | `NATIVE`, `AVX512` | `NATIVE` |
| Output Projection | `out_projection_backend` | `NATIVE`, `ONEDNN`, `TPP`, `AOCLDLP` | `TPP` |
| MLP | `mlp_backend` | `NATIVE`, `ONEDNN`, `TPP`, `IMBPS`, `AOCLDLP` | `TPP` |
| LM Head | `lm_head_backend` | `NATIVE`, `ONEDNN`, `TPP`, `AOCLDLP` | `TPP` |
| RoPE | `rope_backend` | `NATIVE`, `AVX512` | `AVX512` |

For example, `--op_config '{"norm_backend": "NATIVE"}'` changes only normalization. See [KV Cache Backends](LLM.md#kv-cache-backends) for compatible cache and attention settings.

### Automatic Prefix Caching

`SLAB_POOL` and `PAGED` reuse complete prompt-prefix blocks across requests by
default. Set `PACE_PREFIX_CACHE=0` before launching the server to disable this,
or set `PACE_PREFIX_HASH=sha256` to use SHA-256 instead of the default
`xxhash` block hash. `PACE_MAX_CACHE_TOKENS` overrides the implicit token
capacity for either pooled backend; `--kv_cache_memory_gb` provides an explicit
memory budget. Cache hit and pool utilization statistics are exposed through
`/v1/server_metrics` and Prometheus. See the
[Performance Guide](PerformanceGuide.md#environment-variables-reference) for
the remaining cache and backend environment variables.

The STeP backend keeps its own caches and reuses the previous request's when the
next prompt starts with the same tokens. `PACE_PREFIX_CACHE` and the statistics
apply to it as well; see [STeP](STeP.md#prefix-caching).

> For backend selection and benchmarking guidance, refer to the [Performance Guide](PerformanceGuide.md).

---

## Router API

### Completions

Send text generation requests. The route implements an OpenAI-shaped subset of
the [v1 completions API](https://platform.openai.com/docs/api-reference/completions)
plus PACE-specific fields. Both streaming and non-streaming modes are supported.

**POST** `/v1/completions`

**Request Body** (`CompletionRequest`):

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `model` | `str` | *required* | Model name (must match `--server_model`) |
| `prompt` | `str`, `List[str]`, `List[int]`, or `List[List[int]]` | *required* | Input text(s) or token ID(s) for generation |
| `stream` | `bool` | `false` | Enable Server-Sent Events streaming |
| `stream_options` | `dict` | `None` | Set `{"include_usage": true}` to emit a final usage-only streaming chunk |
| `max_tokens` | `int` | `16` | Maximum tokens to generate |
| `temperature` | `float` | `None` | Sampling temperature (0 = greedy, >0 = random) |
| `top_p` | `float` | `None` | Nucleus sampling threshold |
| `top_k` | `int` | `None` | Top-k sampling (PACE extension) |
| `min_p` | `float` | `None` | Minimum probability threshold (PACE extension) |
| `min_tokens` | `int` | `None` | Minimum generated tokens (PACE extension) |
| `seed` | `int` | `None` | Random seed for reproducibility |
| `stop` | `str` or `List[str]` | `None` | Stop generation on these strings |
| `echo` | `bool` | `false` | Prepend prompt text to output |
| `logprobs` | `int` | `None` | Return sampled token logprobs and up to this many top alternatives |
| `suffix` | `str` | `None` | Append this text after generated output |
| `n` | `int` | `1` | Number of completions (only 1 supported) |
| `best_of` | `int` | `None` | Accepted only when omitted or set to `1` |
| `frequency_penalty` | `float` | `0.0` | Penalty based on token frequency |
| `presence_penalty` | `float` | `0.0` | Accepted but not applied |
| `repetition_penalty` | `float` | `None` | Multiplicative repetition penalty (PACE extension) |
| `ignore_eos` | `bool` | `None` | Ignore EOS stopping (PACE extension) |
| `do_sample` | `bool` | `None` | Explicitly select random or greedy sampling (PACE extension) |
| `skip_special_tokens` | `bool` | `true` | Skip special tokens during decoding (PACE extension) |
| `logit_bias` | `dict` | `None` | Accepted but not applied |
| `user` | `str` | `None` | Accepted but not used |
| `mlperf_mode` | `bool` | `false` | Return space-delimited token IDs as text; streaming uses `text/plain` |

> **Note**: When `temperature` is `None` or `0`, greedy decoding is used. When `temperature > 0`, random sampling is enabled automatically.
> `echo` and `suffix` currently affect non-streaming text completions only.
> Prompt logprobs require non-streaming, non-chunked `echo=true`; chat
> completions do not return logprobs.
> `mlperf_mode` accepts one prompt per request.

**Non-streaming example:**

```bash
curl -sS http://localhost:8080/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen/Qwen3-8B",
    "prompt": "Explain quantum computing in simple terms.",
    "max_tokens": 64
  }'
```

Read the generated text in `choices[0].text`.

**Non-streaming response format** (OpenAI-compatible `text_completion`):

```json
{
  "id": "cmpl-a1b2c3d4-...",
  "object": "text_completion",
  "created": 1714400000,
  "model": "Qwen/Qwen3-8B",
  "choices": [
    {
      "index": 0,
      "text": "Quantum computing uses quantum bits...",
      "logprobs": null,
      "finish_reason": "stop"
    }
  ],
  "usage": {
    "prompt_tokens": 8,
    "completion_tokens": 42,
    "total_tokens": 50
  }
}
```

**Streaming example:**

```bash
curl -sS -X POST "http://localhost:8080/v1/completions" \
  -H "Content-Type: application/json" \
  -H "Accept: text/event-stream" \
  --data-binary '{
    "model": "Qwen/Qwen3-8B",
    "prompt": "Write a haiku about CPU inference.",
    "stream": true,
    "max_tokens": 50,
    "temperature": 0
  }' --no-buffer
```

**Streaming response format** (Server-Sent Events):

```
data: {"id":"cmpl-...","object":"text_completion","choices":[{"index":0,"text":"Silicon"}]}

data: {"id":"cmpl-...","object":"text_completion","choices":[{"index":0,"text":" threads"}]}

data: {"id":"cmpl-...","object":"text_completion","choices":[{"index":0,"text":" weave"}]}

data: [DONE]
```

Every response includes an `id` field (e.g. `cmpl-a1b2c3d4-...`) in the JSON body following the OpenAI format.
Streaming responses also include an `X-Request-ID` HTTP header: for single-prompt requests this is the per-prompt request ID; for multi-prompt requests it is the shared group ID that ties all `choices[].index` entries together.

### Chat Completions

Send OpenAI-compatible chat messages. The router applies the configured
tokenizer's chat template and uses the same sampling and scheduling path as
text completions. Both streaming and non-streaming responses are supported.
Only text content is accepted.

**POST** `/v1/chat/completions`

Use the [README chat request](../README.md#send-a-request) with a tokenizer that provides a chat template. Use `max_completion_tokens` to cap the reply or `stream: true` to stream it. Chat requests generate one completion and do not return token logprobs.

### Embeddings

**POST** `/v1/embeddings`

OpenAI-compatible sentence embeddings. Requires `--server_model` to be an
encoder architecture. The router tokenizes and forwards token ids to an
encode engine instance.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `model` | `str` | required | Must match the loaded encoder (full name or unambiguous short name) |
| `input` | `str`, `list[str]`, `list[int]`, or `list[list[int]]` | required | Text(s) or token-id sequence(s); must not be empty |
| `pooling` | `"cls"`, `"mean"`, `"last"` | model default | PACE extension: how token states are pooled |
| `normalize` | `bool` | model default | PACE extension: L2-normalise the vectors |
| `dimensions` | `int` | — | Not supported; rejected with HTTP 400 |
| `encoding_format` | `"float"` | `"float"` | `"base64"` is rejected with HTTP 400 |

```bash
curl -sS -X POST "http://localhost:8080/v1/embeddings" \
  -H "Content-Type: application/json" \
  -d '{"model": "org/embedding_bert", "input": ["hello world", "how are you"]}' | jq
```

```json
{
  "object": "list",
  "data": [
    {"object": "embedding", "index": 0, "embedding": [0.012, -0.034, ...]},
    {"object": "embedding", "index": 1, "embedding": [0.051, 0.007, ...]}
  ],
  "model": "org/embedding_bert",
  "usage": {"prompt_tokens": 9, "completion_tokens": 0, "total_tokens": 9}
}
```

### Classification (vLLM-SR)

**POST** `/classify`

A classifier encoder serves [vLLM Semantic Router](vLLM-SR.md)'s `http_classify`
contract on `/classify`. This endpoint is used exclusively by vLLM-SR and is not a
general classification API. The request body is `{"inputs": "<text>"}` and the
reply shape is chosen from the loaded model:

* a sequence classifier (intent, jailbreak) answers `label_distribution.v1` —
  `[{"label": str, "score": float}, ...]`, one entry per class;
* a token classifier (PII) answers `token_spans.v1` —
  `{"spans": [{"label", "score", "start", "end", "text"}, ...]}`.

Labels come from the model's `id2label`.

```bash
curl -sS -X POST "http://localhost:8080/classify" \
  -H "Content-Type: application/json" \
  -d '{"inputs": "what is 2 + 2?"}' | jq
```

```json
[{"label": "math", "score": 0.97}, {"label": "other", "score": 0.03}]
```

### Health Check

Verifies the service is up and returns scheduler health details.

**GET** `/v1/health`

```bash
curl -s http://localhost:8080/v1/health | jq
```

**Response:**
```json
{
  "status": "healthy",
  "service": "frontend",
  "scheduler_running": true,
  "queue_size": 0,
  "active_requests": 0,
  "server_metrics_enabled": false
}
```

### Check Request Status

Returns the status of an **active** (queued or processing) request by its ID. Completed requests are removed from the scheduler's tracking and will return 404.

**GET** `/v1/status/{request_id}`

```bash
curl -s http://localhost:8080/v1/status/a1b2c3d4-... | jq
```

**Response (active request):**
```json
{
  "request_id": "a1b2c3d4-...",
  "status": "processing",
  "message": "Request a1b2c3d4-... is processing",
  "created_at": "2026-03-30T10:15:00"
}
```

> Returns **404** if the request has already completed or the ID is unknown.

### Queue Status

Returns the current queue size and active request count.

**GET** `/v1/queue/status`

```bash
curl -s http://localhost:8080/v1/queue/status | jq
```

**Response:**
```json
{
  "queue_size": 3,
  "active_requests": 2
}
```

### Server Metrics (JSON)

Returns aggregate scheduler session metrics. Requires `--scheduler_metrics_enabled True`.

**GET** `/v1/server_metrics`

```bash
curl -s http://localhost:8080/v1/server_metrics | jq
```

**Response:**
```json
{
  "sched_session_ttft": 0.245,
  "sched_session_tpot": 0.032,
  "sched_active_ttft_time": 1.47,
  "sched_requests_served_per_second": 2.1,
  "sched_total_generated_tokens": 1580
}
```

### List Available Models

Proxies through to the backend engine and returns the model that engine loaded (the `--server_model` value), in OpenAI list shape. The list is empty until the model is loaded.

**GET** `/v1/models`

```bash
curl -s http://localhost:8080/v1/models | jq
```

### Current Configuration

Returns the configured model, KV-cache type, and explicitly configured
attention backend. If no attention backend was supplied in `--op_config`, the
response reports `"N/A"` rather than the cache-derived effective backend.

**GET** `/v1/config`

```bash
curl -s http://localhost:8080/v1/config | jq
```


### Responses

**POST** `/v1/responses` is the OpenAI Responses surface: string or message-list
`input`, optional `instructions`, sampling fields, function tools, optional
in-memory `store` (default false) / `previous_response_id`, plus **GET**
retrieve and **POST** cancel.
Background mode and multimodal input are not supported.

```bash
curl -sS -X POST "http://localhost:8080/v1/responses" \
  -H "Content-Type: application/json" \
  --data-binary '{
    "model": "Qwen/Qwen3-8B",
    "input": "Explain quantum computing in simple terms.",
    "max_output_tokens": 100
  }' | jq
```

Enable tools with `--enable_auto_tool_choice` (optional `--tool_call_parser`).
Parsers default from architecture: `hermes` for Qwen2/3, `llama3_json` /
`llama4_json` for Llama. Chat uses nested `tools` / `message.tool_calls`;
Responses uses flat tools and top-level `function_call` /
`function_call_output` items. Only `tool_choice` values `"auto"` and `"none"`
are enforced.

### Prometheus Metrics

Raw Prometheus metrics endpoint for scraping.

**GET** `/metrics`

```bash
curl -s http://localhost:8080/metrics
```

See the [full monitoring example](InferenceServerMonitoring.md#full-monitoring-example) for Prometheus and scheduler metrics setup.

---

## NUMA and Multi-Instance Configuration

The launcher uses `numactl` to pin each engine instance to specific CPU cores and NUMA memory nodes.

**Default behavior** (no NUMA flags): The launcher auto-detects socket-0 physical cores and splits them evenly across instances.

**Explicit binding:**

The examples below assume a **2-socket machine with 128 physical cores per socket** (256 total). Each socket corresponds to one NUMA node:
- **NUMA node 0** — Socket 0, cores 0–127
- **NUMA node 1** — Socket 1, cores 128–255

Adjust the core ranges and node IDs to match your actual topology (check with `lscpu` or `numactl --hardware`).

```bash
# Single instance pinned to socket 0 (128 cores, NUMA node 0)
pace-server --numa_physcpubind "0-127" --numa_membind "0"

# 2 instances, one per socket (each gets 128 cores and its local memory)
pace-server \
  --num_engine_instances 2 \
  --numa_physcpubind "0-127;128-255" \
  --numa_membind "0;1"

# 4 instances on socket 0 only (128 cores split into 4 × 32)
pace-server \
  --num_engine_instances 4 \
  --numa_physcpubind "0-31;32-63;64-95;96-127" \
  --numa_membind "0;0;0;0"
```

Each engine instance also sets:
- `OMP_NUM_THREADS` = number of cores in its binding
- `OMP_WAIT_POLICY` from `--omp_wait_policy` (`active` by default)

## Continuous batching example

Use a pooled KV cache with `continuous_batch`. This example limits each engine step to 2,048 tokens and each prefill chunk to 512 tokens.

```bash
pace-server \
  --server_model Qwen/Qwen3-8B \
  --kv_cache_type SLAB_POOL \
  --serve_type continuous_batch \
  --token_budget 2048 \
  --max_prefill_chunk 512
```

## HTTP Timeout Configuration

The router uses configurable HTTP timeouts for communicating with engine instances. Override via environment variables:

| Environment Variable | Default | Description |
|---------------------|---------|-------------|
| `HTTP_TIMEOUT_TOTAL` | `300` | Total request timeout in seconds (5 min for long inference) |
| `HTTP_TIMEOUT_CONNECT` | `30` | Connection establishment timeout |
| `HTTP_TIMEOUT_SOCK_CONNECT` | `30` | Socket connection timeout |
| `HTTP_TIMEOUT_SOCK_READ` | `30` | Read timeout between data chunks |

---

## Online Speculative Decoding (PARD)

Set `--spec_config` at launch to enable PARD1 or PARD2 for the server instance. See [Serve Qwen3 8B with PARD2](SpeculativeDecoding.md#serve-qwen3-8b-with-pard2) for the launch command and first request.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `type` | `str` | `"pard"` | Only `"pard"` is supported, including PARD2 |
| `model_name` | `str` | *required* | HuggingFace name or path to the draft model |
| `num_speculative_tokens` | `int` | `12` | Number of tokens to speculate per step |
| `draft_kv_cache_memory_gb` | `float` | `None` | Memory budget for draft model's KV cache |
| `pard2_mode` | `str` | `"auto"` | `auto`, `independent`, or `dependent`. Target-dependent PARD2 bypasses prefix-cache reuse, including when `auto` selects it |

Requests must use greedy decoding (`temperature: 0`). With `continuous_batch`, each speculative decode step reserves `num_speculative_tokens + 1` tokens against the step budget.

The streaming format is unchanged. An SSE chunk can contain text from multiple accepted tokens, so don’t assume each chunk is one token:

```text
data: {"id":"cmpl-...","object":"text_completion","choices":[{"index":0,"text":"Speculative decoding is a technique"}]}

data: {"id":"cmpl-...","object":"text_completion","choices":[{"index":0,"text":" that uses a draft model."}]}

data: [DONE]
```

---

## Supported Models

See [Model and Feature Support](ModelSupport.md) for architectures, precision, and speculative decoding checkpoints.

## Examples

- [Server Basic](../examples/pace_server_basic.py)
- [Server Playbook](../examples/playbook_server.ipynb)
- [PARD Playbook](../examples/playbook_server_speculative.ipynb)
- [Engine internals](../pace/server/engine/README.md)

## Demos

- [Speculative Decoding (Curses Grid)](../demos/pace_server_speculative_demo.py)
- [Interactive Generation](../demos/server_chat_demo.py)
