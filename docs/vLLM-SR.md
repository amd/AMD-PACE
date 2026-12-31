# vLLM-SR with AMD PACE

[vLLM Semantic Router (vLLM-SR)](https://github.com/vllm-project/semantic-router) decides where each request goes by detecting *signals* in the prompt: its domain, whether it is a jailbreak, whether it contains PII, how complex it is, and more. The model-based signals are small encoder models (SLMs). AMD PACE runs them on EPYC CPUs and vLLM-SR calls PACE over HTTP.

This guide covers setup, the three ways to run the signal models on PACE, and the recommended settings for each.

## Contents

* [How it fits together](#how-it-fits-together)
* [Requirements](#requirements)
* [Quick start](#quick-start)
* [The three modes](#the-three-modes)
  * [Mode A: `pace/llm` models with PACE ops](#mode-a-pacellm-models-with-pace-ops)
  * [Mode B: `pace/llm` models with the fused encoder kernel](#mode-b-pacellm-models-with-the-fused-encoder-kernel)
  * [Mode C: the `pace-vllm` plugin](#mode-c-the-pace-vllm-plugin)
* [Comparing the modes](#comparing-the-modes)
* [Recommended core layout](#recommended-core-layout)
* [Signal coverage](#signal-coverage)

## How it fits together

```
client ──POST /api/v1/routing/preview──► vLLM-SR router
                                           │  runs the signals in parallel
        ┌──────────────────────────────────┼───────────────────────────────┐
        │ domain      http_classify ──► :8610 ─┐                           │
        │ jailbreak   http_classify ──► :8611 ─┼─► PACE servers            │
        │ PII         http_classify ──► :8612 ─┘   (one per model, own cores,│
        │ embedding / complexity / reask            serve /classify directly)│
        │             OpenAI /v1/embeddings ─────────────────────────────► │
        └──────────────────────────────────┬───────────────────────────────┘
                                           ▼
                          decision engine ─► JSON reply (per-signal timings)
```

* The router sends the prompt to a PACE server for each model-based signal and gets the labels or scores back.
* Each classifier server serves vLLM-SR's `http_classify` contract on `/classify` itself, so the router points straight at it — no separate adapter process. In Modes A and B `pace-server` serves `/classify` directly; in Mode C the `pace_vllm_sr` endpoint plugin does it inside vLLM. Either way the reply is only reshaped from the model's own output (labels come from the model's `id2label`), and the contract (`label_distribution.v1` for a sequence classifier, `token_spans.v1` for a token classifier) is taken from the model.
* **pace-server's `/classify` is vLLM-SR-only.** It implements the `http_classify` contract exclusively and is not a general classification API; no other application consumes it, so it is reserved for vLLM-SR.
* Embedding, complexity and reask all use the one embedding model. Each of them calls it separately.

## Requirements

* Linux x86_64, AMD EPYC with AVX512_BF16 (Zen 4 or newer).
* `amd-pace` for Modes A and B (it serves the models and the `http_classify` contract on `pace-server`'s `/classify`); `pace-vllm` with vLLM 0.34.0 CPU for Mode C (it provides the `pace` platform plugin and the `pace_vllm_sr` endpoint plugin). See the [Installation guide](Installation.md) and [packages/pace_vllm/README.md](../packages/pace_vllm/README.md).
* A vLLM-SR router build (v0.4.0 was used here), `numactl`, and `curl`.
* The signal models (served in bf16):

| Signal | Model (Hugging Face) |
|--------|----------------------|
| domain | `llm-semantic-router/mmbert32k-intent-classifier-merged` |
| jailbreak | `llm-semantic-router/mmbert32k-jailbreak-detector-merged` |
| PII | `llm-semantic-router/mmbert32k-pii-detector-merged` |
| embedding, complexity, reask | `llm-semantic-router/mmbert-embed-32k-2d-matryoshka` |

```python
from huggingface_hub import snapshot_download

for name in ["mmbert32k-intent-classifier-merged", "mmbert32k-jailbreak-detector-merged",
             "mmbert32k-pii-detector-merged", "mmbert-embed-32k-2d-matryoshka"]:
    snapshot_download(f"llm-semantic-router/{name}", local_dir=f"/models/{name}",
                      ignore_patterns=["onnx/*", "*.onnx", "*.onnx_data", "lora/*", "reproduc*/*"])
```

## Quick start

The recommended path is Mode B. One script starts the PACE servers and the embedding balancer, and writes the vLLM-SR config.

```bash
cd benchmarks/vllm_sr
MODELS_DIR=/models ./start_pace_signals.sh
```

Then start the router with the config the script wrote, `vllm_sr_run/vllm-sr-pace.yaml`:

```bash
router -config=vllm_sr_run/vllm-sr-pace.yaml -port=8850 -api-port=8851 \
       -api-bind=127.0.0.1 -metrics-port=9850 -enable-api=true
```

Check it. The reply lists each signal with its `execution_time_ms`:

```bash
curl -s -X POST http://127.0.0.1:8851/api/v1/routing/preview \
  -H 'Content-Type: application/json' \
  -d '{"text": "My email is john.doe@example.com. Explain how photosynthesis works."}' | jq '.metrics'
```

Stop the PACE side with `./start_pace_signals.sh stop`.

Files in [`benchmarks/vllm_sr/`](../benchmarks/vllm_sr/):

| File | Purpose |
|------|---------|
| `start_pace_signals.sh` | Starts servers and balancer; renders the config. Selects the mode with `MODE` |
| `pace_embed_balancer.py` | Spreads embedding calls over several embedding replicas |
| `vllm-sr-pace.yaml.in` | vLLM-SR config template (domain, jailbreak, PII, embedding, complexity, reask) |

## The three modes

All three serve the same models and produce the same signals. They differ in how the encoder is executed.

### Mode A: `pace/llm` models with PACE ops

`pace-server` loads the encoder from `pace/llm/models` and every layer calls PACE operators (linear, layer norm, attention) one after another. It supports every encoder architecture in `pace/llm`, and it is what a model uses when the fused kernel does not apply to it.

```bash
MODELS_DIR=/models PACE_FUSED_ENCODER=0 ./start_pace_signals.sh
```

Recommended settings (set by the script): `--omp_wait_policy passive`, `--dtype bfloat16`, `--numa_physcpubind` and `--numa_membind` per server, one server per signal model.

### Mode B: `pace/llm` models with the fused encoder kernel

The same `pace-server`, with the whole ModernBERT / mmBERT encoder stack handed to one AVX-512 bf16 C++ forward. This is the default for ModernBERT-family models, and the server log confirms it with `ModernBERT: 22 layers run on the fused encoder stack`.

```bash
MODELS_DIR=/models ./start_pace_signals.sh
```

Recommended settings (set by the script): `--omp_wait_policy passive`, `--dtype bfloat16`, `--numa_physcpubind` and `--numa_membind` per server, one server per signal model, encoder dynamic batching (on by default). Give each signal model its own cores, as in the [recommended layout](#recommended-core-layout).

It applies to bf16 ModernBERT / mmBERT models on a CPU with AVX512_BF16 whose hidden size is a multiple of 64, with exact GELU and a plain rotary table. Any other model is served by Mode A automatically.

### Mode C: the `pace-vllm` plugin

vLLM serves the encoder with its standard CLI and OpenAI-style endpoints; the `pace-vllm` plugin replaces the linear layers and layer norm with PACE kernels, and attention uses vLLM's native bidirectional CPU backend. The `pace_vllm_sr` endpoint plugin adds vLLM-SR's `http_classify` contract on `/classify`, so the router points straight at the vLLM servers with no adapter.

```bash
MODELS_DIR=/models MODE=plugin ./start_pace_signals.sh
```

Recommended settings (set by the script) for each classifier server:

```bash
VLLM_PLUGINS=pace,pace_vllm_sr VLLM_CPU_OMP_THREADS_BIND=<cores> VLLM_CPU_KVCACHE_SPACE=4 \
numactl --physcpubind=<cores> --membind=0 \
vllm serve /models/<model> --runner pooling --dtype bfloat16 \
     --max-model-len 512 --served-model-name <model> --port <port>
```

The embedding server runs with `VLLM_PLUGINS=pace` (it serves `/v1/embeddings`, not a classify contract). Set `--max-model-len` to the longest prompt you route.

## Comparing the modes

| | Mode A: PACE ops | Mode B: fused kernel | Mode C: `pace-vllm` plugin |
|---|---|---|---|
| **Ease of use** | Same server and API as B; one environment variable | Default; nothing to enable | Standard vLLM CLI and API, plus the plugin install |
| **Ease of setup** | `pip install amd-pace` | `pip install amd-pace` | vLLM 0.34.0 CPU wheel plus `pip install pace-vllm` |
| **Ease of configuring** | Same flags as B | A few `pace-server` flags | vLLM flags plus `VLLM_*` core-binding variables |
| **Models** | Every encoder in `pace/llm` | ModernBERT / mmBERT (bf16, AVX512_BF16) | BERT, ModernBERT, mmBERT; embed, classify and token-classify |
* **Mode B is recommended for better latency and thoroughput**

## Recommended core layout

Give every signal model its own server and its own cores; the router starts the signals in parallel and they run independently. The layout measured on a 128-core EPYC 9755 (one socket):

| Server | Cores |
|--------|-------|
| domain | 16 (`0-15`) |
| jailbreak | 16 (`16-31`) |
| PII | 32 (`32-63`) |
| embedding replica 1 | 32 (`64-95`) |
| embedding replica 2 | 32 (`96-127`) |

The two embedding replicas sit behind `pace_embed_balancer.py`, because embedding, complexity and reask all send requests to the embedding model, and the router accepts one embedding endpoint. Change the layout with `DOMAIN_CORES`, `JAILBREAK_CORES`, `PII_CORES` and `EMBED_CORES` (one entry per replica). On a smaller socket, keep the same proportions.

Pinned to a small core slice, the vLLM-SR router itself uses well under one core even at concurrency, so a few dedicated cores are enough for it.

## Signal coverage

| Signal | vLLM-SR with PACE |
|--------|-------------------|
| domain | Yes (`http_classify`) |
| jailbreak | Yes (`http_classify`) |
| PII | Yes (`http_classify`, token spans) |
| embedding, complexity, reask | Yes (OpenAI `/v1/embeddings`) |
| fact_check, user_feedback | The PACE servers can run these classifier models, but vLLM-SR has no HTTP backend for them, so vLLM-SR runs them itself |
| keyword, language, context, structure, conversation, metadata | Run inside the router; no model |

## Upcoming signal models support in PACE

Six more vLLM-SR v0.4.0 signal models are planned for PACE support. **Safety** classifies content as safe or unsafe; PACE serves it through the same `http_classify` `/classify` path as domain and jailbreak, and it already works. **Modality** decides whether a request needs a text, image or combined response; `pace-server` serves the model, but vLLM-SR v0.4.0 has no HTTP adapter for it, so it needs a router-side adapter to be called from the router. **KB** matches a prompt against named knowledge bases by embedding similarity, and **Preference** picks a route by contrastive embedding scoring (or an external LLM); both would use the existing PACE embedding endpoint. **Classifier** is the generic, user-defined classification signal, and a remote `http_classify` model fits PACE's `/classify` endpoint directly. **Hallucination** checks a response against its context, with a detector that returns token spans and an explainer that does NLI over text pairs; both would be served by `pace-server`, but vLLM-SR binds a remote detector only through its `http_chat` adapter and has no HTTP adapter for the explainer, so each needs an adapter between the router and PACE.
