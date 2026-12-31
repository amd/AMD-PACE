# pace-vllm

vLLM platform plugin for AMD **PACE** (Platform Aware Compute Engine) on CPU.

Drop-in: install it next to vLLM, and `vllm serve` automatically routes through PACE — same vLLM CLI and Python API, PACE's kernels and KV cache underneath. No changes to your existing scripts.

## What you get

- **Drop-in** — `vllm.platform_plugins` entry point is auto-discovered at startup; nothing to wire up.
- **PACE kernels for free** — vLLM's CPU attention backend, KV cache, and Linear / RMSNorm layers are transparently replaced with their PACE equivalents (`pace::rmsnorm`, `pace::libxsmmlinear_plain`, `SlabPool`-backed KV).
- **Fused MLP under compile mode** — gated SwiGLU / GeGLU and ungated `fc1->act->fc2` MLPs are rewritten into a single `pace::libxsmm_fused_mlp` call.
- **FusedMoE** — vLLM's unquantized CPU MoE path can use PACE's optimized routed-expert implementation.
- **Self-contained** — bundles its own `libpace_cpp.so`, so you don't need `amd-pace` installed alongside.

## Contents

* [Requirements](#requirements)
* [Install](#install)
* [Usage](#usage)
* [What works](#what-works)
* [What doesn't (yet)](#what-doesnt-yet)
* [Tests](#tests)
* [Internals (deep dive)](docs/Internals.md)
* [License](#license)

## Requirements

- Linux x86_64 with AVX512F + AVX512_BF16 (AMD Zen4 / EPYC 5th Gen or newer)
- Python 3.10 – 3.14
- vLLM 0.34.0 (CPU build) — see [docs/Internals.md](docs/Internals.md#vllm-version-compatibility) for the exact version and how it's enforced.

## Install

### From PyPI (recommended)

1. **Create a Python 3.12 env.** Either `uv` (vLLM's recommendation) or `conda` (PACE's recommendation) works — pick whichever you prefer.

   With **uv**:
   ```bash
   uv venv pace-vllm-env --python 3.12
   source pace-vllm-env/bin/activate
   ```

   With **conda** (use [miniforge](https://conda-forge.org/miniforge/)):
   ```bash
   conda create -n pace-vllm-env python=3.12 -y
   conda activate pace-vllm-env
   ```

   > pace-vllm supports Python 3.10 – 3.14; 3.12 is the most thoroughly exercised version.

2. **Install vLLM (CPU build).** The `+cpu` wheel isn't on PyPI, so pull it from vLLM's GitHub release directly:

   ```bash
   pip install --extra-index-url https://download.pytorch.org/whl/cpu \
     https://github.com/vllm-project/vllm/releases/download/v0.34.0/vllm-0.34.0+cpu-cp38-abi3-manylinux_2_39_x86_64.whl
   ```

3. **Install pace-vllm:**

   ```bash
   pip install pace-vllm
   ```

### From source (developers)

1. Create a Python 3.12 env with miniforge. Install miniforge from [here](https://conda-forge.org/miniforge/), then:

    ```bash
    conda create -n pace-vllm-env-py3.12 python=3.12 -y
    conda activate pace-vllm-env-py3.12
    ```

2. Build and install pace-vllm:

    ```bash
    cd amd-pace
    pip install -r packages/pace_vllm/build_requirements.txt
    pip install --no-build-isolation -v packages/pace_vllm
    ```

> **Do not use editable install** (`pip install -e .`). It skips the CMake step that builds and copies `libpace_cpp.so` into the package — the resulting install will fail to load the native library at runtime. Always use the `pip install --no-build-isolation` flow above.

## Usage

vLLM auto-discovers pace-vllm at startup; just run vLLM normally.

CLI:

```bash
LD_PRELOAD="${CONDA_PREFIX}/lib/libtcmalloc.so" \
  numactl --physcpubind=0-95 --membind=0 \
  VLLM_CPU_KVCACHE_SPACE=350 \
  vllm serve meta-llama/Llama-3.1-8B
```

Python:

```python
from vllm import LLM, SamplingParams


def main() -> None:
    llm = LLM(model="meta-llama/Llama-3.1-8B", dtype="bfloat16")
    out = llm.generate(
        ["The capital of France is"], SamplingParams(max_tokens=8)
    )
    print(out[0].outputs[0].text)


if __name__ == "__main__":
    main()
```

> The `if __name__ == "__main__":` guard is **required**: vLLM v1's engine spawns a subprocess for the worker, and without the guard the subprocess re-imports the script and recursively spawns until the OS refuses.

You'll see `Loading plugin pace ... pace-vllm: plugin active, PacePlatform registered.` in the startup logs — that's confirmation it's live. The full annotated log breakdown lives in [docs/Internals.md](docs/Internals.md#startup-log-lines).

To pin discovery to pace-vllm only:

```bash
VLLM_PLUGINS=pace vllm serve <model>
```

To disable pace-vllm and run pure stock vLLM:

```bash
VLLM_PLUGINS="" vllm serve <model>
```

### vLLM-SR classifier endpoint

`/classify` is not an OpenAI endpoint. It is a vLLM route for sequence classifiers: it takes `{"input": ...}` and returns `data[0].probs`. A token classifier (for example PII) has no `/classify` in vLLM at all. The [vLLM-SR](https://github.com/vllm-project/semantic-router) `http_classify` backend posts to the same path with a different body and expects a different reply, so it cannot talk to vLLM directly:

| | Request | Reply |
| --- | --- | --- |
| vLLM `/classify` | `{"input": "<text>"}` | `{"data": [{"label", "probs", ...}]}` |
| vLLM-SR `http_classify`, sequence classifier (domain, jailbreak) | `{"inputs": "<text>"}` | `label_distribution.v1`: `[{"label", "score"}, ...]`, one per class |
| vLLM-SR `http_classify`, token classifier (PII) | `{"inputs": "<text>"}` | `token_spans.v1`: `{"spans": [{"label", "score", "start", "end", "text"}]}` |

pace-vllm ships an opt-in vLLM endpoint plugin, `pace_vllm_sr`, that answers the vLLM-SR request on `/classify`, so no separate adapter process is needed. Start one server per classifier model:

```bash
VLLM_PLUGINS=pace,pace_vllm_sr vllm serve <classifier> --runner pooling --max-model-len 512 --port 8610
```

Requirements:

- Name `pace` as well as `pace_vllm_sr` in `VLLM_PLUGINS`. vLLM loads only the plugins that are named, so without `pace` the PACE platform is not loaded.
- `--runner pooling`, and `--max-model-len` at least as long as your longest prompt.
- Labels come from the model's `id2label` (`config.json`), so it must hold the real label names.
- A token classifier's model directory must contain `tokenizer.json`. It is used to map tokens to character offsets, and the server refuses to start without it.

Point each vLLM-SR classifier at its server. vLLM-SR always posts to `/classify` on the configured address and port, so there is no path to set:

```yaml
global:
  model_catalog:
    external:
    - name: pace-intent
      model_role: classification
      llm_endpoint: {address: 127.0.0.1, port: 8610, protocol: http}
    - name: pace-guard
      model_role: guardrail
      llm_endpoint: {address: 127.0.0.1, port: 8611, protocol: http}
    - name: pace-pii
      model_role: classification
      llm_endpoint: {address: 127.0.0.1, port: 8612, protocol: http}
    modules:
      prompt_guard:
        backend: {protocol: http_classify, contract: label_distribution.v1, model: pace-guard}
      classifier:
        domain:
          backend: {protocol: http_classify, contract: label_distribution.v1, model: pace-intent}
        pii:
          backend: {protocol: http_classify, contract: token_spans.v1, model: pace-pii}
```

Only the `backend` and `llm_endpoint` keys are shown. Keep the rest of each block (`enabled`, `threshold`, label mapping paths and so on) as it is.

A sequence classifier uses `contract: label_distribution.v1` and a token classifier (PII) uses `token_spans.v1`. The embedding, complexity and reask signals do not use `/classify`. They call `/v1/embeddings` on a regular pace-vllm embedding server (`vllm serve <embedding-model> --runner pooling`), which needs no endpoint plugin.

How `/classify` behaves when the plugin is loaded:

| Request | Result |
| --- | --- |
| Body has `"inputs"` (vLLM-SR) | vLLM-SR reply: `label_distribution.v1` (sequence classifier) or `token_spans.v1` (token classifier). `"inputs"` must be a string, else 400. The `Content-Type` is not checked, because vLLM-SR request headers are configurable. |
| Any other body, sequence classifier | vLLM's own `/classify` (`{"input": ...}`), unchanged: same replies, same validation errors, and `Content-Type` must be `application/json`. |
| Any other body, token classifier | 501. vLLM has no `/classify` for token classifiers; use `/pooling`. |

The route is wrapped like vLLM's own: it is listed in `/openapi.json` (without a request-body schema), counts in `/load` with `--enable-server-load-tracking`, and cancels the work when the client disconnects. Endpoint plugins load only when named in `VLLM_PLUGINS`. With `VLLM_PLUGINS` unset, vLLM logs a warning that it found the endpoint plugin and did not load it, and `/classify` stays vLLM's own. A server started with `VLLM_PLUGINS=pace` is unchanged.

## Configuration

| Variable | Source | Behavior |
| --- | --- | --- |
| `VLLM_PLUGINS` | vLLM | unset -> all discovered plugins except endpoint plugins, which vLLM loads only when named (it logs a warning for them). `pace` -> only pace-vllm. `pace,pace_vllm_sr` -> pace-vllm plus the [vLLM-SR `/classify` endpoint](#vllm-sr-classifier-endpoint). `""` -> no plugins. |
| `VLLM_CPU_KVCACHE_SPACE` / `--kv-cache-memory-bytes` | vLLM | Explicit CPU KV cache budget. When unset, `PaceWorker.determine_available_memory` delegates to vLLM's `CPUWorker` auto-formula (`numa_total * memory_fraction - process_RSS`) and stashes the result on `cache_config.kv_cache_memory_bytes` so `PaceKVCache.from_kv_cache_config` reads a populated field either way. |
| `PACE_VLLM_SLAB_BLOCK_SIZE` | pace-vllm | Optional integer override that skips the C++ L2 autotuner and forces a specific SlabPool block size (in tokens). Unset/empty leaves the autotuner in charge; non-positive or non-integer raises at startup. |
| `OMP_NUM_THREADS` | OpenMP | CPU thread count for inference. |
| `PACE_VLLM_CUSTOM_OPS` | pace-vllm | Which pace `CustomOp` OOTs auto-fire in compile mode. Accepts `all` (default), `none`, or `rms_norm`. Per-op `+/-` overrides via `compilation_config.custom_ops` still apply. |
| `PACE_VLLM_ACCELERATE_LAYERNORM` | pace-vllm | Optional boolean-like override for the bf16 `LayerNorm` replacement. Unset enables it for pooling/encoder models and leaves decoder models unchanged. `0` / `false` / `off` / `no` (or empty) disables it; `1` / `true` / `on` / `yes` enables it for any model. Any other value raises at startup. |
| `PACE_VLLM_FUSED_MLP` | pace-vllm | Set to `0` / `false` / `off` / `no` / `disable` / `disabled` to skip `FusedMLPPass` entirely (MLPs stay on three `pace::libxsmmlinear_plain` calls). Unset (default) or any other value keeps the pass enabled. Useful for A/B'ing fused vs unfused without rebuilding. |
| `enforce_eager` (vLLM `LLM` / `--enforce-eager`) | vLLM | `False` (default) lets `FusedMLPPass` rewrite MLP blocks into `pace::libxsmm_fused_mlp`. `True` disables compile entirely; the pass early-returns and the MLP stays on three separate TPP Linears. `FusedMLPPass` is **not** gated by `PACE_VLLM_CUSTOM_OPS`. |

## What works

- **Models** — decoder-only model paths with standard, sliding-window, or sink attention use PACE's CPU attention and operator integrations. Exact architecture availability is determined by the installed supported vLLM version.
- **MLP fusion** (compile mode only) — gated SwiGLU / GeGLU and ungated `fc1->act->fc2`, across silu / gelu-tanh / gelu-exact / relu.
- **KV sharing across layers**.
- **Prefix caching** — PACE's SlabPool connector retains and restores reusable prefix blocks.
- **vLLM preemption** — slab K/V resets when vLLM frees blocks; the sequence re-prefills from token 0 on resume.
- **FusedMoE** — PACE's routed-expert path is registered as a vLLM out-of-tree implementation.
- **Decoder-only attention**.
- **Encoder / pooling models** (BERT/bge, ModernBERT/mmBERT) for embeddings (`pooling_task="embed"`) and sequence classification (`"classify"`). These run through vLLM's native bidirectional CPU attention while PACE accelerates the linear layers (TPP) and `LayerNorm` (bf16 kernel) underneath; no KV cache is allocated (encoder-only specs are filtered out of the SlabPool).
- **Token classification / NER / PII** (`pooling_task="token_classify"`): the ModernBERT/BERT token classifier loads, TPP-packs, accelerates LayerNorm, takes the encoder-only path, and the pooler is recognized. Verify with [`examples/token_classification_pii.py`](examples/token_classification_pii.py).

- **vLLM-SR classifier endpoint** — the opt-in `pace_vllm_sr` endpoint plugin serves vLLM-SR's `http_classify` request on `/classify` for sequence and token classifiers (see [vLLM-SR classifier endpoint](#vllm-sr-classifier-endpoint)).

## What doesn't (yet)

- PACE's SlabPool attention backend for encoder / cross attention — the custom backend is causal-decode only (`AttentionType.DECODER`); encoder / non-causal attention falls through to vLLM's native CPU backend (by design — encoder/pooling models still run, see What works above).
- Chunked-local attention (for example, Llama 4 local-attention layers).
- MLA and FP8 KV cache, BNB (bitsandbytes) quantization.
- Prefix caching with speculative decoding, async scheduling, KV offloading,
  another KV connector, or hybrid Mamba/SSM cache models. Prefix caching
  requires the `uni` or `mp` executor and uniform slab block sizing.
- Multi-process tensor / pipeline parallel (one worker per instance).

## Tests

To run all the unit tests:

```
cd packages/pace_vllm/tests
python -m unittest [-v]
```

To run a specific test:

```
cd packages/pace_vllm/tests
python -m unittest kv_cache.test_kv_cache.TestPaceKVCacheSpec.test_uniform_factory_replicates_num_blocks
```

## License

MIT. Copyright (c) 2026 Advanced Micro Devices, Inc. See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE) for third-party notices.
