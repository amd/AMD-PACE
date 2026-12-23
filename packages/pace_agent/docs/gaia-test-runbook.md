# GAIA Test Runbook (PACE Agent)

Step-by-step guide for running GAIA validation tasks with PACE Agent. Share this
document with anyone executing GAIA smoke tests or benchmark runs.

For deeper reference see also:

- [gaia-planner.md](gaia-planner.md) — full GAIA integration details
- [browser-setup.md](browser-setup.md) — Chrome / chromedriver setup
- [nsjail-agent.md](nsjail-agent.md) — sandbox and attachment tooling

---

## 1. Prerequisites

| Requirement | Notes |
|---|---|
| **Linux host** | Tested on Ubuntu 22.04+ |
| **Python 3.10+** | Use a dedicated venv or conda env (e.g. `atlas_env`) |
| **Network** | LLM gateway + HuggingFace + web browsing need outbound access |
| **Repo checkout** | Clone `amd_pace` and work from the repository root |
| **LLM endpoint** | OpenAI-compatible `/v1/chat/completions` with tool-calling — remote gateway **or** local Radeon vLLM (§3) |
| **HF token** | Required for official GAIA dataset (`gaia-benchmark/GAIA` is gated) |
| **nsjail** (recommended) | Code execution tool; without it, use `--allow-local-executor` for dev only |
| **Chrome** (recommended) | Required for `browse_web`; see [Browser setup](#4-browser-setup-one-time) |
| **ROCm + Radeon GPU** (local LLM) | e.g. Radeon AI PRO R9700S (`gfx1201`); see §3 |

---

## 2. One-time environment setup

### 2.1 Create and activate a Python environment

```bash
conda activate atlas_env          # or your team env name
# OR
python3 -m venv ~/.venv/pace_agent && source ~/.venv/pace_agent/bin/activate
```

### 2.2 Install PACE Agent (editable)

Run from the **repository root** (`amd_pace/`):

```bash
pip install -e ./packages/pace_agent
```

Optional extras:

```bash
pip install -e "./packages/pace_agent[fast]"   # faster JSON/HTML tiers
pip install -e "./packages/pace_agent[pdf]"    # PDF text extraction
```

### 2.3 Set HuggingFace token (official GAIA dataset)

Accept the dataset terms on the Hub, then:

```bash
export HF_TOKEN=hf_...
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}    # model cache; point at a shared one if you have it
```

### 2.4 Set nsjail path (recommended)

```bash
export NSJAIL_BIN=/path/to/nsjail    # or ensure `nsjail` is on PATH
```

If nsjail is not available yet, add `--allow-local-executor` to GAIA commands
(**development only** — runs unsandboxed code on the host).

---

## 3. Launch LLM on Radeon GPUs

The reference host has **2× AMD Radeon AI PRO R9700S** (`gfx1201`, 32 GB HBM each) with
**ROCm 7.2**. GAIA talks to any OpenAI-compatible server at `/v1/chat/completions`.
The planner **must support tool calling** (unless you run with `--no-tools`).

Verify GPUs:

```bash
rocm-smi
rocminfo | grep -E 'Marketing Name|gfx'
```

Prior GAIA runs on the reference host used model id `gratex/Qwen3.6-27B-W4A16-g32-asym`
(weights cached under `$HF_HOME/hub/`).

### 3.1 ROCm environment variables

Set before launching vLLM (Docker or native):

```bash
export ROCR_VISIBLE_DEVICES=0          # 0 = first GPU, 1 = second, 0,1 = both
export HIP_VISIBLE_DEVICES=0
export HSA_OVERRIDE_GFX_VERSION=12.0.1 # required for R9700S / gfx1201
export PYTORCH_HIP_ALLOC_CONF=expandable_segments:True
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}
export HUGGINGFACE_HUB_CACHE=$HF_HOME/hub
```

| Goal | Settings |
|---|---|
| LLM on GPU 0 only | `ROCR_VISIBLE_DEVICES=0` |
| LLM on GPU 1 only | `ROCR_VISIBLE_DEVICES=1` |
| Tensor-parallel on both | `ROCR_VISIBLE_DEVICES=0,1` + vLLM `--tensor-parallel-size 2` |
| LLM on GPU 0, vision on GPU 1 | planner `:8000` GPU 0; vision vLLM `:8001` GPU 1 |

### 3.2 Start vLLM — Docker (recommended)

Pull once:

```bash
docker pull rocm/vllm:rocm7.13.0_gfx120X-all_ubuntu24.04_py3.13_pytorch_2.10.0_vllm_0.19.1
```

Start planner LLM on GPU 0, port 8000:

```bash
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}
export ROCR_VISIBLE_DEVICES=0
export HSA_OVERRIDE_GFX_VERSION=12.0.1

docker run -d --name gaia-vllm-planner \
  --device=/dev/kfd --device=/dev/dri \
  --group-add video \
  --shm-size 16g \
  -p 8000:8000 \
  -v "$HF_HOME:/root/.cache/huggingface" \
  -e HSA_OVERRIDE_GFX_VERSION=12.0.1 \
  -e PYTORCH_HIP_ALLOC_CONF=expandable_segments:True \
  -e HF_HOME=/root/.cache/huggingface \
  rocm/vllm:rocm7.13.0_gfx120X-all_ubuntu24.04_py3.13_pytorch_2.10.0_vllm_0.19.1 \
  vllm serve gratex/Qwen3.6-27B-W4A16-g32-asym \
    --host 0.0.0.0 \
    --port 8000 \
    --served-model-name gratex/Qwen3.6-27B-W4A16-g32-asym \
    --gpu-memory-utilization 0.92 \
    --max-model-len 16384 \
    --enable-auto-tool-choice \
    --tool-call-parser hermes
```

If vLLM fails to load the gratex checkpoint, try `Qwen/Qwen3-30B-A3B-GPTQ-Int4`
(~17 GB) and update `--served-model-name` / GAIA `--model` to match.

Verify (first load may take 10–20 minutes):

```bash
docker logs -f gaia-vllm-planner
curl -s http://localhost:8000/v1/models | python3 -m json.tool
```

Stop:

```bash
docker stop gaia-vllm-planner && docker rm gaia-vllm-planner
```

### 3.3 Start vLLM — native conda (alternative)

A CPU-only vLLM install will not use the Radeon GPUs. Create a ROCm vLLM env per
[vLLM AMD installation docs](https://docs.vllm.ai/en/latest/getting_started/installation/gpu.html#amd-rocm),
then:

```bash
export ROCR_VISIBLE_DEVICES=0 HSA_OVERRIDE_GFX_VERSION=12.0.1
export PYTORCH_HIP_ALLOC_CONF=expandable_segments:True HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}

vllm serve gratex/Qwen3.6-27B-W4A16-g32-asym \
  --host 0.0.0.0 --port 8000 \
  --served-model-name gratex/Qwen3.6-27B-W4A16-g32-asym \
  --gpu-memory-utilization 0.92 --max-model-len 16384 \
  --enable-auto-tool-choice --tool-call-parser hermes
```

### 3.4 Optional: vision LLM on GPU 1

For video/image GAIA tasks, run a separate vision model while the planner uses GPU 0
(or a remote gateway):

```bash
docker run -d --name gaia-vllm-vision \
  --device=/dev/kfd --device=/dev/dri --group-add video --shm-size 16g \
  -p 8001:8001 -v "$HF_HOME:/root/.cache/huggingface" \
  -e HSA_OVERRIDE_GFX_VERSION=12.0.1 \
  -e PYTORCH_HIP_ALLOC_CONF=expandable_segments:True \
  -e ROCR_VISIBLE_DEVICES=1 \
  rocm/vllm:rocm7.13.0_gfx120X-all_ubuntu24.04_py3.13_pytorch_2.10.0_vllm_0.19.1 \
  vllm serve Qwen/Qwen3-VL-8B-Instruct \
    --host 0.0.0.0 --port 8001 \
    --served-model-name Qwen/Qwen3-VL-8B-Instruct \
    --gpu-memory-utilization 0.90 --enable-auto-tool-choice
```

### 3.5 GAIA environment variables for the LLM

**All-local** (planner on Radeon vLLM `:8000`):

```bash
export GAIA_SKIP_PREFLIGHT=1
export OPENAI_BASE_URL=http://localhost:8000/v1
export OPENAI_MODEL=gratex/Qwen3.6-27B-W4A16-g32-asym   # must match --served-model-name
export OPENAI_API_KEY=none
```

**Remote gateway** (planner on gateway):

```bash
export LLM_GATEWAY_BASE_URL=https://<your-gateway>/v1
export LLM_GATEWAY_MODEL=<model-id>
export LLM_GATEWAY_KEY=<api-key>
```

OpenAI-style aliases (`OPENAI_BASE_URL`, `OPENAI_MODEL`, `OPENAI_API_KEY`) also work.

**Split** (gateway planner + local Radeon vision on `:8001`):

```bash
export LLM_GATEWAY_BASE_URL=https://<your-gateway>/v1
export LLM_GATEWAY_MODEL=<gateway-model-id>
export LLM_GATEWAY_KEY=<gateway-api-key>
export GAIA_LOCAL_BASE_URL=http://localhost:8001/v1
export GAIA_LOCAL_KEY=none
export GAIA_VISION_MODEL=Qwen/Qwen3-VL-8B-Instruct
```

Pass to GAIA with `--local-base-url`, `--local-api-key`, `--video-model`, `--image-model`.
The gateway subscription header is never sent to the local endpoint.

| Variable | Purpose |
|---|---|
| `OPENAI_BASE_URL` / `LLM_GATEWAY_BASE_URL` | Planner + WebVoyager LLM (`…/v1`) |
| `OPENAI_MODEL` / `LLM_GATEWAY_MODEL` | Model id in API requests |
| `OPENAI_API_KEY` / `LLM_GATEWAY_KEY` | API key; gateway key sets AMD subscription header |
| `GAIA_SKIP_PREFLIGHT` | `1` = skip health check (required for local servers) |
| `GAIA_LOCAL_BASE_URL` | Local endpoint for vision/audio tools |
| `GAIA_LOCAL_KEY` | Bearer token for local endpoint (usually `none`) |
| `GAIA_VISION_MODEL` | Model id for vision/audio on local endpoint |
| `ROCR_VISIBLE_DEVICES` / `HIP_VISIBLE_DEVICES` | GPU mask for vLLM process |
| `HSA_OVERRIDE_GFX_VERSION` | `12.0.1` for R9700S |
| `PYTORCH_HIP_ALLOC_CONF` | `expandable_segments:True` — reduces load OOM |

### Profile run

GAIA runs as a PACE Agent profile agent. Planner turns and in-process WebVoyager
share the profile LLM client, and the run directory gets the same trajectory and
trace files as other profile agents:

```bash
pace-agent profile --benchmark gaia --config packages/pace_agent/configs/gaia_run.example.json
```

`python -m pace_agent.examples.run_gaia --config ...` takes that same path.
`PACE_AGENT_GAIA_LEGACY=1` restores the previous worker-queue runner.

---

## 4. Browser setup (one-time)

`browse_web` needs Selenium plus a matching Chrome + chromedriver pair.

### Option A — Reuse an existing Atlas install

If you previously ran GAIA under Atlas and still have `~/.atlas_sel/`:

```bash
ln -sf ~/.atlas_sel ~/.pace_agent_sel
```

### Option B — Fresh Chrome-for-Testing install (recommended)

```bash
mkdir -p ~/.pace_agent_sel && cd ~/.pace_agent_sel
json=https://googlechromelabs.github.io/chrome-for-testing/last-known-good-versions-with-downloads.json
for kind in chrome chromedriver; do
  url=$(curl -s "$json" | python3 -c "import sys,json;d=json.load(sys.stdin);print(next(x['url'] for x in d['channels']['Stable']['downloads']['$kind'] if x['platform']=='linux64'))")
  curl -sSL "$url" -o "$kind.zip" && unzip -q -o "$kind.zip" && rm "$kind.zip"
done
chmod +x chrome-linux64/chrome chromedriver-linux64/chromedriver
```

On minimal servers, also install runtime libraries:

```bash
sudo apt-get install -y libnss3 libatk-bridge2.0-0 libgtk-3-0 libasound2 libgbm1
```

---

## 5. Preflight checks

Run before your first GAIA test:

```bash
pace-agent check
```

**Required for GAIA with browsing:**

```text
[ok ] pace_agent
[ok ] selenium
[ok ] chrome: /home/<user>/.pace_agent_sel/chrome-linux64/chrome
```

`[MISS]` on optional items (`torch`, `selectolax`, `perf_event_paranoid`, etc.)
is normal and does not block GAIA.

Quick browser smoke test:

```bash
python -c "
from pace_agent.bench.workloads.browser import SeleniumBrowser
b = SeleniumBrowser(headless=True)
b.navigate('https://example.com')
print('Browser OK:', b.driver.title)
b.quit()
"
```

---

## 6. Running GAIA

### Important: working directory

Run commands from the **repository root** (`amd_pace/`), not from
`packages/atlas/`. The old Atlas tree may contain empty `gaia_planner/` stub
directories that break imports if used as the current working directory.

```bash
cd /path/to/amd_pace    # repository root
```

### 6.1 Smoke test — one Level-1 task (CLI)

All-local Radeon:

```bash
python -m pace_agent.examples.run_gaia \
    --split validation \
    --level 1 \
    --max-tasks 1 \
    --model "$OPENAI_MODEL" \
    --base-url "$OPENAI_BASE_URL" \
    --api-key "$OPENAI_API_KEY"
```

Remote gateway:

```bash
python -m pace_agent.examples.run_gaia \
    --split validation \
    --level 1 \
    --max-tasks 1 \
    --model "$LLM_GATEWAY_MODEL" \
    --base-url "$LLM_GATEWAY_BASE_URL" \
    --api-key "$LLM_GATEWAY_KEY"
```

Split (gateway + local vision):

```bash
python -m pace_agent.examples.run_gaia \
    --split validation --level 1 --max-tasks 1 \
    --model "$LLM_GATEWAY_MODEL" \
    --base-url "$LLM_GATEWAY_BASE_URL" \
    --api-key "$LLM_GATEWAY_KEY" \
    --local-base-url "$GAIA_LOCAL_BASE_URL" \
    --local-api-key "$GAIA_LOCAL_KEY" \
    --video-model "$GAIA_VISION_MODEL" \
    --image-model "$GAIA_VISION_MODEL"
```

### 6.2 Run via JSON config (recommended for repeated testing)

```bash
python -m pace_agent.examples.run_gaia \
    --config packages/pace_agent/configs/gaia_run.example.json
```

The example config accepts either naming scheme: it reads
`${LLM_GATEWAY_BASE_URL}` / `${LLM_GATEWAY_MODEL}` and falls back to
`${OPENAI_BASE_URL}` / `${OPENAI_MODEL}`, with the key taken from the first of
`LLM_GATEWAY_KEY` / `OPENAI_API_KEY` that is set. Export one pair before running,
or the load fails naming the variables it needs.

A gateway that authenticates on a subscription header needs that header too, or
every task fails with `401 … missing subscription key`. The example config sends
`Ocp-Apim-Subscription-Key` only when the key came from `LLM_GATEWAY_KEY`, so a
local endpoint reached through `OPENAI_API_KEY` never sees it:

```json
"api_key_env": ["LLM_GATEWAY_KEY", "OPENAI_API_KEY"],
"subscription_header": {"LLM_GATEWAY_KEY": "Ocp-Apim-Subscription-Key"}
```

To run a **single known task**, set `benchmark.task_id` in the config:

```json
"benchmark": {
  "huggingface": true,
  "level": 1,
  "split": "validation",
  "task_id": "e1fc63a2-da7a-432f-be78-7c4a95598703"
}
```

### 6.3 Local sample tasks (no HuggingFace)

```bash
python -m pace_agent.examples.run_gaia \
    packages/pace_agent/configs/gaia_sample_tasks.json \
    --task-id gaia_015 \
    --model "$OPENAI_MODEL" \
    --base-url "$OPENAI_BASE_URL" \
    --api-key "$OPENAI_API_KEY"
```

### 6.4 Parallel workers

Set worker count in the JSON config only (`parallel` or `workers`):

```json
"parallel": 4
```

---

## 7. Outputs and how to read results

### GAIA answers and scoring

```text
gaia-results/<timestamp>/
├── results.jsonl
└── summary.json
```

### PACE Agent profiling summaries

```text
pace-agent-gaia/<timestamp>/
├── env.json
├── result.json
└── <task-id>/result.json
```

### What to check in a healthy run

| Field | Healthy | Problem sign |
|---|---|---|
| `summary.json` → `errors` | `0` | Non-zero → task crashed |
| `result.json` → `degraded` | `false` | `true` → tool failures (often browser) |
| `tool_failures_by_tool` → `browse_web` | absent or `0` | `1+` → browser not working |
| `answer` in `results.jsonl` | concrete value | `"unknown"` / empty → investigate trace |

---

## 8. Troubleshooting

### LLM / Radeon

| Symptom | Fix |
|---|---|
| vLLM OOM on load | Use quantized model; lower `--max-model-len` or `--gpu-memory-utilization` |
| `HIP error: invalid device function` | Set `HSA_OVERRIDE_GFX_VERSION=12.0.1` |
| vLLM sees 0 GPUs | Docker: `--device=/dev/kfd --device=/dev/dri --group-add video`; check `rocm-smi` |
| GAIA HTTP 400 on tool calls | Add `--enable-auto-tool-choice`; try `--tool-call-parser qwen3_coder` for Qwen3.x |
| GAIA preflight fails | Wait for vLLM startup; or `export GAIA_SKIP_PREFLIGHT=1` |
| Wrong model id | Match `--served-model-name` to GAIA `--model`; check `curl localhost:8000/v1/models` |

Monitor GPU: `watch -n1 rocm-smi`

### GAIA / browser

**`ImportError: cannot import name '__all__' from 'gaia_planner'`** — run from repo
root (`amd_pace/`), not `packages/atlas/`. Optionally:
`rm -rf packages/atlas/gaia_planner packages/atlas/nsjail_agent`

**`BrowserUnavailable`** — complete [Browser setup](#4-browser-setup-one-time); or
`ln -sf ~/.atlas_sel ~/.pace_agent_sel` if migrating from Atlas.

**`browse_web` fails but answer is correct** — run is `degraded: true`; fix browser
before trusting web-heavy tasks.

**nsjail failures** — set `NSJAIL_BIN`; dev-only fallback: `--allow-local-executor`.

**HuggingFace errors** — confirm `HF_TOKEN` and dataset terms accepted on the Hub.

---

## 9. Quick reference — full test cycle

Terminal 1 — LLM on Radeon GPU 0:

```bash
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface} ROCR_VISIBLE_DEVICES=0 HSA_OVERRIDE_GFX_VERSION=12.0.1

docker run -d --name gaia-vllm-planner \
  --device=/dev/kfd --device=/dev/dri --group-add video --shm-size 16g \
  -p 8000:8000 -v "$HF_HOME:/root/.cache/huggingface" \
  -e HSA_OVERRIDE_GFX_VERSION=12.0.1 \
  -e PYTORCH_HIP_ALLOC_CONF=expandable_segments:True \
  rocm/vllm:rocm7.13.0_gfx120X-all_ubuntu24.04_py3.13_pytorch_2.10.0_vllm_0.19.1 \
  vllm serve gratex/Qwen3.6-27B-W4A16-g32-asym \
    --host 0.0.0.0 --port 8000 \
    --served-model-name gratex/Qwen3.6-27B-W4A16-g32-asym \
    --enable-auto-tool-choice --tool-call-parser hermes \
    --gpu-memory-utilization 0.92 --max-model-len 16384

docker logs -f gaia-vllm-planner
```

Terminal 2 — GAIA:

```bash
conda activate atlas_env
cd /path/to/amd_pace

export GAIA_SKIP_PREFLIGHT=1
export OPENAI_BASE_URL=http://localhost:8000/v1
export OPENAI_MODEL=gratex/Qwen3.6-27B-W4A16-g32-asym
export OPENAI_API_KEY=none
export HF_TOKEN=hf_...
export NSJAIL_BIN=/path/to/nsjail

pace-agent check

python -m pace_agent.examples.run_gaia \
    --split validation --level 1 --max-tasks 1 \
    --model "$OPENAI_MODEL" \
    --base-url "$OPENAI_BASE_URL" \
    --api-key "$OPENAI_API_KEY"

ls -la gaia-results/$(ls -t gaia-results | head -1)/
ls -la pace-agent-gaia/$(ls -t pace-agent-gaia | head -1)/
```

---

## 10. Getting help

When reporting a failure, include:

1. Exact command run and working directory (`pwd`)
2. Output of `pace-agent check` and `rocm-smi`
3. Paths to `gaia-results/<timestamp>/summary.json` and
   `pace-agent-gaia/<timestamp>/result.json`
4. The `tool_events` snippet for any failed tool from `results.jsonl`
5. Python environment (`which python`, `pip show pace-agent`)
6. vLLM logs (`docker logs gaia-vllm-planner`) if using local GPU LLM
