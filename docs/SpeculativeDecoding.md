# Speculative Decoding in AMD PACE

This document provides an overview of the Speculative Decoding feature in AMD PACE, which is designed to enhance the performance of Large Language Models (LLMs) by allowing them to generate text more efficiently.

Currently, AMD PACE supports speculative decoding for LLMs, specifically through the PARallel Draft Model Adaptation (PARD) technique.


## PARD

PARallel Draft Model Adaptation (PARD) is a speculative decoding technique that accelerates text generation by using a smaller, faster draft model to predict multiple tokens ahead, which are then verified by the main target model. This approach can significantly reduce the number of forward passes required for text generation. You can know more about PARD in the [PARD paper](https://arxiv.org/pdf/2504.18583).

## PARD Implementation in AMD PACE

AMD PACE implements PARD speculative decoding with the following key components:

### Key Components

- **Target Model**: The main model that produces the final output
- **Draft Model**: A smaller, faster model used for speculation
- **PARD Token**: Special token used for parallel speculation
- **Acceptance Algorithm**: Logic to determine which speculated tokens to accept

### Architecture

Repeat until end of sequence
```
Input Prompt
     ↓
Draft Model → Speculate N tokens → PARD tokens
     ↓
Target Model → Verify all tokens in parallel
     ↓
Acceptance Algorithm → Keep valid tokens + 1 correction
     ↓
Output Tokens
```

## Configuration

PARD is configured using the `PardSpecDecodeConfig` class:

```python
from pace.llm.configs import PardSpecDecodeConfig

pard_config = PardSpecDecodeConfig(
    model_name_or_path="path/to/draft/model",
    pard_token=None,  # Auto-detected from model config
    num_speculative_tokens=12,  # Number of tokens to speculate
    pard2_mode="auto",
)
```

### PardSpecDecodeConfig Parameters

#### Required Parameters

- `model_name_or_path` (str)
    - **Description**: Path to the draft model or model name from HuggingFace Hub
    - **Example**: `"amd/PARD-Qwen2.5-0.5B"` or `"/path/to/local/model"`
    - **Requirements**: Must be a valid model path or HuggingFace model name

### Optional Parameters

- `pard_token` (Optional[torch.Tensor])
    - **Description**: Special token used for parallel speculation (used at the time of training the draft model)
    - **Default**: `None` (auto-detected from model config)
    - **Usage**: Usually auto-detected from the draft model's configuration

- `num_speculative_tokens` (int)
    - **Description**: Number of tokens to speculate ahead
    - **Default**: `12`
    - **Constraint**: Positive integer

- `draft_kv_cache_memory_gb` (Optional[float])
    - **Description**: Optional memory budget for the draft model's KV cache
    - **Default**: `None`
    - **Server behavior**: If omitted while the target `kv_cache_memory_gb` is
      set, the server derives a proportional draft budget from the target and
      draft KV dimensions.

- `pard2_mode` (str)
    - **Values**: `"auto"`, `"independent"`, or `"dependent"`
    - **Default**: `"auto"`
    - **Behavior**: `auto` uses target-dependent mode for a PARD2 checkpoint and
      ordinary PARD for other checkpoints. `independent` runs a PARD2 checkpoint
      without target features. `dependent` requires a PARD2 checkpoint and its
      published `warp_model.bin`.

## PARD2

Target-dependent PARD2 reads the target layers listed in the draft checkpoint,
projects their concatenated hidden states into the draft hidden size, and adds
the projected features to the draft token embeddings. Proposal verification and
KV-cache rollback reuse the PARD path.

Dependent PARD2 does not speculate during prefill. The draft needs target
hidden states from the completed target forward, so prefill only warms the
draft cache and the first token is a plain target sample. Decode then runs
the normal draft/verify loop. This is by design and raises TTFT relative to
PARD1, which can propose during prefill.

PARD1 and target-independent PARD2 retain prefix caching. Target-dependent
PARD2 bypasses prefix-cache claim and insertion until projected feature
sidecars are stored with cached prefix blocks.

### Serve Qwen3 8B with PARD2

If the [Quickstart](../README.md#quickstart) server is still running, stop it
before starting this one on the same port:

```bash
pace-server --server_model Qwen/Qwen3-8B --dtype bfloat16 \
  --kv_cache_type SLAB_POOL --serve_type continuous_batch \
  --spec_config '{"model_name": "amd/PARD2-Qwen3-8B", "num_speculative_tokens": 15, "pard2_mode": "dependent"}'
```

Send a chat request with `temperature: 0` for greedy decoding:

```bash
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3-8B",
    "temperature": 0,
    "messages": [
      {"role": "user", "content": "Explain CPU inference in one sentence."}
    ]
  }'
```

## Usage Example

```python
import torch
from transformers import AutoTokenizer
from pace.llm import LLMModel, PardSpecDecodeConfig, SamplingConfig

model_name = "Qwen/Qwen2.5-7B-Instruct"

# Configure PARD
pard_config = PardSpecDecodeConfig(
    model_name_or_path="amd/PARD-Qwen2.5-0.5B",
    num_speculative_tokens=12
)

# Initialize model with PARD
model = LLMModel(
    model_name_or_path=model_name,
    dtype=torch.bfloat16,
    spec_config=pard_config
)

# Tokenize input
tokenizer = AutoTokenizer.from_pretrained(model_name)
inputs = tokenizer("Hello, how are you?", return_tensors="pt")

# Configure sampling
sampling_config = SamplingConfig(
    max_new_tokens=100,
    temperature=0,
    return_text=True
)

# Generate with speculative decoding
response = model.generate(inputs, sampling_config=sampling_config)
```
For a more detailed example, refer to the [PARD example](../examples/pace_llm_pard.py).

## Note
1. While PARD is configured, requests must use greedy decoding; non-greedy
   requests fail instead of falling back to ordinary decoding.
2. The inference server supports PARD with `iterative`,
   `continuous_prefill_first`, and `continuous_batch` scheduling. With
   `continuous_batch`, each decode reserves `num_speculative_tokens + 1` tokens
   from the step token budget.
