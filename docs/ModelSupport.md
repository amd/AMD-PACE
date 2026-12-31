# Model and Feature Support

This page lists the models available through PACE LLM, PARD1, PARD2, STeP, and the encoder APIs. Configuration and implementation details remain in their feature guides.

## Contents

- [PACE LLM models](#pace-llm-models)
- [Precision](#precision)
- [PARD1 and PARD2 models](#pard1-and-pard2-models)
- [STeP models](#step-models)
- [Encoder and classification models](#encoder-and-classification-models)

## PACE LLM models

PACE LLM is the standard model path used by `LLMModel` and `pace-server`.

| Model family | Variants | Special constraints |
|---|---|---|
| OPT | OPT | — |
| Llama | Llama 3, Llama 4 | Llama 4 supports text input only |
| GPT-J | GPT-J | — |
| Phi | Phi 3, Phi 4 | — |
| Qwen | Qwen 2, 2.5, 3, 3 MoE, 3.5, 3.5 MoE | — |
| Gemma | Gemma 3, Gemma 4 | Text input only |
| GPT-OSS | GPT-OSS | MXFP4 expert weights are supported with `dtype=auto` |

The registered Hugging Face architecture names are listed in `pace/llm/models/model_list.py`.

## Precision

| Configuration | Support |
|---|---|
| `dtype=bfloat16` | All PACE LLM decoder models |
| `dtype=float32` | All PACE LLM decoder models |
| `dtype=auto` | BF16, with supported GPT-OSS expert weights retained in MXFP4 |

GPT-OSS MXFP4 retention requires the TPP MLP backend. Other MLP backends dequantize the expert weights to BF16. See [Model dtype and MXFP4 weights](PerformanceGuide.md#model-dtype-and-mxfp4-weights).

## PARD1 and PARD2 models

The published PARD model checkpoints are maintained in the [AMD PARD repository](https://github.com/AMD-AGI/PARD#model-weights).

### PARD1

| Model series | Published checkpoint |
|---|---|
| Llama 3 | [`amd/PARD-Llama-3.2-1B`](https://huggingface.co/amd/PARD-Llama-3.2-1B) |
| Llama 4 | [`amd/PARD-Llama-4-1B`](https://huggingface.co/amd/PARD-Llama-4-1B) |
| DeepSeek-R1-Distill-Qwen | [`amd/PARD-DeepSeek-R1-Distill-Qwen-1.5B`](https://huggingface.co/amd/PARD-DeepSeek-R1-Distill-Qwen-1.5B) |
| Qwen 2.5 | [`amd/PARD-Qwen2.5-0.5B`](https://huggingface.co/amd/PARD-Qwen2.5-0.5B) |
| Qwen 3 | [`amd/PARD-Qwen3-0.6B`](https://huggingface.co/amd/PARD-Qwen3-0.6B) |

### PARD2

| Model series | Published checkpoint |
|---|---|
| Llama 3.1 8B | [`amd/PARD2-Llama-3.1-8B`](https://huggingface.co/amd/PARD2-Llama-3.1-8B) |
| Qwen 3 8B | [`amd/PARD2-Qwen3-8B`](https://huggingface.co/amd/PARD2-Qwen3-8B) |
| Qwen 3 14B | [`amd/PARD2-Qwen3-14B`](https://huggingface.co/amd/PARD2-Qwen3-14B) |

See [Speculative Decoding](SpeculativeDecoding.md) for PARD1 and PARD2 configuration, compatibility requirements, and runtime behavior.

## STeP models

| Model group | Models listed in the STeP guide |
|---|---|
| Dense gated FFN | Phi 3, Phi 4 |
| Plain FFN | Phi 1, Phi 2, OPT, Galactica, XGLM |
| Full, sliding-window, or chunked attention | Gemma 2, Gemma 3, Gemma 4, dense Llama 4 variants such as Llama Guard 4 |
| Multimodal checkpoints | Llama 3.2 Vision, Gemma 3, Gemma 4, Qwen2-Audio, Voxtral |

See [STeP](STeP.md) for compatibility rules, calibration, supported checkpoint formats, and runtime limits.

## Encoder and classification models

PACE loads encoder models through `EmbeddingModel`, not `LLMModel`.

| Family | Embeddings | Sequence classification | Token classification |
|---|---|---|---|
| BERT | Supported | Supported | Supported |
| ModernBERT | Supported | Supported | Supported |

`ModernBertForMaskedLM` can load its encoder body, but PACE does not expose a fill-mask API for it.
