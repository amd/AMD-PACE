# PACE LLM

Use `LLMModel` to generate text directly from Python. It takes a Hugging Face model ID or a local checkpoint directory. See [Model and Feature Support](ModelSupport.md) to choose a model and precision, or the [Inference Server](InferenceServer.md) to serve over HTTP.

## Generate text

After [installing AMD PACE](../README.md#install-for-cpu), run:

```python
from pace.llm import LLMModel, SamplingConfig

model = LLMModel("Qwen/Qwen3-0.6B")
tokenizer = model.get_tokenizer()
inputs = tokenizer(["The capital of France is"], return_tensors="pt")

sampling = SamplingConfig(max_new_tokens=16, do_sample=False)
output = model.generate(inputs, sampling)
print(tokenizer.decode(output.output_token_ids[0], skip_special_tokens=True))
```

`max_new_tokens` limits the length of the continuation. Set `do_sample=False` for greedy decoding, or use `do_sample=True` with a positive `temperature` to sample. Pass a Transformers `TextStreamer` as `text_streamer` to see text as it is generated.

See the [batch generation](../examples/pace_llm_basic.py) and [streaming](../examples/pace_llm_streamer.py) examples.

## KV Cache Backends

Leave `kv_cache_type` unset to use PACE’s default. If you also override the attention backend, use a compatible combination:

- `SLAB_POOL` uses `SLAB` attention.
- `PAGED` uses `PAGED` attention.
- `DYNAMIC` and `BMC` use `ONEDNN` or `NATIVE` attention.

See the [Performance Guide](PerformanceGuide.md#kv-cache-selection) for cache selection and tuning.

## Related guides

- [PARD1 and PARD2](SpeculativeDecoding.md) — speculative decoding with a draft checkpoint.
- [STeP](STeP.md) — split model execution across CPU and GPU.

Some methods are adapted from [Hugging Face Transformers](https://github.com/huggingface/transformers) and [vLLM](https://github.com/vllm-project/vllm).
