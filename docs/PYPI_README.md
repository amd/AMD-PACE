# AMD PACE

AMD PACE is an open-source LLM inference engine. Serve models through an OpenAI-compatible API with `pace-server`, or generate text directly from Python with `pace.llm.LLMModel`.

## Requirements

- Linux x86-64 with AVX-512 for optimized CPU inference.
- Python 3.10–3.14.
- `numactl` to run `pace-server` (`conda install conda-forge::numactl` in a Conda environment or `sudo apt install numactl` on Ubuntu).

## Install for CPU

```bash
pip install --extra-index-url https://download.pytorch.org/whl/cpu torch==2.13.0+cpu
pip install amd-pace
```

For ROCm, CUDA, or source builds, see the [Installation guide](https://github.com/amd/amd-pace/blob/main/docs/Installation.md).

## Serve Qwen3 8B

Start the server:

```bash
pace-server --server_model Qwen/Qwen3-8B --dtype bfloat16
```

When the router is ready, send a chat request from another terminal:

```bash
curl -sS http://localhost:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen/Qwen3-8B",
    "messages": [{"role": "user", "content": "Explain CPU inference in one sentence."}],
    "chat_template_kwargs": {"enable_thinking": false},
    "max_completion_tokens": 64
  }'
```

Read the reply in `choices[0].message.content`.

## Documentation

- [Inference server](https://github.com/amd/amd-pace/blob/main/docs/InferenceServer.md) — server flags, batching, and API reference.
- [PACE LLM](https://github.com/amd/amd-pace/blob/main/docs/LLM.md) — generate text from Python.
- [Model and feature support](https://github.com/amd/amd-pace/blob/main/docs/ModelSupport.md) — supported checkpoints and precision.
- [PARD2 setup](https://github.com/amd/amd-pace/blob/main/docs/SpeculativeDecoding.md#serve-qwen3-8b-with-pard2) — add speculative decoding to the Qwen3 server.

The [GitHub repository](https://github.com/amd/amd-pace) also includes the [vLLM plugin](https://github.com/amd/amd-pace/tree/main/packages/pace_vllm) and [PACE Agent](https://github.com/amd/amd-pace/tree/main/packages/pace_agent).

## Support

Report bugs or request features in [GitHub Issues](https://github.com/amd/amd-pace/issues).

## License

AMD PACE is licensed under the MIT License. See the [LICENSE](https://github.com/amd/amd-pace/blob/main/LICENSE) file for details. Third-party notices are in [NOTICE](https://github.com/amd/amd-pace/blob/main/NOTICE).
