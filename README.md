<p align="center">
  <img src="docs/assets/amd-pace-banner.svg" width="100%" alt="AMD PACE: Fast LLM Inference and Agentic AI">
</p>

<p align="center">
  <a href="https://pypi.org/project/amd-pace/"><img src="https://img.shields.io/pypi/v/amd-pace?color=FF5A1F&label=PyPI" alt="PyPI version"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-1F2328" alt="MIT license"></a>
  <a href="https://github.com/amd/amd-pace/stargazers"><img src="https://img.shields.io/github/stars/amd/amd-pace?style=social" alt="GitHub stars"></a>
</p>

<p align="center">
  <a href="#quickstart"><b>Quickstart</b></a> &nbsp;·&nbsp;
  <a href="packages/pace_vllm/"><b>vLLM plugin</b></a> &nbsp;·&nbsp;
  <a href="packages/pace_agent/"><b>PACE Agent</b></a> &nbsp;·&nbsp;
  <a href="#examples"><b>Examples</b></a> &nbsp;·&nbsp;
  <a href="#benchmarks"><b>Benchmarks</b></a> &nbsp;·&nbsp;
  <a href="#documentation"><b>Documentation</b></a>
</p>

**AMD PACE** is an open-source LLM inference engine and serving stack built for AMD EPYC™ CPUs.

Serving an LLM involves more than running its model layers. The runtime must schedule requests, manage the KV cache, batch work, and expose an API for applications. PACE brings these pieces together with CPU-native operators and an OpenAI-compatible server. It can run directly, integrate with vLLM through `pace-vllm`, or support LangGraph workflow profiling through PACE Agent.

## Highlights

- **Inference server** — OpenAI-compatible text and chat APIs with continuous batching, NUMA-aware execution, prefix caching, and Prometheus metrics.
- **[PARD2 speculative decoding](docs/SpeculativeDecoding.md#serve-qwen3-8b-with-pard2)** — Runs a smaller draft model ahead of the target model, then verifies proposed tokens in parallel for greedy requests.
- **vLLM plugin** — `pace-vllm` keeps the vLLM CLI and Python API while routing eligible CPU work through PACE. See the [vLLM plugin guide](packages/pace_vllm/).
- **PACE Agent** — Profiles, replays, and optimizes non-model work in LangGraph agents. See the [PACE Agent guide](packages/pace_agent/).

## Quickstart

PACE supports Python 3.10–3.14. Python 3.12 is the most thoroughly tested version.

### Install for CPU

```bash
pip install --extra-index-url https://download.pytorch.org/whl/cpu torch==2.13.0+cpu
pip install amd-pace
```

### Start a server

Follow the [server prerequisites](docs/Installation.md#run-the-inference-server) before starting `pace-server`.

```bash
pace-server --server_model Qwen/Qwen3-8B --dtype bfloat16
```

### Send a request

```bash
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3-8B",
    "messages": [
      {"role": "user", "content": "Explain CPU inference in one sentence."}
    ]
  }'
```

> [!NOTE]
> PACE is designed and tested for systems with AVX-512. Older CPUs may use slower reference implementations or may not support every path.

For environment setup, GPU installation, source builds, and environment checks, see the [Installation guide](docs/Installation.md).

## Documentation

- **Serve a model:** [Inference server](docs/InferenceServer.md)
- **Use vLLM:** [`pace-vllm`](packages/pace_vllm/)
- **Profile agents:** [PACE Agent](packages/pace_agent/)
- **Add speculative decoding:** [PARD1 and PARD2](docs/SpeculativeDecoding.md)
- **Split a model across CPU and GPU:** [STeP](docs/STeP.md)
- **Check model and feature compatibility:** [Model support guide](docs/ModelSupport.md)
- **Install for GPU or build from source:** [Installation guide](docs/Installation.md)
- **Tune and profile performance:** [Performance guide](docs/PerformanceGuide.md)
- **Monitor a server:** [Inference server monitoring](docs/InferenceServerMonitoring.md)
- **Understand SlabPool attention:** [SlabPool attention](docs/SlabAttention.md)

## Examples

- [Offline generation](examples/pace_llm_basic.py)
- [Streaming generation](examples/pace_llm_streamer.py)
- [Minimal server client](examples/pace_server_basic.py)
- [Server notebook](examples/playbook_server.ipynb)
- [Speculative server notebook](examples/playbook_server_speculative.ipynb)
- [STeP CPU/GPU inference](examples/pace_step.py)
- [GPT-OSS chat notebook](examples/pace_gpt-oss_chat.ipynb)
- [Sarvam Translate notebook](examples/pace_sarvam_translate_quickstart.ipynb)

## Benchmarks

- [LLM performance](benchmarks/llm/performance/README.md) — throughput, latency, and serving workloads.
- [LLM accuracy](benchmarks/llm/accuracy/README.md) — model evaluation and accuracy checks.
- [MLPerf LLM inference](docs/MLPerf.md) — server-scenario setup and results.
- [vLLM-SR with PACE](docs/vLLM-SR.md) — signal-serving launcher and configuration.

## Known limitations

| Feature | Unsupported configuration | Use instead |
|---|---|---|
| GPT-OSS and Qwen2 | ONEDNN attention | `SLAB_POOL` with SLAB attention or `PAGED` with PAGED attention |
| Llama 4 and Gemma 4 | Vision and audio inputs in native PACE | Text inputs |
| `continuous_batch` | `BMC` or `DYNAMIC` KV cache | `SLAB_POOL` or `PAGED` |
| PARD | Random sampling | Greedy decoding |
| OpenAI Responses API | Background mode and multimodal input | Synchronous text input |

Package-specific limits are documented in the [`pace-vllm`](packages/pace_vllm/) and [PACE Agent](packages/pace_agent/) guides.

## Resources

- [Agentic Flow with AMD PACE](https://www.amd.com/en/developer/resources/technical-articles/2026/agentic-flow-with-amd-pace.html)
- [A vLLM Plugin for CPU Inference](https://www.amd.com/en/developer/resources/technical-articles/2026/amd-pace-integrates-with-vllm.html)
- [High-Performance Platform Aware Compute Engine](https://www.amd.com/en/developer/resources/technical-articles/2026/amd-pace---high-performance-platform-aware-compute-engine.html)
- [PARD speculative decoding](https://github.com/AMD-AGI/PARD)

## Citation

If AMD PACE helps your work, cite the project:

```bibtex
@software{amd_pace,
  author  = {{Advanced Micro Devices, Inc.}},
  title   = {{AMD PACE}: Platform Aware Compute Engine},
  year    = {2026},
  url     = {https://github.com/amd/amd-pace},
  license = {MIT}
}
```

<details>
<summary><b>BibTeX for methods included in PACE</b></summary>

### PARD

```bibtex
@inproceedings{an2026pard,
  title     = {{PARD}: Accelerating {LLM} Inference with Low-Cost {PAR}allel Draft Model Adaptation},
  author    = {An, Zihao and Bai, Huajun and Liu, Ziqiong and Li, Dong and Barsoum, Emad},
  booktitle = {International Conference on Learning Representations},
  year      = {2026},
  url       = {https://openreview.net/forum?id=XbOyv7iVGL}
}
```

### EQUIP

```bibtex
@inproceedings{ramachandran-etal-2026-equip,
  title     = {{EQUIP}: {EQU}ivariant Preserving In-Place Updates for Efficient Token Pruning},
  author    = {Ramachandran, Arun and Govindarajan, R and Annavaram, Murali and Raghavendra, Prakash},
  booktitle = {Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics},
  year      = {2026},
  pages     = {26303--26323},
  doi       = {10.18653/v1/2026.acl-long.1210},
  url       = {https://aclanthology.org/2026.acl-long.1210/}
}
```

### In STeP

```bibtex
@inproceedings{radhakrishnan2026instep,
  title     = {In {STeP}: Speculative Tensor Parallelism for Concurrent Heterogeneous Inference of {LLMs}},
  author    = {Radhakrishnan, Viren Luke and Kashyap, Dhruva and Nayak, Pranav K and Bhattacharyya, Chiranjib and Raghavendra, Prakash},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026},
  url       = {https://neurips.cc/virtual/2026/loc/sydney/poster/155402}
}
```

### IMBPS

```bibtex
@inproceedings{nagaraja2025imbps,
  title     = {{IMBPS}: Iterative {MLP} Blocks with Parameter Splits for Improving {LLM} Inference},
  author    = {Nagaraja, Ganesh Prasad and Ramachandran, Arun Coimbatore and Sharma, Shubhendu and Govindarajan, R. and Raghavendra, Prakash Sathyanath},
  booktitle = {2025 IEEE 32nd International Conference on High Performance Computing, Data, and Analytics},
  year      = {2025},
  pages     = {183--193},
  doi       = {10.1109/HiPC66333.2025.00027},
  url       = {https://ieeexplore.ieee.org/document/11433372/}
}
```

</details>

## Contributing

Contributions are welcome. Start with the [contributing guide](docs/Contributing.md).

<sub>AMD PACE is released under the [MIT license](LICENSE). AMD, EPYC, Instinct, Radeon, and combinations thereof are trademarks of Advanced Micro Devices, Inc.</sub>
