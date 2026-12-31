# Benchmarking Large Language Models

## Contents
1. [Scenarios](#scenarios)
    1. [Offline](#offline)
2. [Benchmarking Infrastructure](#benchmarking-infrastructure)
    1. [Data Generator](#data-generator)
    2. [System Metrics](#system-metrics)
    3. [Token Metrics](#token-metrics)

## Scenarios

### Offline

This document provides an overview of the benchmarking process for language models using the `benchmark_llm_offline.py` script. The script benchmarks the offline performance (throughput and latency) of language models using different frameworks, with different configurations and data types.

#### Configuration

The benchmarking process is configured using a JSON file. Below is an example configuration file:

```json
{
    "frameworks": [
        "pace",
        "hf"
    ],
    "model_args": {
        "model_name": "meta-llama/Llama-3.1-8B",
        "dtype": "bf16",
        "llm_operators": {
            "Norm": "AVX512",
            "QKVProjection": "TPP",
            "Attention": "SLAB",
            "OutProjection": "TPP",
            "MLP": "TPP",
            "LMHead": "TPP"
        },
        "spec_config": null
    },
    "use_real_data": true,
    "generation_args": {
        "input_tokens": 128,
        "output_tokens": 128,
        "batch_size": 1,
        "kv_cache_type": "SLAB_POOL",
        "do_sample": false,
        "manual_seed": 0
    },
    "warmup_runs": 2,
    "num_runs": 5,
    "verbose": true,
    "output_dir": "./benchmark_results",
    "token_metrics": {
        "time_to_first_token": false,
        "time_per_tokens": false
    },
    "system_metrics": false
}
```

For speculative decoding, provide `spec_config`, set `batch_size` to 1, and
omit `input_tokens`. GSM8K inputs retain their natural token lengths:

```json
{
    "model_args": {
        "spec_config": {
            "model_name": "amd/PARD-Llama-3.2-1B",
            "num_speculated_tokens": 12
        }
    },
    "generation_args": {
        "output_tokens": 128,
        "batch_size": 1
    }
}
```

#### Configuration Parameters

- `frameworks`: List of frameworks to benchmark (e.g., `"pace"`, `"hf"`, `"vllm"`, `"vllm_zentorch"`, `"zentorch"`).
- `model_args`: Dictionary of model arguments, including:
    - `model_name`: Name of the model to benchmark (e.g., `"facebook/opt-125m"`).
    - `dtype`: Data type to use: `"bf16"`, `"fp16"`, `"fp32"` or `"auto"`. For PACE, `"auto"` runs in bf16 and keeps gpt-oss MXFP4 experts in MXFP4 (see [Model dtype and MXFP4 Weights](../../../docs/PerformanceGuide.md#model-dtype-and-mxfp4-weights)); HF and vLLM receive it unchanged.
    - `llm_operators`: Dictionary specifying operator implementations (e.g., `"Norm": "NATIVE"`).
- `use_real_data`: Boolean indicating whether to use real data from a dataset.
- `generation_args`: Dictionary of generation parameters, including:
    - `input_tokens`: Fixed input length for non-speculative benchmarks.
      Shorter inputs are padded and longer inputs are truncated. This field is
      omitted or set to `null` when `spec_config` is provided.
    - `output_tokens`: Number of output tokens.
    - `batch_size`: Batch size for benchmarking.
    - `kv_cache_type`: Type of key-value cache (e.g., `"BMC"`).
    - `do_sample`: Boolean indicating whether to use sampling.
    - `manual_seed`: Random seed for reproducibility.
- `warmup_runs`: Number of warm-up runs before benchmarking.
- `num_runs`: Number of benchmark runs.
- `verbose`: Boolean indicating whether to print detailed logs.
- `output_dir`: Directory to save benchmark results. Output files are named using the pattern `{frameworks}_{model}_{dtype}_bs{batch}_it{input}_nt{output}_{timestamp}_results.json`, where `{frameworks}` is the list of frameworks joined by `-` and `{timestamp}` is `YYYYMMDD_HHMMSS` to ensure uniqueness across runs.
- `token_metrics`: Dictionary specifying token-level metrics to collect (e.g., `time_to_first_token`, `time_per_tokens`).
- `system_metrics`: Boolean indicating whether to collect system-level metrics.
- `multi_instance`: `null` for the existing single-instance path. Set an object
  with `total_cores` and `num_instances` to run independent, NUMA-bound model
  instances. `numa_corebind` and `numa_membind` accept semicolon-separated per-instance
  overrides. Without `numa_corebind`, the first `total_cores` CPUs the process
  is allowed to use (`os.sched_getaffinity`) are split across instances.
  `system_metrics` must be `false` in this mode.

In multi-instance mode, `batch_size` is the size of every dispatched batch and
`num_runs` is the number of timed batches each instance runs, so the total is
`num_runs * num_instances`. An instance is sent its next batch as soon as it
finishes the previous one. Every instance uses random data for `warmup_runs`;
timed data comes from one shared injector. Aggregate throughput is total tokens divided by the
wall-clock window from the first batch start through the last batch completion.
Each instance loads its own model and cache. `numactl` is required.

NOTE:
1. Either `verbose` or `output_dir` should be set, otherwise the script will not run.

#### Usage
Install required dependencies:

```bash
pip install -r requirements.txt
```

> Note: While benchmarking for ZenTorch, vLLM, or vLLM+ZenTorch, it's the user's responsibility to ensure that the respective frameworks are installed and properly configured with all their dependencies. For `vllm_zentorch`, both `vllm` and `zentorch` must be installed; vLLM will automatically detect and use the zentorch platform plugin.

To run the benchmarking script, use the following command:

```bash
python benchmark_llm_offline.py --config /path/to/config.json
```

## Benchmarking Infrastructure

### Data Generator

The `data.py` file provides utilities for generating input data for benchmarking. It includes a class `BenchMarkDataGenerator` that can generate random input data or use real data from a dataset.

The `BenchMarkDataGenerator` class is used to generate input data for benchmarking the language model. It can generate random input data or use real data from a specified dataset.

If using real data, it loads and tokenizes the dataset using the provided tokenizer, and is saved in memory according to the batch size and input tokens. If using random data, it picks random tokens based on the input tokens and batch size from the tokenizer and the same data will be reused across runs. Once the data is generated, it can be accessed using the `next` method, and it will infinitely loop through the data, giving a random batch of input data each time.

Speculative benchmarks always use the pinned GSM8K test split in deterministic
order with batch size 1. Inputs keep their natural token length without padding
or truncation.

NOTE: Random-selection mode is not suitable for evaluation. Deterministic mode
guarantees input ordering but does not calculate dataset accuracy.

#### Example Usage

```python
from transformers import AutoTokenizer
from data import BenchMarkDataGenerator

# Initialize tokenizer
tokenizer = AutoTokenizer.from_pretrained("facebook/opt-125m")

# Create data generator
data_gen = BenchMarkDataGenerator(
    tokenizer=tokenizer,
    input_tokens=128,
    batch_size=8,
    use_real_data=True
)

# Get data for benchmarking
for _ in range(N):
    data = next(data_gen)
    ...
```

### System Metrics

The SystemMonitor class is designed to capture real-time CPU and RAM usage in a background thread during benchmarking. This can be useful for understanding the system resource consumption of your benchmarks. It includes methods to start and stop monitoring and provides a usage history over time. The data is collected using psutil library, and ran in the background thread to avoid blocking the main thread.

#### Example Usage

```python
from metrics import SystemMonitor

monitor = SystemMonitor(interval=1)
monitor.start()

# ... run the benchmark ...

monitor.stop()
metrics = monitor.get_history()
print("CPU usage:", metrics.cpu_usage)
print("RAM usage (MB):", metrics.ram_usage)
print("Peak RAM usage (MB):", metrics.peak_ram_usage)
```

NOTE:
1. The system monitor should be off when benchmarking for absolute performance, as it can affect the performance from the overhead of collecting metrics.
2. RAM usage is calculated by the difference between the current memory usage and the memory usage at the start of monitoring. If background processes are running, the RAM usage may not be accurate.


### Token Metrics

1. FirstTokenTimerStreamer: The FirstTokenTimerStreamer class is designed to calculate the time taken for the first time token to be generated during the token generation process.

    #### Example Usage

    ```python
    from metrics import FirstTokenTimerStreamer

    first_token_streamer = FirstTokenTimerStreamer()

    start_time = time.time()
    out = model.generate(inputs, streamer=first_token_streamer, **gen_kwargs)

    ttft = streamer.end_time_first_token - start_time
    ```

2. TokenLatencyStreamer: The TokenLatencyStreamer class is designed to calculate the time taken for each token to be generated during the token generation process.

    ##### Example Usage

    ```python
    from metrics import TokenLatencyStreamer

    token_latency_streamer = TokenLatencyStreamer()

    start_time = time.time()
    out = model.generate(inputs, streamer=token_latency_streamer, **gen_kwargs)

    time_per_tokens = streamer.time_per_tokens()
    ```
