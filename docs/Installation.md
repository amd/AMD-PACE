# Install AMD PACE

AMD PACE provides pre-built Linux wheels for Python 3.10–3.14. Python 3.12 is the most thoroughly tested version.

PACE is designed and tested for systems with AVX-512. Systems without AVX-512 may use slower reference implementations or may not support every path.

## Create an environment

Use a fresh environment to keep the PyTorch build and accelerator dependencies isolated:

```bash
conda create -n pace python=3.12 -y
conda activate pace
```

Install [Miniforge](https://conda-forge.org/miniforge/) first if `conda` is not available.

## Install for CPU

Install the CPU build of PyTorch from the PyTorch package index, then install AMD PACE from PyPI:

```bash
pip install --extra-index-url https://download.pytorch.org/whl/cpu torch==2.13.0+cpu
pip install amd-pace
```

## Run the inference server

Before running `pace-server`, install `numactl` for CPU and memory binding. Choose one:

- In your active Conda environment: [`conda install conda-forge::numactl`](https://anaconda.org/conda-forge/numactl)
- Ubuntu: `sudo apt install numactl`

Offline Python inference does not require `numactl`.

Use the [Quickstart](../README.md#start-a-server) to launch the server.

## Install with AMD GPU support

PACE runs on CPU by default. The `gpu` extra adds the dependencies used by features that combine CPU inference with an AMD GPU.

Install the ROCm build of PyTorch first:

```bash
pip install --extra-index-url https://download.pytorch.org/whl/rocm7.2 torch==2.13.0+rocm7.2
pip install "amd-pace[gpu]"
```

## Install with NVIDIA GPU support

Install the CUDA build of PyTorch first:

```bash
pip install torch==2.13.0
pip install "amd-pace[gpu]"
```

## Check the installation

Print the devices and capabilities visible to PACE:

```bash
python -c "from pace.utils import describe_device; print(describe_device())"
```

Run a basic import check:

```bash
python -c "import pace; print('AMD PACE is ready')"
```

## Build from source

Source builds require GCC 12 or newer, G++, Make, and enough memory to compile oneDNN. The Python build requirements install CMake, Ninja, and the other build tools.

On Ubuntu:

```bash
sudo apt update
sudo apt install build-essential gcc-12 g++-12
```

From the repository root, install the CPU development requirements:

```bash
pip install -r requirements.txt
```

Build and install PACE:

```bash
pip install --no-build-isolation -v .
```

`--no-build-isolation` uses the PyTorch already installed in the active environment and avoids creating another build environment.

## Build from source with GPU support

Install the PyTorch build for the target accelerator first. Then install the GPU development requirements, which do not contain the CPU PyTorch pin:

```bash
pip install -r gpu_requirements.txt
pip install --no-build-isolation -v ".[gpu]"
```

## Related packages

These packages have separate installation requirements:

- [`pace-vllm`](../packages/pace_vllm/README.md#install) — vLLM CPU plugin with its own bundled PACE library.
- [PACE Agent](../packages/pace_agent/README.md#install) — agent profiling, deterministic replay, and workflow optimization.

## Common installation problems

### The build uses the wrong PyTorch package

Activate the intended environment, install the correct PyTorch build, and rebuild with `--no-build-isolation`.

### The compiler is too old

Confirm that GCC and G++ are version 12 or newer:

```bash
gcc --version
g++ --version
```

### The build runs out of memory

Compiling oneDNN can use substantial memory. Use a machine with more available RAM or install the pre-built PyPI wheel.

### PACE imports but runs slowly

Check the CPU capabilities reported by `describe_device()`. PACE targets AVX-512 systems; unsupported paths may fall back to reference implementations.
