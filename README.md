
# QuantBench

**Hardware-Aware LLM Inference Benchmarking and Optimization Platform**

QuantBench is an experimental benchmarking platform for evaluating large language model inference performance across different precision formats, model configurations, and inference backends.

It focuses on measuring the trade-offs between inference latency, throughput, GPU memory consumption, system resource utilization, and model quality.

The goal is to make LLM inference optimization measurable and reproducible rather than relying on theoretical performance claims.

## Current Capabilities

### Benchmark Engine

- Configurable LLM inference experiments using YAML.
- Model loading and inference timing.
- Time to First Token (TTFT).
- Time Per Output Token (TPOT).
- End-to-end latency.
- Decode throughput.
- Warm-up and measured execution runs.
- Per-prompt and aggregate benchmark metrics.
- Timestamped experiment result persistence.

### Quantization Experiments

QuantBench currently supports the following precision configurations through Hugging Face Transformers:

| Experiment | Precision | Quantization |
|---|---|---|
| QB001 | FP16 | Baseline |
| QB002 | INT8 | BitsAndBytes LLM.int8() |
| QB003 | INT4 | BitsAndBytes NF4 |

The initial experiments use the same model and workload to isolate the performance impact of quantization.

### Hardware Monitoring

- GPU utilization and memory monitoring.
- GPU power and temperature telemetry.
- System and process resource monitoring.
- PyTorch CUDA allocator memory metrics.
- GPU energy consumption estimation.
- Telemetry persistence alongside benchmark results.

## Initial Quantization Results

**Model:** Qwen/Qwen2.5-0.5B-Instruct
**Hardware:** NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM)
**Backend:** Hugging Face Transformers
**Workload:** 3 prompts, 80 generated tokens, 6 warm-up requests and 15 measured requests per experiment.

Initial observed results:

| Metric | FP16 | INT8 | INT4 NF4 |
|---|---:|---:|---:|
| Model load time | 4.227 s | 4.643 s | 4.363 s |
| Mean TTFT | 19.85 ms | 97.58 ms | 31.19 ms |
| Mean TPOT | 18.03 ms | 83.54 ms | 25.97 ms |
| Mean E2E latency | 1.445 s | 6.698 s | 2.083 s |
| Peak PyTorch allocated memory | 962.01 MiB | Not available | 463.70 MiB |

These are initial measurements from individual experiment runs, not statistically validated performance claims.

The results illustrate an important trade-off: quantization can substantially reduce memory consumption without necessarily improving inference speed. In this initial workload, FP16 was faster, while INT4 NF4 reduced peak PyTorch allocated memory by approximately 52%.

Performance depends on model size, hardware, quantization implementation, backend, and workload.

## Technology Stack

- Python 3.11
- PyTorch
- CUDA
- Hugging Face Transformers
- Hugging Face Accelerate
- BitsAndBytes
- NVIDIA-SMI
- psutil
- YAML and JSON
- pytest
- Ruff

## Project Structure

```text
quantbench/
├── benchmarks/
│   └── run_benchmark.py
├── configs/
│   └── experiments/
│       ├── qb001_fp16.yaml
│       ├── qb002_int8.yaml
│       └── qb003_int4_nf4.yaml
├── prompts/
├── results/
├── src/
│   └── quantbench_engine/
│       ├── core/
│       ├── runners/
│       ├── metrics/
│       ├── monitoring/
│       └── storage/
├── tests/
├── pyproject.toml
└── README.md
```

## Installation

### Prerequisites

- Python 3.11
- NVIDIA GPU with compatible CUDA support
- NVIDIA drivers
- CUDA-enabled PyTorch installation
- uv package manager

Create and activate the environment:

```bash
uv venv
source .venv/bin/activate
```

Install the project with development and quantization dependencies:

```bash
uv pip install -e ".[dev,quantization]"
```

Ensure that PyTorch can access the GPU:

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

## Running Experiments

Run the FP16 baseline:

```bash
python benchmarks/run_benchmark.py \
  --config configs/experiments/qb001_fp16.yaml
```

Run INT8:

```bash
python benchmarks/run_benchmark.py \
  --config configs/experiments/qb002_int8.yaml
```

Run INT4 NF4:

```bash
python benchmarks/run_benchmark.py \
  --config configs/experiments/qb003_int4_nf4.yaml
```

Each experiment produces timestamped benchmark results and associated telemetry.

## Development Roadmap

| Milestone | Scope | Status |
|---|---|---|
| v0.1.0 | Initial benchmark engine | Completed |
| v0.2.0 | Monitoring, telemetry and GPU memory metrics | Completed |
| v0.3.0 | FP16, INT8 and INT4 NF4 quantization experiments | Completed |
| v0.4.0 | Inference backend comparison and GGUF benchmarking | Planned |
| Future | Model quality evaluation and expanded model-size experiments | Planned |

### Planned v0.4.0

- Compare Hugging Face Transformers and llama.cpp inference.
- Add GGUF model support.
- Benchmark GGUF quantization variants such as Q4_K_M, Q5_K_M and Q8_0.
- Compare latency, throughput, memory consumption and energy usage.
- Evaluate the impact of backend and quantization choices on different model sizes.

## Hardware

Initial development environment:

- NVIDIA GeForce RTX 4060 Laptop GPU
- 8 GB GPU memory
- 24 GB physical system RAM
- Windows 11 with Ubuntu on WSL2

## Project Philosophy

QuantBench prioritizes reproducible experiments, measurement integrity, hardware telemetry and model-quality evaluation over simplistic inference speed comparisons.

Quantization is not automatically an optimization. The objective is to understand when a particular precision format or inference backend provides a practical advantage for a given hardware configuration and workload.

## Disclaimer

QuantBench is an experimental engineering and benchmarking project. Reported measurements are hardware- and workload-dependent and should not be interpreted as universal performance guarantees.
