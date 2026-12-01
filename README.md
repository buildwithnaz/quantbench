# QuantBench

**Hardware-Aware LLM Inference Benchmarking and Quantization Analysis**

QuantBench is an experimental benchmarking platform for measuring and analyzing Large Language Model (LLM) inference performance across quantization formats and inference backends.

It currently supports **Hugging Face Transformers** and **llama.cpp**, enabling experiments with FP16, BitsAndBytes INT8/INT4, and GGUF quantization formats.

The project focuses on making inference optimization measurable through latency, throughput, memory utilization, and GPU energy estimates.

## Key Features

### Benchmark Engine

- YAML-driven, configurable inference experiments.
- Warm-up and measured inference runs.
- Model loading and inference timing.
- Time to First Token (TTFT).
- Time Per Output Token (TPOT).
- End-to-end latency.
- Decode and end-to-end throughput.
- Aggregate and per-prompt metrics.
- Timestamped experiment result persistence.

### Inference Backends

| Backend | Framework | Supported formats |
|---|---|---|
| Transformers | Hugging Face Transformers | FP16, INT8, INT4 NF4 |
| llama.cpp | llama-cpp-python | GGUF |

### Quantization Support

| Experiment | Backend | Format | Quantization |
|---|---|---|---|
| QB001 | Transformers | FP16 | Baseline |
| QB002 | Transformers | INT8 | BitsAndBytes LLM.int8() |
| QB003 | Transformers | INT4 | BitsAndBytes NF4 |
| QB004 | llama.cpp | GGUF | Q4_K_M |
| QB005 | llama.cpp | GGUF | Q5_K_M |
| QB006 | llama.cpp | GGUF | Q8_0 |

### Hardware Monitoring and Telemetry

- GPU utilization, memory, power, and temperature monitoring.
- System memory and process resource monitoring.
- PyTorch CUDA allocator metrics for Transformers workloads.
- GPU energy consumption estimation using sampled GPU power telemetry.
- Telemetry persistence alongside benchmark results.
- Explicit handling of allocator differences between PyTorch and llama.cpp.

**Important:** PyTorch CUDA allocator metrics are not applicable to llama.cpp's GGML/CUDA allocations. QuantBench reports these metrics as unavailable for llama.cpp rather than presenting misleading zero values.

## Benchmark Results

### Test Environment

| Component | Configuration |
|---|---|
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU |
| GPU memory | 8 GB |
| CPU | Intel Core i7-13650HX |
| Operating system | Windows 11 + WSL2 Ubuntu |
| Python | 3.11 |
| PyTorch | 2.14.1+cu130 |
| Transformers | 5.24.1 |
| llama-cpp-python | 0.3.37 |

### Workload Configuration

The experiments use the same three raw benchmark prompts and a maximum generation length of 80 tokens.

| Setting | Value |
|---|---:|
| Prompts | 3 |
| Maximum new tokens | 80 |
| Warm-up requests | 6 |
| Measured requests | 15 |
| Batch size | 1 |
| Concurrency | 1 |
| Temperature | 0 |
| Sampling | Disabled |
| Random seed | 42 |

### Observed Performance

The following table shows the selected benchmark results from the recorded experiment reports.

| Experiment | Format | Mean TTFT (ms) | Mean TPOT (ms) | Mean E2E (s) | Decode throughput (tok/s) |
|---|---|---:|---:|---:|---:|
| QB001 | FP16 | 19.85 | 18.03 | 1.445 | 55.74 |
| QB002 | INT8 | 97.58 | 83.54 | 6.698 | 11.98 |
| QB003 | INT4 NF4 | 31.19 | 25.97 | 2.083 | 38.67 |
| QB004 | GGUF Q4_K_M | 5.44 | 3.12 | 0.252 | 320.29 |
| QB005 | GGUF Q5_K_M | 4.71 | 3.07 | 0.248 | 325.39 |
| QB006 | GGUF Q8_0 | 5.38 | 3.45 | 0.278 | 290.06 |

### Memory and GPU Energy Observations

| Experiment | GPU memory (MiB) | Process RSS (MiB) | Estimated GPU energy (J) |
|---|---:|---:|---:|
| QB001 – FP16 | 1,137 | 2,274 | 647.26 |
| QB002 – INT8 | 783 | 1,708 | 849.62 |
| QB003 – INT4 NF4 | 601 | 1,638 | 378.67 |
| QB004 – GGUF Q4_K_M | 813 | 978 | 190.84 |
| QB005 – GGUF Q5_K_M | 835 | 980 | 194.79 |
| QB006 – GGUF Q8_0 | 941 | 969 | 221.88 |

**How to interpret these results**

- FP16 was the fastest of the three recorded Transformers experiments.
- INT8 and INT4 NF4 reduced observed GPU memory consumption relative to FP16, but were slower in this workload.
- Among the recorded GGUF experiments, Q5_K_M had the highest observed decode throughput.
- Q8_0 used more GPU memory and had lower observed throughput than Q4_K_M and Q5_K_M.
- The selected INT8 run had the highest estimated GPU energy consumption among these experiments.

These are observed results from a specific model, workload, GPU, software stack, and set of runs. They are not universal performance guarantees.

**Comparison limitations**

- QB001, QB002, QB003, QB005, and QB006 are represented by one selected experiment run each.
- QB004 is represented by the latest of three recorded runs. Its three decode-throughput measurements were approximately 318.64, 320.89, and 320.29 tokens/s.
- Cross-backend throughput comparisons are indicative. The backends use different tokenization and inference implementations, so identical raw prompts and generation limits do not guarantee identical token-level workloads.
- GPU energy is an estimate derived from sampled GPU power. It is not total system energy and should not be interpreted as wall-power consumption.
- Memory measurements are backend-specific. PyTorch allocator metrics and GGML/CUDA memory allocations are not directly interchangeable.

## Technology Stack

- Python 3.11
- PyTorch
- CUDA
- Hugging Face Transformers
- Hugging Face Accelerate
- BitsAndBytes
- llama.cpp
- llama-cpp-python
- GGUF
- NVIDIA-SMI
- psutil
- Pydantic
- PyYAML
- pytest
- uv

## Project Structure

```text
quantbench/
├── benchmarks/
│   └── run_benchmark.py
├── configs/
│   └── experiments/
│       ├── qb001_fp16.yaml
│       ├── qb002_int8.yaml
│       ├── qb003_int4_nf4.yaml
│       ├── qb004_gguf_q4_k_m.yaml
│       ├── qb005_gguf_q5_k_m.yaml
│       └── qb006_gguf_q8_0.yaml
├── models/
│   └── gguf/
├── prompts/
│   └── benchmark_prompts.json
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
- NVIDIA GPU and compatible NVIDIA driver
- CUDA-enabled PyTorch for GPU-based Transformers experiments
- CUDA Toolkit and compatible build tools for a CUDA-enabled llama.cpp build
- [uv](https://docs.astral.sh/uv/)

Create and activate the environment:

```bash
uv venv
source .venv/bin/activate
```

Install the project and development dependencies:

```bash
uv pip install -e ".[dev,quantization]"
```

For GGUF support:

```bash
uv pip install -e ".[gguf]"
```

If you need both quantization and GGUF support, install all extras together:

```bash
uv pip install -e ".[dev,quantization,gguf]"
```

**CUDA note for llama.cpp:** Installing `llama-cpp-python` does not by itself guarantee CUDA support. The package must be built or installed with a compatible CUDA-enabled configuration. Build flags depend on the GPU, CUDA Toolkit, compiler, and CPU instruction-set support. Refer to the [llama-cpp-python installation documentation](https://github.com/abetlen/llama-cpp-python#installation) for platform-specific instructions.

Verify GPU availability:

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

Verify llama.cpp availability:

```bash
python -c "import llama_cpp; print(llama_cpp.__version__)"
```

## Running Experiments

Run the Transformers FP16 baseline:

```bash
python benchmarks/run_benchmark.py \
  --config configs/experiments/qb001_fp16.yaml
```

Run BitsAndBytes INT8:

```bash
python benchmarks/run_benchmark.py \
  --config configs/experiments/qb002_int8.yaml
```

Run BitsAndBytes INT4 NF4:

```bash
python benchmarks/run_benchmark.py \
  --config configs/experiments/qb003_int4_nf4.yaml
```

Run GGUF Q4_K_M:

```bash
python benchmarks/run_benchmark.py \
  --config configs/experiments/qb004_gguf_q4_k_m.yaml
```

Run GGUF Q5_K_M:

```bash
python benchmarks/run_benchmark.py \
  --config configs/experiments/qb005_gguf_q5_k_m.yaml
```

Run GGUF Q8_0:

```bash
python benchmarks/run_benchmark.py \
  --config configs/experiments/qb006_gguf_q8_0.yaml
```

GGUF model files are not included in the repository. Download the model files specified by the experiment configurations and ensure their paths match the configured `model_path`.

## Benchmark Output

Each experiment creates a timestamped result directory:

```text
results/
└── QB004/
    └── run_YYYYMMDD_HHMMSS/
        ├── report.json
        ├── aggregate_metrics.json
        ├── per_prompt_metrics.json
        ├── individual_runs.json
        ├── config.yaml
        └── telemetry.json
```

The reports preserve experiment configuration, runtime metadata, aggregate metrics, per-prompt results, individual measurements, and monitoring telemetry.

## Testing

Run the test suite:

```bash
pytest -q
```

Run Python compilation checks:

```bash
python -m compileall -q src benchmarks
```

## Roadmap

| Version | Scope | Status |
|---|---|---|
| v0.1.0 | Initial benchmark engine | Completed |
| v0.2.0 | Monitoring, telemetry, and GPU memory metrics | Completed |
| v0.3.0 | Transformers FP16, INT8, and INT4 NF4 experiments | Completed |
| v0.4.0 | llama.cpp backend and GGUF benchmarking | Implemented |
| v0.5.0 | Model quality evaluation and expanded energy analysis | Planned |
| v0.6.0 | Benchmark visualization and dashboard | Planned |

## Project Goals

QuantBench is being developed as a practical exploration of:

- LLM inference performance engineering.
- Quantization and memory-performance trade-offs.
- Backend-specific inference behavior.
- GPU resource monitoring and energy estimation.
- Reproducible benchmarking and experiment analysis.

The long-term goal is to provide a reliable experimental foundation for making informed LLM deployment and inference optimization decisions.

## License

Add the project's chosen open-source license here before publishing if one has not already been added.
