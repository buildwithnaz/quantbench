# QuantBench

**Hardware-Aware LLM Inference Benchmarking and Optimization Platform**

QuantBench is an experimental platform for evaluating and optimizing large language model inference across different model architectures, precision formats, and inference backends.

## Objectives

- Benchmark LLM inference latency, throughput and memory consumption.
- Compare FP16, BF16, INT8, INT4 and GGUF quantization.
- Monitor GPU utilization, power consumption, temperature and system resources.
- Measure energy efficiency using tokens per joule.
- Evaluate model quality alongside inference performance.
- Analyze hardware-aware deployment trade-offs.
- Generate reproducible experiment reports and configuration recommendations.

## Technology Stack

- Python 3.11
- PyTorch and CUDA
- Hugging Face Transformers and Accelerate
- llama.cpp and GGUF
- NVIDIA-SMI and psutil
- YAML, JSON and CSV
- pytest and Ruff

## Development Status

Version: 0.1.0

Current milestone: Benchmark engine foundation and GPU inference validation.

## Hardware

Initial development environment:

- NVIDIA GeForce RTX 4060 Laptop GPU
- 8 GB GPU memory
- 24 GB physical system RAM
- Ubuntu on WSL2

## Project Philosophy

QuantBench prioritizes reproducible experiments, measurement integrity, hardware telemetry and model-quality evaluation over simplistic inference speed comparisons.
