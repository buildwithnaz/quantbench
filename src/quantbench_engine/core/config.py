
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class GenerationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_new_tokens: int = Field(default=128, ge=1)
    temperature: float = Field(default=0.0, ge=0.0)
    do_sample: bool = False
    seed: int = 42


class BenchmarkConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    warmup_runs: int = Field(default=2, ge=0)
    measurement_runs: int = Field(default=5, ge=1)
    batch_size: int = Field(default=1, ge=1)
    concurrency: int = Field(default=1, ge=1)


class QuantizationConfig(BaseModel):
    """Configuration for BitsAndBytes quantization."""

    model_config = ConfigDict(extra="forbid")

    llm_int8_threshold: float = Field(default=6.0, ge=0.0)
    bnb_4bit_quant_type: Literal["nf4", "fp4"] = "nf4"
    bnb_4bit_compute_dtype: Literal[
        "fp16", "bf16", "fp32"
    ] = "fp16"
    bnb_4bit_use_double_quant: bool = False


class LlamaCppConfig(BaseModel):
    """Configuration for llama.cpp inference."""

    model_config = ConfigDict(extra="forbid")

    model_path: str
    n_gpu_layers: int = Field(default=99, ge=-1)
    n_ctx: int = Field(default=2048, ge=1)
    n_batch: int = Field(default=512, ge=1)
    n_threads: int = Field(default=8, ge=1)
    use_mmap: bool = True
    verbose: bool = False


class ExperimentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    experiment_id: str
    name: str
    description: str = ""

    backend: Literal[
        "transformers",
        "llama_cpp",
        "soup",
        "vllm",
    ]

    model_id: str
    model_revision: str | None = None

    precision: Literal[
        "fp32",
        "fp16",
        "bf16",
        "int8",
        "int4",
        "gguf",
    ] = "fp16"

    device: str = "cuda"
    prompts_file: str

    generation: GenerationConfig = Field(
        default_factory=GenerationConfig
    )
    benchmark: BenchmarkConfig = Field(
        default_factory=BenchmarkConfig
    )
    quantization: QuantizationConfig = Field(
        default_factory=QuantizationConfig
    )

    llama_cpp: LlamaCppConfig | None = None

    @model_validator(mode="after")
    def validate_backend_configuration(self):
        if self.precision in {"int8", "int4"}:
            if self.backend != "transformers":
                raise ValueError(
                    "BitsAndBytes INT8/INT4 quantization currently "
                    "requires the transformers backend."
                )

            if not self.device.startswith("cuda"):
                raise ValueError(
                    "BitsAndBytes INT8/INT4 experiments currently "
                    "require a CUDA device."
                )

        if self.backend == "llama_cpp":
            if self.precision != "gguf":
                raise ValueError(
                    "The llama_cpp backend requires precision='gguf'."
                )

            if self.llama_cpp is None:
                raise ValueError(
                    "llama_cpp configuration is required when "
                    "backend='llama_cpp'."
                )

        elif self.precision == "gguf":
            raise ValueError(
                "GGUF precision requires backend='llama_cpp'."
            )

        return self


def load_experiment_config(
    config_path: str | Path,
) -> ExperimentConfig:
    """Load and validate an experiment YAML configuration."""

    path = Path(config_path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Experiment configuration not found: {path}"
        )

    with path.open("r", encoding="utf-8") as file:
        raw_config = yaml.safe_load(file)

    if not isinstance(raw_config, dict):
        raise ValueError(
            f"Invalid experiment configuration: {path}"
        )

    return ExperimentConfig.model_validate(raw_config)
