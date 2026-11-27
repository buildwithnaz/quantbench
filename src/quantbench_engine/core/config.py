
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field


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
