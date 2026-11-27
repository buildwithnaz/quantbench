
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from quantbench_engine.core.config import (
    ExperimentConfig,
    GenerationConfig,
)


@dataclass
class GenerationRequest:
    """Input supplied to an inference backend."""

    prompt: str
    generation: GenerationConfig


@dataclass
class GenerationResult:
    """Raw output and timing information from one inference request."""

    output_text: str
    input_token_ids: list[int]
    output_token_ids: list[int]

    start_time_ns: int
    end_time_ns: int
    generation_start_time_ns: int | None = None

    # Optional timing information for token-level measurements.
    first_token_time_ns: int | None = None
    token_timestamps_ns: list[int] = field(default_factory=list)

    @property
    def input_tokens(self) -> int:
        return len(self.input_token_ids)

    @property
    def output_tokens(self) -> int:
        return len(self.output_token_ids)

    @property
    def total_duration_seconds(self) -> float:
        return (self.end_time_ns - self.start_time_ns) / 1_000_000_000


@dataclass
class RuntimeInfo:
    """Describes the active inference runtime."""

    backend: str
    model_id: str
    device: str
    precision: str

    metadata: dict[str, Any] = field(default_factory=dict)


class BaseRunner(ABC):
    """Abstract contract for all QuantBench inference backends."""

    def __init__(self, config: ExperimentConfig) -> None:
        self.config = config
        self._loaded = False

    @abstractmethod
    def load_model(self) -> None:
        """Load the model and initialize the inference backend."""
        raise NotImplementedError

    @abstractmethod
    def generate(
        self,
        request: GenerationRequest,
    ) -> GenerationResult:
        """Generate a response and return raw request measurements."""
        raise NotImplementedError

    @abstractmethod
    def unload_model(self) -> None:
        """Release model and backend resources."""
        raise NotImplementedError

    @abstractmethod
    def get_runtime_info(self) -> RuntimeInfo:
        """Return information about the active inference runtime."""
        raise NotImplementedError

    @property
    def is_loaded(self) -> bool:
        return self._loaded
