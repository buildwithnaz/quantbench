
import gc
import importlib.metadata
import time
from pathlib import Path
from typing import Any

from llama_cpp import Llama

from quantbench_engine.core.config import ExperimentConfig
from quantbench_engine.runners.base import (
    BaseRunner,
    GenerationRequest,
    GenerationResult,
    RuntimeInfo,
)


class LlamaCppRunner(BaseRunner):
    """Inference runner using llama.cpp and GGUF models."""

    def __init__(self, config: ExperimentConfig) -> None:
        super().__init__(config)

        if config.backend != "llama_cpp":
            raise ValueError(
                "LlamaCppRunner requires backend='llama_cpp'."
            )

        if config.llama_cpp is None:
            raise ValueError(
                "llama_cpp configuration is required."
            )

        self.model: Llama | None = None
        self.model_load_seconds: float | None = None

        self.model_path = Path(
            config.llama_cpp.model_path
        ).expanduser()

        if not self.model_path.is_absolute():
            self.model_path = Path.cwd() / self.model_path

    def load_model(self) -> None:
        """Load the GGUF model."""

        if self._loaded:
            return

        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"GGUF model not found: {self.model_path}"
            )

        settings = self.config.llama_cpp

        load_start_ns = time.perf_counter_ns()

        self.model = Llama(
            model_path=str(self.model_path),
            n_gpu_layers=settings.n_gpu_layers,
            n_ctx=settings.n_ctx,
            n_batch=settings.n_batch,
            n_threads=settings.n_threads,
            use_mmap=settings.use_mmap,
            seed=self.config.generation.seed,
            verbose=settings.verbose,
        )

        self.model_load_seconds = (
            time.perf_counter_ns() - load_start_ns
        ) / 1e9

        self._loaded = True

    def generate(
        self,
        request: GenerationRequest,
    ) -> GenerationResult:
        """Generate output while measuring individual token timings."""

        if not self._loaded or self.model is None:
            raise RuntimeError(
                "Model must be loaded before generation."
            )

        request_start_ns = time.perf_counter_ns()

        # Tokenize the original prompt.
        # This uses the same raw-prompt protocol as TransformersRunner.
        input_token_ids = self.model.tokenize(
            request.prompt.encode("utf-8"),
            add_bos=True,
            special=True,
        )

        generation_start_ns = time.perf_counter_ns()

        generation_config = request.generation

        temperature = (
            generation_config.temperature
            if generation_config.do_sample
            else 0.0
        )

        output_token_ids: list[int] = []
        token_timestamps_ns: list[int] = []

        eos_token_id = self.model.token_eos()

        # Llama.generate() is a lazy generator.
        # Actual prompt evaluation and token generation begin when
        # next() is called.
        token_generator = self.model.generate(
            input_token_ids,
            temp=temperature,
            top_k=40,
            top_p=0.95,
            min_p=0.05,
            reset=True,
        )

        try:
            for _ in range(generation_config.max_new_tokens):

                try:
                    token_id = next(token_generator)
                except StopIteration:
                    break

                # Capture the timestamp immediately after the
                # individual token has been generated.
                token_timestamps_ns.append(
                    time.perf_counter_ns()
                )

                output_token_ids.append(token_id)

                # Include EOS in the generated token count,
                # matching the TransformersRunner convention.
                if token_id == eos_token_id:
                    break

        finally:
            token_generator.close()

        end_ns = time.perf_counter_ns()

        # Decode the actual generated token IDs.
        output_text = self.model.detokenize(
            output_token_ids,
            special=False,
        ).decode(
            "utf-8",
            errors="replace",
        )

        first_token_time_ns = (
            token_timestamps_ns[0]
            if token_timestamps_ns
            else None
        )

        return GenerationResult(
            output_text=output_text,
            input_token_ids=input_token_ids,
            output_token_ids=output_token_ids,
            start_time_ns=request_start_ns,
            generation_start_time_ns=generation_start_ns,
            end_time_ns=end_ns,
            first_token_time_ns=first_token_time_ns,
            token_timestamps_ns=token_timestamps_ns,
        )

    def unload_model(self) -> None:
        """Release the GGUF model and associated resources."""

        if self.model is not None:
            self.model.close()

        self.model = None
        self._loaded = False

        gc.collect()

    def get_runtime_info(self) -> RuntimeInfo:
        """Return runtime and backend information."""

        settings = self.config.llama_cpp

        metadata: dict[str, Any] = {
            "llama_cpp_python_version": (
                importlib.metadata.version("llama-cpp-python")
            ),
            "model_path": str(self.model_path),
            "model_load_seconds": self.model_load_seconds,
            "model_format": "GGUF",
            "gpu_offload_requested": settings.n_gpu_layers,
            "context_size": settings.n_ctx,
            "batch_size": settings.n_batch,
            "cpu_threads": settings.n_threads,
            "streaming": False,
            "token_timing_method": "native_token_generation",
            "token_timestamp_granularity": "individual_token",
            "output_token_count_method": "native_generated_token_ids",
            "prompt_token_count_method": "native_tokenization",
        }

        return RuntimeInfo(
            backend="llama_cpp",
            model_id=self.config.model_id,
            device=self.config.device,
            precision="gguf",
            metadata=metadata,
        )
