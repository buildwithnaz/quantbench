
import gc
import time
from typing import Any

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.generation.streamers import BaseStreamer

from quantbench_engine.core.config import ExperimentConfig
from quantbench_engine.runners.base import (
    BaseRunner,
    GenerationRequest,
    GenerationResult,
    RuntimeInfo,
)


class _TokenTimingStreamer(BaseStreamer):
    """Capture host-side timestamps when generated tokens reach the streamer."""

    def __init__(self) -> None:
        self.token_timestamps_ns: list[int] = []
        self._prompt_received = False

    def put(self, value: torch.Tensor) -> None:
        # The first put() call contains the input prompt.
        # Ignore it; only record generated tokens.
        if not self._prompt_received:
            self._prompt_received = True
            return

        self.token_timestamps_ns.append(time.perf_counter_ns())

    def end(self) -> None:
        pass


class TransformersRunner(BaseRunner):
    """Inference runner using Hugging Face Transformers."""

    def __init__(self, config: ExperimentConfig) -> None:
        super().__init__(config)

        self.tokenizer = None
        self.model = None
        self.model_load_seconds: float | None = None

    def _synchronize_device(self) -> None:
        """Synchronize CUDA operations when running on a CUDA device."""
        if self.config.device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()

    def load_model(self) -> None:
        if self._loaded:
            return

        load_start_ns = time.perf_counter_ns()

        dtype_map = {
            "fp32": torch.float32,
            "fp16": torch.float16,
            "bf16": torch.bfloat16,
        }

        if self.config.precision not in dtype_map:
            raise ValueError(
                f"Unsupported precision for TransformersRunner: "
                f"{self.config.precision}"
            )

        model_dtype = dtype_map[self.config.precision]

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config.model_id,
            revision=self.config.model_revision,
        )

        self.model = AutoModelForCausalLM.from_pretrained(
            self.config.model_id,
            revision=self.config.model_revision,
            dtype=model_dtype,
            low_cpu_mem_usage=True,
        )

        self.model.to(self.config.device)
        self.model.eval()

        self._synchronize_device()

        self.model_load_seconds = (
            time.perf_counter_ns() - load_start_ns
        ) / 1_000_000_000

        self._loaded = True

    def generate(self, request: GenerationRequest) -> GenerationResult:
        if not self._loaded or self.model is None or self.tokenizer is None:
            raise RuntimeError("Model must be loaded before generation.")

        # Request timing begins before tokenization and input preparation.
        request_start_ns = time.perf_counter_ns()

        inputs = self.tokenizer(
            request.prompt,
            return_tensors="pt",
        )

        inputs = {
            key: value.to(self.config.device)
            for key, value in inputs.items()
        }

        input_length = inputs["input_ids"].shape[1]

        streamer = _TokenTimingStreamer()

        generation_config = request.generation

        generation_kwargs: dict[str, Any] = {
            "max_new_tokens": generation_config.max_new_tokens,
            "do_sample": generation_config.do_sample,
            "pad_token_id": self.tokenizer.eos_token_id,
            "streamer": streamer,
        }

        if generation_config.do_sample:
            generation_kwargs["temperature"] = generation_config.temperature

        # Ensure pending CUDA operations are complete before starting
        # the generation-stage timer.
        self._synchronize_device()

        generation_start_ns = time.perf_counter_ns()

        with torch.inference_mode():
            output = self.model.generate(
                **inputs,
                **generation_kwargs,
            )

        # Ensure asynchronous CUDA work is complete before stopping
        # the generation timer.
        self._synchronize_device()

        end_ns = time.perf_counter_ns()

        output_token_ids = output[0, input_length:].tolist()

        output_text = self.tokenizer.decode(
            output_token_ids,
            skip_special_tokens=True,
        )

        first_token_time_ns = (
            streamer.token_timestamps_ns[0]
            if streamer.token_timestamps_ns
            else None
        )

        return GenerationResult(
            output_text=output_text,
            input_token_ids=inputs["input_ids"][0].tolist(),
            output_token_ids=output_token_ids,
            start_time_ns=request_start_ns,
            generation_start_time_ns=generation_start_ns,
            end_time_ns=end_ns,
            first_token_time_ns=first_token_time_ns,
            token_timestamps_ns=streamer.token_timestamps_ns,
        )

    def unload_model(self) -> None:
        self.model = None
        self.tokenizer = None

        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        self._loaded = False

    def get_runtime_info(self) -> RuntimeInfo:
        gpu_name = None

        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)

        return RuntimeInfo(
            backend="transformers",
            model_id=self.config.model_id,
            device=self.config.device,
            precision=self.config.precision,
            metadata={
                "torch_version": torch.__version__,
                "transformers_version": transformers.__version__,
                "cuda_available": torch.cuda.is_available(),
                "gpu_name": gpu_name,
                "model_load_seconds": self.model_load_seconds,
            },
        )
