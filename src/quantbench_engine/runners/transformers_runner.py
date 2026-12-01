
import gc
import importlib.metadata
import time
from typing import Any

import torch
import transformers
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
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
        self.quantization_metadata: dict[str, Any] = {}

    def _synchronize_device(self) -> None:
        """Synchronize CUDA operations when running on a CUDA device."""

        if (
            self.config.device.startswith("cuda")
            and torch.cuda.is_available()
        ):
            torch.cuda.synchronize()

    def _get_quantization_config(self):
        """Build the BitsAndBytes configuration for this experiment."""

        precision = self.config.precision
        quantization = self.config.quantization

        if precision == "int8":
            return BitsAndBytesConfig(
                load_in_8bit=True,
                llm_int8_threshold=(
                    quantization.llm_int8_threshold
                ),
            )

        if precision == "int4":
            compute_dtype_map = {
                "fp16": torch.float16,
                "bf16": torch.bfloat16,
                "fp32": torch.float32,
            }

            compute_dtype = compute_dtype_map[
                quantization.bnb_4bit_compute_dtype
            ]

            return BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type=(
                    quantization.bnb_4bit_quant_type
                ),
                bnb_4bit_compute_dtype=compute_dtype,
                bnb_4bit_use_double_quant=(
                    quantization.bnb_4bit_use_double_quant
                ),
            )

        return None

    def load_model(self) -> None:
        if self._loaded:
            return

        load_start_ns = time.perf_counter_ns()

        dtype_map = {
            "fp32": torch.float32,
            "fp16": torch.float16,
            "bf16": torch.bfloat16,
        }

        if self.config.precision in {"int8", "int4"}:
            if not torch.cuda.is_available():
                raise RuntimeError(
                    "CUDA is required for BitsAndBytes "
                    "INT8/INT4 quantization."
                )

            if not self.config.device.startswith("cuda"):
                raise RuntimeError(
                    "BitsAndBytes quantization requires a CUDA device."
                )

            try:
                bnb_version = importlib.metadata.version(
                    "bitsandbytes"
                )
            except importlib.metadata.PackageNotFoundError as exc:
                raise RuntimeError(
                    "bitsandbytes is not installed. "
                    "Install it using: uv pip install bitsandbytes"
                ) from exc

            quantization_config = (
                self._get_quantization_config()
            )

            model_dtype = (
                torch.float16
                if self.config.precision == "int8"
                else {
                    "fp16": torch.float16,
                    "bf16": torch.bfloat16,
                    "fp32": torch.float32,
                }[
                    self.config.quantization.bnb_4bit_compute_dtype
                ]
            )

            self.quantization_metadata = {
                "method": "bitsandbytes",
                "precision": self.config.precision,
                "bitsandbytes_version": bnb_version,
                "device_map": "single_cuda_device",
            }

            if self.config.precision == "int8":
                self.quantization_metadata.update({
                    "llm_int8_threshold": (
                        self.config.quantization.llm_int8_threshold
                    ),
                })

            if self.config.precision == "int4":
                self.quantization_metadata.update({
                    "bnb_4bit_quant_type": (
                        self.config.quantization.bnb_4bit_quant_type
                    ),
                    "bnb_4bit_compute_dtype": (
                        self.config.quantization.bnb_4bit_compute_dtype
                    ),
                    "bnb_4bit_use_double_quant": (
                        self.config.quantization.bnb_4bit_use_double_quant
                    ),
                })

        else:
            if self.config.precision not in dtype_map:
                raise ValueError(
                    "Unsupported precision for TransformersRunner: "
                    f"{self.config.precision}"
                )

            model_dtype = dtype_map[self.config.precision]
            quantization_config = None
            self.quantization_metadata = {
                "method": "none",
                "precision": self.config.precision,
            }

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config.model_id,
            revision=self.config.model_revision,
        )

        load_kwargs: dict[str, Any] = {
            "revision": self.config.model_revision,
            "dtype": model_dtype,
            "low_cpu_mem_usage": True,
        }

        if quantization_config is not None:
            load_kwargs["quantization_config"] = (
                quantization_config
            )

            # Keep the experiment on one GPU so that CPU offloading
            # does not silently change the benchmark conditions.
            load_kwargs["device_map"] = {
                "": torch.device(self.config.device).index or 0
            }

        self.model = AutoModelForCausalLM.from_pretrained(
            self.config.model_id,
            **load_kwargs,
        )

        # Quantized models are already placed by Accelerate.
        # Calling model.to() on them is unsupported.
        if quantization_config is None:
            self.model.to(self.config.device)

        self.model.eval()

        self._synchronize_device()

        self.model_load_seconds = (
            time.perf_counter_ns() - load_start_ns
        ) / 1_000_000_000

        self._loaded = True

    def generate(
        self,
        request: GenerationRequest,
    ) -> GenerationResult:
        if (
            not self._loaded
            or self.model is None
            or self.tokenizer is None
        ):
            raise RuntimeError(
                "Model must be loaded before generation."
            )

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
            generation_kwargs["temperature"] = (
                generation_config.temperature
            )

        self._synchronize_device()

        generation_start_ns = time.perf_counter_ns()

        with torch.inference_mode():
            output = self.model.generate(
                **inputs,
                **generation_kwargs,
            )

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

        metadata = {
            "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
            "cuda_available": torch.cuda.is_available(),
            "gpu_name": gpu_name,
            "model_load_seconds": self.model_load_seconds,
            "quantization": self.quantization_metadata,
        }

        return RuntimeInfo(
            backend="transformers",
            model_id=self.config.model_id,
            device=self.config.device,
            precision=self.config.precision,
            metadata=metadata,
        )
