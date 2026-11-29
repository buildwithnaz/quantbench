
from __future__ import annotations

import csv
import io
import json
import subprocess
from datetime import datetime, timezone
from typing import Any


class GpuMonitor:
    """Collect GPU telemetry using nvidia-smi."""

    QUERY_FIELDS = [
        "index",
        "name",
        "utilization.gpu",
        "memory.used",
        "memory.total",
        "power.draw",
        "temperature.gpu",
        "clocks.gr",
        "clocks.mem",
    ]

    def __init__(
        self,
        gpu_index: int = 0,
        timeout_seconds: float = 5.0,
    ) -> None:
        if gpu_index < 0:
            raise ValueError("gpu_index must be >= 0")

        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be > 0")

        self.gpu_index = gpu_index
        self.timeout_seconds = timeout_seconds

    @staticmethod
    def _parse_number(value: str | None) -> float | None:
        """Convert an nvidia-smi value to float, or None if unavailable."""
        if value is None:
            return None

        cleaned = value.strip()

        unavailable_values = {
            "",
            "N/A",
            "[N/A]",
            "NOT SUPPORTED",
            "[NOT SUPPORTED]",
            "NOT AVAILABLE",
            "[NOT AVAILABLE]",
        }

        if cleaned.upper() in unavailable_values:
            return None

        try:
            return float(cleaned)
        except ValueError:
            return None

    def _run_query(self, fields: list[str]) -> list[str]:
        """Run an nvidia-smi query and return its first CSV row."""
        command = [
            "nvidia-smi",
            f"--query-gpu={','.join(fields)}",
            "--format=csv,noheader,nounits",
            f"--id={self.gpu_index}",
        ]

        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=self.timeout_seconds,
            check=True,
        )

        reader = csv.reader(io.StringIO(result.stdout))
        row = next(reader, None)

        if row is None:
            raise RuntimeError("nvidia-smi returned no GPU data")

        return [value.strip() for value in row]

    def _empty_sample(
        self,
        timestamp: str,
        error: str,
    ) -> dict[str, Any]:
        return {
            "timestamp": timestamp,
            "available": False,
            "gpu_index": self.gpu_index,
            "name": None,
            "utilization_percent": None,
            "memory_used_mib": None,
            "memory_total_mib": None,
            "power_watts": None,
            "temperature_c": None,
            "graphics_clock_mhz": None,
            "memory_clock_mhz": None,
            "error": error,
        }

    def sample(self) -> dict[str, Any]:
        """Collect one GPU telemetry sample."""
        timestamp = datetime.now(timezone.utc).isoformat()

        try:
            values = self._run_query(self.QUERY_FIELDS)

            if len(values) != len(self.QUERY_FIELDS):
                raise RuntimeError(
                    "Unexpected nvidia-smi response: "
                    f"expected {len(self.QUERY_FIELDS)} fields, "
                    f"received {len(values)}"
                )

            data = dict(zip(self.QUERY_FIELDS, values))

            return {
                "timestamp": timestamp,
                "available": True,
                "gpu_index": int(data["index"]),
                "name": data["name"],
                "utilization_percent": self._parse_number(
                    data["utilization.gpu"]
                ),
                "memory_used_mib": self._parse_number(
                    data["memory.used"]
                ),
                "memory_total_mib": self._parse_number(
                    data["memory.total"]
                ),
                "power_watts": self._parse_number(
                    data["power.draw"]
                ),
                "temperature_c": self._parse_number(
                    data["temperature.gpu"]
                ),
                "graphics_clock_mhz": self._parse_number(
                    data["clocks.gr"]
                ),
                "memory_clock_mhz": self._parse_number(
                    data["clocks.mem"]
                ),
                "error": None,
            }

        except (
            FileNotFoundError,
            subprocess.CalledProcessError,
            subprocess.TimeoutExpired,
            RuntimeError,
            OSError,
        ) as exc:
            return self._sample_with_fallback(timestamp, exc)

    def _sample_with_fallback(
        self,
        timestamp: str,
        original_error: Exception,
    ) -> dict[str, Any]:
        """
        Retry individual fields if the combined query is unsupported.

        This allows partially supported WSL2 telemetry to be collected.
        """
        field_mapping = {
            "index": "gpu_index",
            "name": "name",
            "utilization.gpu": "utilization_percent",
            "memory.used": "memory_used_mib",
            "memory.total": "memory_total_mib",
            "power.draw": "power_watts",
            "temperature.gpu": "temperature_c",
            "clocks.gr": "graphics_clock_mhz",
            "clocks.mem": "memory_clock_mhz",
        }

        sample = self._empty_sample(timestamp, str(original_error))
        successful_queries = 0
        errors: list[str] = []

        for query_field, output_field in field_mapping.items():
            try:
                values = self._run_query([query_field])

                if not values:
                    continue

                value = values[0]

                if query_field == "name":
                    sample[output_field] = value or None
                elif query_field == "index":
                    sample[output_field] = int(value)
                else:
                    sample[output_field] = self._parse_number(value)

                successful_queries += 1

            except (
                FileNotFoundError,
                subprocess.CalledProcessError,
                subprocess.TimeoutExpired,
                RuntimeError,
                OSError,
                ValueError,
            ) as exc:
                errors.append(f"{query_field}: {exc}")

        if successful_queries == 0:
            sample["error"] = (
                f"GPU telemetry unavailable. Combined query: "
                f"{original_error}. Individual queries: {'; '.join(errors)}"
            )
            return sample

        sample["available"] = True
        sample["error"] = None if not errors else "; ".join(errors)

        return sample

    def is_available(self) -> bool:
        """Return whether nvidia-smi can successfully query this GPU."""
        return self.sample()["available"]


if __name__ == "__main__":
    monitor = GpuMonitor()
    print(json.dumps(monitor.sample(), indent=2))
