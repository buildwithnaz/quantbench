
from __future__ import annotations

from typing import Any, Sequence

from quantbench_engine.metrics.statistics import summarize


def _extract_values(
    samples: Sequence[dict[str, Any]],
    *path: str,
) -> list[float]:
    """Extract numeric values from nested telemetry dictionaries."""

    values: list[float] = []

    for sample in samples:
        value: Any = sample

        for key in path:
            if not isinstance(value, dict):
                value = None
                break
            value = value.get(key)

        if isinstance(value, (int, float)) and not isinstance(value, bool):
            values.append(float(value))

    return values


def _metric_summary(
    values: list[float],
    unit: str,
) -> dict[str, Any]:
    """Summarize readings and preserve their unit."""

    result = summarize(values)
    result["unit"] = unit
    result["missing_samples"] = 0

    return result


def memory_metrics(
    samples: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """
    Calculate memory statistics from GPU and system telemetry.

    Values are sampled observations, not guaranteed instantaneous peaks.
    """

    gpu_memory = _extract_values(
        samples, "gpu", "memory_used_mib"
    )

    gpu_total = _extract_values(
        samples, "gpu", "memory_total_mib"
    )

    system_memory = _extract_values(
        samples, "system", "memory", "used_mib"
    )

    process_rss = _extract_values(
        samples, "system", "process", "memory_rss_mib"
    )

    process_vms = _extract_values(
        samples, "system", "process", "memory_vms_mib"
    )

    gpu_memory_percent = []

    for sample in samples:
        gpu = sample.get("gpu", {})

        if not isinstance(gpu, dict):
            continue

        used = gpu.get("memory_used_mib")
        total = gpu.get("memory_total_mib")

        if (
            isinstance(used, (int, float))
            and isinstance(total, (int, float))
            and total > 0
        ):
            gpu_memory_percent.append(
                float(used) / float(total) * 100
            )

    return {
        "gpu_memory": {
            **_metric_summary(gpu_memory, "MiB"),
            "missing_samples": len(samples) - len(gpu_memory),
            "utilization_percent": _metric_summary(
                gpu_memory_percent, "%"
            ),
        },
        "system_memory": {
            **_metric_summary(system_memory, "MiB"),
            "missing_samples": len(samples) - len(system_memory),
        },
        "process_rss": {
            **_metric_summary(process_rss, "MiB"),
            "missing_samples": len(samples) - len(process_rss),
        },
        "process_vms": {
            **_metric_summary(process_vms, "MiB"),
            "missing_samples": len(samples) - len(process_vms),
        },
        "sample_count": len(samples),
    }
