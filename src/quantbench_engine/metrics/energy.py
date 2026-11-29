
from __future__ import annotations

from datetime import datetime
from typing import Any, Sequence

from quantbench_engine.metrics.statistics import summarize


def _parse_timestamp(value: Any) -> float | None:
    """Convert an ISO-8601 timestamp into Unix seconds."""

    if not isinstance(value, str):
        return None

    try:
        return datetime.fromisoformat(value).timestamp()
    except (ValueError, TypeError, OverflowError):
        return None


def _extract_gpu_reading(
    sample: dict[str, Any],
) -> tuple[float, float] | None:
    """Extract GPU power and its source timestamp."""

    gpu = sample.get("gpu")

    if not isinstance(gpu, dict):
        return None

    if not gpu.get("available", False):
        return None

    power = gpu.get("power_watts")
    timestamp = _parse_timestamp(gpu.get("timestamp"))

    if timestamp is None:
        timestamp = _parse_timestamp(sample.get("timestamp"))

    if (
        not isinstance(power, (int, float))
        or isinstance(power, bool)
        or timestamp is None
    ):
        return None

    power = float(power)

    if power < 0:
        return None

    return timestamp, power


def energy_metrics(
    samples: Sequence[dict[str, Any]],
    expected_interval_seconds: float = 0.5,
    max_gap_multiplier: float = 2.5,
) -> dict[str, Any]:
    """
    Estimate GPU energy from sampled GPU power readings.

    Uses trapezoidal numerical integration.

    Intervals exceeding max_gap_multiplier times the expected
    sampling interval are excluded rather than interpolated.

    This estimates GPU energy only, not whole-system energy.
    """

    if expected_interval_seconds <= 0:
        raise ValueError(
            "expected_interval_seconds must be greater than zero"
        )

    if max_gap_multiplier <= 0:
        raise ValueError(
            "max_gap_multiplier must be greater than zero"
        )

    max_gap_seconds = (
        expected_interval_seconds * max_gap_multiplier
    )

    readings = [
        reading
        for sample in samples
        if (reading := _extract_gpu_reading(sample)) is not None
    ]

    readings.sort(key=lambda item: item[0])

    powers = [power for _, power in readings]

    energy_joules = 0.0
    integrated_duration_seconds = 0.0

    integrated_intervals = 0
    skipped_gap_intervals = 0
    invalid_intervals = 0

    for index in range(1, len(readings)):
        previous_timestamp, previous_power = readings[index - 1]
        current_timestamp, current_power = readings[index]

        elapsed = current_timestamp - previous_timestamp

        if elapsed <= 0:
            invalid_intervals += 1
            continue

        if elapsed > max_gap_seconds:
            skipped_gap_intervals += 1
            continue

        average_power = (
            previous_power + current_power
        ) / 2.0

        energy_joules += average_power * elapsed
        integrated_duration_seconds += elapsed
        integrated_intervals += 1

    watt_hours = energy_joules / 3600.0

    energy_available = integrated_intervals > 0

    return {
        "gpu_energy": {
            "estimated_joules": (
                energy_joules if energy_available else None
            ),
            "estimated_watt_hours": (
                watt_hours if energy_available else None
            ),
            "integrated_duration_seconds": (
                integrated_duration_seconds
            ),
            "mean_sampled_power_watts": (
                summarize(powers)["mean"] if powers else None
            ),
            "power_statistics": summarize(powers),
            "valid_power_samples": len(readings),
            "integrated_intervals": integrated_intervals,
            "skipped_gap_intervals": skipped_gap_intervals,
            "invalid_intervals": invalid_intervals,
            "expected_interval_seconds": expected_interval_seconds,
            "maximum_allowed_gap_seconds": max_gap_seconds,
            "unit": "GPU board energy estimate",
            "measurement_scope": "GPU only; excludes CPU, display and other system components",
            "method": "Trapezoidal integration of sampled GPU power",
        },
        "sample_count": len(samples),
    }
