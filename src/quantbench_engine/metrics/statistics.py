
import math
import statistics
from collections.abc import Iterable
from typing import Any


def percentile(
    values: list[float],
    percentile_value: float,
) -> float | None:
    """
    Calculate a percentile using linear interpolation.

    Uses the position: (N - 1) * percentile.
    """

    if not values:
        return None

    if not 0 <= percentile_value <= 100:
        raise ValueError("Percentile must be between 0 and 100.")

    ordered = sorted(values)

    position = (len(ordered) - 1) * percentile_value / 100

    lower_index = math.floor(position)
    upper_index = math.ceil(position)

    if lower_index == upper_index:
        return ordered[lower_index]

    weight = position - lower_index

    return (
        ordered[lower_index] * (1 - weight)
        + ordered[upper_index] * weight
    )


def summarize(
    measurements: Iterable[float],
) -> dict[str, Any]:
    """
    Calculate descriptive statistics for benchmark measurements.

    Empty input returns count=0 and None for all other statistics.
    """

    values = [float(value) for value in measurements]

    if any(not math.isfinite(value) for value in values):
        raise ValueError("Measurements must be finite numbers.")

    if not values:
        return {
            "count": 0,
            "mean": None,
            "median": None,
            "std_dev": None,
            "min": None,
            "max": None,
            "p50": None,
            "p95": None,
        }

    return {
        "count": len(values),
        "mean": statistics.mean(values),
        "median": statistics.median(values),
        "std_dev": (
            statistics.stdev(values)
            if len(values) >= 2
            else None
        ),
        "min": min(values),
        "max": max(values),
        "p50": percentile(values, 50),
        "p95": percentile(values, 95),
    }
