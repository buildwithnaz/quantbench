
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from quantbench_engine.metrics.energy import energy_metrics
from quantbench_engine.metrics.memory import memory_metrics


def make_sample(
    timestamp: datetime,
    power: float | None = 30.0,
    gpu_memory: float | None = 1000.0,
    system_memory: float | None = 2000.0,
    process_rss: float | None = 1500.0,
    process_vms: float | None = 3000.0,
    gpu_available: bool = True,
) -> dict:
    return {
        "timestamp": timestamp.isoformat(),
        "gpu": {
            "available": gpu_available,
            "timestamp": timestamp.isoformat(),
            "power_watts": power,
            "memory_used_mib": gpu_memory,
            "memory_total_mib": 8192.0,
        },
        "system": {
            "available": True,
            "memory": {
                "used_mib": system_memory,
            },
            "process": {
                "memory_rss_mib": process_rss,
                "memory_vms_mib": process_vms,
            },
        },
    }


def test_energy_uses_trapezoidal_integration():
    start = datetime(2026, 11, 29, tzinfo=timezone.utc)

    samples = [
        make_sample(start, power=10.0),
        make_sample(
            start + timedelta(seconds=0.5),
            power=20.0,
        ),
    ]

    result = energy_metrics(samples)
    energy = result["gpu_energy"]

    # Average power = 15 W; duration = 0.5 s.
    assert energy["estimated_joules"] == pytest.approx(7.5)
    assert energy["estimated_watt_hours"] == pytest.approx(
        7.5 / 3600
    )
    assert energy["integrated_intervals"] == 1


def test_energy_skips_excessive_gaps():
    start = datetime(2026, 11, 29, tzinfo=timezone.utc)

    samples = [
        make_sample(start, power=30.0),
        make_sample(
            start + timedelta(seconds=2),
            power=30.0,
        ),
    ]

    result = energy_metrics(samples)
    energy = result["gpu_energy"]

    assert energy["estimated_joules"] is None
    assert energy["integrated_intervals"] == 0
    assert energy["skipped_gap_intervals"] == 1


def test_energy_returns_none_when_power_is_unavailable():
    start = datetime(2026, 11, 29, tzinfo=timezone.utc)

    samples = [
        make_sample(start, power=None),
        make_sample(
            start + timedelta(seconds=0.5),
            power=None,
        ),
    ]

    result = energy_metrics(samples)
    energy = result["gpu_energy"]

    assert energy["estimated_joules"] is None
    assert energy["estimated_watt_hours"] is None
    assert energy["valid_power_samples"] == 0


def test_memory_metrics_calculates_peak_and_mean():
    start = datetime(2026, 11, 29, tzinfo=timezone.utc)

    samples = [
        make_sample(
            start,
            gpu_memory=1000.0,
            system_memory=2000.0,
            process_rss=1500.0,
        ),
        make_sample(
            start + timedelta(seconds=0.5),
            gpu_memory=1200.0,
            system_memory=2200.0,
            process_rss=1600.0,
        ),
    ]

    result = memory_metrics(samples)

    assert result["gpu_memory"]["mean"] == pytest.approx(1100.0)
    assert result["gpu_memory"]["max"] == pytest.approx(1200.0)

    assert result["system_memory"]["mean"] == pytest.approx(2100.0)
    assert result["system_memory"]["max"] == pytest.approx(2200.0)

    assert result["process_rss"]["max"] == pytest.approx(1600.0)


def test_memory_metrics_handles_missing_gpu_readings():
    start = datetime(2026, 11, 29, tzinfo=timezone.utc)

    samples = [
        make_sample(
            start,
            gpu_memory=None,
            gpu_available=False,
        ),
        make_sample(
            start + timedelta(seconds=0.5),
            gpu_memory=1200.0,
        ),
    ]

    result = memory_metrics(samples)

    assert result["gpu_memory"]["count"] == 1
    assert result["gpu_memory"]["missing_samples"] == 1
    assert result["gpu_memory"]["max"] == pytest.approx(1200.0)
