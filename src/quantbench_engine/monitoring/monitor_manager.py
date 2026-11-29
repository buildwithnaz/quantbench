
from __future__ import annotations

from typing import Any

from quantbench_engine.monitoring.telemetry_collector import (
    TelemetryCollector,
)


class MonitorManager:
    """Coordinate telemetry collection during a benchmark phase."""

    def __init__(
        self,
        interval_seconds: float = 0.5,
    ) -> None:
        self.interval_seconds = interval_seconds
        self.collector = TelemetryCollector(
            interval_seconds=interval_seconds
        )

    @property
    def is_running(self) -> bool:
        return self.collector.is_running

    @property
    def sample_count(self) -> int:
        return self.collector.sample_count

    def start(self) -> None:
        """Start GPU and system telemetry collection."""
        self.collector.start()

    def stop(self) -> list[dict[str, Any]]:
        """Stop collection and return the collected samples."""
        return self.collector.stop()

    def get_samples(self) -> list[dict[str, Any]]:
        """Return a snapshot of collected telemetry."""
        return self.collector.get_samples()


if __name__ == "__main__":
    import json
    import time

    manager = MonitorManager(interval_seconds=0.5)

    print("Starting QuantBench monitor manager...")
    manager.start()

    try:
        time.sleep(5)
    except KeyboardInterrupt:
        print("Collection interrupted.")

    samples = manager.stop()

    print(f"\nCollection complete: {len(samples)} samples")
    print("Manager running:", manager.is_running)

    if samples:
        print("\nLatest sample:")
        print(json.dumps(samples[-1], indent=2))
