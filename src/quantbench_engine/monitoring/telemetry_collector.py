
from __future__ import annotations

import json
import threading
import time
from datetime import datetime, timezone
from typing import Any

from quantbench_engine.monitoring.gpu_monitor import GpuMonitor
from quantbench_engine.monitoring.system_monitor import SystemMonitor


class TelemetryCollector:
    """Collect GPU and system telemetry in a background thread."""

    def __init__(
        self,
        interval_seconds: float = 0.5,
        gpu_monitor: GpuMonitor | None = None,
        system_monitor: SystemMonitor | None = None,
    ) -> None:
        if interval_seconds <= 0:
            raise ValueError("interval_seconds must be greater than zero")

        self.interval_seconds = interval_seconds
        self.gpu_monitor = gpu_monitor or GpuMonitor()
        self.system_monitor = system_monitor or SystemMonitor()

        self._samples: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._running = False

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._running

    @property
    def sample_count(self) -> int:
        with self._lock:
            return len(self._samples)

    def get_samples(self) -> list[dict[str, Any]]:
        """Return a snapshot of all collected samples."""
        with self._lock:
            return list(self._samples)

    def _collect_sample(self, sample_index: int) -> dict[str, Any]:
        """Collect one GPU and system telemetry sample."""
        timestamp = datetime.now(timezone.utc).isoformat()

        try:
            gpu_data = self.gpu_monitor.sample()
        except Exception as exc:
            gpu_data = {
                "available": False,
                "error": str(exc),
            }

        try:
            system_data = self.system_monitor.sample()
        except Exception as exc:
            system_data = {
                "available": False,
                "error": str(exc),
            }

        return {
            "sample_index": sample_index,
            "timestamp": timestamp,
            "gpu": gpu_data,
            "system": system_data,
        }

    def _sampling_loop(self) -> None:
        """Background sampling loop."""
        sample_index = 1
        next_sample_time = time.monotonic()

        try:
            while not self._stop_event.is_set():
                sample = self._collect_sample(sample_index)

                with self._lock:
                    self._samples.append(sample)

                sample_index += 1
                next_sample_time += self.interval_seconds

                current_time = time.monotonic()

                # Skip missed intervals instead of running a burst of
                # back-to-back samples when collection takes too long.
                if next_sample_time <= current_time:
                    next_sample_time = current_time + self.interval_seconds

                wait_seconds = max(
                    0.0,
                    next_sample_time - time.monotonic(),
                )

                if self._stop_event.wait(wait_seconds):
                    break

        finally:
            with self._lock:
                self._running = False

    def start(self) -> None:
        """Start background telemetry collection."""
        with self._lock:
            if self._running:
                raise RuntimeError("Telemetry collection is already running")

            if self._thread is not None and self._thread.is_alive():
                raise RuntimeError("Previous telemetry thread is still running")

            self._samples.clear()
            self._stop_event.clear()
            self._running = True

            self._thread = threading.Thread(
                target=self._sampling_loop,
                name="quantbench-telemetry",
                daemon=True,
            )

            self._thread.start()

    def stop(self) -> list[dict[str, Any]]:
        """Stop collection and return all collected samples."""
        with self._lock:
            thread = self._thread

            if thread is None:
                return list(self._samples)

            self._stop_event.set()

        # Wait for the current sample to finish before returning.
        thread.join()

        with self._lock:
            self._running = False
            return list(self._samples)


if __name__ == "__main__":
    collector = TelemetryCollector(interval_seconds=0.5)

    print("Starting telemetry collection...")
    collector.start()

    try:
        time.sleep(5)
    except KeyboardInterrupt:
        print("Collection interrupted.")

    samples = collector.stop()

    print(f"\nCollected {len(samples)} samples.")

    if samples:
        print("\nFirst sample:")
        print(json.dumps(samples[0], indent=2))

        print("\nLast sample:")
        print(json.dumps(samples[-1], indent=2))
