
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Any

import psutil


class SystemMonitor:
    """Collect system and QuantBench process telemetry using psutil."""

    def __init__(self, process: psutil.Process | None = None) -> None:
        self.process = process or psutil.Process(os.getpid())

        # Prime CPU counters. The first cpu_percent() reading is not
        # meaningful until a previous reading has been established.
        psutil.cpu_percent(interval=None)
        self.process.cpu_percent(interval=None)

    @staticmethod
    def _memory_to_mib(value: int) -> float:
        return round(value / (1024 * 1024), 2)

    @staticmethod
    def _safe_percent(value: float | None) -> float | None:
        if value is None:
            return None
        return round(value, 2)

    def sample(self) -> dict[str, Any]:
        """Collect one system telemetry sample."""
        timestamp = datetime.now(timezone.utc).isoformat()

        try:
            cpu_percent = psutil.cpu_percent(interval=None)
            logical_cores = psutil.cpu_count(logical=True)

            memory = psutil.virtual_memory()
            swap = psutil.swap_memory()

            process_memory = self.process.memory_info()
            process_cpu_percent = self.process.cpu_percent(interval=None)
            process_threads = self.process.num_threads()

            return {
                "timestamp": timestamp,
                "available": True,
                "cpu": {
                    "utilization_percent": self._safe_percent(cpu_percent),
                    "logical_cores": logical_cores,
                },
                "memory": {
                    "total_mib": self._memory_to_mib(memory.total),
                    "used_mib": self._memory_to_mib(memory.used),
                    "available_mib": self._memory_to_mib(memory.available),
                    "utilization_percent": self._safe_percent(memory.percent),
                },
                "swap": {
                    "total_mib": self._memory_to_mib(swap.total),
                    "used_mib": self._memory_to_mib(swap.used),
                    "free_mib": self._memory_to_mib(swap.free),
                    "utilization_percent": self._safe_percent(swap.percent),
                },
                "process": {
                    "pid": self.process.pid,
                    "cpu_utilization_percent": self._safe_percent(
                        process_cpu_percent
                    ),
                    "memory_rss_mib": self._memory_to_mib(
                        process_memory.rss
                    ),
                    "memory_vms_mib": self._memory_to_mib(
                        process_memory.vms
                    ),
                    "thread_count": process_threads,
                },
                "error": None,
            }

        except (psutil.Error, OSError) as exc:
            return {
                "timestamp": timestamp,
                "available": False,
                "cpu": None,
                "memory": None,
                "swap": None,
                "process": None,
                "error": str(exc),
            }


if __name__ == "__main__":
    monitor = SystemMonitor()
    print(json.dumps(monitor.sample(), indent=2))
