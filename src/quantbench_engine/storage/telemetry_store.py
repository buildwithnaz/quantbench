
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence


class TelemetryStore:
    """Persist raw GPU and system telemetry for a benchmark run."""

    SCHEMA_VERSION = "1.0"

    def save(
        self,
        run_directory: str | Path,
        samples: Sequence[dict[str, Any]],
        interval_seconds: float,
    ) -> Path:
        """
        Save telemetry samples into an existing benchmark run directory.

        Args:
            run_directory: Directory created by ResultStore.
            samples: Collected GPU and system telemetry records.
            interval_seconds: Configured sampling interval.

        Returns:
            Path to the generated telemetry.json file.
        """
        if interval_seconds <= 0:
            raise ValueError("interval_seconds must be greater than zero")

        directory = Path(run_directory)

        if not directory.exists():
            raise FileNotFoundError(
                f"Benchmark run directory does not exist: {directory}"
            )

        if not directory.is_dir():
            raise NotADirectoryError(
                f"Expected a directory, received: {directory}"
            )

        telemetry = {
            "schema_version": self.SCHEMA_VERSION,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "collection": {
                "configured_interval_seconds": interval_seconds,
                "sample_count": len(samples),
            },
            "samples": list(samples),
        }

        output_path = directory / "telemetry.json"
        temporary_path = directory / "telemetry.json.tmp"

        try:
            with temporary_path.open("w", encoding="utf-8") as file:
                json.dump(
                    telemetry,
                    file,
                    indent=2,
                    ensure_ascii=False,
                    allow_nan=False,
                )
                file.write("\n")

            os.replace(temporary_path, output_path)

        finally:
            if temporary_path.exists():
                temporary_path.unlink()

        return output_path


if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory() as temp_directory:
        store = TelemetryStore()

        test_samples = [
            {
                "sample_index": 1,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "gpu": {"available": True, "utilization_percent": 25.0},
                "system": {"available": True, "cpu": {"utilization_percent": 10.0}},
            }
        ]

        saved_path = store.save(
            run_directory=temp_directory,
            samples=test_samples,
            interval_seconds=0.5,
        )

        print(f"Telemetry saved to: {saved_path}")
        print(saved_path.read_text(encoding="utf-8"))
