
from __future__ import annotations

import json
import shutil
from dataclasses import asdict, is_dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml


class ResultStore:
    """Persist benchmark experiment reports and their associated configuration."""

    def __init__(self, results_dir: str | Path = "results") -> None:
        self.results_dir = Path(results_dir)

    def _create_run_directory(self, experiment_id: str) -> Path:
        experiment_dir = self.results_dir / experiment_id
        experiment_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_id = f"run_{timestamp}"
        run_dir = experiment_dir / run_id

        suffix = 1
        while run_dir.exists():
            run_id = f"run_{timestamp}_{suffix:02d}"
            run_dir = experiment_dir / run_id
            suffix += 1

        run_dir.mkdir()
        return run_dir

    @staticmethod
    def _to_dict(value: Any) -> Any:
        if is_dataclass(value) and not isinstance(value, type):
            return asdict(value)

        if hasattr(value, "model_dump"):
            return value.model_dump(mode="json")

        if isinstance(value, dict):
            return {
                key: ResultStore._to_dict(item)
                for key, item in value.items()
            }

        if isinstance(value, (list, tuple)):
            return [ResultStore._to_dict(item) for item in value]

        return value

    @staticmethod
    def _write_json(path: Path, data: Any) -> None:
        with path.open("w", encoding="utf-8") as file:
            json.dump(
                data,
                file,
                indent=2,
                ensure_ascii=False,
                default=str,
            )
            file.write("\n")

    def save(
        self,
        report: Any,
        config: Any,
        config_path: str | Path | None = None,
    ) -> Path:
        """Save a complete experiment report and return its run directory."""

        report_data = self._to_dict(report)
        experiment_id = report_data["experiment_id"]

        run_dir = self._create_run_directory(experiment_id)

        self._write_json(
            run_dir / "report.json",
            report_data,
        )

        self._write_json(
            run_dir / "aggregate_metrics.json",
            report_data["aggregate_metrics"],
        )

        self._write_json(
            run_dir / "per_prompt_metrics.json",
            report_data["per_prompt_metrics"],
        )

        self._write_json(
            run_dir / "individual_runs.json",
            report_data["runs"],
        )

        config_destination = run_dir / "config.yaml"

        if config_path is not None:
            source_path = Path(config_path)

            if not source_path.is_file():
                raise FileNotFoundError(
                    f"Experiment configuration not found: {source_path}"
                )

            shutil.copy2(source_path, config_destination)
        else:
            config_data = self._to_dict(config)

            with config_destination.open(
                "w",
                encoding="utf-8",
            ) as file:
                yaml.safe_dump(
                    config_data,
                    file,
                    sort_keys=False,
                    allow_unicode=True,
                )

        return run_dir
