
import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import yaml

from quantbench_engine.storage.results import ResultStore


@dataclass
class FakeRun:
    prompt_id: str
    iteration: int
    input_tokens: int
    output_tokens: int
    latency_metrics: dict
    throughput_metrics: dict
    error: str | None = None


@dataclass
class FakeReport:
    experiment_id: str
    experiment_name: str
    model_id: str
    backend: str
    precision: str
    device: str
    warmup_requests: int
    successful_runs: int
    failed_runs: int
    model_load_seconds: float
    runtime_info: dict
    aggregate_metrics: dict
    per_prompt_metrics: dict
    runs: list


def make_report():
    run = FakeRun(
        prompt_id="P001",
        iteration=1,
        input_tokens=12,
        output_tokens=80,
        latency_metrics={"e2e_latency_seconds": 1.5},
        throughput_metrics={"decode_tokens_per_second": 55.0},
    )

    return FakeReport(
        experiment_id="QB001",
        experiment_name="Qwen 0.5B FP16 Baseline",
        model_id="Qwen/Qwen2.5-0.5B-Instruct",
        backend="transformers",
        precision="fp16",
        device="cuda",
        warmup_requests=6,
        successful_runs=1,
        failed_runs=0,
        model_load_seconds=4.5,
        runtime_info={"torch_version": "test"},
        aggregate_metrics={"decode_tokens_per_second": {"mean": 55.0}},
        per_prompt_metrics={"P001": {"runs": 1}},
        runs=[run],
    )


def test_save_creates_all_expected_files(tmp_path):
    config_path = tmp_path / "qb001.yaml"
    config_path.write_text(
        "experiment_id: QB001\nprecision: fp16\n",
        encoding="utf-8",
    )

    store = ResultStore(tmp_path / "results")
    report = make_report()

    run_dir = store.save(
        report=report,
        config=SimpleNamespace(experiment_id="QB001"),
        config_path=config_path,
    )

    expected_files = {
        "report.json",
        "aggregate_metrics.json",
        "per_prompt_metrics.json",
        "individual_runs.json",
        "config.yaml",
    }

    assert {path.name for path in run_dir.iterdir()} == expected_files

    saved_report = json.loads(
        (run_dir / "report.json").read_text(encoding="utf-8")
    )

    assert saved_report["experiment_id"] == "QB001"
    assert saved_report["successful_runs"] == 1

    saved_aggregates = json.loads(
        (run_dir / "aggregate_metrics.json").read_text(encoding="utf-8")
    )

    assert saved_aggregates["decode_tokens_per_second"]["mean"] == 55.0

    saved_runs = json.loads(
        (run_dir / "individual_runs.json").read_text(encoding="utf-8")
    )

    assert len(saved_runs) == 1
    assert saved_runs[0]["prompt_id"] == "P001"

    assert (run_dir / "config.yaml").read_text(
        encoding="utf-8"
    ) == config_path.read_text(encoding="utf-8")


def test_repeated_runs_do_not_overwrite(tmp_path):
    config_path = tmp_path / "qb001.yaml"
    config_path.write_text(
        "experiment_id: QB001\nprecision: fp16\n",
        encoding="utf-8",
    )

    store = ResultStore(tmp_path / "results")
    report = make_report()
    config = SimpleNamespace(experiment_id="QB001")

    first_run = store.save(report, config, config_path)
    second_run = store.save(report, config, config_path)

    assert first_run != second_run
    assert first_run.exists()
    assert second_run.exists()
    assert first_run.parent == second_run.parent


def test_config_can_be_serialized_without_source_file(tmp_path):
    store = ResultStore(tmp_path / "results")
    report = make_report()

    config = {
        "experiment_id": "QB001",
        "precision": "fp16",
        "generation": {"max_new_tokens": 80},
    }

    run_dir = store.save(report, config)

    saved_config = yaml.safe_load(
        (run_dir / "config.yaml").read_text(encoding="utf-8")
    )

    assert saved_config == config


def test_missing_config_source_raises_error(tmp_path):
    store = ResultStore(tmp_path / "results")
    report = make_report()

    missing_config = tmp_path / "missing.yaml"

    try:
        store.save(
            report,
            {"experiment_id": "QB001"},
            config_path=missing_config,
        )
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("Expected FileNotFoundError")
