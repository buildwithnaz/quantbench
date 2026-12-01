
import argparse
import json
from pathlib import Path

from quantbench_engine.core.config import load_experiment_config
from quantbench_engine.core.experiment_manager import ExperimentManager
from quantbench_engine.monitoring.monitor_manager import MonitorManager
from quantbench_engine.runners.transformers_runner import TransformersRunner
from quantbench_engine.storage.results import ResultStore
from quantbench_engine.storage.telemetry_store import TelemetryStore


TELEMETRY_INTERVAL_SECONDS = 0.5


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a QuantBench inference experiment."
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/experiments/qb001_fp16.yaml"),
        help="Path to the experiment YAML configuration.",
    )

    return parser.parse_args()


def create_runner(config):
    if config.backend == "transformers":
        return TransformersRunner(config)

    if config.backend == "llama_cpp":
        from quantbench_engine.runners.llama_cpp_runner import (
            LlamaCppRunner,
        )

        return LlamaCppRunner(config)

    raise ValueError(
        f"Unsupported inference backend: {config.backend}"
    )


def main() -> None:
    args = parse_args()
    config_path = args.config

    config = load_experiment_config(config_path)

    print("\n===== QUANTBENCH EXPERIMENT =====")
    print("Experiment:", config.experiment_id)
    print("Name:", config.name)
    print("Backend:", config.backend)
    print("Model:", config.model_id)
    print("Precision:", config.precision)
    print("Device:", config.device)

    runner = create_runner(config)

    monitor_manager = MonitorManager(
        interval_seconds=TELEMETRY_INTERVAL_SECONDS,
    )

    manager = ExperimentManager(
        config=config,
        runner=runner,
        monitor_manager=monitor_manager,
    )

    report = manager.run()

    print("\n===== QUANTBENCH EXPERIMENT REPORT =====")
    print("Experiment:", report.experiment_id)
    print("Name:", report.experiment_name)
    print("Backend:", report.backend)
    print("Model:", report.model_id)
    print("Precision:", report.precision)
    print("Device:", report.device)
    print("Warm-up requests:", report.warmup_runs)
    print("Successful runs:", report.successful_runs)
    print("Failed runs:", report.failed_runs)
    print("Model load time:", report.model_load_seconds, "seconds")

    print("\n===== RUNTIME INFORMATION =====")
    print(json.dumps(report.runtime_info, indent=2))

    print("\n===== AGGREGATE METRICS =====")
    print(json.dumps(report.aggregate_metrics, indent=2))

    print("\n===== PER-PROMPT METRICS =====")
    print(json.dumps(report.per_prompt_metrics, indent=2))

    print("\n===== MEMORY METRICS =====")
    print(json.dumps(report.memory_metrics, indent=2))

    print("\n===== ENERGY METRICS =====")
    print(json.dumps(report.energy_metrics, indent=2))

    print("\n===== PYTORCH MEMORY METRICS =====")
    print(json.dumps(report.torch_memory_metrics, indent=2))

    print("\n===== INDIVIDUAL RUNS =====")
    for run in report.individual_runs:
        print(f"\nPrompt: {run.prompt_id}")
        print("Iteration:", run.iteration)
        print("Input tokens:", run.input_tokens)
        print("Output tokens:", run.output_tokens)

        if run.error:
            print("Status: FAILED")
            print("Error:", run.error)
            continue

        print("Status: SUCCESS")
        print("Latency metrics:")
        print(json.dumps(run.latency_metrics, indent=2))
        print("Throughput metrics:")
        print(json.dumps(run.throughput_metrics, indent=2))

    result_store = ResultStore()

    run_dir = result_store.save(
        report=report,
        config=config,
        config_path=config_path,
    )

    telemetry_store = TelemetryStore()
    telemetry_path = telemetry_store.save(
        run_directory=run_dir,
        samples=manager.telemetry_samples,
        interval_seconds=TELEMETRY_INTERVAL_SECONDS,
    )

    print("\n===== TELEMETRY SUMMARY =====")
    print(
        "Configured sampling interval:",
        TELEMETRY_INTERVAL_SECONDS,
        "seconds",
    )
    print("Collected samples:", len(manager.telemetry_samples))
    print("Telemetry file:", telemetry_path.resolve())

    print("\n===== RESULTS SAVED =====")
    print("Run directory:", run_dir.resolve())
    print("Files:")

    for path in sorted(run_dir.iterdir()):
        print(" -", path.name)


if __name__ == "__main__":
    main()
