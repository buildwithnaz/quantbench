
import json

from quantbench_engine.core.config import load_experiment_config
from quantbench_engine.core.experiment_manager import ExperimentManager
from quantbench_engine.monitoring.monitor_manager import MonitorManager
from quantbench_engine.runners.transformers_runner import TransformersRunner
from quantbench_engine.storage.results import ResultStore
from quantbench_engine.storage.telemetry_store import TelemetryStore


CONFIG_PATH = "configs/experiments/qb001_fp16.yaml"
TELEMETRY_INTERVAL_SECONDS = 0.5


def main() -> None:
    config = load_experiment_config(CONFIG_PATH)

    runner = TransformersRunner(config)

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
    print(
        "Model load time:",
        report.model_load_seconds,
        "seconds",
    )

    print("\n===== AGGREGATE METRICS =====")
    print(json.dumps(report.aggregates, indent=2))

    print("\n===== PER-PROMPT METRICS =====")
    print(json.dumps(report.per_prompt_metrics, indent=2))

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

    # Save the benchmark report and configuration first.
    result_store = ResultStore()

    run_dir = result_store.save(
        report=report,
        config=config,
        config_path=CONFIG_PATH,
    )

    # Save telemetry in the same experiment run directory.
    telemetry_store = TelemetryStore()

    telemetry_path = telemetry_store.save(
        run_directory=run_dir,
        samples=manager.telemetry_samples,
        interval_seconds=TELEMETRY_INTERVAL_SECONDS,
    )

    print("\n===== TELEMETRY SUMMARY =====")
    print("Configured sampling interval:",
          TELEMETRY_INTERVAL_SECONDS, "seconds")
    print("Collected samples:", len(manager.telemetry_samples))
    print("Telemetry file:", telemetry_path.resolve())

    print("\n===== RESULTS SAVED =====")
    print("Run directory:", run_dir.resolve())
    print("Files:")

    for path in sorted(run_dir.iterdir()):
        print(" -", path.name)


if __name__ == "__main__":
    main()
