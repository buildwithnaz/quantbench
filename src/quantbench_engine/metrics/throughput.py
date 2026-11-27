
from quantbench_engine.metrics.latency import (
    end_to_end_latency,
    inter_token_latencies,
)
from quantbench_engine.runners.base import GenerationResult


def end_to_end_throughput(
    result: GenerationResult,
) -> float | None:
    """
    Generated output tokens per second over the complete request duration.

    Includes prompt processing, first-token latency and decoding.
    """

    duration = end_to_end_latency(result)

    if duration <= 0 or result.output_tokens == 0:
        return None

    return result.output_tokens / duration


def decode_throughput(
    result: GenerationResult,
) -> float | None:
    """
    Inter-token decode rate in tokens per second.

    Uses the interval from the first generated token to the last.
    The numerator is N-1 because N generated tokens contain N-1
    inter-token intervals.

    This is the inverse of average TPOT.
    """

    intervals = inter_token_latencies(result)

    if intervals is None or not intervals:
        return None

    decode_duration = sum(intervals)

    if decode_duration <= 0:
        return None

    return len(intervals) / decode_duration


def throughput_metrics(
    result: GenerationResult,
) -> dict[str, float | None]:
    """Return all available throughput metrics for one request."""

    return {
        "decode_tokens_per_second": decode_throughput(result),
        "end_to_end_tokens_per_second": end_to_end_throughput(result),
    }
