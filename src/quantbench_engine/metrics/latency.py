
from quantbench_engine.runners.base import GenerationResult


NANOSECONDS_PER_SECOND = 1_000_000_000


def _seconds(nanoseconds: int) -> float:
    """Convert nanoseconds to seconds."""
    return nanoseconds / NANOSECONDS_PER_SECOND


def end_to_end_latency(result: GenerationResult) -> float:
    """
    Calculate request-level end-to-end latency.

    Includes input tokenization, input preparation, and model generation.
    Excludes model loading and external network or queueing time.
    """
    duration_ns = result.end_time_ns - result.start_time_ns

    if duration_ns < 0:
        raise ValueError("End timestamp cannot precede request start.")

    return _seconds(duration_ns)


def time_to_first_token(result: GenerationResult) -> float | None:
    """
    Calculate request-level time to first token (TTFT).

    Measures from the beginning of request processing to the first
    generated token.
    """
    if result.first_token_time_ns is None:
        return None

    if result.first_token_time_ns < result.start_time_ns:
        raise ValueError("First-token timestamp precedes request start.")

    if result.first_token_time_ns > result.end_time_ns:
        raise ValueError("First-token timestamp follows request completion.")

    return _seconds(
        result.first_token_time_ns - result.start_time_ns
    )


def generation_time_to_first_token(
    result: GenerationResult,
) -> float | None:
    """
    Calculate generation-stage TTFT.

    Measures from the start of model.generate() to the first generated
    token. Excludes tokenization and input preparation.
    """
    if result.first_token_time_ns is None:
        return None

    if result.generation_start_time_ns is None:
        return None

    if result.generation_start_time_ns < result.start_time_ns:
        raise ValueError(
            "Generation start timestamp precedes request start."
        )

    if result.first_token_time_ns < result.generation_start_time_ns:
        raise ValueError(
            "First-token timestamp precedes generation start."
        )

    if result.first_token_time_ns > result.end_time_ns:
        raise ValueError(
            "First-token timestamp follows request completion."
        )

    return _seconds(
        result.first_token_time_ns - result.generation_start_time_ns
    )


def preprocessing_latency(result: GenerationResult) -> float | None:
    """
    Calculate preprocessing latency.

    Measures the time between request start and model generation start.
    Includes tokenization, input tensor transfer, and synchronization.
    """
    if result.generation_start_time_ns is None:
        return None

    duration_ns = (
        result.generation_start_time_ns - result.start_time_ns
    )

    if duration_ns < 0:
        raise ValueError(
            "Generation start timestamp precedes request start."
        )

    if result.generation_start_time_ns > result.end_time_ns:
        raise ValueError(
            "Generation start timestamp follows request completion."
        )

    return _seconds(duration_ns)


def inter_token_latencies(
    result: GenerationResult,
) -> list[float] | None:
    """
    Calculate time intervals between consecutive generated tokens.

    Returns None if token timestamps are incomplete.
    """
    timestamps = result.token_timestamps_ns

    if len(timestamps) != result.output_tokens:
        return None

    if len(timestamps) < 2:
        return []

    intervals: list[float] = []

    for previous, current in zip(timestamps, timestamps[1:]):
        interval_ns = current - previous

        if interval_ns < 0:
            raise ValueError(
                "Token timestamps must be monotonically increasing."
            )

        intervals.append(_seconds(interval_ns))

    return intervals


def time_per_output_token(
    result: GenerationResult,
) -> float | None:
    """
    Calculate average time per output token (TPOT).

    Uses intervals between consecutive generated tokens.
    """
    intervals = inter_token_latencies(result)

    if intervals is None or not intervals:
        return None

    return sum(intervals) / len(intervals)


def latency_metrics(
    result: GenerationResult,
) -> dict[str, float | None]:
    """Return all latency metrics for a generation result."""
    return {
        "ttft_seconds": time_to_first_token(result),
        "generation_ttft_seconds": generation_time_to_first_token(result),
        "preprocessing_latency_seconds": preprocessing_latency(result),
        "tpot_seconds": time_per_output_token(result),
        "e2e_latency_seconds": end_to_end_latency(result),
    }
