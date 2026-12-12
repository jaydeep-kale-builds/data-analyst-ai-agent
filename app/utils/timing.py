"""Monotonic execution timing utilities."""

from time import perf_counter_ns


class ExecutionTimingError(RuntimeError):
    """Raised when execution timing cannot be calculated safely."""


def start_timer() -> int:
    """Capture a high-resolution monotonic timestamp."""
    timestamp = perf_counter_ns()

    if type(timestamp) is not int:
        raise ExecutionTimingError(
            "Clock must return a native integer timestamp."
        )

    return timestamp


def elapsed_milliseconds(start_ns: int) -> float:
    """Calculate elapsed milliseconds from a monotonic timestamp."""

    if type(start_ns) is not int:
        raise ExecutionTimingError(
            "Start timestamp must be a native integer."
        )

    end_ns = perf_counter_ns()

    if type(end_ns) is not int:
        raise ExecutionTimingError(
            "Clock must return a native integer timestamp."
        )

    elapsed_ns = end_ns - start_ns

    if elapsed_ns < 0:
        raise ExecutionTimingError(
            "Monotonic clock moved backwards."
        )

    try:
        duration_ms = elapsed_ns / 1_000_000
    except OverflowError as exc:
        raise ExecutionTimingError(
            "Execution duration exceeds the supported range."
        ) from exc

    return duration_ms
