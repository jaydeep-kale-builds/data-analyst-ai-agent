"""Deterministic tests for execution timing utilities."""

from unittest.mock import patch

import math
import numpy as np
import pytest

from app.utils.timing import (
    ExecutionTimingError,
    start_timer,
    elapsed_milliseconds,
)


@pytest.mark.parametrize(
    "timestamp",
    [0, 1, 1_000_000_000, -100],
)
def test_start_timer(timestamp):
    with patch(
        "app.utils.timing.perf_counter_ns",
        return_value=timestamp,
    ):
        result = start_timer()

    assert result == timestamp
    assert type(result) is int


@pytest.mark.parametrize(
    "start_ns, end_ns, expected",
    [
        (0, 0, 0.0),
        (0, 1, 0.000001),
        (0, 1_000, 0.001),
        (0, 1_000_000, 1.0),
        (0, 12_500_000, 12.5),
        (0, 1_000_000_000, 1000.0),
        (100, 200, 0.0001),
        (-100, 100, 0.0002),
        (10**18, 10**18 + 1, 0.000001),
        (10**18, 10**18 + 1_000_000, 1.0),
    ],
)
def test_elapsed_milliseconds(
    start_ns,
    end_ns,
    expected,
):
    with patch(
        "app.utils.timing.perf_counter_ns",
        return_value=end_ns,
    ):
        result = elapsed_milliseconds(start_ns)

    assert type(result) is float
    assert result == expected
    assert math.isfinite(result)
    assert result >= 0


@pytest.mark.parametrize(
    "value",
    [
        True,
        False,
        1.0,
        "100",
        None,
        np.int64(100),
    ],
)
def test_invalid_start_timestamp(value):
    with pytest.raises(
        ExecutionTimingError,
        match="Start timestamp",
    ):
        elapsed_milliseconds(value)


@pytest.mark.parametrize(
    "value",
    [
        True,
        False,
        1.0,
        "100",
        None,
        np.int64(100),
    ],
)
def test_invalid_clock_timestamp(value):
    with patch(
        "app.utils.timing.perf_counter_ns",
        return_value=value,
    ):
        with pytest.raises(
            ExecutionTimingError,
            match="Clock must return",
        ):
            start_timer()

        with pytest.raises(
            ExecutionTimingError,
            match="Clock must return",
        ):
            elapsed_milliseconds(0)


def test_backwards_clock_rejected():
    with patch(
        "app.utils.timing.perf_counter_ns",
        return_value=99,
    ):
        with pytest.raises(
            ExecutionTimingError,
            match="moved backwards",
        ):
            elapsed_milliseconds(100)


def test_duration_overflow_rejected():
    with patch(
        "app.utils.timing.perf_counter_ns",
        return_value=10**400,
    ):
        with pytest.raises(
            ExecutionTimingError,
            match="supported range",
        ):
            elapsed_milliseconds(0)


def test_complete_mocked_timing_cycle():
    with patch(
        "app.utils.timing.perf_counter_ns",
        side_effect=[
            1_000_000_000,
            1_012_500_000,
        ],
    ) as clock:
        start_ns = start_timer()
        duration = elapsed_milliseconds(start_ns)

    assert duration == 12.5
    assert clock.call_count == 2


def test_real_monotonic_clock():
    start_ns = start_timer()

    duration = elapsed_milliseconds(start_ns)

    assert type(duration) is float
    assert math.isfinite(duration)
    assert duration >= 0
