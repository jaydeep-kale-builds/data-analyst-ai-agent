"""Boundary and precision tests for datetime conversion."""

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from app.tools.datetime_conversion import (
    DatetimeSafetyError,
    ParsedDatetimeValue,
    parse_datetime_scalar,
)

from tests.test_datetime_integrity import (
    expected_epoch_nanoseconds,
    assert_epoch_integrity,
)


INT64_MIN = -(2 ** 63)
INT64_MAX = (2 ** 63) - 1

NS_FACTORS = {
    "D": 86_400_000_000_000,
    "h": 3_600_000_000_000,
    "m": 60_000_000_000,
    "s": 1_000_000_000,
    "ms": 1_000_000,
    "us": 1_000,
    "ns": 1,
}


# ============================================================
# 1. Exact nanosecond boundary neighbours
# 6 cases
# ============================================================


@pytest.mark.parametrize(
    "value,expected",
    [
        (
            "1677-09-21T00:12:43.145224193",
            INT64_MIN + 1,
        ),
        (
            "1677-09-21T00:12:43.145224194",
            INT64_MIN + 2,
        ),
        (
            "1677-09-21T00:12:43.145224195",
            INT64_MIN + 3,
        ),
        (
            "2262-04-11T23:47:16.854775805",
            INT64_MAX - 2,
        ),
        (
            "2262-04-11T23:47:16.854775806",
            INT64_MAX - 1,
        ),
        (
            "2262-04-11T23:47:16.854775807",
            INT64_MAX,
        ),
    ],
)
def test_exact_nanosecond_boundary_neighbours(
    value,
    expected,
):
    result = assert_epoch_integrity(
        value,
        expected,
    )

    assert result.value.unit == "ns"
    assert result.kind == "datetime"


# ============================================================
# 2. Unrepresentable nanosecond values
# 10 cases
# ============================================================


@pytest.mark.parametrize(
    "value",
    [
        "1677-09-21T00:12:43.145224192",
        "1677-09-21T00:12:43.145224191",
        "2262-04-11T23:47:16.854775808",
        "2262-04-11T23:47:16.854775809",
        "0001-01-01T00:00:00.000000001",
        "1500-01-01T00:00:00.000000001",
        "1677-01-01T00:00:00.000000001",
        "2263-01-01T00:00:00.000000001",
        "2500-01-01T00:00:00.000000001",
        "9999-12-31T23:59:59.999999999",
    ],
)
def test_unrepresentable_nanosecond_values(value):
    with pytest.raises(DatetimeSafetyError):
        parse_datetime_scalar(value)


# ============================================================
# 3. Wide dates with exact coarser precision
# 6 calendar values x 5 fractions = 30 cases
# ============================================================


@pytest.mark.parametrize(
    "base",
    [
        datetime(1, 1, 1),
        datetime(1500, 1, 1),
        datetime(1677, 1, 1),
        datetime(2263, 1, 1),
        datetime(2500, 1, 1),
        datetime(9999, 12, 31, 23, 59, 59),
    ],
)
@pytest.mark.parametrize(
    "fraction_ns",
    [
        0,
        1_000,
        1_000_000,
        123_456_000,
        999_999_000,
    ],
)
def test_wide_dates_with_exact_coarser_precision(
    base,
    fraction_ns,
):
    text = (
        base.isoformat()
        + f".{fraction_ns:09d}"
    )

    expected = expected_epoch_nanoseconds(
        base,
        additional_nanoseconds=fraction_ns,
    )

    result = assert_epoch_integrity(
        text,
        expected,
    )

    assert result.value.unit in {
        "s",
        "ms",
        "us",
    }

    assert result.value.year == base.year
    assert result.value.month == base.month
    assert result.value.day == base.day

    assert result.value.microsecond == (
        fraction_ns // 1_000
    )

    assert result.value.nanosecond == 0


# ============================================================
# 4. Excess fractional precision
# 8 fractions x 4 timezone forms = 32 cases
# ============================================================


@pytest.mark.parametrize(
    "fraction",
    [
        "1234567890",
        "1234567891",
        "0000000000",
        "0000000001",
        "9999999999",
        "123456789012",
        "000000000000001",
        "123456789012345678",
    ],
)
@pytest.mark.parametrize(
    "offset",
    [
        "",
        "Z",
        "+05:30",
        "-04:00",
    ],
)
def test_excess_fractional_precision_is_rejected(
    fraction,
    offset,
):
    text = (
        "2026-01-15T12:30:45."
        + fraction
        + offset
    )

    with pytest.raises(DatetimeSafetyError):
        parse_datetime_scalar(text)


# ============================================================
# 5. NumPy epoch tick preservation
# 7 storage units x 7 tick values = 49 cases
# ============================================================


@pytest.mark.parametrize(
    "unit",
    [
        "D",
        "h",
        "m",
        "s",
        "ms",
        "us",
        "ns",
    ],
)
@pytest.mark.parametrize(
    "ticks",
    [
        -1_000,
        -100,
        -1,
        0,
        1,
        100,
        1_000,
    ],
)
def test_numpy_epoch_ticks_are_preserved(
    unit,
    ticks,
):
    value = np.datetime64(
        ticks,
        unit,
    )

    before_ticks = int(
        value.astype("int64")
    )

    before_dtype = value.dtype

    expected = (
        ticks * NS_FACTORS[unit]
    )

    result = assert_epoch_integrity(
        value,
        expected,
    )

    expected_kind = (
        "date"
        if unit == "D"
        else "datetime"
    )

    assert result.kind == expected_kind

    assert int(
        value.astype("int64")
    ) == before_ticks

    assert value.dtype == before_dtype


# ============================================================
# 6. NumPy nanosecond boundary ticks
# 6 cases
# ============================================================


@pytest.mark.parametrize(
    "ticks",
    [
        INT64_MIN + 1,
        INT64_MIN + 2,
        INT64_MIN + 3,
        INT64_MAX - 2,
        INT64_MAX - 1,
        INT64_MAX,
    ],
)
def test_numpy_nanosecond_boundary_ticks(ticks):
    value = np.datetime64(
        ticks,
        "ns",
    )

    result = assert_epoch_integrity(
        value,
        ticks,
    )

    assert result.value.unit == "ns"

    assert int(
        value.astype("int64")
    ) == ticks


# ============================================================
# 7. Reserved missing sentinel
# 7 cases
# ============================================================


@pytest.mark.parametrize(
    "unit",
    [
        "D",
        "h",
        "m",
        "s",
        "ms",
        "us",
        "ns",
    ],
)
def test_numpy_reserved_missing_sentinel(unit):
    value = np.datetime64(
        INT64_MIN,
        unit,
    )

    assert np.isnat(value)

    result = parse_datetime_scalar(value)

    assert type(result) is ParsedDatetimeValue
    assert result.kind == "missing"
    assert result.value is None

    assert np.isnat(value)


# ============================================================
# 8. Extreme NumPy ticks
# 6 storage units x 2 extreme ticks = 12 cases
# ============================================================


@pytest.mark.parametrize(
    "unit",
    [
        "D",
        "h",
        "m",
        "s",
        "ms",
        "us",
    ],
)
@pytest.mark.parametrize(
    "ticks",
    [
        INT64_MIN + 1,
        INT64_MAX,
    ],
)
def test_extreme_numpy_ticks_cannot_wrap(
    unit,
    ticks,
):
    value = np.datetime64(
        ticks,
        unit,
    )

    before_ticks = int(
        value.astype("int64")
    )

    before_dtype = value.dtype

    with pytest.raises(DatetimeSafetyError):
        parse_datetime_scalar(value)

    assert int(
        value.astype("int64")
    ) == before_ticks

    assert value.dtype == before_dtype


# ============================================================
# 9. Unsupported calendar years
# 6 storage units x 2 calendar years = 12 cases
# ============================================================


@pytest.mark.parametrize(
    "unit",
    [
        "D",
        "h",
        "m",
        "s",
        "ms",
        "us",
    ],
)
@pytest.mark.parametrize(
    "text",
    [
        "0000-12-31",
        "10000-01-01",
    ],
)
def test_numpy_calendar_year_outside_policy(
    unit,
    text,
):
    value = np.datetime64(
        text,
        unit,
    )

    before_ticks = int(
        value.astype("int64")
    )

    with pytest.raises(DatetimeSafetyError):
        parse_datetime_scalar(value)

    assert int(
        value.astype("int64")
    ) == before_ticks


# ============================================================
# 10. Representable timezone boundaries
# 4 cases
# ============================================================


@pytest.mark.parametrize(
    "text,expected,offset_minutes",
    [
        (
            "1677-09-21T05:42:43.145224193+05:30",
            INT64_MIN + 1,
            330,
        ),
        (
            "1677-09-21T01:12:43.145224193+01:00",
            INT64_MIN + 1,
            60,
        ),
        (
            "2262-04-11T19:47:16.854775807-04:00",
            INT64_MAX,
            -240,
        ),
        (
            "2262-04-11T22:47:16.854775807-01:00",
            INT64_MAX,
            -60,
        ),
    ],
)
def test_representable_timezone_boundaries(
    text,
    expected,
    offset_minutes,
):
    result = assert_epoch_integrity(
        text,
        expected,
    )

    assert result.value.unit == "ns"

    assert result.value.utcoffset() == timedelta(
        minutes=offset_minutes
    )


# ============================================================
# 11. Unrepresentable timezone boundaries
# 4 cases
# ============================================================


@pytest.mark.parametrize(
    "text",
    [
        "2262-04-12T05:17:16.854775807+05:30",
        "1677-09-20T20:12:43.145224193-04:00",
        "2262-04-11T23:47:16.854775807-00:01",
        "1677-09-21T00:12:43.145224193+00:01",
    ],
)
def test_unrepresentable_timezone_boundaries(text):
    with pytest.raises(DatetimeSafetyError):
        parse_datetime_scalar(text)


# ============================================================
# 12. UTC calendar boundary adjustment
# 6 cases
# ============================================================


@pytest.mark.parametrize(
    "value",
    [
        "0001-01-01T00:00:00+00:01",
        "0001-01-01T00:00:00+23:59",
        "9999-12-31T23:59:59-00:01",
        "9999-12-31T23:59:59-23:59",
        datetime(
            1,
            1,
            1,
            tzinfo=timezone(
                timedelta(minutes=1)
            ),
        ),
        datetime(
            9999,
            12,
            31,
            23,
            59,
            59,
            tzinfo=timezone(
                timedelta(minutes=-1)
            ),
        ),
    ],
)
def test_utc_adjustment_outside_calendar_policy(
    value,
):
    with pytest.raises(
        DatetimeSafetyError,
        match="UTC calendar boundaries",
    ):
        parse_datetime_scalar(value)


# ============================================================
# 13. Equivalent timezone instants
# 7 cases
# ============================================================


@pytest.mark.parametrize(
    "value",
    [
        "1970-01-01T00:00:00Z",
        "1970-01-01T00:00:00+00:00",
        "1970-01-01T05:30:00+05:30",
        "1969-12-31T20:00:00-04:00",
        "1970-01-01T23:59:00+23:59",
        "1969-12-31T00:01:00-23:59",
        datetime(
            1970,
            1,
            1,
            tzinfo=timezone.utc,
        ),
    ],
)
def test_equivalent_instants_preserve_exact_epoch(
    value,
):
    result = assert_epoch_integrity(
        value,
        0,
    )

    assert result.kind == "datetime"
    assert result.value.tzinfo is not None
