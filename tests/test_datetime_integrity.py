
"""Independent integrity tests for datetime conversion."""

from datetime import (
    date,
    datetime,
    timedelta,
    timezone,
)
from random import Random

import numpy as np
import pandas as pd
import pytest

from app.tools.datetime_conversion import (
    ParsedDatetimeValue,
    parse_datetime_scalar,
)


# ============================================================
# SECTION 1: INDEPENDENT TEST ORACLE
# ============================================================


NANOSECONDS_PER_SECOND = 1_000_000_000
NANOSECONDS_PER_MICROSECOND = 1_000

EPOCH = datetime(1970, 1, 1)

STORAGE_UNIT_FACTORS = {
    "s": 1_000_000_000,
    "ms": 1_000_000,
    "us": 1_000,
    "ns": 1,
}


def timedelta_to_nanoseconds(delta: timedelta) -> int:
    """Convert a timedelta using exact integer arithmetic."""

    return (
        delta.days * 86_400 * NANOSECONDS_PER_SECOND
        + delta.seconds * NANOSECONDS_PER_SECOND
        + delta.microseconds * NANOSECONDS_PER_MICROSECOND
    )


def expected_epoch_nanoseconds(
    value: datetime,
    *,
    additional_nanoseconds: int = 0,
) -> int:
    """Calculate an epoch independently of Pandas."""

    wall_time = value.replace(tzinfo=None)

    result = timedelta_to_nanoseconds(
        wall_time - EPOCH
    )

    if value.tzinfo is not None:
        offset = value.utcoffset()

        assert offset is not None

        result -= timedelta_to_nanoseconds(offset)

    return result + additional_nanoseconds


def actual_epoch_nanoseconds(
    value: pd.Timestamp,
) -> int:
    """Extract the stored epoch without changing resolution."""

    assert type(value) is pd.Timestamp

    stored = value.asm8

    unit, multiplier = np.datetime_data(
        stored.dtype
    )

    assert unit in STORAGE_UNIT_FACTORS
    assert multiplier == 1
    assert not np.isnat(stored)

    ticks = int(stored.astype("int64"))

    return ticks * STORAGE_UNIT_FACTORS[unit]


def assert_epoch_integrity(
    value,
    expected: int,
) -> ParsedDatetimeValue:
    """Verify the public parser against an expected epoch."""

    result = parse_datetime_scalar(value)

    assert type(result) is ParsedDatetimeValue
    assert result.kind in {"date", "datetime"}
    assert type(result.value) is pd.Timestamp

    actual = actual_epoch_nanoseconds(
        result.value
    )

    assert type(actual) is int
    assert actual == expected

    return result


# ============================================================
# SECTION 2: VERIFY THE INDEPENDENT ORACLE
# ============================================================


@pytest.mark.parametrize(
    "value,additional_nanoseconds,expected",
    [
        (datetime(1970, 1, 1), 0, 0),
        (datetime(1970, 1, 1, 0, 0, 1), 0, 1_000_000_000),
        (datetime(1969, 12, 31, 23, 59, 59), 0, -1_000_000_000),
        (datetime(1970, 1, 2), 0, 86_400_000_000_000),
        (datetime(1969, 12, 31), 0, -86_400_000_000_000),
        (datetime(1970, 1, 1, 0, 0, 0, 1), 0, 1_000),
        (datetime(1969, 12, 31, 23, 59, 59, 999999), 0, -1_000),
        (datetime(1970, 1, 1), 1, 1),
        (datetime(1969, 12, 31, 23, 59, 59, 999999), 999, -1),
        (
            datetime(
                1970, 1, 1,
                tzinfo=timezone(timedelta(minutes=330)),
            ),
            0,
            -19_800_000_000_000,
        ),
        (
            datetime(
                1970, 1, 1,
                tzinfo=timezone(timedelta(hours=-4)),
            ),
            0,
            14_400_000_000_000,
        ),
        (
            datetime(2000, 1, 1),
            0,
            946_684_800_000_000_000,
        ),
    ],
)
def test_independent_epoch_oracle(
    value,
    additional_nanoseconds,
    expected,
):
    assert expected_epoch_nanoseconds(
        value,
        additional_nanoseconds=additional_nanoseconds,
    ) == expected


# ============================================================
# SECTION 3: KNOWN EXACT EPOCH VALUES
# ============================================================


@pytest.mark.parametrize(
    "value,expected",
    [
        ("1970-01-01", 0),
        ("1970-01-01T00:00:01", 1_000_000_000),
        ("1969-12-31T23:59:59", -1_000_000_000),
        ("1970-01-02", 86_400_000_000_000),
        ("1969-12-31", -86_400_000_000_000),
        ("1970-01-01T00:00:00.001", 1_000_000),
        ("1970-01-01T00:00:00.000001", 1_000),
        ("1970-01-01T00:00:00.000000001", 1),
        ("1969-12-31T23:59:59.999999999", -1),
        ("2000-01-01", 946_684_800_000_000_000),
        ("1900-01-01", -2_208_988_800_000_000_000),
        (
            "1677-09-21T00:12:43.145224193",
            -9_223_372_036_854_775_807,
        ),
        (
            "2262-04-11T23:47:16.854775807",
            9_223_372_036_854_775_807,
        ),
        (
            "1970-01-01T00:00:00+05:30",
            -19_800_000_000_000,
        ),
        (
            "1970-01-01T00:00:00-04:00",
            14_400_000_000_000,
        ),
        (
            "1970-01-01T05:30:00+05:30",
            0,
        ),
        (
            "1969-12-31T20:00:00-04:00",
            0,
        ),
    ],
)
def test_known_exact_epoch(value, expected):
    assert_epoch_integrity(value, expected)


# ============================================================
# SECTION 4: TIMEZONE AND CALENDAR CROSS-PRODUCT
# ============================================================


@pytest.mark.parametrize(
    "offset_minutes",
    [
        -1439,
        -720,
        -330,
        -240,
        -1,
        0,
        1,
        330,
        345,
        840,
        1439,
    ],
)
@pytest.mark.parametrize(
    "wall_time",
    [
        datetime(1900, 1, 1),
        datetime(1969, 12, 31, 23, 59, 59, 999999),
        datetime(1970, 1, 1),
        datetime(2000, 2, 29, 12, 30, 45, 123456),
        datetime(2026, 12, 13, 10, 30, 45),
        datetime(2500, 1, 1),
    ],
)
def test_fixed_offset_epoch_integrity(
    wall_time,
    offset_minutes,
):
    value = wall_time.replace(
        tzinfo=timezone(
            timedelta(minutes=offset_minutes)
        )
    )

    expected = expected_epoch_nanoseconds(value)

    native_result = assert_epoch_integrity(
        value,
        expected,
    )

    text_result = assert_epoch_integrity(
        value.isoformat(),
        expected,
    )

    assert native_result.value.isoformat() == (
        value.isoformat()
    )

    assert text_result.value.isoformat() == (
        value.isoformat()
    )

    assert native_result.value.utcoffset() == (
        value.utcoffset()
    )

    assert text_result.value.utcoffset() == (
        value.utcoffset()
    )


# ============================================================
# SECTION 5: NANOSSECOND FRACTION INTEGRITY
# ============================================================


@pytest.mark.parametrize(
    "fraction",
    [
        "1",
        "01",
        "001",
        "0001",
        "00001",
        "000001",
        "0000001",
        "00000001",
        "000000001",
        "123456789",
        "999999999",
        "100000001",
        "000001001",
        "123456000",
    ],
)
@pytest.mark.parametrize(
    "base",
    [
        datetime(1969, 12, 31, 23, 59, 59),
        datetime(1970, 1, 1),
        datetime(2026, 12, 13, 10, 30, 45),
    ],
)
def test_fractional_epoch_integrity(base, fraction):
    text = f"{base.isoformat()}.{fraction}"

    fraction_ns = int(
        fraction.ljust(9, "0")
    )

    expected = (
        expected_epoch_nanoseconds(base)
        + fraction_ns
    )

    result = assert_epoch_integrity(
        text,
        expected,
    )

    actual_fraction = (
        result.value.microsecond * 1_000
        + result.value.nanosecond
    )

    assert actual_fraction == fraction_ns


# ============================================================
# SECTION 6: WIDE CALENDAR RANGE
# ============================================================


@pytest.mark.parametrize(
    "value",
    [
        datetime(1, 1, 1),
        datetime(100, 1, 1),
        datetime(1500, 1, 1),
        datetime(1600, 2, 29),
        datetime(1677, 1, 1),
        datetime(2263, 1, 1),
        datetime(2500, 1, 1),
        datetime(3000, 1, 1),
        datetime(9999, 12, 31),
        datetime(9999, 12, 31, 23, 59, 59, 999999),
    ],
)
def test_wide_calendar_epoch_integrity(value):
    expected = expected_epoch_nanoseconds(value)

    native_result = assert_epoch_integrity(
        value,
        expected,
    )

    text_result = assert_epoch_integrity(
        value.isoformat(),
        expected,
    )

    assert native_result.value.isoformat() == (
        value.isoformat()
    )

    assert text_result.value.isoformat() == (
        value.isoformat()
    )


# ============================================================
# SECTION 7: CROSS-TYPE DATE CONSISTENCY
# ============================================================


@pytest.mark.parametrize(
    "value",
    [
        date(1, 1, 1),
        date(1500, 1, 1),
        date(1900, 1, 1),
        date(1969, 12, 31),
        date(1970, 1, 1),
        date(2000, 2, 29),
        date(2026, 12, 13),
        date(2500, 1, 1),
        date(9999, 12, 31),
    ],
)
def test_cross_type_date_epoch_integrity(value):
    midnight = datetime(
        value.year,
        value.month,
        value.day,
    )

    expected = expected_epoch_nanoseconds(
        midnight
    )

    inputs = (
        value,
        value.isoformat(),
        np.datetime64(value.isoformat(), "D"),
    )

    for scalar in inputs:
        result = assert_epoch_integrity(
            scalar,
            expected,
        )

        assert result.kind == "date"

        assert result.value.isoformat() == (
            midnight.isoformat()
        )


# ============================================================
# SECTION 8: REPRODUCIBLE RANDOMIZED VERIFICATION
# ============================================================


def generate_random_datetime_cases():
    """Generate deterministic, valid datetime test cases."""

    rng = Random(20261213)

    start = datetime(1800, 1, 1)

    cases = []

    for _ in range(100):
        wall_time = start + timedelta(
            days=rng.randrange(150_000),
            seconds=rng.randrange(86_400),
            microseconds=rng.randrange(1_000_000),
        )

        offset_minutes = rng.randrange(
            -1439,
            1440,
        )

        extra_ns = rng.randrange(1_000)

        cases.append(
            (
                wall_time,
                offset_minutes,
                extra_ns,
            )
        )

    return cases


@pytest.mark.parametrize(
    "wall_time,offset_minutes,extra_ns",
    generate_random_datetime_cases(),
    ids=[f"random_epoch_{i:03d}" for i in range(100)],
)
def test_randomized_epoch_integrity(
    wall_time,
    offset_minutes,
    extra_ns,
):
    aware = wall_time.replace(
        tzinfo=timezone(
            timedelta(minutes=offset_minutes)
        )
    )

    expected = expected_epoch_nanoseconds(
        aware,
        additional_nanoseconds=extra_ns,
    )

    fraction = (
        aware.microsecond * 1_000
        + extra_ns
    )

    base = aware.replace(
        microsecond=0
    ).isoformat(timespec="seconds")

    # A fixed UTC offset always occupies the final
    # six characters: +HH:MM or -HH:MM.
    text = (
        base[:-6]
        + f".{fraction:09d}"
        + base[-6:]
    )

    result = assert_epoch_integrity(
        text,
        expected,
    )

    assert result.value.utcoffset() == (
        aware.utcoffset()
    )

    assert result.value.microsecond == (
        aware.microsecond
    )

    assert result.value.nanosecond == extra_ns

    actual_wall = (
        result.value.year,
        result.value.month,
        result.value.day,
        result.value.hour,
        result.value.minute,
        result.value.second,
    )

    expected_wall = (
        aware.year,
        aware.month,
        aware.day,
        aware.hour,
        aware.minute,
        aware.second,
    )

    assert actual_wall == expected_wall
