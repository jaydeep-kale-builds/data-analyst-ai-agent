
"""Tests for native datetime and exact NumPy conversion."""

from datetime import datetime, timedelta, timezone, tzinfo

import numpy as np
import pandas as pd
import pytest

from app.tools.datetime_conversion import (
    DatetimeSafetyError,
    ParsedDatetimeValue,
    validate_native_timezone,
    numpy_datetime_epoch_nanoseconds,
    select_exact_datetime_unit,
    parse_numpy_datetime,
    native_datetime_epoch_nanoseconds,
    parse_native_datetime,
)


# ============================================================
# SECTION 1: NATIVE TIMEZONE VALIDATION
# ============================================================


@pytest.mark.parametrize(
    "value",
    [
        datetime(2026, 12, 13),
        pd.Timestamp("2026-12-13"),
    ],
)
def test_naive_timezone(value):
    assert validate_native_timezone(value) is None


@pytest.mark.parametrize(
    "minutes",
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
def test_valid_fixed_timezone(minutes):
    value = datetime(
        2026, 12, 13, 10, 30,
        tzinfo=timezone(timedelta(minutes=minutes)),
    )

    assert validate_native_timezone(value) == minutes


@pytest.mark.parametrize(
    "text,expected_minutes",
    [
        ("2026-12-13T10:30:00Z", 0),
        ("2026-12-13T10:30:00+05:30", 330),
        ("2026-12-13T10:30:00+05:45", 345),
        ("2026-12-13T10:30:00-04:00", -240),
    ],
)
def test_timestamp_timezone(text, expected_minutes):
    value = pd.Timestamp(text)

    assert (
        validate_native_timezone(value)
        == expected_minutes
    )


class CustomTimezone(tzinfo):
    """Timezone implementation outside supported policy."""

    def utcoffset(self, dt):
        return timedelta(hours=2)

    def dst(self, dt):
        return timedelta(0)


@pytest.mark.parametrize(
    "value",
    [
        datetime(2026, 12, 13, fold=1),
        datetime(
            2026, 12, 13,
            tzinfo=timezone.utc,
            fold=1,
        ),
        datetime(
            2026, 12, 13,
            tzinfo=timezone(timedelta(seconds=30)),
        ),
        datetime(
            2026, 12, 13,
            tzinfo=timezone(timedelta(microseconds=1)),
        ),
        datetime(
            2026, 12, 13,
            tzinfo=CustomTimezone(),
        ),
    ],
)
def test_unsafe_native_timezone(value):
    with pytest.raises(DatetimeSafetyError):
        validate_native_timezone(value)


# ============================================================
# SECTION 2: EXACT NUMPY EPOCH EXTRACTION
# ============================================================


@pytest.mark.parametrize(
    "unit,factor",
    [
        ("D", 86_400_000_000_000),
        ("h", 3_600_000_000_000),
        ("m", 60_000_000_000),
        ("s", 1_000_000_000),
        ("ms", 1_000_000),
        ("us", 1_000),
        ("ns", 1),
    ],
)
@pytest.mark.parametrize("ticks", [-1, 0, 1, 123])
def test_numpy_epoch_extraction(unit, factor, ticks):
    value = np.datetime64(ticks, unit)

    result = numpy_datetime_epoch_nanoseconds(value)

    assert type(result) is int
    assert result == ticks * factor


@pytest.mark.parametrize(
    "value,expected",
    [
        (
            np.datetime64("2000-01-01", "D"),
            946_684_800_000_000_000,
        ),
        (
            np.datetime64("1900-01-01", "D"),
            -2_208_988_800_000_000_000,
        ),
        (
            np.datetime64(-(2 ** 63) + 1, "ns"),
            -(2 ** 63) + 1,
        ),
        (
            np.datetime64((2 ** 63) - 1, "ns"),
            (2 ** 63) - 1,
        ),
    ],
)
def test_numpy_epoch_boundaries(value, expected):
    assert (
        numpy_datetime_epoch_nanoseconds(value)
        == expected
    )


@pytest.mark.parametrize(
    "unit",
    ["Y", "M", "W", "ps", "fs", "as", "2D", "3s"],
)
def test_unsupported_numpy_epoch_units(unit):
    value = np.datetime64(1, unit)

    with pytest.raises(DatetimeSafetyError):
        numpy_datetime_epoch_nanoseconds(value)


# ============================================================
# SECTION 3: EXACT STORAGE RESOLUTION
# ============================================================


@pytest.mark.parametrize(
    "epoch_ns,expected",
    [
        (0, ("s", 0)),
        (1_000_000_000, ("s", 1)),
        (-1_000_000_000, ("s", -1)),
        (1_000_000, ("ms", 1)),
        (-1_000_000, ("ms", -1)),
        (1_000, ("us", 1)),
        (-1_000, ("us", -1)),
        (1, ("ns", 1)),
        (-1, ("ns", -1)),
        (1_000_000_001, ("ns", 1_000_000_001)),
        (1_001_000_000, ("ms", 1001)),
        (1_000_001_000, ("us", 1_000_001)),
        (
            -(2 ** 63) + 1,
            ("ns", -(2 ** 63) + 1),
        ),
        (
            (2 ** 63) - 1,
            ("ns", (2 ** 63) - 1),
        ),
    ],
)
def test_exact_datetime_storage_selection(
    epoch_ns,
    expected,
):
    assert select_exact_datetime_unit(epoch_ns) == expected


@pytest.mark.parametrize(
    "epoch_ns",
    [
        -(2 ** 63),
        (2 ** 63) + 1,
        -(2 ** 63) - 1,
    ],
)
def test_unrepresentable_nanosecond_storage(epoch_ns):
    with pytest.raises(DatetimeSafetyError):
        select_exact_datetime_unit(epoch_ns)


# ============================================================
# SECTION 4: NUMPY DATETIME PARSING
# ============================================================


@pytest.mark.parametrize(
    "value,expected,kind",
    [
        (
            np.datetime64("2026-12-13", "D"),
            "2026-12-13T00:00:00",
            "date",
        ),
        (
            np.datetime64("1500-01-01", "D"),
            "1500-01-01T00:00:00",
            "date",
        ),
        (
            np.datetime64("2500-01-01", "D"),
            "2500-01-01T00:00:00",
            "date",
        ),
        (
            np.datetime64("0001-01-01", "D"),
            "0001-01-01T00:00:00",
            "date",
        ),
        (
            np.datetime64("9999-12-31", "D"),
            "9999-12-31T00:00:00",
            "date",
        ),
        (
            np.datetime64(1, "h"),
            "1970-01-01T01:00:00",
            "datetime",
        ),
        (
            np.datetime64(1, "m"),
            "1970-01-01T00:01:00",
            "datetime",
        ),
        (
            np.datetime64(1, "s"),
            "1970-01-01T00:00:01",
            "datetime",
        ),
        (
            np.datetime64(1, "ms"),
            "1970-01-01T00:00:00.001000",
            "datetime",
        ),
        (
            np.datetime64(1, "us"),
            "1970-01-01T00:00:00.000001",
            "datetime",
        ),
        (
            np.datetime64(1, "ns"),
            "1970-01-01T00:00:00.000000001",
            "datetime",
        ),
        (
            np.datetime64(-1, "ns"),
            "1969-12-31T23:59:59.999999999",
            "datetime",
        ),
        (
            np.datetime64(-(2 ** 63) + 1, "ns"),
            "1677-09-21T00:12:43.145224193",
            "datetime",
        ),
        (
            np.datetime64((2 ** 63) - 1, "ns"),
            "2262-04-11T23:47:16.854775807",
            "datetime",
        ),
    ],
)
def test_parse_numpy_datetime(value, expected, kind):
    original_dtype = value.dtype
    original_ticks = int(value.astype("int64"))

    result = parse_numpy_datetime(value)

    assert isinstance(result, ParsedDatetimeValue)
    assert result.kind == kind
    assert type(result.value) is pd.Timestamp
    assert result.value.isoformat() == expected
    assert result.value.tzinfo is None

    # Source preservation.
    assert value.dtype == original_dtype
    assert int(value.astype("int64")) == original_ticks


@pytest.mark.parametrize(
    "value",
    [
        np.datetime64("NaT"),
        np.datetime64("NaT", "ns"),
        np.datetime64("NaT", "ps"),
        np.datetime64("NaT", "2D"),
    ],
)
def test_numpy_missing_datetime(value):
    result = parse_numpy_datetime(value)

    assert result.kind == "missing"
    assert result.value is None


@pytest.mark.parametrize(
    "value",
    [
        np.datetime64("0000-01-01", "D"),
        np.datetime64("10000-01-01", "D"),
        np.datetime64(1, "Y"),
        np.datetime64(1, "M"),
        np.datetime64(1, "W"),
        np.datetime64(1, "ps"),
        np.datetime64(1, "fs"),
        np.datetime64(1, "as"),
        np.datetime64(1, "2D"),
        np.datetime64(1, "3s"),
    ],
)
def test_unsafe_numpy_datetime(value):
    with pytest.raises(DatetimeSafetyError):
        parse_numpy_datetime(value)


# ============================================================
# SECTION 5: NATIVE EPOCH EXTRACTION
# ============================================================


@pytest.mark.parametrize(
    "value,expected",
    [
        (datetime(1970, 1, 1), (0, None)),
        (
            datetime(
                1970, 1, 1,
                tzinfo=timezone.utc,
            ),
            (0, 0),
        ),
        (
            datetime(
                1970, 1, 1, 5, 30,
                tzinfo=timezone(timedelta(minutes=330)),
            ),
            (0, 330),
        ),
        (
            datetime(
                1969, 12, 31, 20,
                tzinfo=timezone(timedelta(hours=-4)),
            ),
            (0, -240),
        ),
        (
            datetime(1970, 1, 1, microsecond=1),
            (1000, None),
        ),
        (
            datetime(
                1969, 12, 31, 23, 59, 59, 999999,
            ),
            (-1000, None),
        ),
        (
            pd.Timestamp(
                "1970-01-01T00:00:00.000000001"
            ),
            (1, None),
        ),
        (
            pd.Timestamp(
                "1969-12-31T23:59:59.999999999"
            ),
            (-1, None),
        ),
        (
            pd.Timestamp(
                "1970-01-01T05:30:00.000000001+05:30"
            ),
            (1, 330),
        ),
        (pd.Timestamp.min, (-(2 ** 63) + 1, None)),
        (pd.Timestamp.max, ((2 ** 63) - 1, None)),
    ],
)
def test_native_epoch_extraction(value, expected):
    result = native_datetime_epoch_nanoseconds(value)

    assert result == expected
    assert type(result[0]) is int


# ============================================================
# SECTION 6: NATIVE DATETIME PARSING
# ============================================================


@pytest.mark.parametrize(
    "value",
    [
        datetime(1970, 1, 1),
        datetime(1500, 1, 1),
        datetime(2500, 1, 1),
        datetime(1, 1, 1),
        datetime(9999, 12, 31, 23, 59, 59, 999999),
        datetime(2000, 2, 29),
        datetime(2026, 12, 13, 10, 30, 45, 123456),
        datetime(
            2026, 12, 13, 10, 30,
            tzinfo=timezone.utc,
        ),
        datetime(
            2026, 12, 13, 10, 30,
            tzinfo=timezone(timedelta(minutes=330)),
        ),
        datetime(
            2026, 12, 13, 10, 30,
            tzinfo=timezone(timedelta(hours=-4)),
        ),
        pd.Timestamp.min,
        pd.Timestamp.max,
        pd.Timestamp(
            "2026-12-13T10:30:45.123456789"
        ),
        pd.Timestamp(
            "2026-12-13T10:30:45.123456789Z"
        ),
    ],
)
def test_native_datetime_parsing(value):
    original_iso = value.isoformat()
    original_offset = value.utcoffset()
    original_fold = value.fold

    result = parse_native_datetime(value)

    assert isinstance(result, ParsedDatetimeValue)
    assert result.kind == "datetime"
    assert type(result.value) is pd.Timestamp

    assert result.value.isoformat() == original_iso
    assert result.value.utcoffset() == original_offset
    assert result.value.fold == original_fold

    assert value.isoformat() == original_iso
    assert value.utcoffset() == original_offset
    assert value.fold == original_fold


@pytest.mark.parametrize(
    "value",
    [
        datetime(
            1, 1, 1,
            tzinfo=timezone(timedelta(hours=1)),
        ),
        datetime(
            9999, 12, 31, 23, 59,
            tzinfo=timezone(timedelta(hours=-1)),
        ),
        datetime(2026, 12, 13, fold=1),
        datetime(
            2026, 12, 13,
            tzinfo=timezone(timedelta(seconds=30)),
        ),
        datetime(
            2026, 12, 13,
            tzinfo=CustomTimezone(),
        ),
    ],
)
def test_unsafe_native_datetime(value):
    with pytest.raises(DatetimeSafetyError):
        parse_native_datetime(value)
