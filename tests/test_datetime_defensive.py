"""Defensive validation and fault injection tests."""

from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from app.tools.datetime_conversion import (
    DatetimeSafetyError,
    classify_datetime_mismatch,
    numpy_datetime_epoch_nanoseconds,
    parse_datetime_scalar,
    parse_timezone_offset,
    select_exact_datetime_unit,
    validate_datetime_format,
    validate_fraction_layout,
    validate_native_timezone,
)

from tests.test_datetime_integrity import (
    actual_epoch_nanoseconds,
    expected_epoch_nanoseconds,
)


# ============================================================
# 1. Valid fractional layouts
# ============================================================


@pytest.mark.parametrize(
    "date_format,value,expected_offset",
    [
        (
            "%Y-%m-%d %H:%M:%S.%f",
            "2026-01-15 12:30:45.123456789",
            None,
        ),
        (
            "%Y-%m-%d %H:%M:%S.%f%z",
            "2026-01-15 12:30:45.123456789+05:30",
            timedelta(hours=5, minutes=30),
        ),
        (
            "%Y-%m-%d %H:%M:%S.%f %z",
            "2026-01-15 12:30:45.123456789 +00:00",
            timedelta(0),
        ),
        (
            "%Y-%m-%d %H:%M:%S.%f-end",
            "2026-01-15 12:30:45.123456789-end",
            None,
        ),
    ],
)
def test_valid_fractional_layout(
    date_format,
    value,
    expected_offset,
):
    compiled = validate_datetime_format(date_format)

    assert compiled is not None
    assert compiled.has_fraction is True

    validate_fraction_layout(compiled)

    result = parse_datetime_scalar(
        value,
        date_format=date_format,
    )

    assert result.kind == "datetime"
    assert type(result.value) is pd.Timestamp

    assert result.value.microsecond == 123456
    assert result.value.nanosecond == 789
    assert result.value.utcoffset() == expected_offset

    tz = (
        timezone(expected_offset)
        if expected_offset is not None
        else None
    )

    expected = expected_epoch_nanoseconds(
        datetime(
            2026, 1, 15, 12, 30, 45,
            tzinfo=tz,
        ),
        additional_nanoseconds=123456789,
    )

    assert actual_epoch_nanoseconds(
        result.value
    ) == expected


# ============================================================
# 2. Unsafe fractional layouts
# ============================================================


@pytest.mark.parametrize(
    "date_format,value,message",
    [
        (
            "%Y-%m-%d %H:%M:%S,%f",
            "2026-01-15 12:30:45,123456",
            "Fractional seconds must immediately follow",
        ),
        (
            "%Y-%m-%d %H:%M:%S%f",
            "2026-01-15 12:30:45123456",
            "Fractional seconds must immediately follow",
        ),
        (
            "%Y-%m-%d %H:%M:%S.%f0",
            "2026-01-15 12:30:45.1234560",
            "Unsafe component after fractional seconds",
        ),
        (
            "%Y-%m-%d %H:%M:%S.%f%%",
            "2026-01-15 12:30:45.123456%",
            "Unsafe component after fractional seconds",
        ),
    ],
)

def test_unsafe_fractional_layout(
    date_format,
    value,
    message,
):
    with pytest.raises(
        DatetimeSafetyError,
        match=message,
    ):
        parse_datetime_scalar(
            value,
            date_format=date_format,
        )


# ============================================================
# 3. Excess fractional precision in mismatched input
# ============================================================


@pytest.mark.parametrize(
    "value",
    [
        "2026-01-15 12:30:45.1234567890",
        "2026-01-15 12:30:45.0000000001",
        "2026-01-15 12:30:45.123456789012",
    ],
)
def test_mismatch_excess_fractional_precision(value):
    with pytest.raises(
        DatetimeSafetyError,
        match="Fractional precision exceeds nine digits",
    ):
        classify_datetime_mismatch(
            value,
            explicit_format=False,
        )


# ============================================================
# 4. Invalid timezone offset types
# ============================================================


@pytest.mark.parametrize(
    "value",
    [
        330,
        5.5,
        True,
        b"+05:30",
        ["+05:30"],
    ],
)
def test_invalid_timezone_offset_type(value):
    with pytest.raises(
        DatetimeSafetyError,
        match="Timezone offset must be a string",
    ):
        parse_timezone_offset(value)


# ============================================================
# 5. Malformed timezone offset strings
# ============================================================


@pytest.mark.parametrize(
    "value",
    [
        "",
        "UTC",
        "IST",
        "+5:30",
        "+05",
        "+05:30:00",
    ],
)
def test_malformed_timezone_offset(value):
    with pytest.raises(
        DatetimeSafetyError,
        match="Unsupported timezone offset",
    ):
        parse_timezone_offset(value)


# ============================================================
# 6. Native timezone validation preconditions
# ============================================================


@pytest.mark.parametrize(
    "value,message",
    [
        (
            pd.NaT,
            "Missing datetime must be classified",
        ),
        (
            None,
            "Timezone validation requires",
        ),
        (
            date(2026, 1, 15),
            "Timezone validation requires",
        ),
        (
            np.datetime64("2026-01-15"),
            "Timezone validation requires",
        ),
        (
            "2026-01-15",
            "Timezone validation requires",
        ),
    ],
)
def test_native_timezone_preconditions(value, message):
    with pytest.raises(
        DatetimeSafetyError,
        match=message,
    ):
        validate_native_timezone(value)


# ============================================================
# 7. NumPy epoch extraction preconditions
# ============================================================


@pytest.mark.parametrize(
    "value",
    [
        None,
        0,
        datetime(2026, 1, 15),
        pd.Timestamp("2026-01-15"),
        np.timedelta64(1, "D"),
    ],
)
def test_numpy_epoch_preconditions(value):
    with pytest.raises(
        DatetimeSafetyError,
        match="Expected a NumPy datetime64 scalar",
    ):
        numpy_datetime_epoch_nanoseconds(value)


# ============================================================
# 8. Exact epoch integer preconditions
# ============================================================


@pytest.mark.parametrize(
    "value",
    [
        None,
        True,
        0.0,
        "0",
        np.int64(0),
        np.uint64(0),
    ],
)
def test_exact_epoch_requires_native_integer(value):
    with pytest.raises(
        DatetimeSafetyError,
        match="Epoch nanoseconds must be a native Python integer",
    ):
        select_exact_datetime_unit(value)
