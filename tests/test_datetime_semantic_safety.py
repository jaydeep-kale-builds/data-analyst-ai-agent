"""Regression tests for datetime semantic safety policies."""

from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from app.tools.datetime_conversion import (
    DatetimeSafetyError,
    parse_datetime_scalar,
    parse_datetime_text,
    parse_timezone_offset,
    validate_datetime_format,
)


# ============================================================
# Invalid fractional configuration
# ============================================================

INVALID_FRACTION_FORMATS = (
    "%Y-%m-%d %H:%M:%S,%f",
    "%Y-%m-%d %H:%M:%S%f",
    "%Y-%m-%d %H:%M:%S.%f0",
    "%Y-%m-%d %H:%M:%S.%f%%",
)


@pytest.mark.parametrize(
    "date_format",
    INVALID_FRACTION_FORMATS,
)
def test_invalid_fraction_format_compilation(date_format):
    """Invalid fractional layouts must fail during compilation."""

    with pytest.raises(DatetimeSafetyError):
        validate_datetime_format(date_format)


@pytest.mark.parametrize(
    "date_format",
    INVALID_FRACTION_FORMATS,
)
@pytest.mark.parametrize(
    "value",
    [
        None,
        pd.NA,
        pd.NaT,
        float("nan"),
        np.datetime64("NaT"),
        date(2026, 1, 15),
        datetime(2026, 1, 15),
        pd.Timestamp("2026-01-15"),
        np.datetime64("2026-01-15"),
        "2026-01-15 12:30:45.123456",
    ],
)
def test_invalid_fraction_configuration_for_all_scalars(
    value,
    date_format,
):
    """No scalar type may bypass configuration validation."""

    with pytest.raises(DatetimeSafetyError):
        parse_datetime_scalar(
            value,
            date_format=date_format,
        )


# ============================================================
# Literal timezone semantic protection
# ============================================================

LITERAL_TIMEZONE_CASES = (
    (
        "%Y-%m-%d %H:%M:%S UTC",
        "2026-01-15 12:30:45 UTC",
    ),
    (
        "%Y-%m-%d %H:%M:%S GMT",
        "2026-01-15 12:30:45 GMT",
    ),
    (
        "%Y-%m-%d %H:%M:%SZ",
        "2026-01-15 12:30:45Z",
    ),
    (
        "%Y-%m-%d %H:%M:%S+05:30",
        "2026-01-15 12:30:45+05:30",
    ),
    (
        "%Y-%m-%d %H:%M:%S-04:00",
        "2026-01-15 12:30:45-04:00",
    ),
    (
        "%Y-%m-%d %H:%M:%S+0530",
        "2026-01-15 12:30:45+0530",
    ),
    (
        "%Y-%m-%d %H:%M:%S-0400",
        "2026-01-15 12:30:45-0400",
    ),
    (
        "%Y-%m-%d %H:%M:%S.%f UTC",
        "2026-01-15 12:30:45.123456789 UTC",
    ),
    (
        "%Y-%m-%d %H:%M:%S.%fZ",
        "2026-01-15 12:30:45.123456789Z",
    ),
    (
        "%Y-%m-%d %H:%M:%S.%f+00:00",
        "2026-01-15 12:30:45.123456789+00:00",
    ),
)


@pytest.mark.parametrize(
    "date_format,value",
    LITERAL_TIMEZONE_CASES,
)
def test_literal_timezone_format_rejected(
    date_format,
    value,
):
    """Timezone-bearing literals must not compile as naive formats."""

    with pytest.raises(DatetimeSafetyError):
        validate_datetime_format(date_format)


@pytest.mark.parametrize(
    "date_format,value",
    LITERAL_TIMEZONE_CASES,
)
def test_literal_timezone_text_rejected(
    date_format,
    value,
):
    """Text parsing must not silently discard timezone semantics."""

    with pytest.raises(DatetimeSafetyError):
        parse_datetime_text(
            value,
            date_format=date_format,
        )


# ============================================================
# Strict timezone helper input validation
# ============================================================

class StringSubclass(str):
    """Used to verify the exact-string-type contract."""


@pytest.mark.parametrize(
    "value",
    [
        np.array(["Z"]),
        np.array(["Z", "+05:30"]),
        np.array("Z"),
        np.array([], dtype=str),
        np.str_("Z"),
        np.str_("+05:30"),
        StringSubclass("Z"),
        ["Z"],
        ("Z",),
        b"Z",
    ],
)
def test_timezone_helper_rejects_non_native_strings(value):
    """Type validation must precede equality comparison."""

    with pytest.raises(
        DatetimeSafetyError,
        match="Timezone offset must be a string",
    ):
        parse_timezone_offset(value)


@pytest.mark.parametrize(
    "value,expected",
    [
        (None, None),
        ("Z", timezone.utc),
        ("+00:00", timezone.utc),
        ("+05:30", timezone(timedelta(minutes=330))),
        ("+0530", timezone(timedelta(minutes=330))),
        ("-04:00", timezone(timedelta(minutes=-240))),
        ("-0400", timezone(timedelta(minutes=-240))),
    ],
)
def test_timezone_helper_valid_inputs(value, expected):
    """Supported native inputs must remain compatible."""

    assert parse_timezone_offset(value) == expected


# ============================================================
# Backward compatibility
# ============================================================

@pytest.mark.parametrize(
    "date_format",
    [
        "%Y-%m-%d",
        "%d/%m/%Y",
        "%Y%m%d",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%d %H:%M:%S.%f",
        "%Y-%m-%d %H:%M:%S%z",
        "%Y-%m-%d %H:%M:%S.%f-end",
        "%Y-%m-%d%%",
    ],
)
def test_valid_format_compatibility(date_format):
    """Legitimate formats must remain supported."""

    compiled = validate_datetime_format(date_format)

    assert compiled is not None
    assert compiled.source_format == date_format


@pytest.mark.parametrize(
    "suffix,expected_offset",
    [
        ("Z", timedelta(0)),
        ("+05:30", timedelta(minutes=330)),
        ("-04:00", timedelta(minutes=-240)),
        ("+0545", timedelta(minutes=345)),
    ],
)
def test_explicit_timezone_preserves_precision(
    suffix,
    expected_offset,
):
    """Explicit timezone parsing must preserve offset and precision."""

    result = parse_datetime_scalar(
        "2026-01-15 12:30:45.123456789" + suffix,
        date_format="%Y-%m-%d %H:%M:%S.%f%z",
    )

    assert result.kind == "datetime"
    assert type(result.value) is pd.Timestamp

    assert result.value.year == 2026
    assert result.value.month == 1
    assert result.value.day == 15
    assert result.value.hour == 12
    assert result.value.minute == 30
    assert result.value.second == 45

    assert result.value.microsecond == 123456
    assert result.value.nanosecond == 789
    assert result.value.utcoffset() == expected_offset
