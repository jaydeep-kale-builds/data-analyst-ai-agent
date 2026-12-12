
"""Permanent tests for the unified datetime scalar parser."""

from datetime import (
    date,
    datetime,
    time,
    timedelta,
    timezone,
    tzinfo,
)
from decimal import Decimal
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from app.tools.datetime_conversion import (
    DatetimeParsingError,
    DatetimeSafetyError,
    ParsedDatetimeValue,
    parse_datetime_scalar,
)


# ============================================================
# SECTION 1: VALID SCALAR CONVERSION
# ============================================================


@pytest.mark.parametrize(
    "value,date_format,expected,kind",
    [
        (
            "2026-12-13", None,
            "2026-12-13T00:00:00", "date",
        ),
        (
            "2026-12-13T10:30", None,
            "2026-12-13T10:30:00", "datetime",
        ),
        (
            "2026-12-13 10:30:45", None,
            "2026-12-13T10:30:45", "datetime",
        ),
        (
            "2026-12-13T10:30:45.123456789", None,
            "2026-12-13T10:30:45.123456789", "datetime",
        ),
        (
            "2026-12-13T10:30:45Z", None,
            "2026-12-13T10:30:45+00:00", "datetime",
        ),
        (
            "2026-12-13T10:30:45+05:30", None,
            "2026-12-13T10:30:45+05:30", "datetime",
        ),
        (
            "2026-12-13T10:30:45-04:00", None,
            "2026-12-13T10:30:45-04:00", "datetime",
        ),
        (
            " 2026-12-13 ", None,
            "2026-12-13T00:00:00", "date",
        ),
        (
            np.str_("2026-12-13"), None,
            "2026-12-13T00:00:00", "date",
        ),
        (
            "01/02/2026", "%d/%m/%Y",
            "2026-02-01T00:00:00", "date",
        ),
        (
            "01/02/2026", "%m/%d/%Y",
            "2026-01-02T00:00:00", "date",
        ),
        (
            "20261213", "%Y%m%d",
            "2026-12-13T00:00:00", "date",
        ),
        (
            date(2026, 12, 13), None,
            "2026-12-13T00:00:00", "date",
        ),
        (
            date(1, 1, 1), None,
            "0001-01-01T00:00:00", "date",
        ),
        (
            date(9999, 12, 31), None,
            "9999-12-31T00:00:00", "date",
        ),
        (
            datetime(2026, 12, 13, 10, 30), None,
            "2026-12-13T10:30:00", "datetime",
        ),
        (
            datetime(1500, 1, 1), None,
            "1500-01-01T00:00:00", "datetime",
        ),
        (
            datetime(2500, 1, 1), None,
            "2500-01-01T00:00:00", "datetime",
        ),
        (
            datetime(
                2026, 12, 13, 10, 30, 45, 123456
            ), None,
            "2026-12-13T10:30:45.123456", "datetime",
        ),
        (
            datetime(
                2026, 12, 13, 10, 30,
                tzinfo=timezone.utc,
            ), None,
            "2026-12-13T10:30:00+00:00", "datetime",
        ),
        (
            datetime(
                2026, 12, 13, 10, 30,
                tzinfo=timezone(timedelta(minutes=330)),
            ), None,
            "2026-12-13T10:30:00+05:30", "datetime",
        ),
        (
            pd.Timestamp(
                "2026-12-13T10:30:45.123456789"
            ), None,
            "2026-12-13T10:30:45.123456789", "datetime",
        ),
        (
            pd.Timestamp.min, None,
            "1677-09-21T00:12:43.145224193", "datetime",
        ),
        (
            pd.Timestamp.max, None,
            "2262-04-11T23:47:16.854775807", "datetime",
        ),
        (
            np.datetime64("2026-12-13", "D"), None,
            "2026-12-13T00:00:00", "date",
        ),
        (
            np.datetime64("1500-01-01", "D"), None,
            "1500-01-01T00:00:00", "date",
        ),
        (
            np.datetime64(1, "s"), None,
            "1970-01-01T00:00:01", "datetime",
        ),
        (
            np.datetime64(1, "ms"), None,
            "1970-01-01T00:00:00.001000", "datetime",
        ),
        (
            np.datetime64(1, "us"), None,
            "1970-01-01T00:00:00.000001", "datetime",
        ),
        (
            np.datetime64(1, "ns"), None,
            "1970-01-01T00:00:00.000000001", "datetime",
        ),
        (
            np.datetime64(-1, "ns"), None,
            "1969-12-31T23:59:59.999999999", "datetime",
        ),
    ],
)
def test_valid_datetime_scalar(
    value,
    date_format,
    expected,
    kind,
):
    result = parse_datetime_scalar(value, date_format)

    assert type(result) is ParsedDatetimeValue
    assert result.kind == kind
    assert type(result.value) is pd.Timestamp
    assert result.value.isoformat() == expected


# ============================================================
# SECTION 2: MISSING VALUE CLASSIFICATION
# ============================================================


@pytest.mark.parametrize(
    "value",
    [
        None,
        pd.NA,
        pd.NaT,
        float("nan"),
        np.float16("nan"),
        np.float32("nan"),
        np.float64("nan"),
        np.longdouble("nan"),
        np.datetime64("NaT"),
        np.datetime64("NaT", "D"),
        np.datetime64("NaT", "ns"),
        np.datetime64("NaT", "ps"),
        np.datetime64("NaT", "2D"),
    ],
)
def test_missing_datetime_scalar(value):
    result = parse_datetime_scalar(value)

    assert type(result) is ParsedDatetimeValue
    assert result.kind == "missing"
    assert result.value is None


# ============================================================
# SECTION 3: ORDINARY PARSING ERRORS
# ============================================================


@pytest.mark.parametrize(
    "value,date_format",
    [
        ("", None),
        ("   ", None),
        ("unknown", None),
        ("NaT", None),
        ("N/A", None),
        ("null", None),
        ("2026-02-30", None),
        ("2026-13-01", None),
        ("2026-04-31", None),
        ("2025-02-29", None),
        ("2026-12-13", "%d/%m/%Y"),
        ("31/02/2026", "%d/%m/%Y"),
    ],
)
def test_datetime_scalar_parsing_error(
    value,
    date_format,
):
    with pytest.raises(DatetimeParsingError) as exc:
        parse_datetime_scalar(value, date_format)

    assert type(exc.value) is DatetimeParsingError


# ============================================================
# SECTION 4: UNSUPPORTED SCALAR TYPES
# ============================================================


class CustomDatetime(datetime):
    """Datetime subclass outside the supported contract."""


class CustomDate(date):
    """Date subclass outside the supported contract."""


@pytest.mark.parametrize(
    "value",
    [
        True,
        False,
        np.bool_(True),
        0,
        1765621800,
        -1,
        np.int64(1765621800),
        np.uint64(1765621800),
        123.5,
        np.float32(123.5),
        np.float64(123.5),
        float("inf"),
        float("-inf"),
        np.float32("inf"),
        Decimal("123"),
        Decimal("NaN"),
        Decimal("Infinity"),
        complex(1, 2),
        np.complex128(1 + 2j),
        time(10, 30),
        timedelta(days=1),
        pd.Timedelta(days=1),
        np.timedelta64(1, "D"),
        np.timedelta64("NaT"),
        ["2026-12-13"],
        ("2026-12-13",),
        {"date": "2026-12-13"},
        {"2026-12-13"},
        np.array("2026-12-13"),
        np.array(["2026-12-13"]),
        b"2026-12-13",
        bytearray(b"2026-12-13"),
        CustomDatetime(2026, 12, 13),
        CustomDate(2026, 12, 13),
    ],
)
def test_unsupported_datetime_scalar(value):
    with pytest.raises(DatetimeSafetyError) as exc:
        parse_datetime_scalar(value)

    assert type(exc.value) is DatetimeSafetyError


# ============================================================
# SECTION 5: UNSAFE TEXT VALUES
# ============================================================


@pytest.mark.parametrize(
    "value",
    [
        "01/02/2026",
        "2026",
        "2026-12",
        "20261213",
        "1765621800",
        "10:30:45",
        "2026-12-13T10:30:45.1234567890",
        "2026-12-13T10:30:45-00:00",
        "2026-12-13T10:30:45+24:00",
        "2026-12-13T10:30:45+05:60",
        "x" * 1025,
    ],
)
def test_unsafe_datetime_text_scalar(value):
    with pytest.raises(DatetimeSafetyError):
        parse_datetime_scalar(value)


# ============================================================
# SECTION 6: UNSAFE NATIVE DATETIME VALUES
# ============================================================


class ForbiddenTimezone(tzinfo):
    """Custom timezone methods must not be invoked."""

    def utcoffset(self, dt):
        raise AssertionError(
            "Unsupported timezone method was executed."
        )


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
            tzinfo=ForbiddenTimezone(),
        ),
        datetime(
            1, 1, 1,
            tzinfo=timezone(timedelta(hours=1)),
        ),
        datetime(
            9999, 12, 31, 23, 59,
            tzinfo=timezone(timedelta(hours=-1)),
        ),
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
    ids=[f"unsafe_native_{i}" for i in range(17)],
)
def test_unsafe_native_datetime_scalar(value):
    with pytest.raises(DatetimeSafetyError):
        parse_datetime_scalar(value)


@pytest.mark.parametrize(
    "zone",
    [
        "Asia/Kolkata",
        "America/New_York",
        "Europe/London",
    ],
)
def test_named_timezone_rejected(zone):
    value = datetime(
        2026, 12, 13, 10, 30,
        tzinfo=ZoneInfo(zone),
    )

    with pytest.raises(DatetimeSafetyError):
        parse_datetime_scalar(value)


# ============================================================
# SECTION 7: CONFIGURATION VALIDATION
# ============================================================


@pytest.mark.parametrize(
    "date_format",
    [
        "",
        " ",
        "mixed",
        "ISO8601",
        "%Y",
        "%y-%m-%d",
        "%H:%M",
        "%Y-%m-%d%",
        "%Y-%m-%d-%Y",
        "%Y-%m-%d %Q",
        123,
        True,
    ],
)
@pytest.mark.parametrize(
    "value",
    [
        None,
        pd.NaT,
        date(2026, 12, 13),
        datetime(2026, 12, 13),
        "2026-12-13",
    ],
)
def test_invalid_configuration_always_rejected(
    value,
    date_format,
):
    with pytest.raises(DatetimeSafetyError):
        parse_datetime_scalar(value, date_format)


@pytest.mark.parametrize(
    "value,expected_kind",
    [
        (None, "missing"),
        (pd.NaT, "missing"),
        (date(2026, 12, 13), "date"),
        (datetime(2026, 12, 13), "datetime"),
        (pd.Timestamp("2026-12-13"), "datetime"),
        (np.datetime64("2026-12-13", "D"), "date"),
    ],
)
def test_valid_format_with_non_text_scalar(
    value,
    expected_kind,
):
    result = parse_datetime_scalar(
        value,
        "%d/%m/%Y",
    )

    assert result.kind == expected_kind

    if expected_kind == "missing":
        assert result.value is None
    else:
        assert type(result.value) is pd.Timestamp
        assert result.value.isoformat() == (
            "2026-12-13T00:00:00"
        )
