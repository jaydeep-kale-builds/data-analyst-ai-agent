
"""Tests for strict datetime text parsing."""

import pandas as pd
import pytest

from app.tools.datetime_conversion import (
    DatetimeParsingError,
    DatetimeSafetyError,
    ParsedDatetimeValue,
    parse_datetime_text,
)


@pytest.mark.parametrize(
    "text,date_format,expected,kind",
    [
        (
            "2026-12-13", None,
            "2026-12-13T00:00:00", "date",
        ),
        (
            "2000-02-29", None,
            "2000-02-29T00:00:00", "date",
        ),
        (
            "1500-01-01", None,
            "1500-01-01T00:00:00", "date",
        ),
        (
            "2500-01-01", None,
            "2500-01-01T00:00:00", "date",
        ),
        (
            "0001-01-01", None,
            "0001-01-01T00:00:00", "date",
        ),
        (
            "9999-12-31", None,
            "9999-12-31T00:00:00", "date",
        ),
        (
            " 2026-12-13 ", None,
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
            "2026-12-13T10:30:45.123456", None,
            "2026-12-13T10:30:45.123456", "datetime",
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
            "2026-12-13 10", "%Y-%m-%d %H",
            "2026-12-13T10:00:00", "datetime",
        ),
        (
            "2026-12-13%", "%Y-%m-%d%%",
            "2026-12-13T00:00:00", "date",
        ),
        (
            "1677-09-21T00:12:43.145224193", None,
            "1677-09-21T00:12:43.145224193", "datetime",
        ),
        (
            "2262-04-11T23:47:16.854775807", None,
            "2262-04-11T23:47:16.854775807", "datetime",
        ),
    ],
)
def test_valid_datetime_text(
    text,
    date_format,
    expected,
    kind,
):
    result = parse_datetime_text(text, date_format)

    assert isinstance(result, ParsedDatetimeValue)
    assert result.kind == kind
    assert type(result.value) is pd.Timestamp
    assert result.value.isoformat() == expected


@pytest.mark.parametrize(
    "text,date_format",
    [
        ("", None),
        (" ", None),
        ("unknown", None),
        ("NaT", None),
        ("N/A", None),
        ("today", None),
        ("tomorrow", None),
        ("2026-02-30", None),
        ("1900-02-29", None),
        ("2026-13-01", None),
        ("2026-00-01", None),
        ("2026-12-32", None),
        ("2026-12-13T24:00:00", None),
        ("2026-12-13T10:60:00", None),
        ("2026-12-13T10:30:60", None),
        ("2026-12-13", "%d/%m/%Y"),
    ],
)
def test_ordinary_datetime_parsing_errors(
    text,
    date_format,
):
    with pytest.raises(DatetimeParsingError):
        parse_datetime_text(text, date_format)


@pytest.mark.parametrize(
    "text",
    [
        "2026",
        "2026-12",
        "12-13",
        "01/02/2026",
        "20261213",
        "1765621800",
        "10:30",
        "10:30:45",
        "2026-12-13T10:30:45.1234567890",
        "2026-12-13T10:30:45+24:00",
        "2026-12-13T10:30:45+05:60",
        "2026-12-13T10:30:45-00:00",
        "2026-12-\x0013",
        "2026-12-\n13",
        "x" * 1025,
        "1677-09-21T00:12:43.145224192",
        "2262-04-11T23:47:16.854775808",
        "1500-01-01T00:00:00.000000001",
        "2500-01-01T00:00:00.000000001",
        "2262-04-12T05:17:16.854775807+05:30",
        "1677-09-20T20:12:43.145224193-04:00",
    ],
)
def test_unsafe_datetime_text(text):
    with pytest.raises(DatetimeSafetyError):
        parse_datetime_text(text)


@pytest.mark.parametrize(
    "value",
    [
        None,
        True,
        123,
        1.5,
        [],
        {},
        pd.NaT,
        b"2026-12-13",
    ],
)
def test_text_parser_rejects_non_text(value):
    with pytest.raises(DatetimeSafetyError):
        parse_datetime_text(value)


@pytest.mark.parametrize(
    "text,expected_epoch",
    [
        ("1970-01-01T00:00:00.000000001", 1),
        ("1969-12-31T23:59:59.999999999", -1),
        ("1970-01-01T05:30:00.000000001+05:30", 1),
        ("1969-12-31T20:00:00.000000001-04:00", 1),
        (
            "1677-09-21T00:12:43.145224193",
            -(2 ** 63) + 1,
        ),
        (
            "2262-04-11T23:47:16.854775807",
            (2 ** 63) - 1,
        ),
    ],
)
def test_exact_nanosecond_epoch(text, expected_epoch):
    result = parse_datetime_text(text)

    assert result.value.value == expected_epoch


@pytest.mark.parametrize(
    "text,expected_minutes",
    [
        ("2026-12-13T10:30:00Z", 0),
        ("2026-12-13T10:30:00+05:30", 330),
        ("2026-12-13T10:30:00+05:45", 345),
        ("2026-12-13T10:30:00-04:00", -240),
        ("2026-12-13T10:30:00+00:01", 1),
        ("2026-12-13T10:30:00-00:01", -1),
    ],
)
def test_timezone_offset_preservation(
    text,
    expected_minutes,
):
    result = parse_datetime_text(text)

    offset = result.value.utcoffset()

    assert offset is not None
    assert offset.total_seconds() == expected_minutes * 60
