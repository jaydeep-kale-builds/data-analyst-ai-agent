
"""Tests for strict datetime format validation."""

import re

import pytest

from app.tools.datetime_conversion import (
    CompiledDatetimeFormat,
    DatetimeSafetyError,
    validate_datetime_format,
)


def test_default_format():
    """None selects the default strict ISO grammar."""

    assert validate_datetime_format(None) is None


@pytest.mark.parametrize(
    "date_format",
    [
        "%Y-%m-%d",
        "%d/%m/%Y",
        "%m/%d/%Y",
        "%Y%m%d",
        "%Y.%m.%d",
        "%Y-%m-%d %H",
        "%Y-%m-%d %H:%M",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%dT%H:%M:%S.%f",
        "%Y-%m-%dT%H:%M:%S%z",
        "%Y-%m-%dT%H:%M:%S.%f%z",
        "%Y-%m-%d%%",
    ],
)
def test_valid_datetime_formats(date_format):
    compiled = validate_datetime_format(date_format)

    assert isinstance(compiled, CompiledDatetimeFormat)
    assert compiled.source_format == date_format
    assert isinstance(compiled.pattern, re.Pattern)

    assert {"Y", "m", "d"} <= set(compiled.directives)


@pytest.mark.parametrize(
    "date_format",
    [
        "",
        " ",
        "mixed",
        "ISO8601",
        "%Y",
        "%Y-%m",
        "%m-%d",
        "%y-%m-%d",
        "%H:%M",
        "%Y-%m-%d%",
        "%Y-%m-%d-%Y",
        "%Y-%m-%d-%m",
        "%Y-%m-%d-%d",
        "%Y-%m-%d %Q",
        "%Y-%m-%d %B",
        "%Y-%m-%d %b",
        "%Y-%m-%d %Z",
        "%Y-%m-%d %I",
        "%Y-%m-%d %p",
        "%Y-%m-%d %M",
        "%Y-%m-%d %S",
        "%Y-%m-%d %f",
        "%Y-%m-%d %z",
        "%Y-%m-%d %H:%S",
        "%Y-%m-%d %H:%M.%f",
        "%Y-%m-%d %H%z",
        " %Y-%m-%d",
        "%Y-%m-%d ",
        "%Y-%m-%d\n",
        "%Y-%m-%d\t",
        "%Y-%m-%d\x00",
        "%Y-%m-%d" + "x" * 300,
    ],
)
def test_invalid_datetime_formats(date_format):
    with pytest.raises(DatetimeSafetyError):
        validate_datetime_format(date_format)


@pytest.mark.parametrize(
    "date_format",
    [
        True,
        False,
        123,
        1.5,
        [],
        {},
        (),
        b"%Y-%m-%d",
    ],
)
def test_invalid_format_types(date_format):
    with pytest.raises(DatetimeSafetyError):
        validate_datetime_format(date_format)


@pytest.mark.parametrize(
    "date_format,has_time,has_fraction,has_timezone",
    [
        ("%Y-%m-%d", False, False, False),
        ("%Y-%m-%d %H", True, False, False),
        ("%Y-%m-%d %H:%M", True, False, False),
        ("%Y-%m-%d %H:%M:%S", True, False, False),
        ("%Y-%m-%d %H:%M:%S.%f", True, True, False),
        ("%Y-%m-%d %H:%M%z", True, False, True),
        ("%Y-%m-%d %H:%M:%S.%f%z", True, True, True),
    ],
)
def test_compiled_format_metadata(
    date_format,
    has_time,
    has_fraction,
    has_timezone,
):
    compiled = validate_datetime_format(date_format)

    assert compiled.has_time is has_time
    assert compiled.has_fraction is has_fraction
    assert compiled.has_timezone is has_timezone


@pytest.mark.parametrize(
    "date_format,text",
    [
        ("%Y-%m-%d", "2026-12-13"),
        ("%d/%m/%Y", "13/12/2026"),
        ("%m/%d/%Y", "12/13/2026"),
        ("%Y%m%d", "20261213"),
        ("%Y.%m.%d", "2026.12.13"),
        ("%Y-%m-%d %H", "2026-12-13 10"),
        ("%Y-%m-%d %H:%M", "2026-12-13 10:30"),
        ("%Y-%m-%d%%", "2026-12-13%"),
    ],
)
def test_compiled_pattern_matches(date_format, text):
    compiled = validate_datetime_format(date_format)

    assert compiled.pattern.fullmatch(text) is not None


@pytest.mark.parametrize(
    "text",
    [
        "2026-1-01",
        "2026-01-1",
        "26-01-01",
        "2026/01/01",
        "2026-01",
        "2026",
        "2026-01-01extra",
        "extra2026-01-01",
    ],
)
def test_compiled_pattern_rejects_invalid_shape(text):
    compiled = validate_datetime_format("%Y-%m-%d")

    assert compiled.pattern.fullmatch(text) is None
