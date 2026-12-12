"""Tests for exact numeric scalar parsing."""

from dataclasses import FrozenInstanceError
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from app.tools.numeric_conversion import (
    MAX_NUMERIC_TEXT_LENGTH,
    NumericConversionError,
    NumericParsingError,
    NumericSafetyError,
    ParsedNumericValue,
    parse_numeric_scalar,
    parse_numeric_text,
)


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("100", 100),
        ("-100", -100),
        ("+100", 100),
        ("0", 0),
        ("-0", 0),
        ("  100  ", 100),
        ("9007199254740993", 9007199254740993),
        (str(-(2**63)), -(2**63)),
        (str(2**63 - 1), 2**63 - 1),
        (str(2**64 - 1), 2**64 - 1),
        (str(2**64), 2**64),
        (123, 123),
        (np.int64(123), 123),
        (np.uint64(2**64 - 1), 2**64 - 1),
    ],
)
def test_exact_integer_parsing(raw, expected):
    result = parse_numeric_scalar(raw)

    assert result.kind == "integer"
    assert type(result.value) is int
    assert result.value == expected


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("0.1", Decimal("0.1")),
        ("100.50", Decimal("100.50")),
        ("-25.75", Decimal("-25.75")),
        (".75", Decimal(".75")),
        ("10.", Decimal("10.")),
        ("+0.25", Decimal("+0.25")),
        ("9007199254740993.25",
         Decimal("9007199254740993.25")),
        (Decimal("0.1"), Decimal("0.1")),
        (Decimal("-0.00"), Decimal("-0.00")),
    ],
)
def test_exact_decimal_parsing(raw, expected):
    result = parse_numeric_scalar(raw)

    assert result.kind == "decimal"
    assert type(result.value) is Decimal
    assert result.value.as_tuple() == expected.as_tuple()


@pytest.mark.parametrize(
    "raw",
    [
        "1e3",
        "2.5e2",
        "1e-3",
        "1e308",
        "1e309",
        "1e-300",
        "1e-400",
        "-1E+10",
    ],
)
def test_scientific_notation_parsing(raw):
    result = parse_numeric_scalar(raw)

    assert result.kind == "scientific"
    assert type(result.value) is Decimal
    assert result.value.as_tuple() == Decimal(raw).as_tuple()


@pytest.mark.parametrize(
    "raw",
    [
        0.0,
        -0.0,
        100.5,
        -25.75,
        np.float32(0.1),
        np.float64(0.1),
    ],
)
def test_native_float_parsing(raw):
    result = parse_numeric_scalar(raw)

    assert result.kind == "float"
    assert type(result.value) is float
    assert result.value.hex() == float(raw).hex()


@pytest.mark.parametrize(
    "raw",
    [
        None,
        pd.NA,
        pd.NaT,
        float("nan"),
        np.float32("nan"),
        np.float64("nan"),
        np.datetime64("NaT"),
        np.timedelta64("NaT"),
    ],
)
def test_missing_value_parsing(raw):
    result = parse_numeric_scalar(raw)

    assert result.kind == "missing"
    assert result.value is None


@pytest.mark.parametrize(
    "raw",
    [
        "",
        " ",
        "invalid",
        "N/A",
        "1,000",
        "$500",
        "10%",
        "1_000",
        "0xFF",
        "1.2.3",
        "1e",
        "1e+",
        "--100",
        "1 000",
        "123abc",
        "1/2",
        "１２３",
    ],
)
def test_invalid_numeric_text(raw):
    with pytest.raises(NumericParsingError):
        parse_numeric_scalar(raw)


@pytest.mark.parametrize(
    "raw",
    [
        "000123",
        "001234",
        "-001",
        "+001",
        "00",
        "01.25",
        "01e3",
    ],
)
def test_leading_zero_protection(raw):
    with pytest.raises(
        NumericSafetyError,
        match="Leading-zero",
    ):
        parse_numeric_scalar(raw)


@pytest.mark.parametrize(
    "raw",
    [
        "inf",
        "-inf",
        "+Infinity",
        "NaN",
        "sNaN",
        float("inf"),
        float("-inf"),
        np.float64("inf"),
        Decimal("Infinity"),
        Decimal("-Infinity"),
        Decimal("NaN"),
        Decimal("sNaN"),
    ],
)
def test_non_finite_value_protection(raw):
    with pytest.raises(NumericSafetyError):
        parse_numeric_scalar(raw)


@pytest.mark.parametrize(
    "raw",
    [
        True,
        False,
        np.bool_(True),
        1 + 2j,
        np.complex128(1 + 2j),
        complex(float("nan"), 0),
        [1, 2],
        {"value": 100},
        (1, 2),
        np.array([1, 2]),
        pd.Series([1, 2]),
        pd.Timestamp("2026-01-01"),
        pd.Timedelta(days=1),
        np.datetime64("2026-01-01"),
        np.timedelta64(1, "D"),
        b"100",
    ],
)
def test_unsupported_scalar_protection(raw):
    with pytest.raises(NumericSafetyError):
        parse_numeric_scalar(raw)


def test_numeric_text_length_boundary():
    raw = "9" * MAX_NUMERIC_TEXT_LENGTH

    result = parse_numeric_text(raw)

    assert result.kind == "integer"
    assert result.value == int(raw)


def test_numeric_text_length_limit():
    raw = "9" * (MAX_NUMERIC_TEXT_LENGTH + 1)

    with pytest.raises(
        NumericSafetyError,
        match="supported length",
    ):
        parse_numeric_text(raw)


def test_invalid_text_function_argument():
    with pytest.raises(NumericSafetyError):
        parse_numeric_text(123)


def test_parsed_result_is_frozen():
    result = ParsedNumericValue(
        kind="integer",
        value=100,
    )

    with pytest.raises(FrozenInstanceError):
        result.value = 200


def test_exception_hierarchy():
    assert issubclass(
        NumericParsingError,
        NumericConversionError,
    )

    assert issubclass(
        NumericSafetyError,
        NumericConversionError,
    )


def test_decimal_exponent_range_protection():
    raw = "1e" + "9" * 100

    with pytest.raises(NumericSafetyError):
        parse_numeric_text(raw)
