"""Cross-type consistency and source preservation tests."""

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from app.tools.datetime_conversion import (
    ParsedDatetimeValue,
    parse_datetime_scalar,
)

from tests.test_datetime_integrity import (
    expected_epoch_nanoseconds,
    actual_epoch_nanoseconds,
    assert_epoch_integrity,
)


def temporal_signature(result):
    """Capture temporal information independently of storage unit."""

    assert type(result) is ParsedDatetimeValue

    if result.kind == "missing":
        assert result.value is None
        return ("missing",)

    value = result.value

    assert type(value) is pd.Timestamp

    return (
        result.kind,
        actual_epoch_nanoseconds(value),
        value.year,
        value.month,
        value.day,
        value.hour,
        value.minute,
        value.second,
        value.microsecond,
        value.nanosecond,
        value.utcoffset(),
        value.fold,
    )


def source_signature(value):
    """Capture observable properties of the original scalar."""

    if type(value) is np.datetime64:
        return (
            type(value),
            str(value.dtype),
            int(value.astype("int64")),
        )

    if type(value) is pd.Timestamp:
        return (
            type(value),
            value.unit,
            actual_epoch_nanoseconds(value),
            value.isoformat(),
            value.fold,
        )

    if type(value) is datetime:
        return (
            type(value),
            value.isoformat(),
            value.tzinfo,
            value.fold,
        )

    return (
        type(value),
        repr(value),
    )


def assert_equivalent_inputs(
    inputs,
    expected_epoch,
    expected_offset=None,
):
    """Verify temporal equivalence and source preservation."""

    signatures = []

    for value in inputs:
        before = source_signature(value)

        result = assert_epoch_integrity(
            value,
            expected_epoch,
        )

        assert result.kind == "datetime"

        assert result.value.utcoffset() == (
            expected_offset
        )

        signatures.append(
            temporal_signature(result)
        )

        assert source_signature(value) == before

    assert signatures

    assert all(
        signature == signatures[0]
        for signature in signatures
    )


# ============================================================
# 1. Naive cross-type datetime equivalence
# 9 parametrized cases, 36 representations
# ============================================================


@pytest.mark.parametrize(
    "base",
    [
        datetime(1970, 1, 1),
        datetime(1969, 12, 31, 23, 59, 59),
        datetime(2000, 2, 29, 12, 30, 45),
        datetime(2026, 1, 15, 12, 30, 45),
        datetime(2026, 1, 15, 12, 30, 45, 123456),
        datetime(1500, 1, 1, 12, 30, 45),
        datetime(2500, 1, 1, 12, 30, 45),
        datetime(1, 1, 1),
        datetime(9999, 12, 31, 23, 59, 59),
    ],
)
def test_naive_cross_type_consistency(base):
    expected = expected_epoch_nanoseconds(base)

    inputs = [
        base.isoformat(),
        base,
        pd.Timestamp(base),
        np.datetime64(base, "us"),
    ]

    assert_equivalent_inputs(
        inputs,
        expected,
    )


# ============================================================
# 2. Fixed-offset cross-type equivalence
# 8 parametrized cases, 24 representations
# ============================================================


@pytest.mark.parametrize(
    "minutes",
    [
        0,
        330,
        -240,
        345,
        840,
        -720,
        1439,
        -1439,
    ],
)
def test_fixed_offset_cross_type_consistency(minutes):
    offset = timedelta(minutes=minutes)

    base = datetime(
        2026,
        1,
        15,
        12,
        30,
        45,
        123456,
        tzinfo=timezone(offset),
    )

    expected = expected_epoch_nanoseconds(base)

    inputs = [
        base.isoformat(),
        base,
        pd.Timestamp(base),
    ]

    assert_equivalent_inputs(
        inputs,
        expected,
        expected_offset=offset,
    )


# ============================================================
# 3. Exact nanosecond cross-type equivalence
# 4 parametrized cases, 12 representations
# ============================================================


@pytest.mark.parametrize(
    "base,fraction",
    [
        (
            datetime(1970, 1, 1),
            1,
        ),
        (
            datetime(1969, 12, 31, 23, 59, 59),
            999999999,
        ),
        (
            datetime(2026, 1, 15, 12, 30, 45),
            123456789,
        ),
        (
            datetime(2026, 1, 15, 12, 30, 45),
            999999999,
        ),
    ],
)
def test_nanosecond_cross_type_consistency(
    base,
    fraction,
):
    text = (
        base.isoformat()
        + f".{fraction:09d}"
    )

    expected = expected_epoch_nanoseconds(
        base,
        additional_nanoseconds=fraction,
    )

    inputs = [
        text,
        pd.Timestamp(expected, unit="ns"),
        np.datetime64(expected, "ns"),
    ]

    assert_equivalent_inputs(
        inputs,
        expected,
    )


# ============================================================
# 4. Repeated parsing consistency
# 12 parametrized cases, 60 repetitions
# ============================================================


@pytest.mark.parametrize(
    "value",
    [
        "2026-01-15T12:30:45",
        "2026-01-15T12:30:45.123456789",
        "2026-01-15T12:30:45+05:30",
        "1500-01-01T00:00:00",
        datetime(2026, 1, 15),
        pd.Timestamp("2026-01-15"),
        np.datetime64("2026-01-15", "D"),
        None,
        pd.NA,
        pd.NaT,
        float("nan"),
        np.datetime64("NaT", "ns"),
    ],
)
def test_repeated_parsing_consistency(value):
    before = source_signature(value)

    reference = temporal_signature(
        parse_datetime_scalar(value)
    )

    assert source_signature(value) == before

    for _ in range(5):
        actual = temporal_signature(
            parse_datetime_scalar(value)
        )

        assert actual == reference
        assert source_signature(value) == before


# ============================================================
# 5. Timestamp round-trip consistency
# 11 parametrized cases
# ============================================================


@pytest.mark.parametrize(
    "value",
    [
        "1970-01-01T00:00:00",
        "1969-12-31T23:59:59.999999999",
        "2026-01-15T12:30:45.123456789",
        "2026-01-15T12:30:45+05:30",
        "2026-01-15T12:30:45-04:00",
        "1500-01-01T00:00:00",
        "2500-01-01T00:00:00",
        "0001-01-01T00:00:00Z",
        "9999-12-31T23:59:59Z",
        "1677-09-21T00:12:43.145224193",
        "2262-04-11T23:47:16.854775807",
    ],
)
def test_timestamp_roundtrip_consistency(value):
    first = parse_datetime_scalar(value)

    assert first.kind == "datetime"
    assert type(first.value) is pd.Timestamp

    before = source_signature(first.value)

    second = parse_datetime_scalar(
        first.value
    )

    assert temporal_signature(first) == (
        temporal_signature(second)
    )

    assert source_signature(first.value) == before
