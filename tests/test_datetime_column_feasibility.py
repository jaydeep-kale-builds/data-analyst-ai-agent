"""Permanent tests for datetime column feasibility analysis."""

from dataclasses import FrozenInstanceError
from datetime import date, datetime

import numpy as np
import pandas as pd
import pytest

from app.tools.datetime_conversion import (
    DatetimeColumnAnalysis,
    DatetimeParsingError,
    DatetimeSafetyError,
    analyze_datetime_column,
    native_datetime_epoch_nanoseconds,
)


def make_dataframe(values):
    """Preserve scalar representations and duplicate index labels."""

    df = pd.DataFrame({
        "Date": pd.Series(values, dtype=object),
        "Sales": list(range(len(values))),
    })

    df.index = [i // 2 for i in range(len(df))]

    return df


def assert_analysis_integrity(result):
    """Verify fundamental analysis invariants."""

    assert type(result) is DatetimeColumnAnalysis

    assert result.total_count == (
        result.original_missing_count
        + result.valid_count
        + result.invalid_count
    )

    assert result.valid_count == (
        result.date_count
        + result.datetime_count
    )

    assert result.valid_count == (
        result.naive_count
        + result.aware_count
    )

    assert len(result.parsed_values) == (
        result.total_count
    )

    assert len(result.coerced_positions) == (
        result.invalid_count
    )

    assert result.projected_missing_count == (
        result.original_missing_count
        + result.invalid_count
    )

    missing_positions = {
        position
        for position, parsed in enumerate(
            result.parsed_values
        )
        if parsed.kind == "missing"
    }

    assert len(missing_positions) == (
        result.projected_missing_count
    )

    assert set(result.coerced_positions).issubset(
        missing_positions
    )

    assert result.coerced_positions == tuple(
        sorted(set(result.coerced_positions))
    )

    assert result.valid_count > 0

    observed_count = (
        result.total_count
        - result.original_missing_count
    )

    expected_percentage = (
        result.valid_count
        / observed_count
        * 100
    )

    assert result.conversion_percentage == pytest.approx(
        expected_percentage,
        abs=0.005,
    )


@pytest.mark.parametrize(
    "values,date_count,datetime_count",
    [
        (
            ["2026-12-01", "2026-12-02"],
            2,
            0,
        ),
        (
            [
                "2026-12-01T10:30:00",
                "2026-12-02T11:45:00",
            ],
            0,
            2,
        ),
        (
            [
                "2026-12-01",
                "2026-12-02T11:45:00",
            ],
            1,
            1,
        ),
        (
            [
                date(2026, 12, 1),
                datetime(2026, 12, 2, 10, 30),
                pd.Timestamp("2026-12-03"),
                np.datetime64("2026-12-04", "D"),
            ],
            2,
            2,
        ),
        (
            ["0001-01-01", "9999-12-31"],
            2,
            0,
        ),
        (
            ["1500-01-01", "2500-01-01"],
            2,
            0,
        ),
        (
            [
                "1970-01-01T00:00:00.000000001",
                "1969-12-31T23:59:59.999999999",
            ],
            0,
            2,
        ),
    ],
)
@pytest.mark.parametrize("errors", ["raise", "coerce"])
def test_valid_column_analysis(
    values,
    date_count,
    datetime_count,
    errors,
):
    df = make_dataframe(values)
    before = df.copy(deep=True)

    result = analyze_datetime_column(
        df,
        "Date",
        errors=errors,
    )

    assert result.column == "Date"
    assert result.source_dtype == "object"
    assert result.errors == errors
    assert result.utc is False

    assert result.valid_count == len(values)
    assert result.date_count == date_count
    assert result.datetime_count == datetime_count

    assert result.naive_count == len(values)
    assert result.aware_count == 0
    assert result.timezone_offsets == ()

    assert result.original_missing_count == 0
    assert result.invalid_count == 0
    assert result.coerced_positions == ()

    assert result.conversion_percentage == 100.0

    assert_analysis_integrity(result)

    pd.testing.assert_frame_equal(
        df,
        before,
        check_exact=True,
    )


@pytest.mark.parametrize(
    "missing",
    [
        None,
        pd.NA,
        pd.NaT,
        float("nan"),
        np.float32("nan"),
        np.float64("nan"),
        np.datetime64("NaT"),
        np.datetime64("NaT", "ns"),
    ],
)
@pytest.mark.parametrize("errors", ["raise", "coerce"])
def test_original_missing_preservation(missing, errors):
    df = make_dataframe([
        missing,
        "2026-12-01",
        missing,
    ])

    before = df.copy(deep=True)

    result = analyze_datetime_column(
        df,
        "Date",
        errors=errors,
    )

    assert result.original_missing_count == 2
    assert result.valid_count == 1
    assert result.invalid_count == 0
    assert result.coerced_positions == ()

    for position in (0, 2):
        parsed = result.parsed_values[position]

        assert parsed.kind == "missing"
        assert parsed.value is None

    assert result.conversion_percentage == 100.0

    assert_analysis_integrity(result)

    pd.testing.assert_frame_equal(
        df,
        before,
        check_exact=True,
    )


@pytest.mark.parametrize(
    "invalid",
    [
        "invalid_date",
        "bad_date",
        "",
        "   ",
        "2026-02-30",
        "2025-02-29",
        "2026-13-01",
        "2026-04-31",
    ],
)
def test_ordinary_parsing_failure_is_coercible(invalid):
    df = make_dataframe([
        "2026-12-01",
        invalid,
        None,
        "2026-12-02",
    ])

    before = df.copy(deep=True)

    result = analyze_datetime_column(
        df,
        "Date",
        errors="coerce",
    )

    assert result.valid_count == 2
    assert result.original_missing_count == 1
    assert result.invalid_count == 1
    assert result.coerced_positions == (1,)
    assert result.projected_missing_count == 2

    assert result.parsed_values[1].kind == "missing"
    assert result.parsed_values[1].value is None

    assert_analysis_integrity(result)

    pd.testing.assert_frame_equal(
        df,
        before,
        check_exact=True,
    )


@pytest.mark.parametrize(
    "invalid",
    [
        "invalid_date",
        "bad_date",
        "",
        "   ",
        "2026-02-30",
        "2025-02-29",
        "2026-13-01",
        "2026-04-31",
    ],
)
def test_raise_policy_rejects_parsing_failure(invalid):
    df = make_dataframe([
        "2026-12-01",
        invalid,
    ])

    before = df.copy(deep=True)

    with pytest.raises(
        DatetimeParsingError,
        match="row position 1",
    ):
        analyze_datetime_column(
            df,
            "Date",
            errors="raise",
        )

    pd.testing.assert_frame_equal(
        df,
        before,
        check_exact=True,
    )


@pytest.mark.parametrize(
    "unsafe",
    [
        True,
        False,
        1765621800,
        1.5,
        float("inf"),
        float("-inf"),
        complex(1, 2),
        np.timedelta64(1, "D"),
        ["2026-12-01"],
        {"date": "2026-12-01"},
        "01/02/2026",
        "2026-12",
        "2026",
        "10:30:00",
        "2026-12-01T10:30:45.1234567891",
        "2026-12-01T10:30:00-00:00",
    ],
)
@pytest.mark.parametrize("errors", ["raise", "coerce"])
def test_hard_safety_violations_are_never_coerced(
    unsafe,
    errors,
):
    df = make_dataframe([
        "2026-12-01",
        unsafe,
    ])

    before = df.copy(deep=True)

    with pytest.raises(
        DatetimeSafetyError,
        match="row position 1",
    ):
        analyze_datetime_column(
            df,
            "Date",
            errors=errors,
        )

    pd.testing.assert_frame_equal(
        df,
        before,
        check_exact=True,
    )


@pytest.mark.parametrize(
    "values",
    [
        [None],
        [pd.NA, pd.NaT],
        [None, float("nan"), np.datetime64("NaT")],
    ],
)
@pytest.mark.parametrize("errors", ["raise", "coerce"])
def test_all_missing_column_is_rejected(values, errors):
    df = make_dataframe(values)
    before = df.copy(deep=True)

    with pytest.raises(DatetimeSafetyError):
        analyze_datetime_column(
            df,
            "Date",
            errors=errors,
        )

    pd.testing.assert_frame_equal(
        df,
        before,
        check_exact=True,
    )


@pytest.mark.parametrize(
    "values",
    [
        ["invalid_date"],
        ["invalid_date", "bad_date"],
        [None, "invalid_date"],
        ["2026-02-30", pd.NA],
    ],
)
def test_coercion_cannot_remove_all_valid_observations(
    values,
):
    df = make_dataframe(values)
    before = df.copy(deep=True)

    with pytest.raises(
        DatetimeSafetyError,
        match="no valid observations",
    ):
        analyze_datetime_column(
            df,
            "Date",
            errors="coerce",
        )

    pd.testing.assert_frame_equal(
        df,
        before,
        check_exact=True,
    )


@pytest.mark.parametrize(
    "date_format,values",
    [
        (
            "%d/%m/%Y",
            ["31/12/2026", "01/01/2027"],
        ),
        (
            "%m/%d/%Y",
            ["12/31/2026", "01/01/2027"],
        ),
        (
            "%Y%m%d",
            ["20261231", "20270101"],
        ),
        (
            "%Y-%m-%d %H:%M:%S",
            [
                "2026-12-31 10:30:00",
                "2027-01-01 11:45:00",
            ],
        ),
    ],
)
@pytest.mark.parametrize("errors", ["raise", "coerce"])
def test_explicit_datetime_formats(
    date_format,
    values,
    errors,
):
    df = make_dataframe(values)
    before = df.copy(deep=True)

    result = analyze_datetime_column(
        df,
        "Date",
        date_format=date_format,
        errors=errors,
    )

    assert result.date_format == date_format
    assert result.valid_count == 2
    assert result.invalid_count == 0

    assert result.parsed_values[0].value.year == 2026
    assert result.parsed_values[0].value.month == 12
    assert result.parsed_values[0].value.day == 31

    assert result.parsed_values[1].value.year == 2027
    assert result.parsed_values[1].value.month == 1
    assert result.parsed_values[1].value.day == 1

    assert_analysis_integrity(result)

    pd.testing.assert_frame_equal(
        df,
        before,
        check_exact=True,
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"errors": "ignore"},
        {"errors": None},
        {"errors": True},
        {"utc": 1},
        {"utc": None},
        {"utc": "True"},
        {"date_format": ""},
        {"date_format": "%Y"},
        {"date_format": "%y-%m-%d"},
        {"date_format": "mixed"},
        {"date_format": "ISO8601"},
        {"date_format": "%Y-%m-%d %H:%M:%S UTC"},
    ],
)
def test_invalid_configuration(kwargs):
    df = make_dataframe(["2026-12-01"])
    before = df.copy(deep=True)

    with pytest.raises(DatetimeSafetyError):
        analyze_datetime_column(
            df,
            "Date",
            **kwargs,
        )

    pd.testing.assert_frame_equal(
        df,
        before,
        check_exact=True,
    )


@pytest.mark.parametrize(
    "column",
    [
        "",
        " ",
        "Unknown",
        None,
        123,
        True,
    ],
)
def test_invalid_target_column(column):
    df = make_dataframe(["2026-12-01"])

    with pytest.raises(DatetimeSafetyError):
        analyze_datetime_column(df, column)


@pytest.mark.parametrize(
    "df",
    [
        None,
        [],
        {},
        pd.Series(["2026-12-01"]),
        pd.DataFrame(),
        pd.DataFrame({"Date": []}),
        pd.DataFrame(
            [["2026-12-01", "2026-12-02"]],
            columns=["Date", "Date"],
        ),
        pd.DataFrame(
            [["2026-12-01"]],
            columns=pd.MultiIndex.from_tuples([
                ("Date", "Value"),
            ]),
        ),
    ],
)
def test_invalid_dataframe(df):
    with pytest.raises(DatetimeSafetyError):
        analyze_datetime_column(df, "Date")


def test_analysis_model_is_immutable():
    df = make_dataframe(["2026-12-01"])

    result = analyze_datetime_column(df, "Date")

    with pytest.raises(FrozenInstanceError):
        result.valid_count = 100


def test_analysis_evidence_uses_immutable_containers():
    df = make_dataframe([
        "2026-12-01",
        "invalid_date",
    ])

    result = analyze_datetime_column(
        df,
        "Date",
        errors="coerce",
    )

    assert type(result.parsed_values) is tuple
    assert type(result.coerced_positions) is tuple
    assert type(result.timezone_offsets) is tuple


def test_multiple_coercions_with_duplicate_index_labels():
    df = make_dataframe([
        "invalid_date",
        "2026-12-01",
        "bad_date",
        None,
        "2026-12-02",
        "2026-02-30",
    ])

    before = df.copy(deep=True)

    result = analyze_datetime_column(
        df,
        "Date",
        errors="coerce",
    )

    assert result.total_count == 6
    assert result.valid_count == 2
    assert result.original_missing_count == 1
    assert result.invalid_count == 3

    assert result.coerced_positions == (0, 2, 5)
    assert result.projected_missing_count == 4
    assert result.conversion_percentage == 40.0

    assert_analysis_integrity(result)

    pd.testing.assert_frame_equal(
        df,
        before,
        check_exact=True,
    )


@pytest.mark.parametrize(
    "value,expected_epoch",
    [
        ("1970-01-01T00:00:00", 0),
        ("1970-01-01T00:00:01", 1_000_000_000),
        ("1969-12-31T23:59:59", -1_000_000_000),
        ("1970-01-01T00:00:00.000000001", 1),
        ("1969-12-31T23:59:59.999999999", -1),
        ("1970-01-01T00:00:00.123456789", 123456789),
    ],
)
def test_exact_naive_epoch_preservation(
    value,
    expected_epoch,
):
    df = make_dataframe([value])
    before = df.copy(deep=True)

    result = analyze_datetime_column(df, "Date")

    epoch, offset = native_datetime_epoch_nanoseconds(
        result.parsed_values[0].value
    )

    assert epoch == expected_epoch
    assert offset is None

    pd.testing.assert_frame_equal(
        df,
        before,
        check_exact=True,
    )
