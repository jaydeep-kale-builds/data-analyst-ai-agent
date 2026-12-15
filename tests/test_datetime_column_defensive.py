"""Defensive tests for datetime column feasibility analysis."""

from datetime import datetime

import numpy as np
import pandas as pd
import pytest

import app.tools.datetime_conversion as conversion

from app.tools.datetime_conversion import (
    DatetimeColumnAnalysis,
    DatetimeSafetyError,
    ParsedDatetimeValue,
    analyze_datetime_column,
    validate_datetime_column,
)


def make_dataframe():
    """Create a controlled source DataFrame."""

    return pd.DataFrame({
        "Date": pd.Series(
            [
                "2026-12-01",
                "2026-12-02",
            ],
            dtype=object,
        ),
        "Sales": [100, 200],
    })


# ==========================================================
# GROUP 1: DEFENSIVE MODEL PROPERTIES
# ==========================================================


def test_conversion_percentage_without_observations():
    """Verify the model's division-by-zero protection."""

    result = DatetimeColumnAnalysis(
        column="Date",
        source_dtype="object",
        date_format=None,
        errors="raise",
        utc=False,
        parsed_values=(
            ParsedDatetimeValue("missing", None),
            ParsedDatetimeValue("missing", None),
        ),
        coerced_positions=(),
        total_count=2,
        original_missing_count=2,
        valid_count=0,
        invalid_count=0,
        date_count=0,
        datetime_count=0,
        naive_count=0,
        aware_count=0,
        timezone_offsets=(),
    )

    assert result.non_missing_count == 0
    assert result.projected_missing_count == 2

    assert result.conversion_percentage == 0.0
    assert type(result.conversion_percentage) is float


# ==========================================================
# GROUP 2: NON-STRING DATAFRAME COLUMN NAMES
# ==========================================================


@pytest.mark.parametrize(
    "invalid_name",
    [
        123,
        1.5,
        None,
        ("Sales", "Amount"),
    ],
    ids=[
        "integer-label",
        "float-label",
        "none-label",
        "tuple-label",
    ],
)
@pytest.mark.parametrize("errors", ["raise", "coerce"])
def test_non_string_dataframe_column_names(
    invalid_name,
    errors,
):
    df = make_dataframe()

    df.columns = pd.Index(
        ["Date", invalid_name],
        dtype=object,
        tupleize_cols=False,
    )

    before = df.copy(deep=True)

    with pytest.raises(
        DatetimeSafetyError,
        match="DataFrame column names must be strings",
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


# ==========================================================
# GROUP 3: INVALID COLUMN SELECTION RESULT
# ==========================================================


class InvalidSelectionDataFrame(pd.DataFrame):
    """Simulate a DataFrame with an invalid selection result."""

    def __getitem__(self, key):
        if isinstance(key, str) and key == "Date":
            return ["unexpected", "result"]

        return super().__getitem__(key)


@pytest.mark.parametrize("errors", ["raise", "coerce"])
def test_target_selection_must_return_series(errors):
    df = InvalidSelectionDataFrame(
        make_dataframe()
    )

    before = pd.DataFrame(df).copy(deep=True)

    with pytest.raises(
        DatetimeSafetyError,
        match="Target column must resolve to a pandas Series",
    ):
        validate_datetime_column(
            df,
            "Date",
            errors=errors,
        )

    pd.testing.assert_frame_equal(
        pd.DataFrame(df),
        before,
        check_exact=True,
    )


# ==========================================================
# GROUP 4: MALFORMED PARSER EVIDENCE
# ==========================================================


@pytest.mark.parametrize(
    "corrupted_result,expected_message",
    [
        (
            None,
            "Unexpected datetime parser result",
        ),
        (
            {"kind": "missing", "value": None},
            "Unexpected datetime parser result",
        ),
        (
            ("missing", None),
            "Unexpected datetime parser result",
        ),
        (
            ParsedDatetimeValue(
                "missing",
                pd.Timestamp("2026-12-01"),
            ),
            "Missing datetime result contains a value",
        ),
        (
            ParsedDatetimeValue(
                "unsupported",
                pd.Timestamp("2026-12-01"),
            ),
            "Unsupported parsed datetime classification",
        ),
        (
            ParsedDatetimeValue(
                "date",
                None,
            ),
            "Valid datetime result must contain",
        ),
        (
            ParsedDatetimeValue(
                "datetime",
                datetime(2026, 12, 1),
            ),
            "Valid datetime result must contain",
        ),
        (
            ParsedDatetimeValue(
                "datetime",
                pd.NaT,
            ),
            "Valid datetime result must contain",
        ),
    ],
    ids=[
        "none-result",
        "dictionary-result",
        "tuple-result",
        "missing-with-timestamp",
        "unsupported-kind",
        "date-without-value",
        "native-datetime-instead-of-timestamp",
        "nat-instead-of-timestamp",
    ],
)
@pytest.mark.parametrize("errors", ["raise", "coerce"])
def test_corrupted_parser_evidence_is_rejected(
    monkeypatch,
    corrupted_result,
    expected_message,
    errors,
):
    df = make_dataframe()
    before = df.copy(deep=True)

    original_parser = conversion.parse_datetime_scalar

    calls = []

    def corrupted_parser(
        value,
        date_format=None,
    ):
        calls.append(value)

        # Allow the first observation to be parsed normally.
        if len(calls) == 1:
            return original_parser(
                value,
                date_format=date_format,
            )

        # Inject corrupted evidence at the second observation.
        return corrupted_result

    monkeypatch.setattr(
        conversion,
        "parse_datetime_scalar",
        corrupted_parser,
    )

    with pytest.raises(
        DatetimeSafetyError,
        match=expected_message,
    ):
        analyze_datetime_column(
            df,
            "Date",
            errors=errors,
        )

    assert calls == [
        "2026-12-01",
        "2026-12-02",
    ]

    pd.testing.assert_frame_equal(
        df,
        before,
        check_exact=True,
    )


# ==========================================================
# GROUP 5: OBSERVATION CONSERVATION
# ==========================================================


class InconsistentLengthSeries(pd.Series):
    """Simulate inconsistent length and iteration evidence."""

    def __len__(self):
        return self.reported_length

    def __iter__(self):
        return iter((
            "2026-12-01",
            "2026-12-02",
        ))


@pytest.mark.parametrize(
    "reported_length",
    [1, 3],
    ids=[
        "underreported-length",
        "overreported-length",
    ],
)
@pytest.mark.parametrize("errors", ["raise", "coerce"])
def test_observation_conservation_failure(
    monkeypatch,
    reported_length,
    errors,
):
    df = make_dataframe()
    before = df.copy(deep=True)

    inconsistent_series = InconsistentLengthSeries(
        [
            "2026-12-01",
            "2026-12-02",
        ],
        dtype=object,
    )

    object.__setattr__(
        inconsistent_series,
        "reported_length",
        reported_length,
    )

    def inconsistent_column_validator(
        *args,
        **kwargs,
    ):
        return inconsistent_series

    monkeypatch.setattr(
        conversion,
        "validate_datetime_column",
        inconsistent_column_validator,
    )

    with pytest.raises(
        DatetimeSafetyError,
        match="Datetime observation conservation failed",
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
