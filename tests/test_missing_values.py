
"""Tests for missing value treatment and numerical storage safety."""

import json

import numpy as np
import pandas as pd
import pytest

from app.schemas.cleaning import (
    FillMissingOperation,
    DropMissingOperation,
)

from app.tools.cleaning import (
    DataCleaningError,
    fill_missing_values,
    drop_missing_rows,
)


# ============================================================
# VALID CONSTANT IMPUTATION
# ============================================================


@pytest.mark.parametrize(
    "values, dtype, replacement, expected",
    [
        pytest.param(
            [1.0, None, 2.0],
            "float64",
            0.1,
            0.1,
            id="float64-constant",
        ),
        pytest.param(
            [1.0, None, 2.0],
            "float32",
            0.1,
            float(np.float32(0.1)),
            id="float32-rounding",
        ),
        pytest.param(
            [1.0, None, 2.0],
            "Float32",
            0.1,
            float(np.float32(0.1)),
            id="nullable-float32-rounding",
        ),
        pytest.param(
            [1, None, 2],
            "Int64",
            9007199254740993,
            9007199254740993,
            id="large-exact-integer",
        ),
        pytest.param(
            [1, None, 2],
            "Int64",
            9223372036854775807,
            9223372036854775807,
            id="maximum-int64",
        ),
        pytest.param(
            [1, None, 2],
            "UInt64",
            18446744073709551615,
            18446744073709551615,
            id="maximum-uint64",
        ),
        pytest.param(
            [1.0, None, 2.0],
            "float64",
            9007199254740992,
            9007199254740992.0,
            id="exact-integer-to-float",
        ),
        pytest.param(
            [True, None, False],
            "boolean",
            False,
            False,
            id="boolean-constant",
        ),
        pytest.param(
            ["West", None, "East"],
            "string",
            "Unknown",
            "Unknown",
            id="string-constant",
        ),
        pytest.param(
            [1.0, None, 2.0],
            "float64",
            0,
            0.0,
            id="zero-constant",
        ),
        pytest.param(
            ["A", None, "B"],
            "string",
            "",
            "",
            id="empty-string-constant",
        ),
    ],
)
def test_valid_constant_imputation(
    values,
    dtype,
    replacement,
    expected,
):
    """Valid replacements preserve dtype and source observations."""

    df = pd.DataFrame({
        "Value": pd.Series(values, dtype=dtype)
    })

    original = df.copy(deep=True)

    operation = FillMissingOperation(
        column="Value",
        strategy="constant",
        value=replacement,
    )

    cleaned, metadata = fill_missing_values(
        df,
        operation,
    )

    actual = cleaned.iloc[1]["Value"]

    if isinstance(actual, np.generic):
        actual = actual.item()

    assert actual == expected
    assert type(actual) is type(expected)

    assert cleaned["Value"].dtype == df["Value"].dtype

    assert metadata["replacement_value"] == expected

    assert (
        metadata["requested_replacement_value"]
        == replacement
    )

    assert metadata["missing_before"] == 1
    assert metadata["missing_after"] == 0
    assert metadata["values_filled"] == 1
    assert metadata["rows_before"] == 3
    assert metadata["rows_after"] == 3
    assert metadata["status"] == "completed"

    assert metadata["dtype_before"] == str(df["Value"].dtype)
    assert metadata["dtype_after"] == str(cleaned["Value"].dtype)

    assert cleaned is not df

    # Audit metadata must support strict JSON serialization.
    json.dumps(metadata, allow_nan=False)

    # Existing observations must remain unchanged.
    observed = original["Value"].notna()

    pd.testing.assert_series_equal(
        cleaned.loc[observed, "Value"],
        original.loc[observed, "Value"],
        check_exact=True,
    )

    # The original dataset must remain unchanged.
    pd.testing.assert_frame_equal(
        df,
        original,
        check_exact=True,
    )


# ============================================================
# UNSAFE CONSTANT IMPUTATION
# ============================================================


@pytest.mark.parametrize(
    "values, dtype, replacement, error_message",
    [
        pytest.param(
            [1.0, None, 2.0],
            "float32",
            1e40,
            "floating-point dtype limits",
            id="float32-overflow",
        ),
        pytest.param(
            [1.0, None, 2.0],
            "float32",
            -1e40,
            "floating-point dtype limits",
            id="negative-float32-overflow",
        ),
        pytest.param(
            [1.0, None, 2.0],
            "Float32",
            1e40,
            "floating-point dtype limits",
            id="nullable-float32-overflow",
        ),
        pytest.param(
            [1.0, None, 2.0],
            "float32",
            1e-50,
            "underflow to zero",
            id="float32-underflow",
        ),
        pytest.param(
            [1.0, None, 2.0],
            "float64",
            9007199254740993,
            "integer precision loss",
            id="float64-integer-precision-loss",
        ),
        pytest.param(
            [1.0, None, 2.0],
            "float32",
            16777217,
            "integer precision loss",
            id="float32-integer-precision-loss",
        ),
        pytest.param(
            [1, None, 2],
            "UInt8",
            256,
            "integer dtype limits",
            id="uint8-overflow",
        ),
        pytest.param(
            [1, None, 2],
            "UInt8",
            -1,
            "integer dtype limits",
            id="negative-unsigned-integer",
        ),
        pytest.param(
            [1, None, 2],
            "Int64",
            1.5,
            "Fractional replacement",
            id="fractional-integer",
        ),
        pytest.param(
            [True, None, False],
            "boolean",
            1,
            "Boolean columns require",
            id="numeric-to-boolean",
        ),
    ],
)
def test_unsafe_constant_imputation(
    values,
    dtype,
    replacement,
    error_message,
):
    """Unsafe replacements must fail without modifying the source."""

    df = pd.DataFrame({
        "Value": pd.Series(values, dtype=dtype)
    })

    original = df.copy(deep=True)

    operation = FillMissingOperation(
        column="Value",
        strategy="constant",
        value=replacement,
    )

    with pytest.raises(
        DataCleaningError,
        match=error_message,
    ):
        fill_missing_values(df, operation)

    pd.testing.assert_frame_equal(
        df,
        original,
        check_exact=True,
    )

    assert df["Value"].isna().sum() == 1


# ============================================================
# STATISTICAL IMPUTATION - SUCCESSFUL OPERATIONS
# ============================================================


@pytest.mark.parametrize(
    "values, dtype, strategy, expected",
    [
        pytest.param(
            [100.0, None, 300.0, 600.0],
            "float64",
            "mean",
            1000 / 3,
            id="standard-mean",
        ),
        pytest.param(
            [100.0, None, 300.0],
            "float64",
            "median",
            200.0,
            id="standard-median",
        ),
        pytest.param(
            [9007199254740993, None, 9007199254740993],
            "Int64",
            "mean",
            9007199254740993,
            id="exact-large-integer-mean",
        ),
        pytest.param(
            [9007199254740993, None, 9007199254740993],
            "Int64",
            "median",
            9007199254740993,
            id="exact-large-integer-median",
        ),
        pytest.param(
            [9223372036854775807, None],
            "Int64",
            "mean",
            9223372036854775807,
            id="maximum-int64-mean",
        ),
        pytest.param(
            [-9223372036854775808, None],
            "Int64",
            "mean",
            -9223372036854775808,
            id="minimum-int64-mean",
        ),
        pytest.param(
            [18446744073709551615, None],
            "UInt64",
            "median",
            18446744073709551615,
            id="maximum-uint64-median",
        ),
        pytest.param(
            [1e308, None, 1e308],
            "float64",
            "mean",
            1e308,
            id="extreme-float-mean",
        ),
        pytest.param(
            [1e308, None, 1e308],
            "float64",
            "median",
            1e308,
            id="extreme-float-median",
        ),
        pytest.param(
            [1e308, None, -1e308],
            "float64",
            "mean",
            0.0,
            id="opposite-sign-extreme-mean",
        ),
        pytest.param(
            [-10, None, -20],
            "Int64",
            "mean",
            -15,
            id="negative-integer-mean",
        ),
        pytest.param(
            [10, None, 20],
            "Int64",
            "median",
            15,
            id="even-integer-median",
        ),
        pytest.param(
            [10, None, 20, 30],
            "Int64",
            "median",
            20,
            id="odd-integer-median",
        ),
        pytest.param(
            [10.0, None, 20.0, 30.0],
            "float64",
            "median",
            20.0,
            id="odd-float-median",
        ),
        pytest.param(
            [10.0, None, 20.0],
            "Float64",
            "mean",
            15.0,
            id="nullable-float-mean",
        ),
        pytest.param(
            [1, None, 2, 2, 3],
            "Int64",
            "mode",
            2,
            id="integer-mode",
        ),
        pytest.param(
            ["West", None, "East", "West"],
            "string",
            "mode",
            "West",
            id="string-mode",
        ),
        pytest.param(
            [True, None, False, True],
            "boolean",
            "mode",
            True,
            id="boolean-mode",
        ),
        pytest.param(
            ["A", None, "B", "A"],
            "category",
            "mode",
            "A",
            id="categorical-mode",
        ),
        pytest.param(
            [2.5, None, 2.5, 3.5],
            "float64",
            "mode",
            2.5,
            id="floating-point-mode",
        ),
    ],
)
def test_statistical_imputation(
    values,
    dtype,
    strategy,
    expected,
):
    """Statistical imputation must preserve numerical accuracy."""

    df = pd.DataFrame({
        "Value": pd.Series(values, dtype=dtype)
    })

    original = df.copy(deep=True)

    operation = FillMissingOperation(
        column="Value",
        strategy=strategy,
    )

    cleaned, metadata = fill_missing_values(
        df,
        operation,
    )

    actual = cleaned["Value"].iloc[1]

    if isinstance(actual, np.generic):
        actual = actual.item()

    assert actual == expected
    assert type(actual) is type(expected)

    assert metadata["replacement_value"] == expected

    assert (
        metadata["requested_replacement_value"]
        == expected
    )

    assert metadata["strategy"] == strategy
    assert metadata["missing_before"] == 1
    assert metadata["missing_after"] == 0
    assert metadata["values_filled"] == 1
    assert metadata["status"] == "completed"

    assert cleaned["Value"].dtype == original["Value"].dtype

    assert len(cleaned) == len(original)

    pd.testing.assert_index_equal(
        cleaned.index,
        original.index,
    )

    observed_mask = original["Value"].notna()

    pd.testing.assert_series_equal(
        cleaned.loc[observed_mask, "Value"],
        original.loc[observed_mask, "Value"],
        check_exact=True,
    )

    pd.testing.assert_frame_equal(
        df,
        original,
        check_exact=True,
    )

    json.dumps(metadata, allow_nan=False)


# ============================================================
# STATISTICAL IMPUTATION - INVALID OPERATIONS
# ============================================================


@pytest.mark.parametrize(
    "values, dtype, strategy, error_message",
    [
        pytest.param(
            [1, None, 2],
            "Int64",
            "mean",
            "Fractional replacement",
            id="fractional-integer-mean",
        ),
        pytest.param(
            [1, None, 2],
            "Int64",
            "median",
            "Fractional replacement",
            id="fractional-integer-median",
        ),
        pytest.param(
            [-1, None, -2],
            "Int64",
            "mean",
            "Fractional replacement",
            id="negative-fractional-mean",
        ),
        pytest.param(
            [None, None],
            "float64",
            "mean",
            "entirely missing column",
            id="all-missing-mean",
        ),
        pytest.param(
            [None, None],
            "Float64",
            "median",
            "entirely missing column",
            id="all-missing-median",
        ),
        pytest.param(
            [None, None],
            "string",
            "mode",
            "entirely missing column",
            id="all-missing-mode",
        ),
        pytest.param(
            ["A", None, "B"],
            "string",
            "mean",
            "real numerical column",
            id="string-mean",
        ),
        pytest.param(
            ["A", None, "B"],
            "string",
            "median",
            "real numerical column",
            id="string-median",
        ),
        pytest.param(
            [True, None, False],
            "boolean",
            "mean",
            "real numerical column",
            id="boolean-mean",
        ),
        pytest.param(
            [True, None, False],
            "boolean",
            "median",
            "real numerical column",
            id="boolean-median",
        ),
        pytest.param(
            [1.0, None, np.inf],
            "float64",
            "mean",
            "non-finite",
            id="positive-infinity-mean",
        ),
        pytest.param(
            [1.0, None, -np.inf],
            "float64",
            "median",
            "non-finite",
            id="negative-infinity-median",
        ),
        pytest.param(
            ["A", None, "B"],
            "string",
            "mode",
            "ambiguous",
            id="tied-string-mode",
        ),
        pytest.param(
            [1, None, 2],
            "Int64",
            "mode",
            "ambiguous",
            id="tied-integer-mode",
        ),
        pytest.param(
            [True, None, False],
            "boolean",
            "mode",
            "ambiguous",
            id="tied-boolean-mode",
        ),
    ],
)
def test_invalid_statistical_imputation(
    values,
    dtype,
    strategy,
    error_message,
):
    """Invalid statistical strategies must fail safely."""

    df = pd.DataFrame({
        "Value": pd.Series(values, dtype=dtype)
    })

    original = df.copy(deep=True)

    operation = FillMissingOperation(
        column="Value",
        strategy=strategy,
    )

    with pytest.raises(
        DataCleaningError,
        match=error_message,
    ):
        fill_missing_values(df, operation)

    pd.testing.assert_frame_equal(
        df,
        original,
        check_exact=True,
    )


# ============================================================
# MISSING ROW REMOVAL - ANY / ALL
# ============================================================


@pytest.mark.parametrize(
    "how, expected_indices, removed, missing_after",
    [
        pytest.param(
            "any",
            [0],
            3,
            0,
            id="drop-any-missing",
        ),
        pytest.param(
            "all",
            [0, 1, 2],
            1,
            2,
            id="drop-all-missing",
        ),
    ],
)
def test_drop_missing_rows_strategies(
    how,
    expected_indices,
    removed,
    missing_after,
):
    df = pd.DataFrame({
        "Sales": [100.0, None, 300.0, None],
        "Profit": [10.0, 20.0, None, None],
    })

    original = df.copy(deep=True)

    operation = DropMissingOperation(
        subset=("Sales", "Profit"),
        how=how,
    )

    cleaned, metadata = drop_missing_rows(
        df,
        operation,
    )

    expected = original.loc[expected_indices]

    pd.testing.assert_frame_equal(
        cleaned,
        expected,
        check_exact=True,
    )

    assert metadata["rows_before"] == 4
    assert metadata["rows_after"] == len(expected)
    assert metadata["rows_removed"] == removed

    assert (
        metadata["removal_percentage"]
        == removed / 4 * 100
    )

    assert metadata["missing_before"] == 4
    assert metadata["missing_after"] == missing_after
    assert metadata["status"] == "completed"
    assert metadata["how"] == how
    assert metadata["subset"] == ["Sales", "Profit"]

    pd.testing.assert_frame_equal(
        df,
        original,
        check_exact=True,
    )

    json.dumps(metadata, allow_nan=False)


def test_drop_missing_single_column():
    """Missing values outside the subset must be ignored."""

    df = pd.DataFrame({
        "Sales": [100.0, None, 300.0],
        "Profit": [None, 20.0, 30.0],
    })

    original = df.copy(deep=True)

    cleaned, metadata = drop_missing_rows(
        df,
        DropMissingOperation(
            subset=("Sales",),
            how="any",
        ),
    )

    pd.testing.assert_frame_equal(
        cleaned,
        original.iloc[[0, 2]],
        check_exact=True,
    )

    assert cleaned["Profit"].isna().sum() == 1
    assert metadata["rows_removed"] == 1
    assert metadata["missing_after"] == 0

    pd.testing.assert_frame_equal(
        df,
        original,
        check_exact=True,
    )


def test_drop_missing_duplicate_indices():
    """Duplicate index labels must not remove unrelated rows."""

    df = pd.DataFrame(
        {"Sales": [100.0, None, 300.0]},
        index=[5, 5, 5],
    )

    original = df.copy(deep=True)

    cleaned, metadata = drop_missing_rows(
        df,
        DropMissingOperation(
            subset=("Sales",),
        ),
    )

    pd.testing.assert_frame_equal(
        cleaned,
        original.iloc[[0, 2]],
        check_exact=True,
    )

    assert cleaned.index.tolist() == [5, 5]
    assert metadata["rows_removed"] == 1

    pd.testing.assert_frame_equal(
        df,
        original,
        check_exact=True,
    )


def test_drop_missing_preserves_valid_falsy_values():
    """Zero, False and empty strings are not null values."""

    df = pd.DataFrame({
        "Value": pd.Series(
            [0, False, "", None],
            dtype="object",
        )
    })

    original = df.copy(deep=True)

    cleaned, metadata = drop_missing_rows(
        df,
        DropMissingOperation(
            subset=("Value",),
        ),
    )

    pd.testing.assert_frame_equal(
        cleaned,
        original.iloc[:3],
        check_exact=True,
    )

    assert len(cleaned) == 3
    assert type(cleaned["Value"].iloc[0]) is int
    assert type(cleaned["Value"].iloc[1]) is bool
    assert type(cleaned["Value"].iloc[2]) is str

    assert metadata["rows_removed"] == 1

    pd.testing.assert_frame_equal(
        df,
        original,
        check_exact=True,
    )


def test_drop_missing_no_change():
    """No matching rows should return an independent copy."""

    df = pd.DataFrame({
        "Sales": [100, 200, 300]
    })

    original = df.copy(deep=True)

    cleaned, metadata = drop_missing_rows(
        df,
        DropMissingOperation(
            subset=("Sales",),
        ),
    )

    assert cleaned is not df
    assert metadata["status"] == "no_change"
    assert metadata["rows_removed"] == 0
    assert metadata["removal_percentage"] == 0.0
    assert metadata["rows_before"] == 3
    assert metadata["rows_after"] == 3
    assert metadata["missing_before"] == 0
    assert metadata["missing_after"] == 0

    pd.testing.assert_frame_equal(
        cleaned,
        original,
        check_exact=True,
    )

    cleaned.iloc[0, 0] = 999

    pd.testing.assert_frame_equal(
        df,
        original,
        check_exact=True,
    )


def test_drop_missing_unknown_column():
    df = pd.DataFrame({
        "Sales": [100.0, None]
    })

    original = df.copy(deep=True)

    with pytest.raises(
        DataCleaningError,
        match="Column does not exist",
    ):
        drop_missing_rows(
            df,
            DropMissingOperation(
                subset=("Revenue",),
            ),
        )

    pd.testing.assert_frame_equal(
        df,
        original,
        check_exact=True,
    )


@pytest.mark.parametrize("how", ["any", "all"])
def test_drop_missing_rejects_empty_result(how):
    df = pd.DataFrame({
        "Sales": [None, None],
        "Profit": [None, None],
    })

    original = df.copy(deep=True)

    with pytest.raises(
        DataCleaningError,
        match="remove every row",
    ):
        drop_missing_rows(
            df,
            DropMissingOperation(
                subset=("Sales", "Profit"),
                how=how,
            ),
        )

    pd.testing.assert_frame_equal(
        df,
        original,
        check_exact=True,
    )


def test_drop_missing_preserves_dtypes():
    df = pd.DataFrame({
        "Quantity": pd.Series(
            [1, None, 3],
            dtype="Int64",
        ),
        "Region": pd.Series(
            ["West", "East", "North"],
            dtype="category",
        ),
        "Active": pd.Series(
            [True, False, None],
            dtype="boolean",
        ),
        "Date": pd.to_datetime([
            "2026-01-01",
            "2026-01-02",
            "2026-01-03",
        ]),
    })

    original = df.copy(deep=True)

    cleaned, metadata = drop_missing_rows(
        df,
        DropMissingOperation(
            subset=("Quantity",),
        ),
    )

    assert cleaned.dtypes.equals(original.dtypes)

    pd.testing.assert_frame_equal(
        cleaned,
        original.iloc[[0, 2]],
        check_exact=True,
    )

    assert metadata["rows_removed"] == 1

    pd.testing.assert_frame_equal(
        df,
        original,
        check_exact=True,
    )


# ============================================================
# ADVANCED IMPUTATION EDGE CASES
# ============================================================


def test_fill_missing_no_change():
    df = pd.DataFrame({
        "Sales": [100, 200, 300]
    })

    original = df.copy(deep=True)

    cleaned, metadata = fill_missing_values(
        df,
        FillMissingOperation(
            column="Sales",
            strategy="mean",
        ),
    )

    assert cleaned is not df
    assert metadata["status"] == "no_change"
    assert metadata["values_filled"] == 0
    assert metadata["missing_before"] == 0
    assert metadata["missing_after"] == 0
    assert metadata["replacement_value"] is None
    assert metadata["requested_replacement_value"] is None

    pd.testing.assert_frame_equal(
        cleaned,
        original,
        check_exact=True,
    )

    cleaned.iloc[0, 0] = 999

    pd.testing.assert_frame_equal(
        df,
        original,
        check_exact=True,
    )


def test_fill_missing_unknown_column():
    df = pd.DataFrame({
        "Sales": [100.0, None]
    })

    original = df.copy(deep=True)

    with pytest.raises(
        DataCleaningError,
        match="Column does not exist",
    ):
        fill_missing_values(
            df,
            FillMissingOperation(
                column="Revenue",
                strategy="mean",
            ),
        )

    pd.testing.assert_frame_equal(
        df,
        original,
        check_exact=True,
    )


def test_fill_missing_wrong_operation_type():
    df = pd.DataFrame({
        "Sales": [100.0, None]
    })

    with pytest.raises(
        DataCleaningError,
        match="Expected a FillMissingOperation",
    ):
        fill_missing_values(
            df,
            DropMissingOperation(
                subset=("Sales",),
            ),
        )


def test_drop_missing_wrong_operation_type():
    df = pd.DataFrame({
        "Sales": [100.0, None]
    })

    with pytest.raises(
        DataCleaningError,
        match="Expected a DropMissingOperation",
    ):
        drop_missing_rows(
            df,
            FillMissingOperation(
                column="Sales",
                strategy="mean",
            ),
        )


def test_fill_missing_duplicate_indices():
    df = pd.DataFrame(
        {"Sales": [100.0, None, 300.0, None]},
        index=[5, 5, 8, 8],
    )

    original = df.copy(deep=True)

    cleaned, metadata = fill_missing_values(
        df,
        FillMissingOperation(
            column="Sales",
            strategy="mean",
        ),
    )

    assert cleaned["Sales"].tolist() == [
        100.0, 200.0, 300.0, 200.0
    ]

    assert cleaned.index.tolist() == [5, 5, 8, 8]
    assert metadata["values_filled"] == 2

    pd.testing.assert_frame_equal(
        df,
        original,
        check_exact=True,
    )


def test_fill_missing_multiple_columns_preserved():
    df = pd.DataFrame({
        "Sales": [100.0, None, 300.0],
        "Profit": [10.0, None, 30.0],
        "Region": ["West", "East", None],
    })

    original = df.copy(deep=True)

    cleaned, metadata = fill_missing_values(
        df,
        FillMissingOperation(
            column="Sales",
            strategy="median",
        ),
    )

    assert cleaned["Sales"].tolist() == [
        100.0, 200.0, 300.0
    ]

    pd.testing.assert_frame_equal(
        cleaned[["Profit", "Region"]],
        original[["Profit", "Region"]],
        check_exact=True,
    )

    assert metadata["values_filled"] == 1

    pd.testing.assert_frame_equal(
        df,
        original,
        check_exact=True,
    )


@pytest.mark.parametrize(
    "dtype, replacement",
    [
        ("Int64", 0),
        ("Float64", 0.0),
        ("string", "Unknown"),
        ("boolean", False),
    ],
)
def test_constant_imputation_entirely_missing_column(
    dtype,
    replacement,
):
    df = pd.DataFrame({
        "Value": pd.Series(
            [None, None, None],
            dtype=dtype,
        )
    })

    original = df.copy(deep=True)

    cleaned, metadata = fill_missing_values(
        df,
        FillMissingOperation(
            column="Value",
            strategy="constant",
            value=replacement,
        ),
    )

    assert cleaned["Value"].tolist() == [
        replacement,
        replacement,
        replacement,
    ]

    assert cleaned["Value"].dtype == original["Value"].dtype
    assert metadata["values_filled"] == 3
    assert metadata["missing_after"] == 0

    json.dumps(metadata, allow_nan=False)

    pd.testing.assert_frame_equal(
        df,
        original,
        check_exact=True,
    )


def test_fill_missing_datetime_mode():
    df = pd.DataFrame({
        "Date": pd.to_datetime([
            "2026-01-01",
            None,
            "2026-01-01",
            "2026-01-02",
        ])
    })

    original = df.copy(deep=True)

    cleaned, metadata = fill_missing_values(
        df,
        FillMissingOperation(
            column="Date",
            strategy="mode",
        ),
    )

    expected = pd.Timestamp("2026-01-01")

    assert cleaned["Date"].iloc[1] == expected
    assert cleaned["Date"].dtype == original["Date"].dtype

    assert (
        metadata["replacement_value"]
        == expected.isoformat()
    )

    json.dumps(metadata, allow_nan=False)

    pd.testing.assert_frame_equal(
        df,
        original,
        check_exact=True,
    )


def test_fill_missing_timedelta_mode():
    df = pd.DataFrame({
        "Duration": pd.to_timedelta([
            "1 day",
            None,
            "1 day",
            "2 days",
        ])
    })

    original = df.copy(deep=True)

    cleaned, metadata = fill_missing_values(
        df,
        FillMissingOperation(
            column="Duration",
            strategy="mode",
        ),
    )

    expected = pd.Timedelta(days=1)

    assert cleaned["Duration"].iloc[1] == expected

    assert (
        metadata["replacement_value"]
        == expected.isoformat()
    )

    assert (
        cleaned["Duration"].dtype
        == original["Duration"].dtype
    )

    json.dumps(metadata, allow_nan=False)

    pd.testing.assert_frame_equal(
        df,
        original,
        check_exact=True,
    )


def test_fill_missing_existing_category():
    df = pd.DataFrame({
        "Region": pd.Series(
            ["West", None, "East"],
            dtype="category",
        )
    })

    original = df.copy(deep=True)

    cleaned, metadata = fill_missing_values(
        df,
        FillMissingOperation(
            column="Region",
            strategy="constant",
            value="West",
        ),
    )

    assert cleaned["Region"].iloc[1] == "West"

    assert (
        cleaned["Region"].dtype
        == original["Region"].dtype
    )

    assert metadata["values_filled"] == 1

    pd.testing.assert_frame_equal(
        df,
        original,
        check_exact=True,
    )


def test_fill_missing_unknown_category():
    df = pd.DataFrame({
        "Region": pd.Series(
            ["West", None, "East"],
            dtype="category",
        )
    })

    original = df.copy(deep=True)

    with pytest.raises(DataCleaningError):
        fill_missing_values(
            df,
            FillMissingOperation(
                column="Region",
                strategy="constant",
                value="Unknown",
            ),
        )

    pd.testing.assert_frame_equal(
        df,
        original,
        check_exact=True,
    )


def test_fill_missing_string_into_numeric():
    df = pd.DataFrame({
        "Sales": [100.0, None, 300.0]
    })

    original = df.copy(deep=True)

    with pytest.raises(
        DataCleaningError,
        match="Numerical columns require",
    ):
        fill_missing_values(
            df,
            FillMissingOperation(
                column="Sales",
                strategy="constant",
                value="Unknown",
            ),
        )

    pd.testing.assert_frame_equal(
        df,
        original,
        check_exact=True,
    )


def test_fill_missing_infinite_mode():
    df = pd.DataFrame({
        "Value": [np.inf, None, np.inf, 10.0]
    })

    original = df.copy(deep=True)

    with pytest.raises(DataCleaningError):
        fill_missing_values(
            df,
            FillMissingOperation(
                column="Value",
                strategy="mode",
            ),
        )

    pd.testing.assert_frame_equal(
        df,
        original,
        check_exact=True,
    )


# ============================================================
# DEFENSIVE OPERATION VALIDATION
# ============================================================


@pytest.mark.parametrize(
    "subset, how, error_message",
    [
        pytest.param(
            (),
            "any",
            "At least one target column",
            id="empty-subset",
        ),
        pytest.param(
            ("Sales", "Sales"),
            "any",
            "Duplicate target columns",
            id="duplicate-subset",
        ),
        pytest.param(
            ("Sales",),
            "invalid",
            "Unsupported removal strategy",
            id="invalid-removal-strategy",
        ),
    ],
)
def test_drop_missing_bypassed_schema_validation(
    subset,
    how,
    error_message,
):
    df = pd.DataFrame({
        "Sales": [100.0, None, 300.0]
    })

    original = df.copy(deep=True)

    # Intentionally bypass Pydantic validation.
    operation = DropMissingOperation.model_construct(
        subset=subset,
        how=how,
    )

    with pytest.raises(
        DataCleaningError,
        match=error_message,
    ):
        drop_missing_rows(df, operation)

    pd.testing.assert_frame_equal(
        df,
        original,
        check_exact=True,
    )


def test_fill_missing_unsupported_strategy():
    df = pd.DataFrame({
        "Sales": [100.0, None, 300.0]
    })

    original = df.copy(deep=True)

    operation = FillMissingOperation.model_construct(
        column="Sales",
        strategy="unsupported",
    )

    with pytest.raises(
        DataCleaningError,
        match="Unsupported missing value strategy",
    ):
        fill_missing_values(df, operation)

    pd.testing.assert_frame_equal(
        df,
        original,
        check_exact=True,
    )


# ============================================================
# DATASET INTEGRATION TESTS
# ============================================================


def test_dirty_sales_median_imputation_integration():
    from pathlib import Path

    from app.tools.ingestion import load_dataset
    from app.tools.profiling import profile_dataset
    from app.tools.cleaning import normalize_columns

    dataset_path = (
        Path(__file__).resolve().parents[1]
        / "data"
        / "samples"
        / "dirty_sales.csv"
    )

    raw_df = load_dataset(dataset_path)

    original = raw_df.copy(deep=True)

    normalized_df, mapping = normalize_columns(raw_df)

    normalized_original = normalized_df.copy(deep=True)

    before_profile = profile_dataset(normalized_df)

    cleaned_df, metadata = fill_missing_values(
        normalized_df,
        FillMissingOperation(
            column="sales",
            strategy="median",
        ),
    )

    after_profile = profile_dataset(cleaned_df)

    assert mapping["Sales"] == "sales"

    assert before_profile["dataset_summary"]["rows"] == 8
    assert before_profile["data_quality"]["missing_cells"] == 12

    assert after_profile["dataset_summary"]["rows"] == 8
    assert after_profile["data_quality"]["missing_cells"] == 10

    assert metadata["replacement_value"] == 15000.0
    assert metadata["values_filled"] == 2

    assert cleaned_df["sales"].isna().sum() == 0
    assert cleaned_df["sales"].sum() == 167000.0

    assert (
        after_profile["data_quality"]["duplicate_rows"]
        == before_profile["data_quality"]["duplicate_rows"]
    )

    pd.testing.assert_frame_equal(
        raw_df,
        original,
        check_exact=True,
    )

    pd.testing.assert_frame_equal(
        normalized_df,
        normalized_original,
        check_exact=True,
    )

    json.dumps(metadata, allow_nan=False)
    json.dumps(after_profile, allow_nan=False)


def test_dirty_sales_row_removal_integration():
    from pathlib import Path

    from app.tools.ingestion import load_dataset
    from app.tools.profiling import profile_dataset
    from app.tools.cleaning import normalize_columns

    dataset_path = (
        Path(__file__).resolve().parents[1]
        / "data"
        / "samples"
        / "dirty_sales.csv"
    )

    raw_df = load_dataset(dataset_path)

    original = raw_df.copy(deep=True)

    normalized_df, _ = normalize_columns(raw_df)

    normalized_original = normalized_df.copy(deep=True)

    cleaned_df, metadata = drop_missing_rows(
        normalized_df,
        DropMissingOperation(
            subset=("sales",),
            how="any",
        ),
    )

    profile = profile_dataset(cleaned_df)

    assert metadata["rows_before"] == 8
    assert metadata["rows_after"] == 6
    assert metadata["rows_removed"] == 2
    assert metadata["removal_percentage"] == 25.0

    assert profile["dataset_summary"]["rows"] == 6
    assert profile["data_quality"]["missing_cells"] == 8

    assert cleaned_df["sales"].isna().sum() == 0
    assert cleaned_df["sales"].sum() == 137000.0

    assert cleaned_df.index.tolist() == [
        0, 1, 2, 5, 6, 7
    ]

    pd.testing.assert_frame_equal(
        raw_df,
        original,
        check_exact=True,
    )

    pd.testing.assert_frame_equal(
        normalized_df,
        normalized_original,
        check_exact=True,
    )

    json.dumps(metadata, allow_nan=False)
    json.dumps(profile, allow_nan=False)
