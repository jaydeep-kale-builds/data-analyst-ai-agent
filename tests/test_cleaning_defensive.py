"""Defensive validation and fault-injection tests."""

import numpy as np
import pandas as pd
import pytest

from pandas.testing import assert_frame_equal

from app.schemas.cleaning import FillMissingOperation
from app.tools import cleaning
from app.tools.cleaning import DataCleaningError


# ==========================================================
# 1. NUMERICAL HELPER VALIDATION
# ==========================================================


def test_integer_replacement_empty_column():

    series = pd.Series([], dtype="Int64")

    with pytest.raises(
        DataCleaningError,
        match="empty column"
    ):
        cleaning.calculate_integer_replacement(
            series,
            "mean"
        )


def test_integer_replacement_invalid_strategy():

    series = pd.Series([10, 20], dtype="Int64")

    with pytest.raises(
        DataCleaningError,
        match="Unsupported numerical strategy"
    ):
        cleaning.calculate_integer_replacement(
            series,
            "invalid"
        )


def test_float_replacement_invalid_strategy():

    series = pd.Series([10.0, 20.0])

    with pytest.raises(
        DataCleaningError,
        match="Unsupported numerical strategy"
    ):
        cleaning.calculate_float_replacement(
            series,
            "invalid"
        )


def test_float_replacement_non_finite_result(monkeypatch):

    series = pd.Series([10.0, 20.0])

    monkeypatch.setattr(
        cleaning.statistics,
        "mean",
        lambda values: float("inf")
    )

    with pytest.raises(
        DataCleaningError,
        match="Calculated replacement is not finite"
    ):
        cleaning.calculate_float_replacement(
            series,
            "mean"
        )


# ==========================================================
# 2. REPLACEMENT VALIDATION
# ==========================================================


@pytest.mark.parametrize(
    "value",
    [
        [1, 2],
        {"value": 10},
        (1, 2),
        np.array([1, 2]),
    ],
    ids=[
        "list",
        "dictionary",
        "tuple",
        "numpy-array",
    ]
)
def test_reject_non_scalar_replacement(value):

    series = pd.Series([10.0, None])

    with pytest.raises(
        DataCleaningError,
        match="scalar value"
    ):
        cleaning.validate_fill_value(
            series,
            value
        )


@pytest.mark.parametrize(
    "value",
    [
        None,
        pd.NA,
        np.nan,
        pd.NaT,
    ],
    ids=[
        "none",
        "pandas-na",
        "numpy-nan",
        "pandas-nat",
    ]
)
def test_reject_missing_replacement(value):

    series = pd.Series([10.0, None])

    with pytest.raises(
        DataCleaningError,
        match="cannot be a missing value"
    ):
        cleaning.validate_fill_value(
            series,
            value
        )


def test_integral_float_replacement():

    series = pd.Series(
        [10, None],
        dtype="Int64"
    )

    result = cleaning.prepare_storage_value(
        series,
        20.0
    )

    assert type(result) is int
    assert result == 20


def test_reject_complex_storage_dtype():

    series = pd.Series(
        [1 + 2j, np.nan],
        dtype="complex128"
    )

    with pytest.raises(
        DataCleaningError,
        match="Complex numerical columns"
    ):
        cleaning.prepare_storage_value(
            series,
            10
        )


def test_reject_unrepresentable_large_integer():

    series = pd.Series(
        [10.0, None],
        dtype="float64"
    )

    with pytest.raises(
        DataCleaningError,
        match="cannot be safely represented"
    ):
        cleaning.prepare_storage_value(
            series,
            10 ** 400
        )


# ==========================================================
# 3. AUDIT SERIALIZATION VALIDATION
# ==========================================================


@pytest.mark.parametrize(
    "value",
    [
        float("inf"),
        float("-inf"),
        float("nan"),
    ],
    ids=[
        "positive-infinity",
        "negative-infinity",
        "nan",
    ]
)
def test_reject_non_finite_audit_value(value):

    with pytest.raises(
        DataCleaningError,
        match="Audit replacement must be finite"
    ):
        cleaning.serialize_replacement(value)


@pytest.mark.parametrize(
    "value",
    [
        [1, 2],
        {"value": 10},
        1 + 2j,
        object(),
    ],
    ids=[
        "list",
        "dictionary",
        "complex",
        "arbitrary-object",
    ]
)
def test_reject_unsupported_audit_value(value):

    with pytest.raises(
        DataCleaningError,
        match="Unsupported replacement type"
    ):
        cleaning.serialize_replacement(value)


# ==========================================================
# 4. STORED VALUE INTEGRITY
# ==========================================================


def test_stored_validation_without_missing_positions():

    original = pd.Series([10, 20])
    filled = original.copy()

    with pytest.raises(
        DataCleaningError,
        match="No inserted replacement values"
    ):
        cleaning.validate_stored_replacement(
            original,
            filled,
            30
        )


def test_stored_validation_type_mismatch():

    original = pd.Series(
        [10, None],
        dtype="object"
    )

    filled = pd.Series(
        [10, 20.0],
        dtype="object"
    )

    with pytest.raises(
        DataCleaningError,
        match="Stored replacement type differs"
    ):
        cleaning.validate_stored_replacement(
            original,
            filled,
            20
        )


def test_stored_validation_value_mismatch():

    original = pd.Series(
        [10, None],
        dtype="Int64"
    )

    filled = pd.Series(
        [10, 30],
        dtype="Int64"
    )

    with pytest.raises(
        DataCleaningError,
        match="Stored replacement differs"
    ):
        cleaning.validate_stored_replacement(
            original,
            filled,
            20
        )


def test_stored_validation_inconsistent_values():

    original = pd.Series(
        [10, None, None],
        dtype="Int64"
    )

    filled = pd.Series(
        [10, 20, 30],
        dtype="Int64"
    )

    with pytest.raises(
        DataCleaningError,
        match="Inserted replacement values are inconsistent"
    ):
        cleaning.validate_stored_replacement(
            original,
            filled,
            20
        )


# ==========================================================
# 5. CALCULATION FAILURE INJECTION
# ==========================================================


def test_numerical_calculation_failure(monkeypatch):

    df = pd.DataFrame({
        "Sales": [100.0, None, 300.0]
    })

    original = df.copy(deep=True)

    operation = FillMissingOperation(
        column="Sales",
        strategy="mean"
    )

    def broken_calculation(*args, **kwargs):
        raise OverflowError("Simulated numerical failure")

    monkeypatch.setattr(
        cleaning,
        "calculate_float_replacement",
        broken_calculation
    )

    with pytest.raises(
        DataCleaningError,
        match="Unable to calculate numerical replacement"
    ) as error:

        cleaning.fill_missing_values(
            df,
            operation
        )

    assert isinstance(
        error.value.__cause__,
        OverflowError
    )

    assert_frame_equal(df, original)


def test_mode_calculation_failure(monkeypatch):

    df = pd.DataFrame({
        "Region": ["West", None, "West"]
    })

    original = df.copy(deep=True)

    operation = FillMissingOperation(
        column="Region",
        strategy="mode"
    )

    def broken_mode(*args, **kwargs):
        raise TypeError("Simulated mode failure")

    monkeypatch.setattr(
        pd.Series,
        "mode",
        broken_mode
    )

    with pytest.raises(
        DataCleaningError,
        match="Unable to calculate column mode"
    ) as error:

        cleaning.fill_missing_values(
            df,
            operation
        )

    assert isinstance(
        error.value.__cause__,
        TypeError
    )

    assert_frame_equal(df, original)


def test_empty_mode_result(monkeypatch):

    df = pd.DataFrame({
        "Region": ["West", None, "West"]
    })

    original = df.copy(deep=True)

    operation = FillMissingOperation(
        column="Region",
        strategy="mode"
    )

    monkeypatch.setattr(
        pd.Series,
        "mode",
        lambda self: pd.Series([], dtype=self.dtype)
    )

    with pytest.raises(
        DataCleaningError,
        match="No mode is available"
    ):
        cleaning.fill_missing_values(
            df,
            operation
        )

    assert_frame_equal(df, original)


# ==========================================================
# 6. IMPUTATION POSTCONDITION TESTS
# ==========================================================


@pytest.mark.parametrize(
    "failure, expected_error",
    [
        (
            "dtype_changed",
            "Imputation would change the column data type"
        ),
        (
            "missing_remaining",
            "did not fill all targeted missing values"
        ),
        (
            "observations_changed",
            "Imputation unexpectedly modified"
        ),
    ]
)
def test_imputation_integrity_failure(
    monkeypatch,
    failure,
    expected_error
):

    df = pd.DataFrame({
        "Sales": [100.0, None, 300.0]
    })

    original = df.copy(deep=True)

    operation = FillMissingOperation(
        column="Sales",
        strategy="constant",
        value=200.0
    )

    original_fillna = pd.Series.fillna

    def corrupted_fillna(self, *args, **kwargs):

        if failure == "missing_remaining":
            return self.copy(deep=True)

        result = original_fillna(
            self,
            *args,
            **kwargs
        )

        if failure == "dtype_changed":
            return result.astype("object")

        if failure == "observations_changed":
            result.iloc[0] = 999.0

        return result

    monkeypatch.setattr(
        pd.Series,
        "fillna",
        corrupted_fillna
    )

    with pytest.raises(
        DataCleaningError,
        match=expected_error
    ):
        cleaning.fill_missing_values(
            df,
            operation
        )

    assert_frame_equal(df, original)



# ==========================================================
# FINAL STORED VALUE TYPE INTEGRITY REGRESSION TESTS
# ==========================================================


@pytest.mark.parametrize(
    "expected, replacements",
    [
        pytest.param(
            1,
            [1, True],
            id="boolean-instead-of-integer",
        ),
        pytest.param(
            1,
            [1, 1.0],
            id="float-instead-of-integer",
        ),
        pytest.param(
            True,
            [True, 1],
            id="integer-instead-of-boolean",
        ),
        pytest.param(
            1.0,
            [1.0, 1],
            id="integer-instead-of-float",
        ),
        pytest.param(
            1,
            [1, pd.NA],
            id="missing-replacement",
        ),
        pytest.param(
            1,
            [1, 2],
            id="incorrect-value",
        ),
        pytest.param(
            "Unknown",
            ["Unknown", "Other"],
            id="incorrect-string",
        ),
        pytest.param(
            1,
            [1, 1, True],
            id="late-type-mismatch",
        ),
        pytest.param(
            pd.Timestamp("2026-01-01"),
            [
                pd.Timestamp("2026-01-01"),
                "2026-01-01T00:00:00",
            ],
            id="datetime-string-type-mismatch",
        ),
    ],
)
def test_reject_inconsistent_inserted_replacements(
    expected,
    replacements,
):

    original = pd.Series(
        ["Existing"] + [None] * len(replacements),
        dtype="object",
    )

    filled = pd.Series(
        ["Existing"] + replacements,
        dtype="object",
    )

    original_snapshot = original.copy(deep=True)
    filled_snapshot = filled.copy(deep=True)

    with pytest.raises(
        DataCleaningError,
        match="Inserted replacement values are inconsistent",
    ):
        cleaning.validate_stored_replacement(
            original,
            filled,
            expected,
        )

    pd.testing.assert_series_equal(
        original,
        original_snapshot,
        check_exact=True,
    )

    pd.testing.assert_series_equal(
        filled,
        filled_snapshot,
        check_exact=True,
    )


@pytest.mark.parametrize(
    "expected, replacements",
    [
        pytest.param(
            1,
            [1, 1],
            id="consistent-integers",
        ),
        pytest.param(
            True,
            [True, True],
            id="consistent-booleans",
        ),
        pytest.param(
            1.0,
            [1.0, 1.0],
            id="consistent-floats",
        ),
        pytest.param(
            "Unknown",
            ["Unknown", "Unknown"],
            id="consistent-strings",
        ),
        pytest.param(
            1,
            [np.int64(1), np.int32(1)],
            id="equivalent-numpy-integers",
        ),
        pytest.param(
            True,
            [np.bool_(True), True],
            id="equivalent-numpy-booleans",
        ),
        pytest.param(
            1.5,
            [np.float32(1.5), np.float64(1.5)],
            id="equivalent-numpy-floats",
        ),
        pytest.param(
            pd.Timestamp("2026-01-01"),
            [
                pd.Timestamp("2026-01-01"),
                pd.Timestamp("2026-01-01"),
            ],
            id="consistent-timestamps",
        ),
        pytest.param(
            pd.Timedelta(days=1),
            [
                pd.Timedelta(days=1),
                pd.Timedelta(days=1),
            ],
            id="consistent-timedeltas",
        ),
    ],
)
def test_accept_consistent_inserted_replacements(
    expected,
    replacements,
):

    original = pd.Series(
        ["Existing"] + [None] * len(replacements),
        dtype="object",
    )

    filled = pd.Series(
        ["Existing"] + replacements,
        dtype="object",
    )

    result = cleaning.validate_stored_replacement(
        original,
        filled,
        expected,
    )

    expected_serialized = cleaning.serialize_replacement(
        expected
    )

    assert result == expected_serialized
    assert type(result) is type(expected_serialized)


def test_stored_validation_rejects_length_mismatch():

    original = pd.Series(
        [10, None, None],
        dtype="object",
    )

    filled = pd.Series(
        [10, 20],
        dtype="object",
    )

    with pytest.raises(
        DataCleaningError,
        match="requires equal lengths",
    ):
        cleaning.validate_stored_replacement(
            original,
            filled,
            20,
        )


def test_stored_validation_duplicate_indices():

    original = pd.Series(
        [10, None, None],
        index=[5, 5, 5],
        dtype="object",
    )

    filled = pd.Series(
        [10, 20, 20],
        index=[5, 5, 5],
        dtype="object",
    )

    result = cleaning.validate_stored_replacement(
        original,
        filled,
        20,
    )

    assert result == 20
    assert type(result) is int


def test_imputation_rejects_late_type_corruption(
    monkeypatch,
):

    df = pd.DataFrame({
        "Value": pd.Series(
            ["Existing", None, None],
            dtype="object",
        )
    })

    original = df.copy(deep=True)

    operation = FillMissingOperation(
        column="Value",
        strategy="constant",
        value=1,
    )

    def corrupted_fillna(self, *args, **kwargs):

        result = self.copy(deep=True)

        result.iloc[1] = 1
        result.iloc[2] = True

        return result

    monkeypatch.setattr(
        pd.Series,
        "fillna",
        corrupted_fillna,
    )

    with pytest.raises(
        DataCleaningError,
        match="Inserted replacement values are inconsistent",
    ):
        cleaning.fill_missing_values(
            df,
            operation,
        )

    pd.testing.assert_frame_equal(
        df,
        original,
        check_exact=True,
    )
