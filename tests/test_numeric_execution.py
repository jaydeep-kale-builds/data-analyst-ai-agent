from dataclasses import replace
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

import app.tools.numeric_conversion as numeric

from app.schemas.cleaning import (
    ConvertNumericOperation,
    NormalizeColumnsOperation,
)

from app.tools.numeric_conversion import (
    NumericConversionError,
    build_verified_numeric_plan,
    construct_numeric_array,
    materialize_numeric_series,
    convert_numeric_column,
    validate_numeric_dataframe_integrity,
)


VALID_CASES = [
    ("integers", ["100", "200"], "raise",
     "Int64", [100, 200]),

    ("nullable", ["100", None, "200"], "raise",
     "Int64", [100, None, 200]),

    ("large_integer", ["9007199254740993", None], "raise",
     "Int64", [9007199254740993, None]),

    ("signed_boundaries",
     [str(-(2**63)), None, str(2**63 - 1)],
     "raise", "Int64",
     [-(2**63), None, 2**63 - 1]),

    ("unsigned_boundaries",
     ["0", None, str(2**64 - 1)],
     "raise", "UInt64",
     [0, None, 2**64 - 1]),

    ("decimals", ["0.1", "25.75", None], "raise",
     "Float64", [0.1, 25.75, None]),

    ("coercion", ["100", "invalid", None, "25.75"],
     "coerce", "Float64",
     [100.0, None, None, 25.75]),

    ("negative_zero", [Decimal("-0.00"), "0.5"],
     "raise", "Float64", [-0.0, 0.5]),

    ("scientific", ["1e-300", "0.5"], "raise",
     "Float64", [1e-300, 0.5]),

    ("native_integers", [100, 200, 300], "raise",
     "Int64", [100, 200, 300]),

    ("native_floats", [1.5, -0.0, 2.0], "raise",
     "Float64", [1.5, -0.0, 2.0]),

    ("integral_decimals", ["100.00", "200.0"],
     "raise", "Int64", [100, 200]),
]


def make_series(values):
    return pd.Series(
        values,
        dtype=object,
        name="Sales",
        index=pd.Index(
            [i // 2 for i in range(len(values))],
            name="Row_ID",
        ),
    )


def assert_numeric_values(actual, expected):
    assert len(actual) == len(expected)

    for stored, wanted in zip(actual, expected):

        if wanted is None:
            assert stored is pd.NA

        elif type(wanted) is int:
            assert isinstance(stored, (int, np.integer))
            assert not isinstance(stored, (bool, np.bool_))
            assert int(stored) == wanted

        elif type(wanted) is float:
            assert isinstance(stored, (float, np.floating))
            assert float(stored).hex() == wanted.hex()

        else:
            raise AssertionError("Unexpected test value.")


@pytest.mark.parametrize(
    "label,raw,errors,dtype,expected",
    VALID_CASES,
    ids=[case[0] for case in VALID_CASES],
)
def test_materialize_numeric_series(
    label, raw, errors, dtype, expected
):
    source = make_series(raw)
    snapshot = source.copy(deep=True)

    analysis, plan = build_verified_numeric_plan(
        source, errors=errors
    )

    result = materialize_numeric_series(
        source, analysis, plan
    )

    assert result is not source
    assert str(result.dtype) == dtype
    assert result.name == source.name

    pd.testing.assert_index_equal(
        source.index, result.index, exact=True
    )

    assert_numeric_values(result, expected)

    assert int(result.isna().sum()) == (
        analysis.projected_missing_count
    )

    pd.testing.assert_series_equal(
        source, snapshot, check_exact=True
    )

    result.iloc[0] = 999

    pd.testing.assert_series_equal(
        source, snapshot, check_exact=True
    )


@pytest.mark.parametrize(
    "label,raw,errors,dtype,expected",
    VALID_CASES,
    ids=[case[0] for case in VALID_CASES],
)
def test_dataframe_conversion(
    label, raw, errors, dtype, expected
):
    size = len(raw)

    df = pd.DataFrame({
        "Product": pd.Categorical(["Laptop"] * size),
        "Sales": pd.array(raw, dtype=object),
        "Quantity": pd.array(range(size), dtype="Int64"),
        "Active": pd.array([True] * size, dtype="boolean"),
        "Order_Date": pd.date_range(
            "2026-01-01", periods=size, tz="UTC"
        ),
    })

    df.index = make_series(raw).index
    df.columns.name = "Dataset_Columns"

    snapshot = df.copy(deep=True)

    operation = ConvertNumericOperation(
        column="Sales", errors=errors
    )

    result, analysis, plan = convert_numeric_column(
        df, operation
    )

    assert result is not df
    assert result.shape == df.shape
    assert str(result["Sales"].dtype) == dtype
    assert plan.target_dtype == dtype

    assert_numeric_values(result["Sales"], expected)

    pd.testing.assert_index_equal(
        df.index, result.index, exact=True
    )

    pd.testing.assert_index_equal(
        df.columns, result.columns, exact=True
    )

    pd.testing.assert_frame_equal(
        df.drop(columns="Sales"),
        result.drop(columns="Sales"),
        check_exact=True,
    )

    assert int(result["Sales"].isna().sum()) == (
        analysis.projected_missing_count
    )

    pd.testing.assert_frame_equal(
        df, snapshot, check_exact=True
    )

    result.iloc[0, result.columns.get_loc("Sales")] = 999

    pd.testing.assert_frame_equal(
        df, snapshot, check_exact=True
    )


@pytest.fixture
def verified_dataframe():
    df = pd.DataFrame({
        "Sales": ["100", "200", "300"],
        "Product": ["Laptop", "Mouse", "Monitor"],
        "Quantity": [1, 2, 3],
        "Mixed": pd.array(
            [True, 1, 1.0], dtype=object
        ),
    })

    df.index = pd.Index(
        [10, 10, 20], name="Row_ID"
    )

    operation = ConvertNumericOperation(column="Sales")

    converted, analysis, plan = convert_numeric_column(
        df, operation
    )

    return df, operation, converted, analysis, plan


@pytest.mark.parametrize(
    "invalid_source",
    [
        None,
        [],
        {},
        "invalid",
        pd.DataFrame({"Sales": []}),
        pd.DataFrame(
            [["100", "200"]],
            columns=["Sales", "Sales"],
        ),
        pd.DataFrame(
            [["100", "200"]],
            columns=["Sales", 10],
        ),
    ],
)
def test_invalid_dataframe_rejected(invalid_source):
    operation = ConvertNumericOperation(column="Sales")

    with pytest.raises(NumericConversionError):
        convert_numeric_column(invalid_source, operation)


@pytest.mark.parametrize(
    "invalid_operation",
    [
        None,
        {},
        "invalid",
        NormalizeColumnsOperation(),
        ConvertNumericOperation(column="Revenue"),
        ConvertNumericOperation(column="Sales").model_copy(
            update={"errors": "ignore"}
        ),
        ConvertNumericOperation(column="Sales").model_copy(
            update={"column": ""}
        ),
        ConvertNumericOperation(column="Sales").model_copy(
            update={"column": 123}
        ),
    ],
)
def test_invalid_operation_rejected(
    verified_dataframe, invalid_operation
):
    df = verified_dataframe[0]
    snapshot = df.copy(deep=True)

    with pytest.raises(NumericConversionError):
        convert_numeric_column(df, invalid_operation)

    pd.testing.assert_frame_equal(
        df, snapshot, check_exact=True
    )


@pytest.mark.parametrize("errors", ["raise", "coerce"])
@pytest.mark.parametrize(
    "raw",
    [
        ["00100", "200"],
        ["9007199254740993", "0.5"],
        [str(2**64), "100"],
        [str(-(2**63) - 1), "100"],
        ["1e309", "0.5"],
        ["1e-400", "0.5"],
        ["inf", "100"],
        [True, "100"],
        [1 + 2j, "100"],
        ["invalid", "unknown"],
        [None, None],
    ],
)
def test_unsafe_conversion_rejected(raw, errors):
    df = pd.DataFrame({
        "Sales": pd.array(raw, dtype=object)
    })

    snapshot = df.copy(deep=True)

    operation = ConvertNumericOperation(
        column="Sales", errors=errors
    )

    with pytest.raises(NumericConversionError):
        convert_numeric_column(df, operation)

    pd.testing.assert_frame_equal(
        df, snapshot, check_exact=True
    )


@pytest.mark.parametrize(
    "column",
    [
        "Order_ID",
        "CustomerID",
        "SKU",
        "Phone",
        "Postal_Code",
        "Account_Number",
    ],
)
def test_identifier_conversion_rejected(column):
    df = pd.DataFrame({column: ["100", "200"]})

    operation = ConvertNumericOperation(
        column=column, errors="coerce"
    )

    with pytest.raises(NumericConversionError):
        convert_numeric_column(df, operation)


@pytest.mark.parametrize(
    "fault",
    [
        "original_returned",
        "removed_row",
        "removed_column",
        "reordered_columns",
        "changed_index",
        "changed_index_name",
        "changed_column_name",
        "changed_unrelated_value",
        "changed_unrelated_dtype",
        "changed_object_type",
        "changed_target_value",
        "changed_target_missing",
        "changed_target_dtype",
    ],
)
def test_dataframe_integrity_rejects_corruption(
    verified_dataframe, fault
):
    df, _, converted, analysis, plan = verified_dataframe

    candidate = converted.copy(deep=True)

    if fault == "original_returned":
        candidate = df

    elif fault == "removed_row":
        candidate = candidate.iloc[:-1]

    elif fault == "removed_column":
        candidate = candidate.drop(columns="Product")

    elif fault == "reordered_columns":
        candidate = candidate[
            ["Product", "Sales", "Quantity", "Mixed"]
        ]

    elif fault == "changed_index":
        candidate.index = [1, 2, 3]

    elif fault == "changed_index_name":
        candidate.index.name = "Different_Index"

    elif fault == "changed_column_name":
        candidate.columns.name = "Different_Columns"

    elif fault == "changed_unrelated_value":
        candidate.iloc[0, 2] = 999

    elif fault == "changed_unrelated_dtype":
        candidate["Quantity"] = (
            candidate["Quantity"].astype("float64")
        )

    elif fault == "changed_object_type":
        candidate.iloc[0, 3] = 1

    elif fault == "changed_target_value":
        candidate.iloc[0, 0] = 999

    elif fault == "changed_target_missing":
        candidate.iloc[0, 0] = pd.NA

    elif fault == "changed_target_dtype":
        candidate["Sales"] = (
            candidate["Sales"].astype("float64")
        )

    with pytest.raises(NumericConversionError):
        validate_numeric_dataframe_integrity(
            df, candidate, "Sales", analysis, plan
        )


@pytest.mark.parametrize(
    "storage_values",
    [
        (999, 200, 300),
        (None, 200, 300),
        (100.0, 200, 300),
        (True, 200, 300),
        (100, 200),
        (100, 200, 300, 400),
    ],
)
def test_corrupted_storage_plan_rejected(
    verified_dataframe, storage_values
):
    df, _, converted, analysis, plan = verified_dataframe

    corrupted = replace(
        plan, storage_values=storage_values
    )

    with pytest.raises(NumericConversionError):
        validate_numeric_dataframe_integrity(
            df, converted, "Sales", analysis, corrupted
        )


@pytest.mark.parametrize(
    "fault",
    [
        "changed_value",
        "changed_missing",
        "changed_name",
        "changed_index",
    ],
)
def test_stale_series_analysis_rejected(fault):
    source = make_series(["100", None, "300"])

    analysis, plan = build_verified_numeric_plan(source)

    changed = source.copy(deep=True)

    if fault == "changed_value":
        changed.iloc[0] = "999"

    elif fault == "changed_missing":
        changed.iloc[1] = "200"

    elif fault == "changed_name":
        changed.name = "Revenue"

    elif fault == "changed_index":
        # Plans describe positional values, not index labels.
        # Changing only labels should preserve the new index.
        changed.index = pd.Index([5, 6, 7])

        result = materialize_numeric_series(
            changed, analysis, plan
        )

        pd.testing.assert_index_equal(
            result.index, changed.index, exact=True
        )

        assert_numeric_values(result, [100, None, 300])
        return

    with pytest.raises(NumericConversionError):
        materialize_numeric_series(
            changed, analysis, plan
        )


@pytest.mark.parametrize(
    "invalid_values",
    [
        (999, 200, 300),
        (None, 200, 300),
        (True, 200, 300),
    ],
)
def test_corrupted_materialization_rejected(
    verified_dataframe, monkeypatch, invalid_values
):
    df, operation, _, _, _ = verified_dataframe

    snapshot = df.copy(deep=True)

    def corrupted_materialization(source, analysis, plan):
        return pd.Series(
            invalid_values,
            dtype="Int64",
            index=source.index,
            name=source.name,
        )

    monkeypatch.setattr(
        numeric,
        "materialize_numeric_series",
        corrupted_materialization,
    )

    with pytest.raises(NumericConversionError):
        convert_numeric_column(df, operation)

    pd.testing.assert_frame_equal(
        df, snapshot, check_exact=True
    )


def test_single_column_dataframe():
    df = pd.DataFrame({"Sales": ["100", "200"]})

    converted, _, _ = convert_numeric_column(
        df, ConvertNumericOperation(column="Sales")
    )

    assert converted.shape == (2, 1)
    assert_numeric_values(converted["Sales"], [100, 200])


def test_already_nullable_numeric_column():
    df = pd.DataFrame({
        "Sales": pd.array([100, None, 300], dtype="Int64")
    })

    converted, _, _ = convert_numeric_column(
        df, ConvertNumericOperation(column="Sales")
    )

    assert converted is not df

    pd.testing.assert_frame_equal(
        converted, df, check_exact=True
    )


def test_conversion_evidence_matches_actual_output():
    df = pd.DataFrame({
        "Sales": ["100", "invalid", None, "0.1"]
    })

    converted, analysis, plan = convert_numeric_column(
        df,
        ConvertNumericOperation(
            column="Sales", errors="coerce"
        ),
    )

    assert analysis.total_count == 4
    assert analysis.original_missing_count == 1
    assert analysis.valid_count == 2
    assert analysis.invalid_count == 1
    assert analysis.coerced_positions == (1,)
    assert analysis.projected_missing_count == 2

    assert plan.target_dtype == "Float64"
    assert plan.rounded_positions == (3,)

    assert_numeric_values(
        converted["Sales"],
        [100.0, None, None, 0.1],
    )
