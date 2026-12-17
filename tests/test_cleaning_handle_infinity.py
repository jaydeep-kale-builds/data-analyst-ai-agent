"""Permanent regression tests for infinity handling."""

import json

import numpy as np
import pandas as pd
import pytest

from app.schemas.cleaning import HandleInfinityOperation
from app.tools.cleaning import (
    DataCleaningError,
    handle_infinity,
)


FLOAT_DTYPES = [
    "float16",
    "float32",
    "float64",
    "Float32",
    "Float64",
]

INTEGER_DTYPES = [
    "int8",
    "int16",
    "int32",
    "int64",
    "uint8",
    "uint16",
    "uint32",
    "uint64",
    "Int8",
    "Int16",
    "Int32",
    "Int64",
    "UInt8",
    "UInt16",
    "UInt32",
    "UInt64",
]

STRATEGIES = [
    "replace_with_missing",
    "replace_with_constant",
    "drop_rows",
]


def make_frame(values, dtype, index=None):
    size = len(values)

    if index is None:
        index = pd.Index(
            [position // 2 for position in range(size)],
            name="transaction_id",
        )

    frame = pd.DataFrame(
        {
            "Value": pd.Series(
                values,
                dtype=dtype,
                index=index,
            ),
            "Sales": pd.Series(
                range(100, 100 + size),
                dtype="Int64",
                index=index,
            ),
            "Region": pd.Series(
                ["Mumbai"] * size,
                dtype="string",
                index=index,
            ),
        },
        index=index,
    )

    frame.columns.name = "source_columns"

    return frame


def make_operation(strategy, value=0):
    if strategy == "replace_with_constant":
        return HandleInfinityOperation(
            column="Value",
            strategy=strategy,
            value=value,
        )

    return HandleInfinityOperation(
        column="Value",
        strategy=strategy,
    )


def assert_exact_frame(actual, expected):
    pd.testing.assert_frame_equal(
        actual,
        expected,
        check_exact=True,
        check_dtype=True,
        check_index_type=True,
        check_column_type=True,
        check_names=True,
    )


def assert_object_scalars(actual, expected):
    assert actual.dtype == object
    assert expected.dtype == object

    for left, right in zip(
        actual, expected, strict=True
    ):
        assert type(left) is type(right)

        if right is None or right is pd.NA or right is pd.NaT:
            assert left is right

        elif pd.isna(right):
            assert pd.isna(left)

        else:
            assert left == right


def assert_success(
    source,
    operation,
    expected_values,
    positive_count,
    negative_count,
    retained_positions=None,
):
    snapshot = source.copy(deep=True)

    operation_snapshot = operation.model_dump_json()

    if retained_positions is None:
        retained_positions = list(range(len(source)))

    expected = snapshot.iloc[
        retained_positions
    ].copy(deep=True)

    expected_series = pd.Series(
        expected_values,
        index=expected.index,
        name="Value",
        dtype=source["Value"].dtype,
    )

    expected.isetitem(0, expected_series)

    result, metadata = handle_infinity(
        source,
        operation,
    )

    assert result is not source

    assert_exact_frame(result, expected)

    assert result.index.identical(expected.index)
    assert result.columns.identical(source.columns)
    assert result.dtypes.equals(source.dtypes)

    pd.testing.assert_series_equal(
        result["Value"].isna(),
        expected["Value"].isna(),
    )

    if source["Value"].dtype == object:
        assert_object_scalars(
            result["Value"],
            expected["Value"],
        )

    for value in result["Value"]:
        if pd.isna(value):
            continue

        if isinstance(value, (float, np.floating)):
            assert np.isfinite(value)

    infinity_before = (
        positive_count + negative_count
    )

    rows_removed = (
        len(source) - len(expected)
    )

    values_replaced = (
        infinity_before - rows_removed
    )

    missing_before = int(
        snapshot["Value"].isna().sum()
    )

    missing_after = (
        missing_before + values_replaced
        if operation.strategy == "replace_with_missing"
        else missing_before
    )

    expected_metadata = {
        "operation": "handle_infinity",
        "column": "Value",
        "strategy": operation.strategy,
        "rows_before": len(source),
        "rows_after": len(expected),
        "positive_infinity_count": positive_count,
        "negative_infinity_count": negative_count,
        "infinity_before": infinity_before,
        "infinity_after": 0,
        "values_replaced": values_replaced,
        "rows_removed": rows_removed,
        "missing_before": missing_before,
        "missing_after": missing_after,
        "dtype_before": str(source["Value"].dtype),
        "dtype_after": str(source["Value"].dtype),
        "status": (
            "completed"
            if infinity_before
            else "no_change"
        ),
    }

    assert type(metadata) is dict
    assert metadata == expected_metadata

    assert int(
        result["Value"].isna().sum()
    ) == missing_after

    assert json.loads(
        json.dumps(metadata, allow_nan=False)
    ) == expected_metadata

    assert "value" not in metadata
    assert "replacement_value" not in metadata

    assert_exact_frame(source, snapshot)

    if source["Value"].dtype == object:
        assert_object_scalars(
            source["Value"],
            snapshot["Value"],
        )

    assert (
        operation.model_dump_json()
        == operation_snapshot
    )

    return result, metadata


def assert_rejected(source, operation):
    snapshot = (
        source.copy(deep=True)
        if isinstance(source, pd.DataFrame)
        else None
    )

    with pytest.raises(DataCleaningError):
        handle_infinity(source, operation)

    if snapshot is not None:
        assert_exact_frame(source, snapshot)


class TestInfinityFloatStorage:

    @pytest.mark.parametrize("dtype", FLOAT_DTYPES)
    @pytest.mark.parametrize(
        "strategy,value,expected,positions",
        [
            pytest.param(
                "replace_with_missing",
                None,
                [100, None, None, None, 500],
                None,
                id="replace-with-missing",
            ),
            pytest.param(
                "replace_with_constant",
                0,
                [100, 0, 0, None, 500],
                None,
                id="integer-constant",
            ),
            pytest.param(
                "replace_with_constant",
                0.125,
                [100, 0.125, 0.125, None, 500],
                None,
                id="fractional-constant",
            ),
            pytest.param(
                "replace_with_constant",
                -25,
                [100, -25, -25, None, 500],
                None,
                id="negative-constant",
            ),
            pytest.param(
                "drop_rows",
                None,
                [100, None, 500],
                [0, 3, 4],
                id="drop-infinite-rows",
            ),
        ],
    )
    def test_float_storage(
        self, dtype, strategy, value,
        expected, positions,
    ):
        source = make_frame(
            [100, np.inf, -np.inf, np.nan, 500],
            dtype,
        )

        assert_success(
            source,
            make_operation(strategy, value),
            expected,
            positive_count=1,
            negative_count=1,
            retained_positions=positions,
        )


class TestInfinityIntegerStorage:

    @pytest.mark.parametrize("dtype", INTEGER_DTYPES)
    @pytest.mark.parametrize("strategy", STRATEGIES)
    def test_integer_storage_no_change(
        self, dtype, strategy,
    ):
        values = (
            [1, 2, None]
            if dtype[0].isupper()
            else [1, 2, 3]
        )

        assert_success(
            make_frame(values, dtype),
            make_operation(strategy, 0),
            values,
            positive_count=0,
            negative_count=0,
        )


class TestInfinityObjectStorage:

    @pytest.mark.parametrize(
        "strategy,value,expected,positions",
        [
            pytest.param(
                "replace_with_missing",
                None,
                [
                    100, None, None, None,
                    np.nan, pd.NA, pd.NaT, 2.5,
                ],
                None,
                id="object-missing",
            ),
            pytest.param(
                "replace_with_constant",
                0,
                [
                    100, 0, 0, None,
                    np.nan, pd.NA, pd.NaT, 2.5,
                ],
                None,
                id="object-integer-constant",
            ),
            pytest.param(
                "replace_with_constant",
                0.125,
                [
                    100, 0.125, 0.125, None,
                    np.nan, pd.NA, pd.NaT, 2.5,
                ],
                None,
                id="object-float-constant",
            ),
            pytest.param(
                "replace_with_constant",
                -5,
                [
                    100, -5, -5, None,
                    np.nan, pd.NA, pd.NaT, 2.5,
                ],
                None,
                id="object-negative-constant",
            ),
            pytest.param(
                "replace_with_constant",
                2**53 + 1,
                [
                    100, 2**53 + 1, 2**53 + 1,
                    None, np.nan, pd.NA, pd.NaT, 2.5,
                ],
                None,
                id="object-large-exact-integer",
            ),
            pytest.param(
                "drop_rows",
                None,
                [100, None, np.nan, pd.NA, pd.NaT, 2.5],
                [0, 3, 4, 5, 6, 7],
                id="object-drop-rows",
            ),
        ],
    )
    def test_object_storage(
        self, strategy, value, expected, positions,
    ):
        source = make_frame(
            [
                100, np.inf, -np.inf, None,
                np.nan, pd.NA, pd.NaT, 2.5,
            ],
            object,
        )

        assert_success(
            source,
            make_operation(strategy, value),
            expected,
            positive_count=1,
            negative_count=1,
            retained_positions=positions,
        )


class TestInfinityDistribution:

    @pytest.mark.parametrize("strategy", STRATEGIES)
    @pytest.mark.parametrize(
        "original,positive,negative,infinite_positions",
        [
            pytest.param(
                [np.inf, 10, np.inf, None],
                2, 0, [0, 2],
                id="positive-only",
            ),
            pytest.param(
                [-np.inf, 10, -np.inf, None],
                0, 2, [0, 2],
                id="negative-only",
            ),
            pytest.param(
                [np.inf, -np.inf, np.inf, 10],
                2, 1, [0, 1, 2],
                id="unequal-sign-counts",
            ),
            pytest.param(
                [np.inf, -np.inf, None],
                1, 1, [0, 1],
                id="retain-missing-row",
            ),
        ],
    )
    def test_distribution(
        self, strategy, original, positive,
        negative, infinite_positions,
    ):
        expected = original.copy()
        retained = None

        if strategy == "drop_rows":
            retained = [
                position
                for position in range(len(original))
                if position not in infinite_positions
            ]

            expected = [
                original[position]
                for position in retained
            ]

        else:
            replacement = (
                None
                if strategy == "replace_with_missing"
                else 0
            )

            for position in infinite_positions:
                expected[position] = replacement

        assert_success(
            make_frame(original, "Float64"),
            make_operation(strategy),
            expected,
            positive_count=positive,
            negative_count=negative,
            retained_positions=retained,
        )


class TestInfinityNoChange:

    @pytest.mark.parametrize("strategy", STRATEGIES)
    @pytest.mark.parametrize(
        "dtype,values",
        [
            pytest.param(
                "float64",
                [1.0, -2.0, 0.0],
                id="finite-floats",
            ),
            pytest.param(
                "Float64",
                [1.0, None, 2.0],
                id="finite-with-missing",
            ),
            pytest.param(
                "Float32",
                [None, None],
                id="all-missing-floats",
            ),
            pytest.param(
                object,
                [1, 2.5, None, pd.NA],
                id="mixed-numeric-object",
            ),
            pytest.param(
                object,
                [None, np.nan, pd.NA, pd.NaT],
                id="all-missing-object",
            ),
            pytest.param(
                "float16",
                [-0.0, 0.0, 0.125],
                id="signed-zero-and-finite",
            ),
        ],
    )
    def test_no_change(self, strategy, dtype, values):
        assert_success(
            make_frame(values, dtype),
            make_operation(strategy),
            values,
            positive_count=0,
            negative_count=0,
        )


class TestInfinityIndexes:

    @pytest.mark.parametrize(
        "strategy",
        ["replace_with_missing", "drop_rows"],
    )
    @pytest.mark.parametrize(
        "index_factory",
        [
            pytest.param(
                lambda: pd.RangeIndex(4, name="row"),
                id="range-index",
            ),
            pytest.param(
                lambda: pd.Index(
                    [10, 10, 20, 30],
                    name="row",
                ),
                id="duplicate-integer-index",
            ),
            pytest.param(
                lambda: pd.Index(
                    ["a", "a", "b", "c"],
                    name="row",
                ),
                id="duplicate-string-index",
            ),
            pytest.param(
                lambda: pd.date_range(
                    "2026-01-01",
                    periods=4,
                    tz="UTC",
                    name="timestamp",
                ),
                id="datetime-index",
            ),
            pytest.param(
                lambda: pd.MultiIndex.from_tuples(
                    [
                        ("A", 1),
                        ("A", 1),
                        ("B", 2),
                        ("C", 3),
                    ],
                    names=["group", "row"],
                ),
                id="multi-index",
            ),
        ],
    )
    def test_index_preservation(
        self, strategy, index_factory,
    ):
        source = make_frame(
            [100, np.inf, -np.inf, 500],
            "Float64",
            index=index_factory(),
        )

        if strategy == "drop_rows":
            expected = [100, 500]
            retained = [0, 3]

        else:
            expected = [100, None, None, 500]
            retained = None

        assert_success(
            source,
            make_operation(strategy),
            expected,
            positive_count=1,
            negative_count=1,
            retained_positions=retained,
        )


class TestInfinityNumericBoundaries:

    @pytest.mark.parametrize(
        "dtype,value",
        [
            pytest.param(
                "float16", 65504.0,
                id="float16-maximum",
            ),
            pytest.param(
                "float16", -65504.0,
                id="float16-minimum",
            ),
            pytest.param(
                "float32",
                float(np.finfo(np.float32).max),
                id="float32-maximum",
            ),
            pytest.param(
                "Float32",
                -float(np.finfo(np.float32).max),
                id="float32-minimum",
            ),
            pytest.param(
                "float64",
                float(np.finfo(np.float64).max),
                id="float64-maximum",
            ),
            pytest.param(
                "Float64",
                -float(np.finfo(np.float64).max),
                id="float64-minimum",
            ),
            pytest.param(
                "float16", 2.0**-24,
                id="float16-subnormal",
            ),
            pytest.param(
                "float32", 2.0**-149,
                id="float32-subnormal",
            ),
            pytest.param(
                "Float64", 2**53,
                id="exact-large-integer",
            ),
            pytest.param(
                "Float64", 2**60,
                id="exact-power-of-two",
            ),
        ],
    )
    def test_representable_constant(self, dtype, value):
        assert_success(
            make_frame([np.inf, -np.inf, 1.0], dtype),
            make_operation(
                "replace_with_constant",
                value,
            ),
            [value, value, 1.0],
            positive_count=1,
            negative_count=1,
        )


class TestInfinityUnsafeConstants:

    @pytest.mark.parametrize(
        "dtype,value",
        [
            pytest.param(
                "float16", 1e10,
                id="float16-overflow",
            ),
            pytest.param(
                "float32", 1e40,
                id="float32-overflow",
            ),
            pytest.param(
                "float16", 1e-20,
                id="float16-underflow",
            ),
            pytest.param(
                "float32", 1e-50,
                id="float32-underflow",
            ),
            pytest.param(
                "float16", 0.1,
                id="float16-precision-loss",
            ),
            pytest.param(
                "Float32", 0.1,
                id="float32-precision-loss",
            ),
            pytest.param(
                "Float64", 2**53 + 1,
                id="float64-inexact-integer",
            ),
            pytest.param(
                "Float32", 2**24 + 1,
                id="float32-inexact-integer",
            ),
            pytest.param(
                "float16", 2049,
                id="float16-inexact-integer",
            ),
        ],
    )
    def test_reject_unsafe_constant(self, dtype, value):
        source = make_frame(
            [np.inf, -np.inf, 1.0],
            dtype,
        )

        operation = make_operation(
            "replace_with_constant",
            value,
        )

        snapshot = operation.model_dump_json()

        assert_rejected(source, operation)

        assert operation.model_dump_json() == snapshot


class TestInfinityUnsafeIntegerConstants:

    @pytest.mark.parametrize(
        "dtype,value",
        [
            pytest.param(
                "int8", 128,
                id="signed-overflow",
            ),
            pytest.param(
                "uint8", -1,
                id="unsigned-negative",
            ),
            pytest.param(
                "UInt64", 2**64,
                id="uint64-overflow",
            ),
            pytest.param(
                "Int64", 1.5,
                id="fractional-integer-constant",
            ),
            pytest.param(
                "Int64", 1.0,
                id="float-kind-in-integer-storage",
            ),
        ],
    )
    def test_validate_constant_even_without_infinity(
        self, dtype, value,
    ):
        assert_rejected(
            make_frame([1, 2, 3], dtype),
            make_operation(
                "replace_with_constant",
                value,
            ),
        )


class TestInfinityUnsupportedTargets:

    @pytest.mark.parametrize(
        "dtype,values",
        [
            pytest.param(
                "string", ["inf", "10"],
                id="string",
            ),
            pytest.param(
                "str", ["-inf", "10"],
                id="str",
            ),
            pytest.param(
                "bool", [True, False],
                id="numpy-boolean",
            ),
            pytest.param(
                "boolean", [True, None],
                id="nullable-boolean",
            ),
            pytest.param(
                "category", ["A", "B"],
                id="categorical",
            ),
            pytest.param(
                "datetime64[ns]",
                ["2026-01-01", "2026-01-02"],
                id="datetime",
            ),
            pytest.param(
                "timedelta64[ns]", [1, 2],
                id="timedelta",
            ),
            pytest.param(
                "complex128", [1 + 2j, 2 + 3j],
                id="complex",
            ),
            pytest.param(
                object, [np.inf, "10"],
                id="mixed-string-object",
            ),
            pytest.param(
                object, [np.inf, True],
                id="mixed-boolean-object",
            ),
        ],
    )
    def test_reject_unsupported_target(
        self, dtype, values,
    ):
        assert_rejected(
            make_frame(values, dtype),
            make_operation("replace_with_missing"),
        )


class TestInfinityInvalidInputs:

    @pytest.mark.parametrize(
        "source_factory,operation_factory",
        [
            pytest.param(
                lambda: None,
                lambda: make_operation(
                    "replace_with_missing"
                ),
                id="invalid-source-type",
            ),
            pytest.param(
                lambda: pd.DataFrame(),
                lambda: make_operation(
                    "replace_with_missing"
                ),
                id="empty-source",
            ),
            pytest.param(
                lambda: make_frame(
                    [1.0, np.inf], "Float64"
                ),
                lambda: HandleInfinityOperation(
                    column="Unknown",
                    strategy="replace_with_missing",
                ),
                id="unknown-column",
            ),
            pytest.param(
                lambda: pd.DataFrame(
                    [[np.inf, 1.0]],
                    columns=["Value", "Value"],
                ),
                lambda: make_operation(
                    "replace_with_missing"
                ),
                id="duplicate-columns",
            ),
            pytest.param(
                lambda: make_frame(
                    [np.inf, -np.inf], "Float64"
                ),
                lambda: make_operation("drop_rows"),
                id="reject-removal-of-all-rows",
            ),
            pytest.param(
                lambda: make_frame(
                    [np.inf, 1.0], "Float64"
                ),
                lambda: None,
                id="invalid-operation-type",
            ),
        ],
    )
    def test_reject_invalid_inputs(
        self, source_factory, operation_factory,
    ):
        assert_rejected(
            source_factory(),
            operation_factory(),
        )


class TestInfinityCorruptedOperations:

    @pytest.mark.parametrize(
        "updates",
        [
            pytest.param(
                {"column": ""},
                id="empty-column",
            ),
            pytest.param(
                {"column": 100},
                id="invalid-column-type",
            ),
            pytest.param(
                {"strategy": "unknown"},
                id="unknown-strategy",
            ),
            pytest.param(
                {"strategy": "replace_with_constant"},
                id="missing-required-constant",
            ),
            pytest.param(
                {"value": 10},
                id="unexpected-constant",
            ),
            pytest.param(
                {
                    "strategy": "replace_with_constant",
                    "value": float("inf"),
                },
                id="infinite-constant",
            ),
            pytest.param(
                {
                    "strategy": "replace_with_constant",
                    "value": float("nan"),
                },
                id="nan-constant",
            ),
            pytest.param(
                {
                    "strategy": "replace_with_constant",
                    "value": True,
                },
                id="boolean-constant",
            ),
            pytest.param(
                {"operation": "replace_values"},
                id="invalid-discriminator",
            ),
        ],
    )
    def test_reject_corrupted_operation(self, updates):
        operation = make_operation(
            "replace_with_missing"
        ).model_copy(update=updates)

        assert_rejected(
            make_frame(
                [np.inf, -np.inf, 1.0],
                "Float64",
            ),
            operation,
        )


class TestInfinityExecutionIntegrity:

    def test_independent_deterministic_results(self):
        source = make_frame(
            [100, np.inf, -np.inf, None, 500],
            "Float64",
        )

        snapshot = source.copy(deep=True)

        operation = make_operation(
            "replace_with_constant",
            0,
        )

        first, first_metadata = assert_success(
            source,
            operation,
            [100, 0, 0, None, 500],
            positive_count=1,
            negative_count=1,
        )

        second, second_metadata = assert_success(
            source,
            operation,
            [100, 0, 0, None, 500],
            positive_count=1,
            negative_count=1,
        )

        assert first is not second
        assert first_metadata is not second_metadata
        assert first_metadata == second_metadata

        second_snapshot = second.copy(deep=True)

        first.iloc[0, 0] = 999.0
        first.iloc[0, 1] = 999999
        first.iloc[0, 2] = "Changed"

        first_metadata["infinity_before"] = 999

        assert_exact_frame(source, snapshot)
        assert_exact_frame(second, second_snapshot)

        assert second_metadata["infinity_before"] == 2
