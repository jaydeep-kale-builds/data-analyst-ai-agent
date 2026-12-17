"""Permanent regression tests for explicit value replacement."""

import json

import numpy as np
import pandas as pd
import pytest

from app.schemas.cleaning import ReplaceValuesOperation
from app.tools.cleaning import (
    DataCleaningError,
    replace_values,
)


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
        },
        index=index,
    )

    frame.columns.name = "source_columns"

    return frame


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
        actual,
        expected,
        strict=True,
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
    replaced,
):
    snapshot = source.copy(deep=True)

    operation_snapshot = operation.model_dump_json()

    expected = make_frame(
        expected_values,
        dtype=source["Value"].dtype,
        index=source.index,
    )

    result, metadata = replace_values(
        source,
        operation,
    )

    assert result is not source

    assert_exact_frame(result, expected)

    assert result.shape == source.shape
    assert result.index.identical(source.index)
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

    missing_before = int(
        snapshot["Value"].isna().sum()
    )

    replacement_with_missing = (
        operation.new_value is None
    )

    missing_after = (
        missing_before + replaced
        if replacement_with_missing
        else missing_before
    )

    expected_metadata = {
        "operation": "replace_values",
        "column": "Value",
        "rows_before": len(snapshot),
        "rows_after": len(snapshot),
        "missing_before": missing_before,
        "missing_after": missing_after,
        "values_replaced": replaced,
        "replacement_with_missing": (
            replacement_with_missing
        ),
        "dtype_before": str(snapshot["Value"].dtype),
        "dtype_after": str(snapshot["Value"].dtype),
        "status": (
            "completed" if replaced else "no_change"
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

    assert "old_value" not in metadata
    assert "new_value" not in metadata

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
    snapshot = source.copy(deep=True)

    with pytest.raises(DataCleaningError):
        replace_values(source, operation)

    assert_exact_frame(source, snapshot)


class TestReplaceValuesStrings:

    @pytest.mark.parametrize(
        "dtype,original,old,new,expected,count",
        [
            pytest.param(
                "str",
                ["Mumbai", "mumbai", "Mumbai City", None],
                "Mumbai", "Bombay",
                ["Bombay", "mumbai", "Mumbai City", None],
                1,
                id="exact-case-sensitive-match",
            ),
            pytest.param(
                "string",
                ["A", "B", "A", pd.NA],
                "A", "C",
                ["C", "B", "C", pd.NA],
                2,
                id="nullable-string",
            ),
            pytest.param(
                "string",
                ["", " ", None, ""],
                "", "Unknown",
                ["Unknown", " ", None, "Unknown"],
                2,
                id="empty-old-value",
            ),
            pytest.param(
                "string",
                ["caf\u00e9", "cafe", None],
                "caf\u00e9", "coffee",
                ["coffee", "cafe", None],
                1,
                id="unicode-exact-match",
            ),
            pytest.param(
                "string",
                ["Unknown", "Known", None],
                "Unknown", "",
                ["", "Known", None],
                1,
                id="empty-new-value",
            ),
        ],
    )
    def test_string_replacement(
        self, dtype, original, old, new,
        expected, count,
    ):
        assert_success(
            make_frame(original, dtype),
            ReplaceValuesOperation(
                column="Value",
                old_value=old,
                new_value=new,
            ),
            expected,
            count,
        )


class TestReplaceValuesIntegers:

    @pytest.mark.parametrize(
        "dtype,original,old,new,expected",
        [
            pytest.param(
                "Int64", [1, 2, None],
                1, 99, [99, 2, None],
                id="nullable-integer",
            ),
            pytest.param(
                "int8", [0, 1, 2],
                0, -128, [-128, 1, 2],
                id="int8-minimum",
            ),
            pytest.param(
                "int8", [0, 1, 2],
                0, 127, [127, 1, 2],
                id="int8-maximum",
            ),
            pytest.param(
                "UInt8", [0, 1, None],
                0, 255, [255, 1, None],
                id="uint8-maximum",
            ),
            pytest.param(
                "UInt64", [0, 1, None],
                0, 2**64 - 1,
                [2**64 - 1, 1, None],
                id="uint64-maximum",
            ),
            pytest.param(
                "Int64", [1, 2, None],
                1, 2**53 + 1,
                [2**53 + 1, 2, None],
                id="integer-above-float-exact-range",
            ),
        ],
    )
    def test_integer_replacement(
        self, dtype, original, old, new, expected,
    ):
        assert_success(
            make_frame(original, dtype),
            ReplaceValuesOperation(
                column="Value",
                old_value=old,
                new_value=new,
            ),
            expected,
            replaced=1,
        )


class TestReplaceValuesFloats:

    @pytest.mark.parametrize(
        "dtype,original,old,new,expected",
        [
            pytest.param(
                "Float64", [1.5, 2.5, None],
                1.5, 3.75, [3.75, 2.5, None],
                id="nullable-float64",
            ),
            pytest.param(
                "Float32", [1.5, 2.5, None],
                1.5, 0.125, [0.125, 2.5, None],
                id="nullable-float32",
            ),
            pytest.param(
                "float64", [1.5, 2.5, np.nan],
                1.5, 0.1, [0.1, 2.5, np.nan],
                id="numpy-float64",
            ),
            pytest.param(
                "float16", [1.5, 2.5, np.nan],
                1.5, 0.125, [0.125, 2.5, np.nan],
                id="numpy-float16",
            ),
            pytest.param(
                "Float64",
                [1.5, np.inf, -np.inf, None],
                1.5, 2.5,
                [2.5, np.inf, -np.inf, None],
                id="preserve-existing-infinity",
            ),
        ],
    )
    def test_float_replacement(
        self, dtype, original, old, new, expected,
    ):
        assert_success(
            make_frame(original, dtype),
            ReplaceValuesOperation(
                column="Value",
                old_value=old,
                new_value=new,
            ),
            expected,
            replaced=1,
        )


class TestReplaceValuesBooleans:

    @pytest.mark.parametrize(
        "dtype,original,expected",
        [
            pytest.param(
                "bool",
                [True, False, True],
                [False, False, False],
                id="numpy-boolean",
            ),
            pytest.param(
                "boolean",
                [True, None, True],
                [False, None, False],
                id="nullable-boolean",
            ),
        ],
    )
    def test_boolean_replacement(
        self, dtype, original, expected,
    ):
        assert_success(
            make_frame(original, dtype),
            ReplaceValuesOperation(
                column="Value",
                old_value=True,
                new_value=False,
            ),
            expected,
            replaced=2,
        )


class TestReplaceValuesObjects:

    @pytest.mark.parametrize(
        "old,new,position",
        [
            pytest.param(
                1, 99, 0,
                id="integer-only",
            ),
            pytest.param(
                1.0, 9.5, 1,
                id="float-only",
            ),
            pytest.param(
                True, False, 2,
                id="boolean-only",
            ),
            pytest.param(
                "1", "nine", 3,
                id="string-only",
            ),
            pytest.param(
                1, 1.0, 0,
                id="integer-to-float",
            ),
            pytest.param(
                True, 1, 2,
                id="boolean-to-integer",
            ),
            pytest.param(
                "1", 1, 3,
                id="string-to-integer",
            ),
        ],
    )
    def test_type_aware_matching(
        self, old, new, position,
    ):
        original = [
            1, 1.0, True, "1",
            None, np.nan, pd.NA, pd.NaT,
        ]

        expected = original.copy()
        expected[position] = new

        assert_success(
            make_frame(original, object),
            ReplaceValuesOperation(
                column="Value",
                old_value=old,
                new_value=new,
            ),
            expected,
            replaced=1,
        )

    def test_numpy_scalar_matching(self):
        original = [
            np.int64(1),
            np.float64(1.0),
            np.bool_(True),
            "1",
            None,
        ]

        expected = [
            99,
            np.float64(1.0),
            np.bool_(True),
            "1",
            None,
        ]

        assert_success(
            make_frame(original, object),
            ReplaceValuesOperation(
                column="Value",
                old_value=1,
                new_value=99,
            ),
            expected,
            replaced=1,
        )


class TestReplaceValuesMissing:

    @pytest.mark.parametrize(
        "dtype,original,old,expected",
        [
            pytest.param(
                "str",
                ["A", "B", None], "A",
                [None, "B", None],
                id="str-missing",
            ),
            pytest.param(
                "string",
                ["A", "B", pd.NA], "A",
                [pd.NA, "B", pd.NA],
                id="nullable-string-missing",
            ),
            pytest.param(
                "Int64",
                [1, 2, None], 1,
                [None, 2, None],
                id="nullable-integer-missing",
            ),
            pytest.param(
                "UInt8",
                [1, 2, None], 1,
                [None, 2, None],
                id="nullable-unsigned-missing",
            ),
            pytest.param(
                "Float64",
                [1.5, 2.5, None], 1.5,
                [None, 2.5, None],
                id="nullable-float-missing",
            ),
            pytest.param(
                "float64",
                [1.5, 2.5, np.nan], 1.5,
                [np.nan, 2.5, np.nan],
                id="numpy-float-missing",
            ),
            pytest.param(
                "boolean",
                [True, False, None], True,
                [None, False, None],
                id="nullable-boolean-missing",
            ),
            pytest.param(
                object,
                [1, 1.0, True, None, np.nan, pd.NA, pd.NaT],
                1,
                [None, 1.0, True, None, np.nan, pd.NA, pd.NaT],
                id="object-missing-sentinel-preservation",
            ),
        ],
    )
    def test_replace_with_missing(
        self, dtype, original, old, expected,
    ):
        assert_success(
            make_frame(original, dtype),
            ReplaceValuesOperation(
                column="Value",
                old_value=old,
                new_value=None,
            ),
            expected,
            replaced=1,
        )


class TestReplaceValuesNoChange:

    @pytest.mark.parametrize(
        "dtype,original,old,new",
        [
            pytest.param(
                "string", ["A", "B", None],
                "C", "D",
                id="no-string-match",
            ),
            pytest.param(
                "Int64", [1, 2, None],
                3, 4,
                id="no-integer-match",
            ),
            pytest.param(
                "Float64", [None, None],
                1.5, 2.5,
                id="all-missing",
            ),
            pytest.param(
                object, [1.0, True, "1", None],
                1, None,
                id="no-type-aware-match",
            ),
        ],
    )
    def test_no_change(
        self, dtype, original, old, new,
    ):
        assert_success(
            make_frame(original, dtype),
            ReplaceValuesOperation(
                column="Value",
                old_value=old,
                new_value=new,
            ),
            original,
            replaced=0,
        )


class TestReplaceValuesIndexes:

    @pytest.mark.parametrize(
        "index_factory",
        [
            pytest.param(
                lambda: pd.RangeIndex(3, name="row"),
                id="range-index",
            ),
            pytest.param(
                lambda: pd.Index(
                    [10, 10, 20], name="row"
                ),
                id="duplicate-integer-index",
            ),
            pytest.param(
                lambda: pd.Index(
                    ["a", "a", "b"], name="row"
                ),
                id="duplicate-string-index",
            ),
            pytest.param(
                lambda: pd.date_range(
                    "2026-01-01",
                    periods=3,
                    tz="UTC",
                    name="timestamp",
                ),
                id="datetime-index",
            ),
            pytest.param(
                lambda: pd.MultiIndex.from_tuples(
                    [("A", 1), ("A", 1), ("B", 2)],
                    names=["group", "row"],
                ),
                id="multi-index",
            ),
        ],
    )
    def test_index_preservation(self, index_factory):
        assert_success(
            make_frame(
                [1, 2, None],
                "Int64",
                index=index_factory(),
            ),
            ReplaceValuesOperation(
                column="Value",
                old_value=1,
                new_value=99,
            ),
            [99, 2, None],
            replaced=1,
        )


class TestReplaceValuesUnsafeReplacement:

    @pytest.mark.parametrize(
        "dtype,original,old,new",
        [
            pytest.param(
                "int8", [1, 2], 1, 128,
                id="signed-overflow",
            ),
            pytest.param(
                "int8", [1, 2], 1, -129,
                id="signed-underflow",
            ),
            pytest.param(
                "UInt8", [1, 2], 1, 256,
                id="unsigned-overflow",
            ),
            pytest.param(
                "UInt8", [1, 2], 1, -1,
                id="unsigned-negative",
            ),
            pytest.param(
                "Int64", [1, 2], 1, 2**63,
                id="int64-overflow",
            ),
            pytest.param(
                "UInt64", [1, 2], 1, 2**64,
                id="uint64-overflow",
            ),
            pytest.param(
                "Int64", [1, 2], 1, 1.5,
                id="fractional-integer-replacement",
            ),
            pytest.param(
                "Int64", [1, 2], 1, 2.0,
                id="float-kind-in-integer-column",
            ),
            pytest.param(
                "float16", [1.5, 2.5], 1.5, 1e10,
                id="float16-overflow",
            ),
            pytest.param(
                "float32", [1.5, 2.5], 1.5, 1e40,
                id="float32-overflow",
            ),
            pytest.param(
                "float32", [1.5, 2.5], 1.5, 1e-50,
                id="float32-underflow",
            ),
            pytest.param(
                "Float32", [1.5, 2.5], 1.5, 0.1,
                id="float32-precision-loss",
            ),
            pytest.param(
                "float16", [1.5, 2.5], 1.5, 0.1,
                id="float16-precision-loss",
            ),
            pytest.param(
                "int64", [1, 2], 1, None,
                id="missing-in-nonnullable-integer",
            ),
            pytest.param(
                "bool", [True, False], True, None,
                id="missing-in-nonnullable-boolean",
            ),
            pytest.param(
                "Int64", [1, 2], 99, 1.5,
                id="invalid-new-value-with-no-match",
            ),
            pytest.param(
                "Float64", [1.0, 2.0], 1, 3.0,
                id="invalid-old-scalar-kind",
            ),
        ],
    )
    def test_reject_unsafe_replacement(
        self, dtype, original, old, new,
    ):
        source = make_frame(original, dtype)

        operation = ReplaceValuesOperation(
            column="Value",
            old_value=old,
            new_value=new,
        )

        operation_snapshot = operation.model_dump_json()

        assert_rejected(source, operation)

        assert (
            operation.model_dump_json()
            == operation_snapshot
        )


class TestReplaceValuesUnsupportedTargets:

    @pytest.mark.parametrize(
        "source_factory,old,new",
        [
            pytest.param(
                lambda: make_frame(
                    ["A", "B"], "category"
                ),
                "A", "C",
                id="categorical",
            ),
            pytest.param(
                lambda: make_frame(
                    ["2026-01-01", "2026-01-02"],
                    "datetime64[ns]",
                ),
                "2026-01-01", "2026-01-03",
                id="datetime",
            ),
            pytest.param(
                lambda: make_frame(
                    [1, 2], "timedelta64[ns]"
                ),
                1, 3,
                id="timedelta",
            ),
            pytest.param(
                lambda: make_frame(
                    [1 + 2j, 2 + 3j], "complex128"
                ),
                1, 3,
                id="complex",
            ),
            pytest.param(
                lambda: make_frame(
                    [1, [2, 3]], object
                ),
                1, 99,
                id="nested-object",
            ),
            pytest.param(
                lambda: make_frame(
                    [1, pd.Timestamp("2026-01-01")],
                    object,
                ),
                1, 99,
                id="unsupported-object-scalar",
            ),
        ],
    )
    def test_reject_unsupported_target(
        self, source_factory, old, new,
    ):
        assert_rejected(
            source_factory(),
            ReplaceValuesOperation(
                column="Value",
                old_value=old,
                new_value=new,
            ),
        )


class TestReplaceValuesOperationBoundary:

    @pytest.mark.parametrize(
        "updates",
        [
            pytest.param(
                {"column": ""},
                id="empty-column",
            ),
            pytest.param(
                {"column": "Unknown"},
                id="unknown-column",
            ),
            pytest.param(
                {"column": 100},
                id="invalid-column-type",
            ),
            pytest.param(
                {"old_value": None},
                id="missing-old-value",
            ),
            pytest.param(
                {"new_value": float("nan")},
                id="nan-new-value",
            ),
            pytest.param(
                {"new_value": float("inf")},
                id="infinite-new-value",
            ),
            pytest.param(
                {"new_value": 1},
                id="identical-old-and-new",
            ),
            pytest.param(
                {"operation": "clean_text"},
                id="invalid-discriminator",
            ),
        ],
    )
    def test_reject_corrupted_operation(self, updates):
        source = make_frame(
            [1, 2, None], "Int64"
        )

        operation = ReplaceValuesOperation(
            column="Value",
            old_value=1,
            new_value=99,
        ).model_copy(update=updates)

        assert_rejected(source, operation)

    @pytest.mark.parametrize(
        "operation",
        [
            pytest.param(None, id="none"),
            pytest.param(True, id="boolean"),
            pytest.param(
                "replace_values", id="string"
            ),
            pytest.param(
                {
                    "column": "Value",
                    "old_value": 1,
                    "new_value": 99,
                },
                id="dictionary",
            ),
        ],
    )
    def test_reject_invalid_operation_type(
        self, operation,
    ):
        assert_rejected(
            make_frame([1, 2, None], "Int64"),
            operation,
        )


class TestReplaceValuesExecutionIntegrity:

    def test_independent_deterministic_results(self):
        source = make_frame(
            [1, 2, None], "Int64"
        )

        snapshot = source.copy(deep=True)

        operation = ReplaceValuesOperation(
            column="Value",
            old_value=1,
            new_value=99,
        )

        first, first_metadata = assert_success(
            source,
            operation,
            [99, 2, None],
            replaced=1,
        )

        second, second_metadata = assert_success(
            source,
            operation,
            [99, 2, None],
            replaced=1,
        )

        assert first is not second
        assert first_metadata is not second_metadata
        assert first_metadata == second_metadata

        second_snapshot = second.copy(deep=True)

        first.iloc[0, 0] = 777
        first.iloc[0, 1] = 999999

        first_metadata["values_replaced"] = 999

        assert_exact_frame(source, snapshot)
        assert_exact_frame(second, second_snapshot)

        assert second_metadata["values_replaced"] == 1
