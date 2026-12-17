"""Permanent regression tests for the clean-text engine."""

import json

import numpy as np
import pandas as pd
import pytest

from app.schemas.cleaning import CleanTextOperation
from app.tools.cleaning import (
    DataCleaningError,
    clean_text,
)


def make_frame(values, dtype="string", index=None):
    size = len(values)

    if index is None:
        index = pd.Index(
            [position // 2 for position in range(size)],
            name="transaction_id",
        )

    frame = pd.DataFrame(
        {
            "Region": pd.Series(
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
    changed,
):
    snapshot = source.copy(deep=True)

    operation_snapshot = operation.model_dump_json()

    expected = make_frame(
        expected_values,
        dtype=source["Region"].dtype,
        index=source.index,
    )

    result, metadata = clean_text(
        source,
        operation,
    )

    assert result is not source

    assert_exact_frame(result, expected)

    assert result.index.identical(source.index)

    assert result.columns.identical(source.columns)

    assert result.dtypes.equals(source.dtypes)

    assert result.shape == source.shape

    pd.testing.assert_series_equal(
        result["Region"].isna(),
        snapshot["Region"].isna(),
    )

    if source["Region"].dtype == object:
        assert_object_scalars(
            result["Region"],
            expected["Region"],
        )

    expected_metadata = {
        "operation": "clean_text",
        "column": "Region",
        "strip_whitespace": operation.strip_whitespace,
        "collapse_whitespace": operation.collapse_whitespace,
        "case": operation.case,
        "rows_before": len(snapshot),
        "rows_after": len(snapshot),
        "missing_before": int(
            snapshot["Region"].isna().sum()
        ),
        "missing_after": int(
            snapshot["Region"].isna().sum()
        ),
        "values_changed": changed,
        "dtype_before": str(snapshot["Region"].dtype),
        "dtype_after": str(snapshot["Region"].dtype),
        "status": "completed" if changed else "no_change",
    }

    assert type(metadata) is dict

    assert metadata == expected_metadata

    assert json.loads(
        json.dumps(metadata, allow_nan=False)
    ) == expected_metadata

    assert_exact_frame(source, snapshot)

    if source["Region"].dtype == object:
        assert_object_scalars(
            source["Region"],
            snapshot["Region"],
        )

    assert (
        operation.model_dump_json()
        == operation_snapshot
    )

    return result, metadata


class TestCleanTextTransformations:

    @pytest.mark.parametrize(
        "strip,collapse,case,original,expected",
        [
            pytest.param(
                True, False, "preserve",
                "  Mumbai  ", "Mumbai",
                id="strip-only",
            ),
            pytest.param(
                False, True, "preserve",
                "Mumbai\t  City", "Mumbai City",
                id="collapse-only",
            ),
            pytest.param(
                False, False, "lower",
                "MuMbAi", "mumbai",
                id="lower-only",
            ),
            pytest.param(
                False, False, "upper",
                "Mumbai", "MUMBAI",
                id="upper-only",
            ),
            pytest.param(
                False, False, "title",
                "mUMBAI cITY", "Mumbai City",
                id="title-only",
            ),
            pytest.param(
                True, True, "preserve",
                "  Mumbai \t City  ", "Mumbai City",
                id="strip-collapse",
            ),
            pytest.param(
                True, False, "lower",
                "  MUMBAI  ", "mumbai",
                id="strip-lower",
            ),
            pytest.param(
                True, False, "upper",
                "  mumbai  ", "MUMBAI",
                id="strip-upper",
            ),
            pytest.param(
                True, False, "title",
                "  mUMBAI  ", "Mumbai",
                id="strip-title",
            ),
            pytest.param(
                False, True, "lower",
                "MUMBAI\nCITY", "mumbai city",
                id="collapse-lower",
            ),
            pytest.param(
                True, True, "lower",
                "  mUMBAI   CITY  ", "mumbai city",
                id="all-lower",
            ),
            pytest.param(
                True, True, "upper",
                "  Mumbai   City  ", "MUMBAI CITY",
                id="all-upper",
            ),
            pytest.param(
                True, True, "title",
                "  mUMBAI   cITY  ", "Mumbai City",
                id="all-title",
            ),
            pytest.param(
                True, True, "upper",
                "\u00a0stra\u00dfe\u2003caf\u00e9\u00a0",
                "STRASSE CAF\u00c9",
                id="unicode-whitespace-and-case",
            ),
        ],
    )
    def test_transformations(
        self,
        strip,
        collapse,
        case,
        original,
        expected,
    ):
        source = make_frame(
            [original, original, None]
        )

        operation = CleanTextOperation(
            column="Region",
            strip_whitespace=strip,
            collapse_whitespace=collapse,
            case=case,
        )

        assert_success(
            source,
            operation,
            [expected, expected, None],
            changed=2,
        )


class TestCleanTextStorage:

    @pytest.mark.parametrize(
        "dtype",
        [
            pytest.param("str", id="str-dtype"),
            pytest.param("string", id="nullable-string"),
            pytest.param(object, id="object-dtype"),
        ],
    )
    def test_preserve_storage_and_missing(self, dtype):
        original = [
            "  MUMBAI  ",
            None,
            np.nan,
            pd.NA,
            pd.NaT,
            "delhi",
            "",
        ]

        source = make_frame(
            original,
            dtype=dtype,
        )

        # Use the actual stored missing sentinels.
        expected = list(source["Region"])

        expected[0] = "mumbai"

        operation = CleanTextOperation(
            column="Region",
            strip_whitespace=True,
            collapse_whitespace=True,
            case="lower",
        )

        assert_success(
            source,
            operation,
            expected,
            changed=1,
        )


class TestCleanTextIndexes:

    @pytest.mark.parametrize(
        "index_factory",
        [
            pytest.param(
                lambda: pd.RangeIndex(
                    3, name="row"
                ),
                id="range-index",
            ),
            pytest.param(
                lambda: pd.Index(
                    [10, 10, 20],
                    name="row",
                ),
                id="duplicate-integer-index",
            ),
            pytest.param(
                lambda: pd.Index(
                    ["a", "a", "b"],
                    name="row",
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
                    [
                        ("A", 1),
                        ("A", 1),
                        ("B", 2),
                    ],
                    names=["group", "row"],
                ),
                id="multi-index",
            ),
        ],
    )
    def test_preserve_index(self, index_factory):
        source = make_frame(
            ["  Mumbai ", " Delhi ", None],
            index=index_factory(),
        )

        assert_success(
            source,
            CleanTextOperation(
                column="Region",
                case="lower",
            ),
            ["mumbai", "delhi", None],
            changed=2,
        )


class TestCleanTextNoChange:

    @pytest.mark.parametrize(
        "original,expected,changed",
        [
            pytest.param(
                ["mumbai", "delhi", None],
                ["mumbai", "delhi", None],
                0,
                id="already-clean",
            ),
            pytest.param(
                [None, pd.NA, np.nan],
                [None, pd.NA, np.nan],
                0,
                id="all-missing",
            ),
            pytest.param(
                ["", "", None],
                ["", "", None],
                0,
                id="empty-strings",
            ),
            pytest.param(
                ["   ", "\t\n", None],
                ["", "", None],
                2,
                id="whitespace-to-empty",
            ),
        ],
    )
    def test_no_change_and_empty_values(
        self,
        original,
        expected,
        changed,
    ):
        source = make_frame(original)

        assert_success(
            source,
            CleanTextOperation(
                column="Region",
                strip_whitespace=True,
                collapse_whitespace=True,
                case="lower",
            ),
            expected,
            changed,
        )


class TestCleanTextTargetBoundary:

    @pytest.mark.parametrize(
        "source_factory,column",
        [
            pytest.param(
                lambda: make_frame(["Mumbai"]),
                "Unknown",
                id="unknown-column",
            ),
            pytest.param(
                lambda: make_frame(
                    [1, 2], dtype="Int64"
                ),
                "Region",
                id="integer-column",
            ),
            pytest.param(
                lambda: make_frame(
                    [1.5, 2.5], dtype="Float64"
                ),
                "Region",
                id="float-column",
            ),
            pytest.param(
                lambda: make_frame(
                    [True, False], dtype="boolean"
                ),
                "Region",
                id="boolean-column",
            ),
            pytest.param(
                lambda: make_frame(
                    ["Mumbai", 100], dtype=object
                ),
                "Region",
                id="mixed-object-column",
            ),
            pytest.param(
                lambda: make_frame(
                    ["Mumbai", "Delhi"],
                    dtype="category",
                ),
                "Region",
                id="categorical-column",
            ),
            pytest.param(
                lambda: pd.DataFrame(
                    [["Mumbai", "Delhi"]],
                    columns=["Region", "Region"],
                ),
                "Region",
                id="duplicate-column-labels",
            ),
        ],
    )
    def test_reject_invalid_target(
        self,
        source_factory,
        column,
    ):
        source = source_factory()

        snapshot = source.copy(deep=True)

        operation = CleanTextOperation(
            column=column,
            case="lower",
        )

        operation_snapshot = operation.model_dump_json()

        with pytest.raises(DataCleaningError):
            clean_text(source, operation)

        assert_exact_frame(source, snapshot)

        assert (
            operation.model_dump_json()
            == operation_snapshot
        )


class TestCleanTextOperationBoundary:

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
                {"strip_whitespace": "true"},
                id="invalid-strip-flag",
            ),
            pytest.param(
                {"case": "invalid"},
                id="invalid-case",
            ),
            pytest.param(
                {
                    "strip_whitespace": False,
                    "collapse_whitespace": False,
                    "case": "preserve",
                },
                id="no-transformation",
            ),
            pytest.param(
                {"operation": "drop_columns"},
                id="invalid-discriminator",
            ),
        ],
    )
    def test_reject_corrupted_operation(self, updates):
        source = make_frame([" Mumbai ", None])

        snapshot = source.copy(deep=True)

        operation = CleanTextOperation(
            column="Region",
        ).model_copy(update=updates)

        with pytest.raises(DataCleaningError):
            clean_text(source, operation)

        assert_exact_frame(source, snapshot)

    @pytest.mark.parametrize(
        "operation",
        [
            pytest.param(None, id="none"),
            pytest.param(True, id="boolean"),
            pytest.param("clean_text", id="string"),
            pytest.param(
                {"column": "Region"},
                id="dictionary",
            ),
        ],
    )
    def test_reject_invalid_operation_type(
        self,
        operation,
    ):
        source = make_frame([" Mumbai ", None])

        snapshot = source.copy(deep=True)

        with pytest.raises(DataCleaningError):
            clean_text(source, operation)

        assert_exact_frame(source, snapshot)


class TestCleanTextExecutionIntegrity:

    def test_independent_deterministic_results(self):
        source = make_frame(
            ["  MUMBAI  ", "delhi", None]
        )

        snapshot = source.copy(deep=True)

        operation = CleanTextOperation(
            column="Region",
            case="lower",
        )

        first, first_metadata = assert_success(
            source,
            operation,
            ["mumbai", "delhi", None],
            changed=1,
        )

        second, second_metadata = assert_success(
            source,
            operation,
            ["mumbai", "delhi", None],
            changed=1,
        )

        assert first is not second

        assert first_metadata is not second_metadata

        assert first_metadata == second_metadata

        second_snapshot = second.copy(deep=True)

        first.iloc[0, 0] = "modified"
        first.iloc[0, 1] = 999999

        first_metadata["values_changed"] = 999

        assert_exact_frame(source, snapshot)

        assert_exact_frame(second, second_snapshot)

        assert second_metadata["values_changed"] == 1
