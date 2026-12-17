"""Permanent regression tests for the drop-columns cleaning engine."""

import json

import pandas as pd
import pytest

from app.schemas.cleaning import DropColumnsOperation
from app.tools.cleaning import (
    DataCleaningError,
    drop_columns,
)


@pytest.fixture
def source_frame():
    frame = pd.DataFrame(
        {
            "Order ID": pd.array(
                [101, 102, 103, 104],
                dtype="Int64",
            ),
            "Sales": pd.array(
                [1200, 800, None, 1500],
                dtype="Int64",
            ),
            "Region": pd.array(
                ["Mumbai", "Pune", "Delhi", None],
                dtype="string",
            ),
            "Notes": pd.array(
                ["A", None, "C", "D"],
                dtype="string",
            ),
        }
    )

    frame.index = pd.Index(
        [10, 10, 20, 30],
        name="transaction_id",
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


def assert_metadata(
    metadata,
    source,
    result,
    requested,
):
    removed = len(requested)

    expected = {
        "operation": "drop_columns",
        "columns": list(requested),
        "rows_before": len(source),
        "rows_after": len(result),
        "columns_before": source.shape[1],
        "columns_after": result.shape[1],
        "columns_removed": removed,
        "removal_percentage": (
            removed / source.shape[1] * 100.0
        ),
        "status": "completed",
    }

    assert type(metadata) is dict
    assert metadata == expected

    serialized = json.dumps(
        metadata,
        allow_nan=False,
    )

    assert json.loads(serialized) == expected


class TestDropColumnsSuccess:

    @pytest.mark.parametrize(
        "requested,retained",
        [
            pytest.param(
                ("Notes",),
                ("Order ID", "Sales", "Region"),
                id="single-column",
            ),
            pytest.param(
                ("Notes", "Order ID"),
                ("Sales", "Region"),
                id="non-adjacent-columns",
            ),
            pytest.param(
                ("Sales", "Region"),
                ("Order ID", "Notes"),
                id="adjacent-columns",
            ),
            pytest.param(
                ("Region", "Notes", "Order ID"),
                ("Sales",),
                id="retain-one-column",
            ),
            pytest.param(
                ("Order ID", "Notes"),
                ("Sales", "Region"),
                id="different-request-order",
            ),
        ],
    )
    def test_exact_column_removal(
        self,
        source_frame,
        requested,
        retained,
    ):
        snapshot = source_frame.copy(deep=True)

        operation = DropColumnsOperation(
            columns=requested,
        )

        operation_snapshot = (
            operation.model_dump_json()
        )

        expected = snapshot.loc[
            :,
            list(retained),
        ].copy(deep=True)

        result, metadata = drop_columns(
            source_frame,
            operation,
        )

        assert_exact_frame(result, expected)

        assert result is not source_frame

        assert tuple(result.columns) == retained

        assert len(result) == len(snapshot)

        assert_metadata(
            metadata,
            snapshot,
            result,
            requested,
        )

        assert_exact_frame(
            source_frame,
            snapshot,
        )

        assert (
            operation.model_dump_json()
            == operation_snapshot
        )


class TestDropColumnsIndexPreservation:

    @pytest.mark.parametrize(
        "index_factory",
        [
            pytest.param(
                lambda: pd.RangeIndex(
                    4,
                    name="row",
                ),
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
                id="timezone-datetime-index",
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
    def test_preserve_index(
        self,
        source_frame,
        index_factory,
    ):
        source_frame.index = index_factory()

        snapshot = source_frame.copy(deep=True)

        result, metadata = drop_columns(
            source_frame,
            DropColumnsOperation(
                columns=("Notes",),
            ),
        )

        expected = snapshot.iloc[:, :3]

        assert_exact_frame(result, expected)

        assert result.index.identical(
            snapshot.index
        )

        assert_metadata(
            metadata,
            snapshot,
            result,
            ("Notes",),
        )

        assert_exact_frame(
            source_frame,
            snapshot,
        )


class TestDropColumnsDtypePreservation:

    def test_preserve_mixed_data_types(self):
        source = pd.DataFrame(
            {
                "integer": pd.array(
                    [1, None, 3],
                    dtype="Int64",
                ),
                "float": pd.array(
                    [1.5, None, 3.5],
                    dtype="Float32",
                ),
                "boolean": pd.array(
                    [True, None, False],
                    dtype="boolean",
                ),
                "text": pd.array(
                    ["A", None, "C"],
                    dtype="string",
                ),
                "category": pd.Categorical(
                    ["low", "high", "low"],
                    categories=["low", "high"],
                    ordered=True,
                ),
                "datetime": pd.date_range(
                    "2026-01-01",
                    periods=3,
                    tz="UTC",
                ),
                "object": pd.Series(
                    [1, True, "1"],
                    dtype=object,
                ),
                "remove": [100, 200, 300],
            }
        )

        snapshot = source.copy(deep=True)

        result, metadata = drop_columns(
            source,
            DropColumnsOperation(
                columns=("remove",),
            ),
        )

        assert_exact_frame(
            result,
            snapshot.iloc[:, :-1],
        )

        assert result.dtypes.equals(
            snapshot.dtypes.iloc[:-1]
        )

        assert [
            type(value)
            for value in result["object"]
        ] == [int, bool, str]

        assert_metadata(
            metadata,
            snapshot,
            result,
            ("remove",),
        )

        assert_exact_frame(source, snapshot)


class TestDropColumnsSourceBoundary:

    @pytest.mark.parametrize(
        "source_factory",
        [
            pytest.param(
                lambda: None,
                id="none",
            ),
            pytest.param(
                lambda: [1, 2],
                id="list",
            ),
            pytest.param(
                lambda: pd.Series([1, 2]),
                id="series",
            ),
            pytest.param(
                lambda: pd.DataFrame(),
                id="empty-dataframe",
            ),
            pytest.param(
                lambda: pd.DataFrame(
                    columns=["Notes", "Sales"]
                ),
                id="zero-rows",
            ),
            pytest.param(
                lambda: pd.DataFrame(
                    index=[0, 1]
                ),
                id="zero-columns",
            ),
            pytest.param(
                lambda: pd.DataFrame(
                    [[1, 2]],
                    columns=[100, "Notes"],
                ),
                id="non-string-column",
            ),
        ],
    )
    def test_invalid_source(
        self,
        source_factory,
    ):
        source = source_factory()

        snapshot = (
            source.copy(deep=True)
            if isinstance(source, pd.DataFrame)
            else None
        )

        with pytest.raises(DataCleaningError):
            drop_columns(
                source,
                DropColumnsOperation(
                    columns=("Notes",),
                ),
            )

        if snapshot is not None:
            assert_exact_frame(
                source,
                snapshot,
            )


class TestDropColumnsSelectionBoundary:

    @pytest.mark.parametrize(
        "requested",
        [
            pytest.param(
                ("Unknown",),
                id="unknown-column",
            ),
            pytest.param(
                ("Notes", "Unknown"),
                id="partially-unknown-selection",
            ),
            pytest.param(
                (
                    "Order ID",
                    "Sales",
                    "Region",
                    "Notes",
                ),
                id="remove-all-columns",
            ),
        ],
    )
    def test_invalid_selection(
        self,
        source_frame,
        requested,
    ):
        snapshot = source_frame.copy(deep=True)

        operation = DropColumnsOperation(
            columns=requested,
        )

        operation_snapshot = (
            operation.model_dump_json()
        )

        with pytest.raises(DataCleaningError):
            drop_columns(
                source_frame,
                operation,
            )

        assert_exact_frame(
            source_frame,
            snapshot,
        )

        assert (
            operation.model_dump_json()
            == operation_snapshot
        )

    def test_ambiguous_column_names(self):
        source = pd.DataFrame(
            [[1, 2, 3], [4, 5, 6]],
            columns=["Sales", "Notes", "Notes"],
        )

        snapshot = source.copy(deep=True)

        with pytest.raises(DataCleaningError):
            drop_columns(
                source,
                DropColumnsOperation(
                    columns=("Notes",),
                ),
            )

        assert_exact_frame(source, snapshot)


class TestDropColumnsOperationBoundary:

    @pytest.mark.parametrize(
        "updates",
        [
            pytest.param(
                {"columns": ()},
                id="empty-selection",
            ),
            pytest.param(
                {"columns": ("Notes", "Notes")},
                id="duplicate-selection",
            ),
            pytest.param(
                {"columns": ["Notes"]},
                id="mutable-selection",
            ),
            pytest.param(
                {"columns": (100,)},
                id="invalid-column-type",
            ),
            pytest.param(
                {"operation": "clean_text"},
                id="incorrect-discriminator",
            ),
        ],
    )
    def test_corrupted_operation(
        self,
        source_frame,
        updates,
    ):
        snapshot = source_frame.copy(deep=True)

        operation = DropColumnsOperation(
            columns=("Notes",),
        ).model_copy(update=updates)

        with pytest.raises(DataCleaningError):
            drop_columns(
                source_frame,
                operation,
            )

        assert_exact_frame(
            source_frame,
            snapshot,
        )

    @pytest.mark.parametrize(
        "operation",
        [
            pytest.param(
                None,
                id="none",
            ),
            pytest.param(
                "drop_columns",
                id="string",
            ),
            pytest.param(
                {"columns": ("Notes",)},
                id="dictionary",
            ),
            pytest.param(
                True,
                id="boolean",
            ),
        ],
    )
    def test_invalid_operation_type(
        self,
        source_frame,
        operation,
    ):
        snapshot = source_frame.copy(deep=True)

        with pytest.raises(DataCleaningError):
            drop_columns(
                source_frame,
                operation,
            )

        assert_exact_frame(
            source_frame,
            snapshot,
        )


class TestDropColumnsExecutionIntegrity:

    def test_independent_results(
        self,
        source_frame,
    ):
        snapshot = source_frame.copy(deep=True)

        operation = DropColumnsOperation(
            columns=("Notes",),
        )

        first, first_metadata = drop_columns(
            source_frame,
            operation,
        )

        second, second_metadata = drop_columns(
            source_frame,
            operation,
        )

        assert first is not second
        assert first_metadata is not second_metadata

        expected = snapshot.iloc[:, :3]

        assert_exact_frame(first, expected)
        assert_exact_frame(second, expected)

        first.iloc[0, 1] = 999999

        first_metadata["columns"].append(
            "unexpected"
        )

        assert_exact_frame(
            source_frame,
            snapshot,
        )

        assert_exact_frame(
            second,
            expected,
        )

        assert second_metadata["columns"] == [
            "Notes"
        ]

        assert operation.columns == ("Notes",)

    def test_deterministic_execution(
        self,
        source_frame,
    ):
        snapshot = source_frame.copy(deep=True)

        operation = DropColumnsOperation(
            columns=("Region", "Notes"),
        )

        first, first_metadata = drop_columns(
            source_frame,
            operation,
        )

        second, second_metadata = drop_columns(
            source_frame,
            operation,
        )

        expected = snapshot.iloc[:, :2]

        assert_exact_frame(first, expected)
        assert_exact_frame(second, expected)

        assert first_metadata == second_metadata

        assert_metadata(
            first_metadata,
            snapshot,
            first,
            operation.columns,
        )

        assert_exact_frame(
            source_frame,
            snapshot,
        )
