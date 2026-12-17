"""Regression coverage for duplicate comparison-mode semantics."""

import pandas as pd
import pytest

from app.schemas.cleaning import RemoveDuplicatesOperation

from app.schemas.cleaning_execution import (
    CleaningExecutionAudit,
)

from app.services.cleaning_service import (
    execute_cleaning_operation,
)


@pytest.mark.parametrize(
    "columns,subset,expected_mode",
    [
        (
            ("region",),
            None,
            "exact",
        ),
        (
            ("region",),
            ("region",),
            "exact",
        ),
        (
            ("region", "sales"),
            None,
            "exact",
        ),
        (
            ("region", "sales"),
            ("region", "sales"),
            "exact",
        ),
        (
            ("region", "sales"),
            ("region",),
            "subset",
        ),
        (
            ("region", "sales"),
            ("sales", "region"),
            "exact",
        ),
    ],
    ids=[
        "single-implicit-all",
        "single-explicit-all",
        "multiple-implicit-all",
        "multiple-explicit-all",
        "multiple-partial",
        "multiple-reordered-all",
    ],
)
@pytest.mark.parametrize(
    "keep,retained",
    [
        ("first", [0, 2]),
        ("last", [1, 2]),
        ("none", [2]),
    ],
)
def test_duplicate_comparison_mode(
    columns,
    subset,
    expected_mode,
    keep,
    retained,
):
    """Validate comparison mode and retained data independently."""

    data = {
        "region": pd.array(
            ["mumbai", "mumbai", "pune"],
            dtype="str",
        ),
    }

    if "sales" in columns:
        data["sales"] = pd.array(
            [100, 100, 200],
            dtype="Int64",
        )

    source = pd.DataFrame(data)

    snapshot = source.copy(deep=True)

    operation = RemoveDuplicatesOperation(
        subset=subset,
        keep=keep,
    )

    operation_snapshot = operation.model_dump_json()

    expected_indexes = {
        "first": pd.RangeIndex(0, 4, 2),
        "last": pd.RangeIndex(1, 3, 1),
        "none": pd.RangeIndex(2, 3, 1),
    }

    expected_index = expected_indexes[keep]

    assert expected_index.tolist() == retained

    expected = pd.DataFrame(
        {
            column: pd.array(
                [data[column][position] for position in retained],
                dtype=data[column].dtype,
            )
            for column in columns
        },
        index=expected_index,
    )

    try:
        result = execute_cleaning_operation(
            source,
            operation,
        )

        assert result.dataframe is not source

        pd.testing.assert_frame_equal(
            result.dataframe,
            expected,
            check_dtype=True,
            check_exact=True,
            check_index_type=True,
            check_column_type=True,
            check_names=True,
        )

        audit = result.audit

        assert audit.status == "completed"
        assert audit.operation_count == 1

        assert audit.rows_before == 3
        assert audit.rows_after == len(retained)

        assert audit.columns_before == len(columns)
        assert audit.columns_after == len(columns)

        item = audit.operations[0]

        assert item.operation_index == 0
        assert item.operation == "remove_duplicates"

        metadata = item.metadata

        assert metadata is not None

        assert metadata.comparison_mode == expected_mode

        assert metadata.subset == (
            columns if subset is None else subset
        )

        assert metadata.keep == keep

        assert metadata.rows_removed == (
            3 - len(retained)
        )

        assert item.rows_removed == (
            3 - len(retained)
        )

        restored = (
            CleaningExecutionAudit.model_validate_json(
                audit.model_dump_json(),
                strict=True,
            )
        )

        assert restored == audit

    finally:
        pd.testing.assert_frame_equal(
            source,
            snapshot,
            check_dtype=True,
            check_exact=True,
            check_index_type=True,
        )

        assert (
            operation.model_dump_json()
            == operation_snapshot
        )
