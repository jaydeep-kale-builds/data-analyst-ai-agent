import json
import math

import numpy as np
import pandas as pd
import pytest

from app.schemas.cleaning import (
    CleaningPlan,
    NormalizeColumnsOperation,
    DropColumnsOperation,
    CleanTextOperation,
    ReplaceValuesOperation,
    RemoveDuplicatesOperation,
    ConvertNumericOperation,
    HandleInfinityOperation,
    FillMissingOperation,
    ConvertDatetimeOperation,
    DropMissingOperation,
)

from app.schemas.cleaning_execution import (
    CleaningExecutionAudit,
    CleaningOperationAudit,
)

from app.schemas.cleaning_metadata import (
    NormalizeColumnsMetadata,
    DropColumnsMetadata,
    CleanTextMetadata,
    ReplaceValuesMetadata,
    FillMissingMetadata,
    DropMissingMetadata,
    NumericConversionMetadata,
    DatetimeConversionMetadata,
    HandleInfinityMetadata,
)

from app.services.cleaning_service import (
    CleaningExecutionResult,
    execute_cleaning_plan,
    execute_cleaning_operation,
)


OPERATION_NAMES = (
    "normalize_columns",
    "drop_columns",
    "clean_text",
    "replace_values",
    "remove_duplicates",
    "convert_numeric",
    "handle_infinity",
    "fill_missing",
    "convert_datetime",
    "drop_missing",
)


EXPECTED_DIMENSIONS = (
    (8, 6, 8, 6),
    (8, 6, 8, 5),
    (8, 5, 8, 5),
    (8, 5, 8, 5),
    (8, 5, 7, 5),
    (7, 5, 7, 5),
    (7, 5, 7, 5),
    (7, 5, 7, 5),
    (7, 5, 7, 5),
    (7, 5, 6, 5),
)


def make_source():
    return pd.DataFrame(
        {
            "Order ID": pd.array(
                [101, 101, 102, 103, 104, 105, 106, 107],
                dtype="Int64",
            ),
            "Region": pd.array(
                [
                    " Mumbai ",
                    "MUMBAI",
                    "BOMBAY",
                    "Pune",
                    "Delhi",
                    "Nashik",
                    "Mumbai",
                    "Pune",
                ],
                dtype="str",
            ),
            "Sales": pd.array(
                [
                    "100", "100", "200", "150",
                    "250", "invalid", "300", "500",
                ],
                dtype="str",
            ),
            "Profit": pd.array(
                [
                    20, 20, 40, np.inf,
                    -np.inf, 10, 60, 100,
                ],
                dtype="Float64",
            ),
            "Order Date": pd.array(
                [
                    "2026-01-01",
                    "2026-01-01",
                    "2026-01-02",
                    "2026-01-03",
                    "2026-01-04",
                    "2026-01-05",
                    "invalid",
                    "2026-01-07",
                ],
                dtype="str",
            ),
            "Notes": pd.array(
                list("ABCDEFGH"),
                dtype="str",
            ),
        }
    )


def make_plan():
    return CleaningPlan(
        description="Ten-operation retail integration",
        operations=(
            NormalizeColumnsOperation(),
            DropColumnsOperation(
                columns=("notes",),
            ),
            CleanTextOperation(
                column="region",
                strip_whitespace=True,
                collapse_whitespace=True,
                case="lower",
            ),
            ReplaceValuesOperation(
                column="region",
                old_value="bombay",
                new_value="mumbai",
            ),
            RemoveDuplicatesOperation(
                keep="first",
            ),
            ConvertNumericOperation(
                column="sales",
                errors="coerce",
            ),
            HandleInfinityOperation(
                column="profit",
                strategy="replace_with_constant",
                value=0.0,
            ),
            FillMissingOperation(
                column="sales",
                strategy="constant",
                value=0,
            ),
            ConvertDatetimeOperation(
                column="order_date",
                date_format="%Y-%m-%d",
                errors="coerce",
            ),
            DropMissingOperation(
                subset=("order_date",),
                how="any",
            ),
        ),
    )


def expected_intermediate(step):
    """
    Construct independent expected data for a plan prefix.

    No production cleaning engine is used to calculate
    the expected result.
    """

    assert 1 <= step <= 10

    order_ids = [
        101, 101, 102, 103, 104, 105, 106, 107
    ]

    if step < 3:
        regions = [
            " Mumbai ", "MUMBAI", "BOMBAY",
            "Pune", "Delhi", "Nashik",
            "Mumbai", "Pune",
        ]
    elif step == 3:
        regions = [
            "mumbai", "mumbai", "bombay",
            "pune", "delhi", "nashik",
            "mumbai", "pune",
        ]
    else:
        regions = [
            "mumbai", "mumbai", "mumbai",
            "pune", "delhi", "nashik",
            "mumbai", "pune",
        ]

    if step < 6:
        sales = [
            "100", "100", "200", "150",
            "250", "invalid", "300", "500",
        ]
        sales_dtype = "str"
    elif step < 8:
        sales = [
            100, 100, 200, 150,
            250, pd.NA, 300, 500,
        ]
        sales_dtype = "Int64"
    else:
        sales = [
            100, 100, 200, 150,
            250, 0, 300, 500,
        ]
        sales_dtype = "Int64"

    if step < 7:
        profits = [
            20, 20, 40, np.inf,
            -np.inf, 10, 60, 100,
        ]
    else:
        profits = [
            20, 20, 40, 0,
            0, 10, 60, 100,
        ]

    dates = [
        "2026-01-01",
        "2026-01-01",
        "2026-01-02",
        "2026-01-03",
        "2026-01-04",
        "2026-01-05",
        "invalid" if step < 9 else None,
        "2026-01-07",
    ]

    date_dtype = (
        "str" if step < 9 else "datetime64[s]"
    )

    if step < 5:
        positions = list(range(8))
        index = pd.RangeIndex(8)
    elif step < 10:
        positions = [0, 2, 3, 4, 5, 6, 7]
        index = pd.Index(
            positions, dtype="int64"
        )
    else:
        positions = [0, 2, 3, 4, 5, 7]
        index = pd.Index(
            positions, dtype="int64"
        )

    def select(values, dtype):
        return pd.array(
            [values[position] for position in positions],
            dtype=dtype,
        )

    columns = {
        "order_id": select(order_ids, "Int64"),
        "region": select(regions, "str"),
        "sales": select(sales, sales_dtype),
        "profit": select(profits, "Float64"),
        "order_date": select(dates, date_dtype),
    }

    if step == 1:
        columns["notes"] = select(
            list("ABCDEFGH"),
            "str",
        )

    return pd.DataFrame(
        columns,
        index=index,
    )


def expected_final():
    return pd.DataFrame(
        {
            "order_id": pd.array(
                [101, 102, 103, 104, 105, 107],
                dtype="Int64",
            ),
            "region": pd.array(
                [
                    "mumbai", "mumbai", "pune",
                    "delhi", "nashik", "pune",
                ],
                dtype="str",
            ),
            "sales": pd.array(
                [100, 200, 150, 250, 0, 500],
                dtype="Int64",
            ),
            "profit": pd.array(
                [20, 40, 0, 0, 10, 100],
                dtype="Float64",
            ),
            "order_date": pd.array(
                [
                    "2026-01-01",
                    "2026-01-02",
                    "2026-01-03",
                    "2026-01-04",
                    "2026-01-05",
                    "2026-01-07",
                ],
                dtype="datetime64[s]",
            ),
        },
        index=pd.Index(
            [0, 2, 3, 4, 5, 7],
            dtype="int64",
        ),
    )


def assert_exact_frame(actual, expected):
    pd.testing.assert_frame_equal(
        actual,
        expected,
        check_dtype=True,
        check_exact=True,
        check_index_type=True,
        check_column_type=True,
        check_names=True,
        check_like=False,
    )


def stable_audit(audit):
    payload = audit.model_dump(mode="json")

    payload.pop("execution_duration_ms")

    for operation in payload["operations"]:
        operation.pop("execution_duration_ms")

        if operation["operation"] == "remove_duplicates":
            operation["metadata"].pop(
                "execution_duration_ms"
            )

    return payload


@pytest.fixture
def completed_execution():
    source = make_source()
    plan = make_plan()

    source_snapshot = source.copy(deep=True)
    plan_snapshot = plan.model_dump_json()

    result = execute_cleaning_plan(
        source,
        plan,
    )

    yield source, plan, result

    assert_exact_frame(
        source,
        source_snapshot,
    )

    assert plan.model_dump_json() == plan_snapshot


class TestExtendedIntegrationOutput:

    def test_exact_final_dataset(
        self, completed_execution
    ):
        source, plan, result = completed_execution

        assert type(result) is CleaningExecutionResult

        assert result.dataframe is not source

        assert_exact_frame(
            result.dataframe,
            expected_final(),
        )

        assert result.dataframe.shape == (6, 5)

    def test_final_data_quality(
        self, completed_execution
    ):
        _, _, result = completed_execution

        frame = result.dataframe

        assert not frame.isna().any().any()

        assert frame["order_id"].is_unique

        assert not frame.duplicated().any()

        assert np.isfinite(
            frame["sales"].to_numpy(dtype="float64")
        ).all()

        assert np.isfinite(
            frame["profit"].to_numpy(dtype="float64")
        ).all()

        assert "notes" not in frame.columns

    def test_business_totals(
        self, completed_execution
    ):
        _, _, result = completed_execution

        frame = result.dataframe

        assert int(frame["sales"].sum()) == 1200

        assert float(frame["profit"].sum()) == 170.0

        assert len(frame) == 6

        assert frame["region"].nunique() == 4

    def test_regional_aggregation(
        self, completed_execution
    ):
        _, _, result = completed_execution

        grouped = (
            result.dataframe
            .groupby("region")[["sales", "profit"]]
            .sum()
        )

        assert grouped["sales"].to_dict() == {
            "delhi": 250,
            "mumbai": 300,
            "nashik": 0,
            "pune": 650,
        }

        assert grouped["profit"].to_dict() == {
            "delhi": 0.0,
            "mumbai": 60.0,
            "nashik": 10.0,
            "pune": 100.0,
        }


class TestExtendedIntegrationAudit:

    def test_consolidated_dimensions(
        self, completed_execution
    ):
        _, _, result = completed_execution

        audit = result.audit

        assert type(audit) is CleaningExecutionAudit

        assert audit.schema_version == "1.0"
        assert audit.status == "completed"
        assert audit.operation_count == 10

        assert audit.rows_before == 8
        assert audit.rows_after == 6
        assert audit.columns_before == 6
        assert audit.columns_after == 5

        assert audit.rows_removed == 2
        assert audit.columns_removed == 1

        assert math.isfinite(
            audit.execution_duration_ms
        )

        assert audit.execution_duration_ms >= 0

    def test_operation_order(
        self, completed_execution
    ):
        _, _, result = completed_execution

        operations = result.audit.operations

        assert tuple(
            item.operation
            for item in operations
        ) == OPERATION_NAMES

        assert tuple(
            item.operation_index
            for item in operations
        ) == tuple(range(10))

    @pytest.mark.parametrize(
        "index", range(10)
    )
    def test_operation_dimensions(
        self, completed_execution, index
    ):
        _, _, result = completed_execution

        operation = result.audit.operations[index]

        assert type(operation) is CleaningOperationAudit

        assert (
            operation.rows_before,
            operation.columns_before,
            operation.rows_after,
            operation.columns_after,
        ) == EXPECTED_DIMENSIONS[index]

        assert operation.rows_removed == (
            operation.rows_before
            - operation.rows_after
        )

        assert operation.columns_removed == (
            operation.columns_before
            - operation.columns_after
        )

        assert math.isfinite(
            operation.execution_duration_ms
        )

        assert operation.execution_duration_ms >= 0

    def test_audit_continuity(
        self, completed_execution
    ):
        _, _, result = completed_execution

        audit = result.audit

        previous_shape = (
            audit.rows_before,
            audit.columns_before,
        )

        for operation in audit.operations:
            assert (
                operation.rows_before,
                operation.columns_before,
            ) == previous_shape

            previous_shape = (
                operation.rows_after,
                operation.columns_after,
            )

        assert previous_shape == result.dataframe.shape

        assert sum(
            item.rows_removed
            for item in audit.operations
        ) == 2

        assert sum(
            item.columns_removed
            for item in audit.operations
        ) == 1

    def test_strict_json_roundtrip(
        self, completed_execution
    ):
        _, _, result = completed_execution

        serialized = json.dumps(
            result.audit.model_dump(mode="json"),
            allow_nan=False,
        )

        restored = (
            CleaningExecutionAudit.model_validate_json(
                serialized,
                strict=True,
            )
        )

        assert restored == result.audit

        assert restored is not result.audit


class TestExtendedIntegrationMetadata:

    @pytest.mark.parametrize(
        "index,model_name",
        [
            (0, "NormalizeColumnsMetadata"),
            (1, "DropColumnsMetadata"),
            (2, "CleanTextMetadata"),
            (3, "ReplaceValuesMetadata"),
            (4, "DuplicateRemovalAudit"),
            (5, "NumericConversionMetadata"),
            (6, "HandleInfinityMetadata"),
            (7, "FillMissingMetadata"),
            (8, "DatetimeConversionMetadata"),
            (9, "DropMissingMetadata"),
        ],
    )
    def test_metadata_variant(
        self,
        completed_execution,
        index,
        model_name,
    ):
        _, _, result = completed_execution

        metadata = result.audit.operations[index].metadata

        assert metadata is not None

        assert type(metadata).__name__ == model_name

        assert metadata.operation == OPERATION_NAMES[index]

        assert type(metadata).model_validate_json(
            metadata.model_dump_json(),
            strict=True,
        ) == metadata

    def test_normalization_metadata(
        self, completed_execution
    ):
        _, _, result = completed_execution

        metadata = result.audit.operations[0].metadata

        assert type(metadata) is NormalizeColumnsMetadata

        assert metadata.renamed_count == 6

        assert len(metadata.column_mapping) == 6

    def test_drop_columns_metadata(
        self, completed_execution
    ):
        _, _, result = completed_execution

        metadata = result.audit.operations[1].metadata

        assert type(metadata) is DropColumnsMetadata

        assert metadata.columns == ("notes",)
        assert metadata.rows_before == 8
        assert metadata.rows_after == 8
        assert metadata.columns_before == 6
        assert metadata.columns_after == 5
        assert metadata.columns_removed == 1

        assert metadata.removal_percentage == pytest.approx(
            100.0 / 6.0
        )

        assert metadata.status == "completed"

    def test_clean_text_metadata(
        self, completed_execution
    ):
        _, _, result = completed_execution

        metadata = result.audit.operations[2].metadata

        assert type(metadata) is CleanTextMetadata

        assert metadata.column == "region"
        assert metadata.values_changed == 8
        assert metadata.missing_before == 0
        assert metadata.missing_after == 0
        assert metadata.strip_whitespace is True
        assert metadata.collapse_whitespace is True
        assert metadata.case == "lower"
        assert metadata.status == "completed"

    def test_replace_values_metadata(
        self, completed_execution
    ):
        _, _, result = completed_execution

        metadata = result.audit.operations[3].metadata

        assert type(metadata) is ReplaceValuesMetadata

        assert metadata.column == "region"
        assert metadata.values_replaced == 1
        assert metadata.replacement_with_missing is False
        assert metadata.missing_before == 0
        assert metadata.missing_after == 0
        assert metadata.status == "completed"

    def test_duplicate_removal_metadata(
        self, completed_execution
    ):
        _, _, result = completed_execution

        metadata = result.audit.operations[4].metadata

        assert metadata.rows_before == 8
        assert metadata.rows_after == 7
        assert metadata.rows_removed == 1

    def test_numeric_conversion_metadata(
        self, completed_execution
    ):
        _, _, result = completed_execution

        metadata = result.audit.operations[5].metadata

        assert type(metadata) is NumericConversionMetadata

        assert metadata.column == "sales"
        assert metadata.errors == "coerce"
        assert metadata.total_count == 7
        assert metadata.valid_count == 6
        assert metadata.invalid_count == 1
        assert metadata.original_missing_count == 0
        assert metadata.projected_missing_count == 1
        assert metadata.target_dtype == "Int64"

    def test_infinity_metadata(
        self, completed_execution
    ):
        _, _, result = completed_execution

        metadata = result.audit.operations[6].metadata

        assert type(metadata) is HandleInfinityMetadata

        assert metadata.column == "profit"

        assert metadata.strategy == (
            "replace_with_constant"
        )

        assert metadata.positive_infinity_count == 1
        assert metadata.negative_infinity_count == 1
        assert metadata.infinity_before == 2
        assert metadata.infinity_after == 0
        assert metadata.values_replaced == 2
        assert metadata.rows_removed == 0
        assert metadata.missing_before == 0
        assert metadata.missing_after == 0
        assert metadata.status == "completed"

    def test_fill_missing_metadata(
        self, completed_execution
    ):
        _, _, result = completed_execution

        metadata = result.audit.operations[7].metadata

        assert type(metadata) is FillMissingMetadata

        assert metadata.column == "sales"
        assert metadata.missing_before == 1
        assert metadata.missing_after == 0
        assert metadata.values_filled == 1
        assert metadata.status == "completed"

    def test_datetime_conversion_metadata(
        self, completed_execution
    ):
        _, _, result = completed_execution

        metadata = result.audit.operations[8].metadata

        assert type(metadata) is DatetimeConversionMetadata

        assert metadata.column == "order_date"
        assert metadata.total_count == 7
        assert metadata.invalid_count == 1
        assert metadata.original_missing_count == 0
        assert metadata.projected_missing_count == 1
        assert metadata.target_dtype == "datetime64[s]"

    def test_drop_missing_metadata(
        self, completed_execution
    ):
        _, _, result = completed_execution

        metadata = result.audit.operations[9].metadata

        assert type(metadata) is DropMissingMetadata

        assert metadata.rows_before == 7
        assert metadata.rows_after == 6
        assert metadata.rows_removed == 1

    def test_replacement_metadata_privacy(
        self, completed_execution
    ):
        _, _, result = completed_execution

        forbidden = {
            "old_value",
            "new_value",
            "value",
            "replacement_value",
            "requested_replacement_value",
        }

        for index in (3, 6):
            payload = (
                result.audit.operations[index]
                .metadata.model_dump()
            )

            assert forbidden.isdisjoint(payload)


class TestExtendedIntegrationPrefixes:

    @pytest.mark.parametrize(
        "step", range(1, 11)
    )
    def test_exact_plan_prefix(self, step):
        source = make_source()
        source_snapshot = source.copy(deep=True)

        full_plan = make_plan()

        prefix = CleaningPlan(
            operations=full_plan.operations[:step],
        )

        plan_snapshot = prefix.model_dump_json()

        result = execute_cleaning_plan(
            source,
            prefix,
        )

        assert_exact_frame(
            result.dataframe,
            expected_intermediate(step),
        )

        assert result.audit.operation_count == step

        assert tuple(
            item.operation
            for item in result.audit.operations
        ) == OPERATION_NAMES[:step]

        assert_exact_frame(
            source,
            source_snapshot,
        )

        assert prefix.model_dump_json() == plan_snapshot

    def test_manual_public_service_chain(self):
        source = make_source()
        snapshot = source.copy(deep=True)

        plan = make_plan()
        plan_snapshot = plan.model_dump_json()

        working = source

        for index, operation in enumerate(
            plan.operations,
            start=1,
        ):
            previous = working.copy(deep=True)

            result = execute_cleaning_operation(
                working,
                operation,
            )

            assert result.dataframe is not working

            assert_exact_frame(
                working,
                previous,
            )

            assert_exact_frame(
                result.dataframe,
                expected_intermediate(index),
            )

            assert result.audit.operation_count == 1

            working = result.dataframe

        assert_exact_frame(
            working,
            expected_final(),
        )

        assert_exact_frame(source, snapshot)

        assert plan.model_dump_json() == plan_snapshot


class TestExtendedIntegrationRepeatability:

    def test_repeated_execution(
        self, completed_execution
    ):
        source, plan, first = completed_execution

        second = execute_cleaning_plan(
            source,
            plan,
        )

        assert_exact_frame(
            first.dataframe,
            second.dataframe,
        )

        assert stable_audit(first.audit) == (
            stable_audit(second.audit)
        )

        assert first.dataframe is not second.dataframe

        assert first.audit is not second.audit

    def test_result_independence(
        self, completed_execution
    ):
        source, plan, first = completed_execution

        second = execute_cleaning_plan(
            source,
            plan,
        )

        first.dataframe.loc[0, "sales"] = 999999

        first.dataframe.loc[0, "region"] = "changed"

        assert_exact_frame(
            second.dataframe,
            expected_final(),
        )

        assert_exact_frame(
            source,
            make_source(),
        )

    def test_serialized_plan_equivalence(
        self, completed_execution
    ):
        source, plan, first = completed_execution

        restored = CleaningPlan.model_validate_json(
            plan.model_dump_json(),
            strict=True,
        )

        assert restored == plan

        second = execute_cleaning_plan(
            source,
            restored,
        )

        assert_exact_frame(
            second.dataframe,
            expected_final(),
        )

        assert stable_audit(first.audit) == (
            stable_audit(second.audit)
        )
