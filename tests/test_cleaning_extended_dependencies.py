"""Verify ordering dependencies between cleaning operations."""

import json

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
    ConvertDatetimeOperation,
    FillMissingOperation,
    DropMissingOperation,
    HandleInfinityOperation,
)

from app.schemas.cleaning_execution import (
    CleaningExecutionAudit,
)

from app.services.cleaning_service import (
    CleaningExecutionError,
    CleaningExecutionResult,
    execute_cleaning_plan,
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


def make_frame(column, values, dtype):
    return pd.DataFrame(
        {
            column: pd.array(values, dtype=dtype),
        }
    )


def execute_verified(source, operations, expected):
    """Execute a real plan and verify its complete public contract."""

    plan = CleaningPlan(
        operations=tuple(operations),
    )

    snapshot = source.copy(deep=True)
    plan_snapshot = plan.model_dump_json()

    try:
        result = execute_cleaning_plan(
            source,
            plan,
        )

        assert type(result) is CleaningExecutionResult

        assert result.dataframe is not source

        assert_exact_frame(
            result.dataframe,
            expected,
        )

        audit = result.audit

        assert audit.status == "completed"

        assert audit.operation_count == len(operations)

        assert (
            audit.rows_before,
            audit.columns_before,
        ) == source.shape

        assert (
            audit.rows_after,
            audit.columns_after,
        ) == expected.shape

        previous_shape = source.shape

        for index, item in enumerate(audit.operations):
            assert item.operation_index == index

            assert item.operation == operations[index].operation

            assert item.metadata is not None

            assert item.metadata.operation == item.operation

            assert (
                item.rows_before,
                item.columns_before,
            ) == previous_shape

            previous_shape = (
                item.rows_after,
                item.columns_after,
            )

        assert previous_shape == expected.shape

        serialized = json.dumps(
            audit.model_dump(mode="json"),
            allow_nan=False,
        )

        restored = CleaningExecutionAudit.model_validate_json(
            serialized,
            strict=True,
        )

        assert restored == audit

        return result

    finally:
        assert_exact_frame(source, snapshot)

        assert plan.model_dump_json() == plan_snapshot


def assert_plan_failure(
    source,
    operations,
    expected_index,
    expected_operation,
):
    """Verify a failed plan without accepting source mutation."""

    plan = CleaningPlan(
        operations=tuple(operations),
    )

    snapshot = source.copy(deep=True)
    plan_snapshot = plan.model_dump_json()

    try:
        with pytest.raises(CleaningExecutionError) as caught:
            execute_cleaning_plan(source, plan)

        error = caught.value
        detail = error.to_detail()

        assert error.error_code == "OPERATION_EXECUTION_FAILED"

        assert detail.error_code == error.error_code

        assert detail.operation_index == expected_index

        assert detail.operation == expected_operation

        assert detail.stage == "execution"

        assert detail.status == "failed"

        assert detail.schema_version == "1.0"

        assert error.__cause__ is not None

        serialized = json.dumps(
            detail.model_dump(mode="json"),
            allow_nan=False,
        )

        assert type(detail).model_validate_json(
            serialized,
            strict=True,
        ) == detail

        return detail

    finally:
        assert_exact_frame(source, snapshot)

        assert plan.model_dump_json() == plan_snapshot


class TestStructuralDependencies:

    @pytest.mark.parametrize(
        "target",
        ["notes", "region"],
    )
    def test_normalization_enables_column_removal(self, target):
        source = pd.DataFrame(
            {
                "Order ID": pd.array(
                    [101, 102],
                    dtype="Int64",
                ),
                "Region": pd.array(
                    ["Mumbai", "Pune"],
                    dtype="str",
                ),
                "Notes": pd.array(
                    ["A", "B"],
                    dtype="str",
                ),
            }
        )

        normalize = NormalizeColumnsOperation()

        drop = DropColumnsOperation(
            columns=(target,),
        )

        expected = pd.DataFrame(
            {
                "order_id": pd.array(
                    [101, 102],
                    dtype="Int64",
                ),
                "region": pd.array(
                    ["Mumbai", "Pune"],
                    dtype="str",
                ),
                "notes": pd.array(
                    ["A", "B"],
                    dtype="str",
                ),
            }
        ).drop(columns=[target])

        result = execute_verified(
            source,
            (normalize, drop),
            expected,
        )

        assert result.audit.operations[0].metadata.renamed_count == 3

        assert result.audit.operations[1].metadata.columns_removed == 1

        assert_plan_failure(
            source,
            (drop, normalize),
            0,
            "drop_columns",
        )

    @pytest.mark.parametrize(
        "case,expected_values",
        [
            ("lower", ["mumbai", "pune"]),
            ("upper", ["MUMBAI", "PUNE"]),
            ("title", ["Mumbai", "Pune"]),
        ],
    )
    def test_normalization_enables_text_cleaning(
        self,
        case,
        expected_values,
    ):
        source = make_frame(
            "Customer Region",
            [" mUMBAI ", "pUNE "],
            "str",
        )

        normalize = NormalizeColumnsOperation()

        clean = CleanTextOperation(
            column="customer_region",
            case=case,
        )

        expected = make_frame(
            "customer_region",
            expected_values,
            "str",
        )

        result = execute_verified(
            source,
            (normalize, clean),
            expected,
        )

        assert result.audit.operations[1].metadata.values_changed == 2

        assert_plan_failure(
            source,
            (clean, normalize),
            0,
            "clean_text",
        )


class TestTextDependencies:

    @pytest.mark.parametrize(
        "raw",
        [" BOMBAY ", "Bombay", "BOMBAY"],
    )
    def test_text_cleaning_enables_replacement(self, raw):
        source = make_frame(
            "region",
            [raw, "Pune"],
            "str",
        )

        clean = CleanTextOperation(
            column="region",
            case="lower",
        )

        replace = ReplaceValuesOperation(
            column="region",
            old_value="bombay",
            new_value="mumbai",
        )

        correct = execute_verified(
            source,
            (clean, replace),
            make_frame(
                "region",
                ["mumbai", "pune"],
                "str",
            ),
        )

        reversed_result = execute_verified(
            source,
            (replace, clean),
            make_frame(
                "region",
                ["bombay", "pune"],
                "str",
            ),
        )

        assert correct.audit.operations[1].metadata.values_replaced == 1

        assert reversed_result.audit.operations[0].metadata.values_replaced == 0

        assert reversed_result.audit.operations[0].metadata.status == "no_change"

    @pytest.mark.parametrize(
        "keep,retained",
        [
            ("first", [0, 2]),
            ("last", [1, 2]),
        ],
    )
    def test_text_cleaning_enables_duplicate_removal(
        self,
        keep,
        retained,
    ):
        source = make_frame(
            "region",
            [" Mumbai ", "MUMBAI", "Pune"],
            "str",
        )

        clean = CleanTextOperation(
            column="region",
            case="lower",
        )

        duplicate = RemoveDuplicatesOperation(
            subset=("region",),
            keep=keep,
        )

        expected = make_frame(
            "region",
            ["mumbai", "pune"],
            "str",
        )

        expected_indexes = {
            "first": pd.RangeIndex(0, 4, 2),
            "last": pd.RangeIndex(1, 3, 1),
        }

        expected.index = expected_indexes[keep]

        assert expected.index.tolist() == retained

        correct = execute_verified(
            source,
            (clean, duplicate),
            expected,
        )

        reversed_result = execute_verified(
            source,
            (duplicate, clean),
            make_frame(
                "region",
                ["mumbai", "mumbai", "pune"],
                "str",
            ),
        )

        assert correct.audit.operations[1].metadata.rows_removed == 1

        assert reversed_result.audit.operations[0].metadata.rows_removed == 0

    @pytest.mark.parametrize(
        "keep,retained",
        [
            ("first", [0, 2]),
            ("last", [1, 2]),
        ],
    )
    def test_replacement_enables_duplicate_removal(
        self,
        keep,
        retained,
    ):
        source = make_frame(
            "region",
            ["bombay", "mumbai", "pune"],
            "str",
        )

        replace = ReplaceValuesOperation(
            column="region",
            old_value="bombay",
            new_value="mumbai",
        )

        duplicate = RemoveDuplicatesOperation(
            subset=("region",),
            keep=keep,
        )

        expected = make_frame(
            "region",
            ["mumbai", "pune"],
            "str",
        )

        expected_indexes = {
            "first": pd.RangeIndex(0, 4, 2),
            "last": pd.RangeIndex(1, 3, 1),
        }

        expected.index = expected_indexes[keep]

        assert expected.index.tolist() == retained

        correct = execute_verified(
            source,
            (replace, duplicate),
            expected,
        )

        reversed_result = execute_verified(
            source,
            (duplicate, replace),
            make_frame(
                "region",
                ["mumbai", "mumbai", "pune"],
                "str",
            ),
        )

        assert correct.audit.operations[1].metadata.rows_removed == 1

        assert reversed_result.audit.operations[0].metadata.rows_removed == 0


class TestConversionDependencies:

    @pytest.mark.parametrize(
        "invalid",
        ["invalid", "unknown", "not_available"],
    )
    def test_numeric_conversion_creates_fillable_missing_values(
        self,
        invalid,
    ):
        source = make_frame(
            "sales",
            ["100", invalid, "300"],
            "str",
        )

        convert = ConvertNumericOperation(
            column="sales",
            errors="coerce",
        )

        fill = FillMissingOperation(
            column="sales",
            strategy="constant",
            value=0,
        )

        result = execute_verified(
            source,
            (convert, fill),
            make_frame(
                "sales",
                [100, 0, 300],
                "Int64",
            ),
        )

        numeric_metadata = result.audit.operations[0].metadata

        fill_metadata = result.audit.operations[1].metadata

        assert numeric_metadata.invalid_count == 1

        assert numeric_metadata.projected_missing_count == 1

        assert fill_metadata.missing_before == 1

        assert fill_metadata.missing_after == 0

        assert fill_metadata.values_filled == 1

    @pytest.mark.parametrize(
        "invalid",
        ["invalid", "unknown"],
    )
    def test_numeric_conversion_precedes_missing_row_removal(
        self,
        invalid,
    ):
        source = make_frame(
            "sales",
            ["100", invalid, "300"],
            "str",
        )

        convert = ConvertNumericOperation(
            column="sales",
            errors="coerce",
        )

        drop = DropMissingOperation(
            subset=("sales",),
            how="any",
        )

        expected = make_frame(
            "sales",
            [100, 300],
            "Int64",
        )

        expected.index = pd.RangeIndex(
            start=0,
            stop=4,
            step=2,
        )

        correct = execute_verified(
            source,
            (convert, drop),
            expected,
        )

        reversed_result = execute_verified(
            source,
            (drop, convert),
            make_frame(
                "sales",
                [100, pd.NA, 300],
                "Int64",
            ),
        )

        assert correct.audit.operations[1].metadata.rows_removed == 1

        assert reversed_result.audit.operations[0].metadata.rows_removed == 0

    @pytest.mark.parametrize(
        "invalid",
        ["invalid", "2026-02-30"],
    )
    def test_datetime_conversion_precedes_missing_row_removal(
        self,
        invalid,
    ):
        source = make_frame(
            "order_date",
            ["2026-01-01", invalid, "2026-01-03"],
            "str",
        )

        convert = ConvertDatetimeOperation(
            column="order_date",
            date_format="%Y-%m-%d",
            errors="coerce",
        )

        drop = DropMissingOperation(
            subset=("order_date",),
            how="any",
        )

        expected = make_frame(
            "order_date",
            ["2026-01-01", "2026-01-03"],
            "datetime64[s]",
        )

        expected.index = pd.RangeIndex(
            start=0,
            stop=4,
            step=2,
        )

        correct = execute_verified(
            source,
            (convert, drop),
            expected,
        )

        reversed_result = execute_verified(
            source,
            (drop, convert),
            make_frame(
                "order_date",
                ["2026-01-01", None, "2026-01-03"],
                "datetime64[s]",
            ),
        )

        assert correct.audit.operations[0].metadata.invalid_count == 1

        assert correct.audit.operations[1].metadata.rows_removed == 1

        assert reversed_result.audit.operations[0].metadata.rows_removed == 0


class TestInfinityDependencies:

    @pytest.mark.parametrize(
        "constant",
        [0.0, 25.0, -10.0],
    )
    def test_infinity_replacement_precedes_fill(self, constant):
        source = make_frame(
            "profit",
            [100, np.inf, -np.inf, pd.NA, 500],
            "Float64",
        )

        infinity = HandleInfinityOperation(
            column="profit",
            strategy="replace_with_missing",
        )

        fill = FillMissingOperation(
            column="profit",
            strategy="constant",
            value=constant,
        )

        correct = execute_verified(
            source,
            (infinity, fill),
            make_frame(
                "profit",
                [100, constant, constant, constant, 500],
                "Float64",
            ),
        )

        reversed_result = execute_verified(
            source,
            (fill, infinity),
            make_frame(
                "profit",
                [100, pd.NA, pd.NA, constant, 500],
                "Float64",
            ),
        )

        assert correct.audit.operations[0].metadata.missing_after == 3

        assert correct.audit.operations[1].metadata.values_filled == 3

        assert reversed_result.audit.operations[0].metadata.values_filled == 1

        assert reversed_result.audit.operations[1].metadata.missing_after == 2

    @pytest.mark.parametrize(
        "infinite",
        [np.inf, -np.inf],
    )
    def test_infinity_replacement_precedes_missing_row_removal(
        self,
        infinite,
    ):
        source = make_frame(
            "profit",
            [100, infinite, pd.NA, 500],
            "Float64",
        )

        infinity = HandleInfinityOperation(
            column="profit",
            strategy="replace_with_missing",
        )

        drop = DropMissingOperation(
            subset=("profit",),
            how="any",
        )

        expected = make_frame(
            "profit",
            [100, 500],
            "Float64",
        )

        expected.index = pd.RangeIndex(
            start=0,
            stop=6,
            step=3,
        )

        reversed_expected = make_frame(
            "profit",
            [100, pd.NA, 500],
            "Float64",
        )

        reversed_expected.index = pd.Index(
            [0, 1, 3],
            dtype="int64",
        )

        correct = execute_verified(
            source,
            (infinity, drop),
            expected,
        )

        reversed_result = execute_verified(
            source,
            (drop, infinity),
            reversed_expected,
        )

        assert correct.audit.operations[1].metadata.rows_removed == 2

        assert reversed_result.audit.operations[0].metadata.rows_removed == 1


class TestReplacementDependencies:

    @pytest.mark.parametrize(
        "replacement",
        [0, 25, -10],
    )
    def test_explicit_missing_replacement_precedes_fill(
        self,
        replacement,
    ):
        source = make_frame(
            "sales",
            [100, -999, 300],
            "Int64",
        )

        replace = ReplaceValuesOperation(
            column="sales",
            old_value=-999,
            new_value=None,
        )

        fill = FillMissingOperation(
            column="sales",
            strategy="constant",
            value=replacement,
        )

        correct = execute_verified(
            source,
            (replace, fill),
            make_frame(
                "sales",
                [100, replacement, 300],
                "Int64",
            ),
        )

        reversed_result = execute_verified(
            source,
            (fill, replace),
            make_frame(
                "sales",
                [100, pd.NA, 300],
                "Int64",
            ),
        )

        assert correct.audit.operations[0].metadata.missing_after == 1

        assert correct.audit.operations[1].metadata.values_filled == 1

        assert reversed_result.audit.operations[0].metadata.values_filled == 0

    @pytest.mark.parametrize(
        "token",
        ["inf", "-inf", "Infinity", "-Infinity"],
    )
    def test_explicit_text_replacement_enables_numeric_conversion(
        self,
        token,
    ):
        source = make_frame(
            "sales",
            ["100", token, "300"],
            "str",
        )

        replace = ReplaceValuesOperation(
            column="sales",
            old_value=token,
            new_value="0",
        )

        convert = ConvertNumericOperation(
            column="sales",
            errors="coerce",
        )

        assert_plan_failure(
            source,
            (convert, replace),
            0,
            "convert_numeric",
        )

        result = execute_verified(
            source,
            (replace, convert),
            make_frame(
                "sales",
                [100, 0, 300],
                "Int64",
            ),
        )

        assert result.audit.operations[0].metadata.values_replaced == 1

        assert result.audit.operations[1].metadata.invalid_count == 0


class TestDependencyFailureRecovery:

    @pytest.mark.parametrize(
        "operation",
        [
            CleanTextOperation(
                column="notes",
                case="lower",
            ),
            ReplaceValuesOperation(
                column="notes",
                old_value=" A ",
                new_value="B",
            ),
            FillMissingOperation(
                column="notes",
                strategy="constant",
                value="unknown",
            ),
            ConvertNumericOperation(
                column="notes",
                errors="coerce",
            ),
        ],
        ids=[
            "clean-text",
            "replace-values",
            "fill-missing",
            "convert-numeric",
        ],
    )
    def test_removed_column_failure_and_corrected_plan(
        self,
        operation,
    ):
        source = pd.DataFrame(
            {
                "order_id": pd.array(
                    [101, 102, 103],
                    dtype="Int64",
                ),
                "notes": pd.array(
                    [" A ", "200", "300"],
                    dtype="str",
                ),
            }
        )

        drop = DropColumnsOperation(
            columns=("notes",),
        )

        detail = assert_plan_failure(
            source,
            (drop, operation),
            1,
            operation.operation,
        )

        assert detail.operation_index == 1

        expected = make_frame(
            "order_id",
            [101, 102, 103],
            "Int64",
        )

        first = execute_verified(
            source,
            (operation, drop),
            expected,
        )

        second = execute_verified(
            source,
            (operation, drop),
            expected,
        )

        assert first.dataframe is not second.dataframe

        first.dataframe.loc[0, "order_id"] = 999

        assert_exact_frame(
            second.dataframe,
            expected,
        )

        assert source.loc[0, "order_id"] == 101

    def test_failure_after_normalization_and_recovery(self):
        source = pd.DataFrame(
            {
                "Order ID": pd.array(
                    [101, 102],
                    dtype="Int64",
                ),
                "Region": pd.array(
                    [" Mumbai ", "PUNE"],
                    dtype="str",
                ),
            }
        )

        normalize = NormalizeColumnsOperation()

        incorrect = CleanTextOperation(
            column="Region",
            case="lower",
        )

        corrected = CleanTextOperation(
            column="region",
            case="lower",
        )

        assert_plan_failure(
            source,
            (normalize, incorrect),
            1,
            "clean_text",
        )

        expected = pd.DataFrame(
            {
                "order_id": pd.array(
                    [101, 102],
                    dtype="Int64",
                ),
                "region": pd.array(
                    ["mumbai", "pune"],
                    dtype="str",
                ),
            }
        )

        result = execute_verified(
            source,
            (normalize, corrected),
            expected,
        )

        assert result.audit.operations[1].metadata.values_changed == 2
