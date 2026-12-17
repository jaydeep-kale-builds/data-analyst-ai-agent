"""Regression tests for strict and sequential cleaning execution."""

from unittest.mock import patch

import pandas as pd
import pytest

from app.schemas.cleaning import (
    CleaningPlan,
    NormalizeColumnsOperation,
    RemoveDuplicatesOperation,
    ConvertNumericOperation,
    ConvertDatetimeOperation,
    FillMissingOperation,
    DropMissingOperation,
    DropColumnsOperation,
    CleanTextOperation,
    ReplaceValuesOperation,
    HandleInfinityOperation,
)

from app.schemas.cleaning_execution import (
    CleaningExecutionAudit,
    CleaningOperationAudit,
)

from app.services import cleaning_service as service


class UnsupportedDropColumnsOperation(DropColumnsOperation):
    """Operation subclass outside the exact-type allowlist."""

    pass


class UnsupportedCleanTextOperation(CleanTextOperation):
    """Operation subclass outside the exact-type allowlist."""

    pass


class UnsupportedReplaceValuesOperation(ReplaceValuesOperation):
    """Operation subclass outside the exact-type allowlist."""

    pass


class UnsupportedHandleInfinityOperation(HandleInfinityOperation):
    """Operation subclass outside the exact-type allowlist."""

    pass


# -------------------------------------------------
# Shared fixtures
# -------------------------------------------------


@pytest.fixture
def source_frame():
    return pd.DataFrame(
        {
            "Sales Amount": [
                "100",
                "100",
                "invalid",
                "300",
            ],
            "Order Date": [
                "2026-01-01",
                "2026-01-01",
                "2026-01-02",
                "2026-01-03",
            ],
            "Region": [
                "Mumbai",
                "Mumbai",
                "Pune",
                "Delhi",
            ],
        },
        index=pd.Index(
            [10, 10, 20, 30],
            name="transaction_id",
        ),
    )


@pytest.fixture
def cleaning_plan():
    return CleaningPlan(
        description="Dependent sales cleaning plan.",
        operations=(
            NormalizeColumnsOperation(),
            RemoveDuplicatesOperation(),
            ConvertNumericOperation(
                column="sales_amount",
                errors="coerce",
            ),
            FillMissingOperation(
                column="sales_amount",
                strategy="mean",
            ),
            ConvertDatetimeOperation(
                column="order_date",
            ),
        ),
    )


@pytest.fixture
def expected_frame():
    return pd.DataFrame(
        {
            "sales_amount": pd.array(
                [100, 200, 300],
                dtype="Int64",
            ),
            "order_date": pd.array(
                [
                    "2026-01-01",
                    "2026-01-02",
                    "2026-01-03",
                ],
                dtype="datetime64[s]",
            ),
            "region": [
                "Mumbai",
                "Pune",
                "Delhi",
            ],
        },
        index=pd.Index(
            [10, 20, 30],
            name="transaction_id",
        ),
    )


def assert_frame_preserved(actual, expected):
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


def assert_execution_error(
    error,
    *,
    index=None,
    operation=None,
):
    assert error.operation_index == index

    if operation is not None:
        assert error.operation == operation


# -------------------------------------------------
# 1. Strict cleaning plan validation
# -------------------------------------------------


class TestCleaningPlanValidation:

    def test_valid_plan_reconstruction(
        self,
        cleaning_plan,
    ):
        validated = service.validate_cleaning_plan(
            cleaning_plan,
        )

        assert type(validated) is CleaningPlan
        assert validated == cleaning_plan
        assert validated is not cleaning_plan

        assert all(
            actual is not original
            for actual, original in zip(
                validated.operations,
                cleaning_plan.operations,
            )
        )

    @pytest.mark.parametrize(
        "candidate",
        [
            None,
            True,
            [],
            {},
            "normalize_columns",
        ],
        ids=[
            "none",
            "boolean",
            "list",
            "dictionary",
            "string",
        ],
    )
    def test_invalid_plan_type(self, candidate):

        with pytest.raises(
            service.CleaningExecutionError,
        ) as captured:

            service.validate_cleaning_plan(candidate)

        assert_execution_error(captured.value)

    @pytest.mark.parametrize(
        "updates",
        [
            {"schema_version": "2.0"},
            {"description": None},
            {"description": 123},
            {"description": "x" * 2001},
            {"operations": ()},
            {"operations": None},
            {
                "operations": [
                    NormalizeColumnsOperation(),
                ],
            },
            {
                "operations": tuple(
                    NormalizeColumnsOperation()
                    for _ in range(101)
                ),
            },
        ],
        ids=[
            "invalid-version",
            "null-description",
            "numeric-description",
            "oversized-description",
            "empty-operations",
            "null-operations",
            "mutable-operations",
            "too-many-operations",
        ],
    )
    def test_corrupted_outer_fields(
        self,
        cleaning_plan,
        updates,
    ):
        candidate = cleaning_plan.model_copy(
            update=updates,
        )

        with pytest.raises(
            service.CleaningExecutionError,
        ) as captured:

            service.validate_cleaning_plan(candidate)

        assert_execution_error(captured.value)

    @pytest.mark.parametrize(
        "operation",
        [
            UnsupportedDropColumnsOperation(
                columns=("region",),
            ),
            UnsupportedCleanTextOperation(
                column="region",
            ),
            UnsupportedReplaceValuesOperation(
                column="region",
                old_value="Mumbai",
                new_value="Pune",
            ),
            UnsupportedHandleInfinityOperation(
                column="sales_amount",
            ),
        ],
        ids=[
            "drop-columns",
            "clean-text",
            "replace-values",
            "handle-infinity",
        ],
    )
    def test_unsupported_operation(
        self,
        operation,
    ):
        plan = CleaningPlan(
            operations=(
                NormalizeColumnsOperation(),
                operation,
            ),
        )

        with pytest.raises(
            service.CleaningExecutionError,
        ) as captured:

            service.validate_cleaning_plan(plan)

        assert_execution_error(
            captured.value,
            index=1,
        )

    @pytest.mark.parametrize(
        "operation",
        [
            NormalizeColumnsOperation().model_copy(
                update={"operation": "invalid"},
            ),
            RemoveDuplicatesOperation().model_copy(
                update={"keep": "invalid"},
            ),
            ConvertNumericOperation(
                column="sales_amount",
            ).model_copy(
                update={"errors": "ignore"},
            ),
            ConvertDatetimeOperation(
                column="order_date",
            ).model_copy(
                update={"utc": "true"},
            ),
            FillMissingOperation(
                column="sales_amount",
                strategy="mean",
            ).model_copy(
                update={"strategy": "invalid"},
            ),
            DropMissingOperation(
                subset=("sales_amount",),
            ).model_copy(
                update={"subset": ["sales_amount"]},
            ),
        ],
        ids=[
            "normalize",
            "duplicates",
            "numeric",
            "datetime",
            "fill-missing",
            "drop-missing",
        ],
    )
    def test_corrupted_nested_operation(
        self,
        cleaning_plan,
        operation,
    ):
        candidate = cleaning_plan.model_copy(
            update={
                "operations": (
                    *cleaning_plan.operations,
                    operation,
                ),
            },
        )

        with pytest.raises(
            service.CleaningExecutionError,
        ) as captured:

            service.validate_cleaning_plan(candidate)

        assert_execution_error(
            captured.value,
            index=5,
        )

    def test_original_plan_preservation(
        self,
        cleaning_plan,
    ):
        before = cleaning_plan.model_dump_json()

        service.validate_cleaning_plan(
            cleaning_plan,
        )

        assert cleaning_plan.model_dump_json() == before


# -------------------------------------------------
# 2. Successful sequential execution
# -------------------------------------------------


class TestSequentialExecution:

    def test_dependent_operations(
        self,
        source_frame,
        cleaning_plan,
        expected_frame,
    ):
        snapshot = source_frame.copy(deep=True)

        with patch.object(
            service,
            "execute_cleaning_operation",
            wraps=service.execute_cleaning_operation,
        ) as executor:

            result = service.execute_cleaning_plan(
                source_frame,
                cleaning_plan,
            )

        assert executor.call_count == 5

        assert [
            call.args[1].operation
            for call in executor.call_args_list
        ] == [
            operation.operation
            for operation in cleaning_plan.operations
        ]

        assert all(
            call.args[0] is not source_frame
            for call in executor.call_args_list
        )

        assert type(result) is (
            service.CleaningExecutionResult
        )

        assert result.dataframe is not source_frame

        assert_frame_preserved(
            result.dataframe,
            expected_frame,
        )

        assert_frame_preserved(
            source_frame,
            snapshot,
        )

    def test_consolidated_audit(
        self,
        source_frame,
        cleaning_plan,
    ):
        result = service.execute_cleaning_plan(
            source_frame,
            cleaning_plan,
        )

        audit = result.audit

        assert type(audit) is CleaningExecutionAudit
        assert audit.status == "completed"
        assert audit.operation_count == 5

        assert [
            item.operation_index
            for item in audit.operations
        ] == list(range(5))

        assert [
            item.operation
            for item in audit.operations
        ] == [
            item.operation
            for item in cleaning_plan.operations
        ]

        assert (
            audit.rows_before,
            audit.rows_after,
        ) == (4, 3)

        assert (
            audit.columns_before,
            audit.columns_after,
        ) == (3, 3)

        assert audit.rows_removed == 1
        assert audit.columns_removed == 0

        assert [
            (item.rows_before, item.rows_after)
            for item in audit.operations
        ] == [
            (4, 4),
            (4, 3),
            (3, 3),
            (3, 3),
            (3, 3),
        ]

        assert all(
            item.execution_duration_ms >= 0
            for item in audit.operations
        )

        assert audit.execution_duration_ms >= sum(
            item.execution_duration_ms
            for item in audit.operations
        )

        restored = (
            CleaningExecutionAudit.model_validate_json(
                audit.model_dump_json(),
            )
        )

        assert restored == audit

    def test_result_independence(
        self,
        source_frame,
        cleaning_plan,
    ):
        snapshot = source_frame.copy(deep=True)

        result = service.execute_cleaning_plan(
            source_frame,
            cleaning_plan,
        )

        result.dataframe.iloc[0, 0] = 999

        assert_frame_preserved(
            source_frame,
            snapshot,
        )

    def test_single_operation_plan(
        self,
        source_frame,
    ):
        plan = CleaningPlan(
            operations=(
                NormalizeColumnsOperation(),
            ),
        )

        result = service.execute_cleaning_plan(
            source_frame,
            plan,
        )

        expected = source_frame.rename(
            columns={
                "Sales Amount": "sales_amount",
                "Order Date": "order_date",
                "Region": "region",
            },
        )

        assert result.audit.operation_count == 1

        assert (
            result.audit.operations[0].operation_index
            == 0
        )

        assert_frame_preserved(
            result.dataframe,
            expected,
        )

    def test_original_six_operations(
        self,
        source_frame,
        cleaning_plan,
        expected_frame,
    ):
        plan = CleaningPlan(
            operations=(
                *cleaning_plan.operations,
                DropMissingOperation(
                    subset=("sales_amount",),
                ),
            ),
        )

        result = service.execute_cleaning_plan(
            source_frame,
            plan,
        )

        assert result.audit.operation_count == 6

        assert_frame_preserved(
            result.dataframe,
            expected_frame,
        )

    def test_maximum_plan_size(self):

        source = pd.DataFrame(
            {"sales": [100, 200]},
        )

        plan = CleaningPlan(
            operations=tuple(
                NormalizeColumnsOperation()
                for _ in range(100)
            ),
        )

        result = service.execute_cleaning_plan(
            source,
            plan,
        )

        assert result.audit.operation_count == 100

        assert [
            item.operation_index
            for item in result.audit.operations
        ] == list(range(100))

        assert_frame_preserved(
            result.dataframe,
            source,
        )

        assert result.dataframe is not source

    def test_multiple_row_removal_operations(self):

        source = pd.DataFrame(
            {
                "sales": pd.array(
                    [100, 100, None, 300],
                    dtype="Int64",
                ),
            },
            index=pd.Index(
                [7, 7, 8, 9],
                name="transaction_id",
            ),
        )

        snapshot = source.copy(deep=True)

        plan = CleaningPlan(
            operations=(
                RemoveDuplicatesOperation(),
                DropMissingOperation(
                    subset=("sales",),
                ),
            ),
        )

        result = service.execute_cleaning_plan(
            source,
            plan,
        )

        assert_frame_preserved(
            result.dataframe,
            source.iloc[[0, 3]],
        )

        assert result.audit.rows_removed == 2

        assert [
            (item.rows_before, item.rows_after)
            for item in result.audit.operations
        ] == [(4, 3), (3, 2)]

        assert_frame_preserved(
            source,
            snapshot,
        )


# -------------------------------------------------
# 3. Source boundary
# -------------------------------------------------


class TestSequentialSourceBoundary:

    @pytest.mark.parametrize(
        "source",
        [
            None,
            [],
            pd.Series([100]),
            pd.DataFrame(columns=["sales"]),
            pd.DataFrame(index=[0, 1]),
        ],
        ids=[
            "none",
            "list",
            "series",
            "zero-rows",
            "zero-columns",
        ],
    )
    def test_invalid_source(
        self,
        source,
        cleaning_plan,
    ):
        with patch.object(
            service,
            "execute_cleaning_operation",
        ) as guard:

            with pytest.raises(
                service.CleaningExecutionError,
            ) as captured:

                service.execute_cleaning_plan(
                    source,
                    cleaning_plan,
                )

            guard.assert_not_called()

        assert_execution_error(captured.value)


# -------------------------------------------------
# 4. Complete preflight validation
# -------------------------------------------------


class TestSequentialPreflight:

    @pytest.mark.parametrize(
        "kind, expected_index",
        [
            ("none", None),
            ("empty", None),
            ("unsupported", 5),
            ("corrupted", 5),
        ],
    )
    def test_reject_before_execution(
        self,
        source_frame,
        cleaning_plan,
        kind,
        expected_index,
    ):
        snapshot = source_frame.copy(deep=True)

        if kind == "none":
            candidate = None

        elif kind == "empty":
            candidate = cleaning_plan.model_copy(
                update={"operations": ()},
            )

        elif kind == "unsupported":
            candidate = CleaningPlan(
                operations=(
                    *cleaning_plan.operations,
                    UnsupportedDropColumnsOperation(
                        columns=("region",),
                    ),
                ),
            )

        else:
            candidate = cleaning_plan.model_copy(
                update={
                    "operations": (
                        *cleaning_plan.operations,
                        ConvertNumericOperation(
                            column="sales_amount",
                        ).model_copy(
                            update={"errors": "ignore"},
                        ),
                    ),
                },
            )

        with patch.object(
            service,
            "execute_cleaning_operation",
        ) as guard:

            with pytest.raises(
                service.CleaningExecutionError,
            ) as captured:

                service.execute_cleaning_plan(
                    source_frame,
                    candidate,
                )

            guard.assert_not_called()

        assert_execution_error(
            captured.value,
            index=expected_index,
        )

        assert_frame_preserved(
            source_frame,
            snapshot,
        )


# -------------------------------------------------
# 5. Failure isolation
# -------------------------------------------------


class TestSequentialFailureHandling:

    def test_actual_engine_failure(
        self,
        source_frame,
    ):
        snapshot = source_frame.copy(deep=True)

        plan = CleaningPlan(
            operations=(
                NormalizeColumnsOperation(),
                RemoveDuplicatesOperation(),
                ConvertNumericOperation(
                    column="sales_amount",
                    errors="raise",
                ),
                FillMissingOperation(
                    column="sales_amount",
                    strategy="mean",
                ),
            ),
        )

        with patch.object(
            service,
            "execute_cleaning_operation",
            wraps=service.execute_cleaning_operation,
        ) as executor:

            with pytest.raises(
                service.CleaningExecutionError,
            ) as captured:

                service.execute_cleaning_plan(
                    source_frame,
                    plan,
                )

        assert executor.call_count == 3

        error = captured.value

        assert_execution_error(
            error,
            index=2,
            operation="convert_numeric",
        )

        assert isinstance(
            error.__cause__,
            service.CleaningExecutionError,
        )

        assert error.__cause__.__cause__ is not None

        assert_frame_preserved(
            source_frame,
            snapshot,
        )

    @pytest.mark.parametrize(
        "failure_index",
        [0, 2, 4],
        ids=["first", "middle", "last"],
    )
    def test_injected_dependency_failure(
        self,
        source_frame,
        cleaning_plan,
        failure_index,
    ):
        snapshot = source_frame.copy(deep=True)

        original = service.execute_cleaning_operation

        injected = RuntimeError(
            "Simulated dependency failure.",
        )

        calls = []

        def failing_executor(source, operation):

            index = len(calls)

            calls.append(operation.operation)

            if index == failure_index:
                raise injected

            return original(source, operation)

        with patch.object(
            service,
            "execute_cleaning_operation",
            side_effect=failing_executor,
        ):

            with pytest.raises(
                service.CleaningExecutionError,
            ) as captured:

                service.execute_cleaning_plan(
                    source_frame,
                    cleaning_plan,
                )

        assert calls == [
            operation.operation
            for operation in cleaning_plan.operations[
                :failure_index + 1
            ]
        ]

        assert_execution_error(
            captured.value,
            index=failure_index,
            operation=cleaning_plan.operations[
                failure_index
            ].operation,
        )

        assert captured.value.__cause__ is injected

        assert_frame_preserved(
            source_frame,
            snapshot,
        )

    def test_column_validation_uses_current_dataset(
        self,
        source_frame,
    ):
        snapshot = source_frame.copy(deep=True)

        plan = CleaningPlan(
            operations=(
                NormalizeColumnsOperation(),
                ConvertNumericOperation(
                    column="Sales Amount",
                    errors="coerce",
                ),
            ),
        )

        with pytest.raises(
            service.CleaningExecutionError,
        ) as captured:

            service.execute_cleaning_plan(
                source_frame,
                plan,
            )

        assert_execution_error(
            captured.value,
            index=1,
            operation="convert_numeric",
        )

        assert_frame_preserved(
            source_frame,
            snapshot,
        )


# -------------------------------------------------
# 6. Result and audit boundaries
# -------------------------------------------------


class TestSequentialResultBoundary:

    @pytest.mark.parametrize(
        "invalid_result",
        [
            None,
            {},
            pd.DataFrame({"sales": [100]}),
        ],
        ids=[
            "none",
            "dictionary",
            "dataframe",
        ],
    )
    def test_invalid_return_structure(
        self,
        source_frame,
        cleaning_plan,
        invalid_result,
    ):
        snapshot = source_frame.copy(deep=True)

        with patch.object(
            service,
            "execute_cleaning_operation",
            return_value=invalid_result,
        ) as executor:

            with pytest.raises(
                service.CleaningExecutionError,
            ) as captured:

                service.execute_cleaning_plan(
                    source_frame,
                    cleaning_plan,
                )

            executor.assert_called_once()

        assert_execution_error(
            captured.value,
            index=0,
            operation="normalize_columns",
        )

        assert isinstance(
            captured.value.__cause__,
            TypeError,
        )

        assert_frame_preserved(
            source_frame,
            snapshot,
        )

    def test_incorrect_audit_operation(
        self,
        source_frame,
        cleaning_plan,
    ):
        snapshot = source_frame.copy(deep=True)

        incorrect = service.execute_cleaning_operation(
            source_frame,
            RemoveDuplicatesOperation(),
        )

        with patch.object(
            service,
            "execute_cleaning_operation",
            return_value=incorrect,
        ):

            with pytest.raises(
                service.CleaningExecutionError,
            ) as captured:

                service.execute_cleaning_plan(
                    source_frame,
                    cleaning_plan,
                )

        assert_execution_error(
            captured.value,
            index=0,
            operation="normalize_columns",
        )

        assert isinstance(
            captured.value.__cause__,
            ValueError,
        )

        assert_frame_preserved(
            source_frame,
            snapshot,
        )

    @pytest.mark.parametrize(
        "alias",
        ["working", "original"],
    )
    def test_dataframe_alias_rejection(
        self,
        source_frame,
        cleaning_plan,
        alias,
    ):
        snapshot = source_frame.copy(deep=True)

        original = service.execute_cleaning_operation

        def alias_executor(source, operation):

            valid = original(source, operation)

            aliased_frame = (
                source
                if alias == "working"
                else source_frame
            )

            return service.CleaningExecutionResult(
                dataframe=aliased_frame,
                audit=valid.audit,
            )

        with patch.object(
            service,
            "execute_cleaning_operation",
            side_effect=alias_executor,
        ):

            with pytest.raises(
                service.CleaningExecutionError,
            ) as captured:

                service.execute_cleaning_plan(
                    source_frame,
                    cleaning_plan,
                )

        assert_execution_error(
            captured.value,
            index=0,
            operation="normalize_columns",
        )

        assert isinstance(
            captured.value.__cause__,
            ValueError,
        )

        assert_frame_preserved(
            source_frame,
            snapshot,
        )

    def test_incorrect_input_dimensions(
        self,
        source_frame,
        cleaning_plan,
    ):
        snapshot = source_frame.copy(deep=True)

        output = source_frame.iloc[:3].copy()

        operation_audit = CleaningOperationAudit(
            operation_index=0,
            operation="normalize_columns",
            rows_before=3,
            rows_after=3,
            columns_before=3,
            columns_after=3,
            execution_duration_ms=1.0,
        )

        audit = CleaningExecutionAudit(
            rows_before=3,
            rows_after=3,
            columns_before=3,
            columns_after=3,
            operations=(operation_audit,),
            execution_duration_ms=2.0,
        )

        incorrect = service.CleaningExecutionResult(
            dataframe=output,
            audit=audit,
        )

        with patch.object(
            service,
            "execute_cleaning_operation",
            return_value=incorrect,
        ):

            with pytest.raises(
                service.CleaningExecutionError,
            ) as captured:

                service.execute_cleaning_plan(
                    source_frame,
                    cleaning_plan,
                )

        assert_execution_error(
            captured.value,
            index=0,
            operation="normalize_columns",
        )

        assert isinstance(
            captured.value.__cause__,
            ValueError,
        )

        assert_frame_preserved(
            source_frame,
            snapshot,
        )

    def test_multiple_audits_in_single_result(
        self,
        source_frame,
        cleaning_plan,
    ):
        snapshot = source_frame.copy(deep=True)

        first = CleaningOperationAudit(
            operation_index=0,
            operation="normalize_columns",
            rows_before=4,
            rows_after=4,
            columns_before=3,
            columns_after=3,
            execution_duration_ms=1.0,
        )

        second = CleaningOperationAudit(
            operation_index=1,
            operation="normalize_columns",
            rows_before=4,
            rows_after=4,
            columns_before=3,
            columns_after=3,
            execution_duration_ms=1.0,
        )

        audit = CleaningExecutionAudit(
            rows_before=4,
            rows_after=4,
            columns_before=3,
            columns_after=3,
            operations=(first, second),
            execution_duration_ms=3.0,
        )

        incorrect = service.CleaningExecutionResult(
            dataframe=source_frame.copy(deep=True),
            audit=audit,
        )

        with patch.object(
            service,
            "execute_cleaning_operation",
            return_value=incorrect,
        ):

            with pytest.raises(
                service.CleaningExecutionError,
            ) as captured:

                service.execute_cleaning_plan(
                    source_frame,
                    cleaning_plan,
                )

        assert_execution_error(
            captured.value,
            index=0,
            operation="normalize_columns",
        )

        assert isinstance(
            captured.value.__cause__,
            ValueError,
        )

        assert_frame_preserved(
            source_frame,
            snapshot,
        )
