"""Regression tests for structured cleaning failures."""

from unittest.mock import patch

import pandas as pd
import pytest

from app.schemas.cleaning import (
    CleaningPlan,
    ConvertNumericOperation,
    DropColumnsOperation,
    NormalizeColumnsOperation,
)
from app.schemas.cleaning_error import CleaningErrorDetail
from app.services import cleaning_service as service


class UnsupportedDropColumnsOperation(DropColumnsOperation):
    """Operation subclass outside the exact-type allowlist."""

    pass


@pytest.fixture
def source():
    return pd.DataFrame(
        {
            "Sales Amount": ["100", "invalid", "300"],
            "Region": ["Mumbai", "Pune", "Delhi"],
        },
        index=pd.Index(
            [10, 10, 20],
            name="transaction_id",
        ),
    )


@pytest.fixture
def normalize():
    return NormalizeColumnsOperation()


@pytest.fixture
def numeric():
    return ConvertNumericOperation(
        column="sales_amount",
        errors="raise",
    )


@pytest.fixture
def coerce():
    return ConvertNumericOperation(
        column="sales_amount",
        errors="coerce",
    )


def assert_error(
    error,
    code,
    stage,
    *,
    index=None,
    operation=None,
):
    detail = error.to_detail()

    assert type(detail) is CleaningErrorDetail
    assert detail.schema_version == "1.0"
    assert detail.status == "failed"
    assert detail.error_code == code
    assert detail.stage == stage
    assert detail.operation_index == index
    assert detail.operation == operation

    assert error.error_code == code
    assert error.stage == stage
    assert error.operation_index == index
    assert error.operation == operation

    assert (
        CleaningErrorDetail.model_validate_json(
            detail.model_dump_json(),
            strict=True,
        )
        == detail
    )

    return detail


class TestErrorClassification:

    @pytest.mark.parametrize(
        "executor_name",
        [
            "execute_cleaning_operation",
            "execute_cleaning_plan",
        ],
    )
    @pytest.mark.parametrize(
        "source_factory",
        [
            lambda: None,
            lambda: [],
            lambda: pd.Series([1, 2]),
            lambda: pd.DataFrame(columns=["sales"]),
            lambda: pd.DataFrame(index=[0, 1]),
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
        executor_name,
        source_factory,
        normalize,
    ):
        executor = getattr(service, executor_name)

        request = (
            CleaningPlan(operations=(normalize,))
            if executor_name == "execute_cleaning_plan"
            else normalize
        )

        with patch.object(
            service,
            "_dispatch_cleaning_engine",
        ) as guard:

            with pytest.raises(
                service.CleaningExecutionError
            ) as caught:
                executor(source_factory(), request)

            guard.assert_not_called()

        assert_error(
            caught.value,
            "INVALID_SOURCE",
            "validation",
        )

    @pytest.mark.parametrize(
        "invalid_plan",
        [None, [], {}, True, "invalid"],
    )
    def test_invalid_plan_type(
        self,
        source,
        invalid_plan,
    ):
        with pytest.raises(
            service.CleaningExecutionError
        ) as caught:
            service.execute_cleaning_plan(
                source,
                invalid_plan,
            )

        assert_error(
            caught.value,
            "INVALID_PLAN",
            "validation",
        )

    @pytest.mark.parametrize(
        "updates",
        [
            {"schema_version": "2.0"},
            {"operations": ()},
            {"description": None},
            {"description": "x" * 2001},
        ],
        ids=[
            "version",
            "empty-operations",
            "invalid-description",
            "long-description",
        ],
    )
    def test_corrupted_plan(
        self,
        source,
        normalize,
        updates,
    ):
        plan = CleaningPlan(
            operations=(normalize,)
        ).model_copy(update=updates)

        with patch.object(
            service,
            "execute_cleaning_operation",
        ) as guard:

            with pytest.raises(
                service.CleaningExecutionError
            ) as caught:
                service.execute_cleaning_plan(
                    source,
                    plan,
                )

            guard.assert_not_called()

        assert_error(
            caught.value,
            "INVALID_PLAN",
            "validation",
        )

    def test_unsupported_operation(self, source):
        operation = UnsupportedDropColumnsOperation(
            columns=("Region",)
        )

        with pytest.raises(
            service.CleaningExecutionError
        ) as caught:
            service.execute_cleaning_operation(
                source,
                operation,
            )

        assert_error(
            caught.value,
            "UNSUPPORTED_OPERATION",
            "validation",
        )

    def test_invalid_discriminator(
        self,
        source,
        normalize,
    ):
        operation = normalize.model_copy(
            update={"operation": "invalid"}
        )

        with pytest.raises(
            service.CleaningExecutionError
        ) as caught:
            service.execute_cleaning_operation(
                source,
                operation,
            )

        assert_error(
            caught.value,
            "INVALID_OPERATION",
            "validation",
        )

    def test_invalid_numeric_configuration(
        self,
        source,
        numeric,
    ):
        operation = numeric.model_copy(
            update={"errors": "ignore"}
        )

        with pytest.raises(
            service.CleaningExecutionError
        ) as caught:
            service.execute_cleaning_operation(
                source,
                operation,
            )

        assert_error(
            caught.value,
            "INVALID_OPERATION",
            "validation",
            operation="convert_numeric",
        )


class TestExecutionErrorPropagation:

    def test_actual_numeric_failure(
        self,
        source,
        normalize,
        numeric,
    ):
        normalized = service.execute_cleaning_operation(
            source,
            normalize,
        ).dataframe

        with pytest.raises(
            service.CleaningExecutionError
        ) as caught:
            service.execute_cleaning_operation(
                normalized,
                numeric,
            )

        assert_error(
            caught.value,
            "OPERATION_EXECUTION_FAILED",
            "execution",
            index=0,
            operation="convert_numeric",
        )

        assert caught.value.__cause__ is not None

    def test_sequential_numeric_failure(
        self,
        source,
        normalize,
        numeric,
    ):
        snapshot = source.copy(deep=True)

        plan = CleaningPlan(
            operations=(normalize, numeric)
        )

        with pytest.raises(
            service.CleaningExecutionError
        ) as caught:
            service.execute_cleaning_plan(
                source,
                plan,
            )

        assert_error(
            caught.value,
            "OPERATION_EXECUTION_FAILED",
            "execution",
            index=1,
            operation="convert_numeric",
        )

        cause = caught.value.__cause__

        assert isinstance(
            cause,
            service.CleaningExecutionError,
        )

        assert cause.operation_index == 0
        assert cause.__cause__ is not None

        pd.testing.assert_frame_equal(
            source,
            snapshot,
            check_exact=True,
        )

    @pytest.mark.parametrize(
        "unsupported",
        [True, False],
    )
    def test_complete_preflight(
        self,
        source,
        normalize,
        numeric,
        unsupported,
    ):
        if unsupported:
            invalid = UnsupportedDropColumnsOperation(
                columns=("Region",)
            )
            code = "UNSUPPORTED_OPERATION"
            operation_name = None
        else:
            invalid = numeric.model_copy(
                update={"errors": "ignore"}
            )
            code = "INVALID_OPERATION"
            operation_name = "convert_numeric"

        plan = CleaningPlan(
            operations=(normalize, invalid)
        )

        with patch.object(
            service,
            "execute_cleaning_operation",
        ) as guard:

            with pytest.raises(
                service.CleaningExecutionError
            ) as caught:
                service.execute_cleaning_plan(
                    source,
                    plan,
                )

            guard.assert_not_called()

        assert_error(
            caught.value,
            code,
            "validation",
            index=1,
            operation=operation_name,
        )

    def test_plan_initialization_failure(
        self,
        source,
        normalize,
    ):
        plan = CleaningPlan(
            operations=(normalize,)
        )

        injected = RuntimeError(
            "Private initialization failure"
        )

        with patch.object(
            pd.DataFrame,
            "copy",
            side_effect=injected,
        ):

            with pytest.raises(
                service.CleaningExecutionError
            ) as caught:
                service.execute_cleaning_plan(
                    source,
                    plan,
                )

        assert_error(
            caught.value,
            "PLAN_EXECUTION_FAILED",
            "execution",
        )

        assert caught.value.__cause__ is injected


class TestAuditErrorPropagation:

    def test_invalid_metadata_type(
        self,
        source,
        normalize,
    ):
        with patch.object(
            service,
            "_dispatch_cleaning_engine",
            return_value=(source.copy(deep=True), []),
        ):

            with pytest.raises(
                service.CleaningExecutionError
            ) as caught:
                service.execute_cleaning_operation(
                    source,
                    normalize,
                )

        assert_error(
            caught.value,
            "METADATA_VALIDATION_FAILED",
            "audit",
            index=0,
            operation="normalize_columns",
        )

    def test_sequential_metadata_failure(
        self,
        source,
        normalize,
        coerce,
    ):
        snapshot = source.copy(deep=True)

        plan = CleaningPlan(
            operations=(normalize, coerce)
        )

        original_builder = service.build_operation_metadata

        injected = RuntimeError(
            "PRIVATE_METADATA_VALUE"
        )

        def fail_second(*args, **kwargs):
            operation = (
                args[0]
                if args
                else kwargs["operation"]
            )

            if operation.operation == "convert_numeric":
                raise injected

            return original_builder(*args, **kwargs)

        with patch.object(
            service,
            "build_operation_metadata",
            side_effect=fail_second,
        ) as mocked:

            with pytest.raises(
                service.CleaningExecutionError
            ) as caught:
                service.execute_cleaning_plan(
                    source,
                    plan,
                )

            assert mocked.call_count == 2

        detail = assert_error(
            caught.value,
            "METADATA_VALIDATION_FAILED",
            "audit",
            index=1,
            operation="convert_numeric",
        )

        assert (
            "PRIVATE_METADATA_VALUE"
            not in detail.model_dump_json()
        )

        cause = caught.value.__cause__

        assert isinstance(
            cause,
            service.CleaningExecutionError,
        )

        assert cause.operation_index == 0
        assert cause.__cause__ is injected

        pd.testing.assert_frame_equal(
            source,
            snapshot,
            check_exact=True,
        )

    def test_sequential_audit_mismatch(
        self,
        source,
        normalize,
        coerce,
    ):
        result = service.execute_cleaning_operation(
            source,
            normalize,
        )

        plan = CleaningPlan(
            operations=(coerce,)
        )

        with patch.object(
            service,
            "execute_cleaning_operation",
            return_value=result,
        ):

            with pytest.raises(
                service.CleaningExecutionError
            ) as caught:
                service.execute_cleaning_plan(
                    source,
                    plan,
                )

        assert_error(
            caught.value,
            "AUDIT_VALIDATION_FAILED",
            "audit",
            index=0,
            operation="convert_numeric",
        )


class TestPublicErrorPrivacy:

    @pytest.mark.parametrize(
        "target,code,stage",
        [
            (
                "_dispatch_cleaning_engine",
                "OPERATION_EXECUTION_FAILED",
                "execution",
            ),
            (
                "build_operation_metadata",
                "METADATA_VALIDATION_FAILED",
                "audit",
            ),
            (
                "CleaningOperationAudit",
                "AUDIT_VALIDATION_FAILED",
                "audit",
            ),
        ],
    )
    def test_sensitive_exception_exclusion(
        self,
        source,
        normalize,
        target,
        code,
        stage,
    ):
        secret = "PRIVATE_INTERNAL_VALUE_987"
        injected = RuntimeError(secret)

        snapshot = source.copy(deep=True)

        with patch.object(
            service,
            target,
            side_effect=injected,
        ):

            with pytest.raises(
                service.CleaningExecutionError
            ) as caught:
                service.execute_cleaning_operation(
                    source,
                    normalize,
                )

        detail = assert_error(
            caught.value,
            code,
            stage,
            index=0,
            operation="normalize_columns",
        )

        assert secret not in detail.model_dump_json()
        assert caught.value.__cause__ is injected

        pd.testing.assert_frame_equal(
            source,
            snapshot,
            check_exact=True,
        )


class TestSuccessfulExecutionRegression:

    def test_successful_plan(
        self,
        source,
        normalize,
        coerce,
    ):
        snapshot = source.copy(deep=True)

        result = service.execute_cleaning_plan(
            source,
            CleaningPlan(
                operations=(normalize, coerce)
            ),
        )

        expected = pd.DataFrame(
            {
                "sales_amount": pd.array(
                    [100, None, 300],
                    dtype="Int64",
                ),
                "region": [
                    "Mumbai",
                    "Pune",
                    "Delhi",
                ],
            },
            index=source.index.copy(),
        )

        pd.testing.assert_frame_equal(
            result.dataframe,
            expected,
            check_exact=True,
        )

        assert result.audit.status == "completed"
        assert result.audit.operation_count == 2

        assert tuple(
            item.operation_index
            for item in result.audit.operations
        ) == (0, 1)

        assert all(
            item.metadata is not None
            for item in result.audit.operations
        )

        pd.testing.assert_frame_equal(
            source,
            snapshot,
            check_exact=True,
        )
