"""Tests for unified cleaning execution contracts."""

from dataclasses import FrozenInstanceError

import pandas as pd
import pytest

from pydantic import ValidationError

from app.schemas.cleaning_execution import (
    CleaningExecutionAudit,
    CleaningOperationAudit,
)

from app.services.cleaning_service import (
    CleaningExecutionError,
    CleaningExecutionResult,
)


@pytest.fixture
def operation_factory():

    def build(**overrides):

        fields = {
            "operation_index": 0,
            "operation": "normalize_columns",
            "rows_before": 10,
            "rows_after": 10,
            "columns_before": 3,
            "columns_after": 3,
            "execution_duration_ms": 1.5,
        }

        fields.update(overrides)

        return CleaningOperationAudit(**fields)

    return build


@pytest.fixture
def audit_factory(operation_factory):

    def build(**overrides):

        operations = (
            operation_factory(),
            operation_factory(
                operation_index=1,
                operation="remove_duplicates",
                rows_after=8,
            ),
            operation_factory(
                operation_index=2,
                operation="fill_missing",
                rows_before=8,
                rows_after=8,
            ),
        )

        fields = {
            "rows_before": 10,
            "rows_after": 8,
            "columns_before": 3,
            "columns_after": 3,
            "operations": operations,
            "execution_duration_ms": 5.0,
        }

        fields.update(overrides)

        return CleaningExecutionAudit(**fields)

    return build


class TestCleaningOperationAudit:

    def test_valid_operation(self, operation_factory):

        audit = operation_factory()

        assert audit.operation_index == 0
        assert audit.rows_removed == 0
        assert audit.columns_removed == 0

    @pytest.mark.parametrize(
        "operation",
        [
            "remove_duplicates",
            "drop_missing",
            "handle_infinity",
        ],
    )
    def test_valid_row_removal(
        self,
        operation_factory,
        operation,
    ):

        audit = operation_factory(
            operation=operation,
            rows_after=7,
        )

        assert audit.rows_removed == 3

    def test_valid_column_removal(self, operation_factory):

        audit = operation_factory(
            operation="drop_columns",
            columns_after=2,
        )

        assert audit.columns_removed == 1

    @pytest.mark.parametrize(
        "overrides",
        [
            {"operation_index": -1},
            {"operation_index": 100},
            {"operation_index": True},
            {"operation_index": "0"},
            {"operation": "unknown"},
            {"rows_before": 0},
            {"rows_after": 0},
            {"rows_before": True},
            {"rows_after": 11},
            {"rows_after": 9},
            {"columns_before": 0},
            {"columns_after": 0},
            {"columns_after": 4},
            {"columns_after": 2},
            {"execution_duration_ms": -1.0},
            {"execution_duration_ms": float("nan")},
            {"execution_duration_ms": float("inf")},
            {"execution_duration_ms": "1.5"},
            {"unexpected": "value"},
        ],
    )
    def test_invalid_operation(
        self,
        operation_factory,
        overrides,
    ):

        with pytest.raises(ValidationError):
            operation_factory(**overrides)

    def test_immutable_operation(self, operation_factory):

        audit = operation_factory()

        with pytest.raises(ValidationError):
            audit.rows_after = 5


class TestCleaningExecutionAudit:

    def test_valid_execution(self, audit_factory):

        audit = audit_factory()

        assert audit.status == "completed"
        assert audit.operation_count == 3
        assert audit.rows_removed == 2
        assert audit.columns_removed == 0

    @pytest.mark.parametrize(
        "overrides",
        [
            {"schema_version": "2.0"},
            {"status": "failed"},
            {"rows_before": 11},
            {"rows_after": 9},
            {"columns_before": 4},
            {"columns_after": 2},
            {"rows_after": 0},
            {"operations": ()},
            {"execution_duration_ms": -1.0},
            {"execution_duration_ms": float("nan")},
            {"execution_duration_ms": float("inf")},
            {"unexpected": True},
        ],
    )
    def test_invalid_execution(
        self,
        audit_factory,
        overrides,
    ):

        with pytest.raises(ValidationError):
            audit_factory(**overrides)

    def test_reject_out_of_order_operations(
        self,
        audit_factory,
    ):

        audit = audit_factory()

        with pytest.raises(ValidationError):
            audit_factory(
                operations=tuple(reversed(audit.operations)),
            )

    def test_reject_row_discontinuity(
        self,
        audit_factory,
        operation_factory,
    ):

        audit = audit_factory()

        broken = operation_factory(
            operation_index=2,
            operation="fill_missing",
            rows_before=7,
            rows_after=7,
        )

        with pytest.raises(
            ValidationError,
            match="row continuity",
        ):
            audit_factory(
                operations=audit.operations[:2] + (broken,),
            )

    def test_reject_column_discontinuity(
        self,
        audit_factory,
        operation_factory,
    ):

        audit = audit_factory()

        broken = operation_factory(
            operation_index=2,
            operation="fill_missing",
            rows_before=8,
            rows_after=8,
            columns_before=2,
            columns_after=2,
        )

        with pytest.raises(
            ValidationError,
            match="column continuity",
        ):
            audit_factory(
                operations=audit.operations[:2] + (broken,),
            )

    def test_reject_mutable_operation_collection(
        self,
        audit_factory,
    ):

        audit = audit_factory()

        with pytest.raises(ValidationError):
            audit_factory(
                operations=list(audit.operations),
            )

    def test_reject_invalid_nested_model(
        self,
        audit_factory,
    ):

        audit = audit_factory()

        corrupted = audit.operations[0].model_copy(
            update={"rows_after": 999},
        )

        with pytest.raises(ValidationError):
            audit_factory(
                operations=(corrupted,) + audit.operations[1:],
            )

    def test_json_round_trip(self, audit_factory):

        audit = audit_factory()

        restored = CleaningExecutionAudit.model_validate_json(
            audit.model_dump_json(),
        )

        assert restored == audit

    def test_python_round_trip(self, audit_factory):

        audit = audit_factory()

        restored = CleaningExecutionAudit.model_validate(
            audit.model_dump(),
        )

        assert restored == audit

    def test_immutable_execution(self, audit_factory):

        audit = audit_factory()

        with pytest.raises(ValidationError):
            audit.rows_after = 5

    def test_maximum_operations(
        self,
        operation_factory,
        audit_factory,
    ):

        operations = tuple(
            operation_factory(operation_index=index)
            for index in range(100)
        )

        audit = audit_factory(
            operations=operations,
            rows_after=10,
        )

        assert audit.operation_count == 100

    def test_reject_operation_limit(
        self,
        operation_factory,
        audit_factory,
    ):

        operations = tuple(
            operation_factory(operation_index=index)
            for index in range(100)
        )

        with pytest.raises(ValidationError):
            audit_factory(
                operations=operations + (operations[-1],),
                rows_after=10,
            )


class TestCleaningExecutionResult:

    @pytest.fixture
    def dataframe(self):

        return pd.DataFrame(
            {
                "sales": range(8),
                "profit": range(8),
                "quantity": range(8),
            }
        )

    def test_valid_result(self, dataframe, audit_factory):

        audit = audit_factory()

        result = CleaningExecutionResult(
            dataframe=dataframe,
            audit=audit,
        )

        assert result.dataframe is dataframe
        assert result.audit is audit

    @pytest.mark.parametrize(
        "shape",
        [
            (7, 3),
            (8, 2),
            (0, 3),
            (8, 0),
        ],
    )
    def test_reject_shape_mismatch(
        self,
        audit_factory,
        shape,
    ):

        rows, columns = shape

        dataframe = pd.DataFrame(
            index=range(rows),
            columns=range(columns),
        )

        with pytest.raises(
            ValueError,
            match="shape does not match",
        ):
            CleaningExecutionResult(
                dataframe=dataframe,
                audit=audit_factory(),
            )

    def test_reject_invalid_dataframe(self, audit_factory):

        with pytest.raises(TypeError):
            CleaningExecutionResult(
                dataframe=None,
                audit=audit_factory(),
            )

    def test_reject_invalid_audit(self, dataframe):

        with pytest.raises(TypeError):
            CleaningExecutionResult(
                dataframe=dataframe,
                audit={},
            )

    def test_reject_corrupted_audit(
        self,
        dataframe,
        audit_factory,
    ):

        corrupted = audit_factory().model_copy(
            update={"rows_before": 999},
        )

        with pytest.raises(ValidationError):
            CleaningExecutionResult(
                dataframe=dataframe,
                audit=corrupted,
            )

    def test_frozen_result(self, dataframe, audit_factory):

        result = CleaningExecutionResult(
            dataframe=dataframe,
            audit=audit_factory(),
        )

        with pytest.raises(FrozenInstanceError):
            result.dataframe = pd.DataFrame()

    def test_dataframe_is_not_implicitly_immutable(
        self,
        dataframe,
        audit_factory,
    ):

        result = CleaningExecutionResult(
            dataframe=dataframe,
            audit=audit_factory(),
        )

        result.dataframe.loc[0, "sales"] = 999

        assert result.dataframe.loc[0, "sales"] == 999


class TestCleaningExecutionError:

    def test_plan_level_error(self):

        error = CleaningExecutionError("Invalid plan.")

        assert str(error) == "Invalid plan."
        assert error.operation_index is None
        assert error.operation is None

    def test_operation_level_error(self):

        error = CleaningExecutionError(
            "Operation failed.",
            operation_index=2,
            operation="convert_numeric",
        )

        assert error.operation_index == 2
        assert error.operation == "convert_numeric"

    def test_exception_chaining(self):

        original = ValueError("Original engine failure.")

        with pytest.raises(CleaningExecutionError) as captured:

            try:
                raise original

            except ValueError as error:
                raise CleaningExecutionError(
                    "Cleaning operation failed.",
                    operation_index=0,
                    operation="fill_missing",
                ) from error

        assert captured.value.__cause__ is original
