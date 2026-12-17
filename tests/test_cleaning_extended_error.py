"""Structured failure and privacy contracts for extended cleaning."""

import json

from unittest.mock import Mock

import pandas as pd
import pytest

from app.schemas.cleaning import (
    DropColumnsOperation,
    CleanTextOperation,
    ReplaceValuesOperation,
    HandleInfinityOperation,
)

from app.schemas.cleaning_error import (
    CleaningErrorDetail,
)

from app.services import cleaning_service as service


PRIVATE_MARKER = "PRIVATE_CUSTOMER_TOKEN_92741"

OPERATIONS = (
    DropColumnsOperation(
        columns=("notes",),
    ),
    CleanTextOperation(
        column="region",
        case="lower",
    ),
    ReplaceValuesOperation(
        column="region",
        old_value="BOMBAY",
        new_value="Mumbai",
    ),
    HandleInfinityOperation(
        column="sales",
        strategy="replace_with_constant",
        value=0.0,
    ),
)

NAMES = tuple(
    operation.operation
    for operation in OPERATIONS
)

PUBLIC_MESSAGES = {
    "OPERATION_EXECUTION_FAILED":
        "Cleaning operation execution failed.",
    "METADATA_VALIDATION_FAILED":
        "Cleaning operation metadata validation failed.",
    "AUDIT_VALIDATION_FAILED":
        "Cleaning execution audit validation failed.",
}

EXPECTED_STAGES = {
    "OPERATION_EXECUTION_FAILED": "execution",
    "METADATA_VALIDATION_FAILED": "audit",
    "AUDIT_VALIDATION_FAILED": "audit",
}


@pytest.fixture
def source():
    frame = pd.DataFrame(
        {
            "order_id": pd.Series(
                [101, 102, 103, 104, 105],
                dtype="Int64",
            ),
            "region": pd.Series(
                [
                    " Mumbai ",
                    "BOMBAY",
                    "Pune",
                    "Delhi",
                    "Mumbai",
                ],
                dtype="str",
            ),
            "sales": pd.Series(
                [
                    100.0,
                    float("inf"),
                    250.0,
                    float("-inf"),
                    500.0,
                ],
                dtype="Float64",
            ),
            "notes": pd.Series(
                [
                    PRIVATE_MARKER,
                    "B",
                    "C",
                    "D",
                    "E",
                ],
                dtype="str",
            ),
        }
    )

    frame.index = pd.Index(
        [10, 10, 20, 30, 40],
        name="transaction_id",
    )

    return frame


def assert_frame(actual, expected):
    pd.testing.assert_frame_equal(
        actual,
        expected,
        check_exact=True,
        check_dtype=True,
        check_index_type=True,
        check_column_type=True,
        check_names=True,
        check_like=False,
    )


def assert_failure(
    error,
    operation,
    code,
):
    assert type(error) is service.CleaningExecutionError

    assert error.error_code == code
    assert error.operation == operation.operation
    assert error.stage == EXPECTED_STAGES[code]

    detail = error.to_detail()

    assert type(detail) is CleaningErrorDetail
    assert detail.schema_version == "1.0"
    assert detail.status == "failed"
    assert detail.error_code == code
    assert detail.stage == EXPECTED_STAGES[code]
    assert detail.operation == operation.operation
    assert detail.operation_index == 0
    assert detail.message == PUBLIC_MESSAGES[code]

    expected_fields = {
        "schema_version",
        "status",
        "error_code",
        "stage",
        "operation_index",
        "operation",
        "message",
    }

    assert set(detail.model_dump()) == expected_fields

    serialized = detail.model_dump_json()

    assert PRIVATE_MARKER not in serialized

    payload = json.loads(serialized)

    assert set(payload) == expected_fields

    restored = CleaningErrorDetail.model_validate_json(
        serialized,
        strict=True,
    )

    assert restored == detail
    assert error.__cause__ is not None

    return detail


REAL_FAILURES = (
    pytest.param(
        DropColumnsOperation(
            columns=("unknown_column",),
        ),
        "unchanged",
        id="drop-unknown-column",
    ),
    pytest.param(
        DropColumnsOperation(
            columns=(
                "order_id",
                "region",
                "sales",
                "notes",
            ),
        ),
        "unchanged",
        id="drop-all-columns",
    ),
    pytest.param(
        DropColumnsOperation(
            columns=("notes",),
        ),
        "duplicate-columns",
        id="drop-ambiguous-columns",
    ),
    pytest.param(
        CleanTextOperation(
            column="unknown_column",
        ),
        "unchanged",
        id="text-unknown-column",
    ),
    pytest.param(
        CleanTextOperation(
            column="order_id",
            case="lower",
        ),
        "unchanged",
        id="text-numeric-column",
    ),
    pytest.param(
        CleanTextOperation(
            column="region",
            case="lower",
        ),
        "mixed-text",
        id="text-mixed-object",
    ),
    pytest.param(
        ReplaceValuesOperation(
            column="unknown_column",
            old_value="A",
            new_value="B",
        ),
        "unchanged",
        id="replace-unknown-column",
    ),
    pytest.param(
        ReplaceValuesOperation(
            column="order_id",
            old_value=101,
            new_value="invalid",
        ),
        "unchanged",
        id="replace-incompatible-value",
    ),
    pytest.param(
        ReplaceValuesOperation(
            column="order_id",
            old_value="101",
            new_value=102,
        ),
        "unchanged",
        id="replace-incompatible-match",
    ),
    pytest.param(
        HandleInfinityOperation(
            column="unknown_column",
        ),
        "unchanged",
        id="infinity-unknown-column",
    ),
    pytest.param(
        HandleInfinityOperation(
            column="region",
        ),
        "unchanged",
        id="infinity-text-column",
    ),
    pytest.param(
        HandleInfinityOperation(
            column="sales",
            strategy="drop_rows",
        ),
        "all-infinity",
        id="infinity-drop-all-rows",
    ),
)


class TestRealExtendedEngineFailures:

    @pytest.mark.parametrize(
        "operation,source_mode",
        REAL_FAILURES,
    )
    def test_real_engine_rejection(
        self,
        operation,
        source_mode,
        source,
        monkeypatch,
    ):
        if source_mode == "duplicate-columns":
            source.columns = [
                "order_id",
                "region",
                "notes",
                "notes",
            ]

        elif source_mode == "mixed-text":
            source["region"] = pd.array(
                ["Mumbai", 123, None, "Delhi", "Pune"],
                dtype=object,
            )

        elif source_mode == "all-infinity":
            source["sales"] = pd.array(
                [
                    float("inf"),
                    float("-inf"),
                    float("inf"),
                    float("-inf"),
                    float("inf"),
                ],
                dtype="Float64",
            )

        snapshot = source.copy(deep=True)
        operation_snapshot = operation.model_dump()

        metadata_builder = Mock(
            side_effect=AssertionError(
                "Metadata executed after engine failure."
            )
        )

        monkeypatch.setattr(
            service,
            "build_operation_metadata",
            metadata_builder,
        )

        with pytest.raises(
            service.CleaningExecutionError
        ) as captured:
            service.execute_cleaning_operation(
                source,
                operation,
            )

        assert_failure(
            captured.value,
            operation,
            "OPERATION_EXECUTION_FAILED",
        )

        metadata_builder.assert_not_called()

        assert_frame(source, snapshot)

        assert operation.model_dump() == (
            operation_snapshot
        )


class TestInjectedExtendedEngineFailures:

    @pytest.mark.parametrize(
        "operation",
        OPERATIONS,
        ids=NAMES,
    )
    def test_engine_exception_classification(
        self,
        operation,
        source,
        monkeypatch,
    ):
        snapshot = source.copy(deep=True)

        original_error = RuntimeError(
            f"Internal engine failure: {PRIVATE_MARKER}"
        )

        engine = Mock(
            side_effect=original_error
        )

        monkeypatch.setattr(
            service.cleaning_engines,
            operation.operation,
            engine,
        )

        with pytest.raises(
            service.CleaningExecutionError
        ) as captured:
            service.execute_cleaning_operation(
                source,
                operation,
            )

        assert_failure(
            captured.value,
            operation,
            "OPERATION_EXECUTION_FAILED",
        )

        assert captured.value.__cause__ is original_error

        engine.assert_called_once()

        assert_frame(source, snapshot)


class TestInvalidEngineReturnContracts:

    @pytest.mark.parametrize(
        "operation",
        OPERATIONS,
        ids=NAMES,
    )
    @pytest.mark.parametrize(
        "return_mode",
        (
            "non-tuple",
            "wrong-arity",
            "non-dataframe",
        ),
    )
    def test_invalid_engine_return(
        self,
        operation,
        return_mode,
        source,
        monkeypatch,
    ):
        snapshot = source.copy(deep=True)

        if return_mode == "non-tuple":
            invalid_result = None

        elif return_mode == "wrong-arity":
            invalid_result = (
                source.copy(deep=True),
            )

        else:
            invalid_result = (
                PRIVATE_MARKER,
                {},
            )

        engine = Mock(
            return_value=invalid_result
        )

        monkeypatch.setattr(
            service.cleaning_engines,
            operation.operation,
            engine,
        )

        metadata_builder = Mock(
            side_effect=AssertionError(
                "Invalid engine result reached metadata."
            )
        )

        monkeypatch.setattr(
            service,
            "build_operation_metadata",
            metadata_builder,
        )

        with pytest.raises(
            service.CleaningExecutionError
        ) as captured:
            service.execute_cleaning_operation(
                source,
                operation,
            )

        assert_failure(
            captured.value,
            operation,
            "OPERATION_EXECUTION_FAILED",
        )

        engine.assert_called_once()
        metadata_builder.assert_not_called()

        assert_frame(source, snapshot)


class TestExtendedMetadataFailures:

    @pytest.mark.parametrize(
        "operation",
        OPERATIONS,
        ids=NAMES,
    )
    @pytest.mark.parametrize(
        "failure_mode",
        (
            "invalid-payload",
            "contradictory-evidence",
        ),
    )
    def test_metadata_failure_classification(
        self,
        operation,
        failure_mode,
        source,
        monkeypatch,
    ):
        snapshot = source.copy(deep=True)

        original_engine = getattr(
            service.cleaning_engines,
            operation.operation,
        )

        def corrupted_engine(frame, validated):
            cleaned, metadata = original_engine(
                frame,
                validated,
            )

            if failure_mode == "invalid-payload":
                return cleaned, None

            payload = dict(metadata)

            payload["rows_before"] += 1
            payload["rows_after"] += 1

            return cleaned, payload

        engine = Mock(
            side_effect=corrupted_engine
        )

        monkeypatch.setattr(
            service.cleaning_engines,
            operation.operation,
            engine,
        )

        audit_builder = Mock(
            side_effect=AssertionError(
                "Invalid metadata reached audit."
            )
        )

        monkeypatch.setattr(
            service,
            "CleaningOperationAudit",
            audit_builder,
        )

        with pytest.raises(
            service.CleaningExecutionError
        ) as captured:
            service.execute_cleaning_operation(
                source,
                operation,
            )

        assert_failure(
            captured.value,
            operation,
            "METADATA_VALIDATION_FAILED",
        )

        engine.assert_called_once()
        audit_builder.assert_not_called()

        assert_frame(source, snapshot)


class TestExtendedAuditFailures:

    @pytest.mark.parametrize(
        "operation",
        OPERATIONS,
        ids=NAMES,
    )
    def test_audit_failure_classification(
        self,
        operation,
        source,
        monkeypatch,
    ):
        snapshot = source.copy(deep=True)

        original_error = ValueError(
            f"Internal audit failure: {PRIVATE_MARKER}"
        )

        original_builder = (
            service.build_operation_metadata
        )

        metadata_spy = Mock(
            wraps=original_builder
        )

        monkeypatch.setattr(
            service,
            "build_operation_metadata",
            metadata_spy,
        )

        audit_builder = Mock(
            side_effect=original_error
        )

        monkeypatch.setattr(
            service,
            "CleaningOperationAudit",
            audit_builder,
        )

        with pytest.raises(
            service.CleaningExecutionError
        ) as captured:
            service.execute_cleaning_operation(
                source,
                operation,
            )

        assert_failure(
            captured.value,
            operation,
            "AUDIT_VALIDATION_FAILED",
        )

        assert captured.value.__cause__ is original_error

        metadata_spy.assert_called_once()
        audit_builder.assert_called_once()

        assert_frame(source, snapshot)


class TestExtendedPublicErrorPrivacy:

    @pytest.mark.parametrize(
        "operation",
        OPERATIONS,
        ids=NAMES,
    )
    @pytest.mark.parametrize(
        "failure_boundary,code",
        (
            (
                "engine",
                "OPERATION_EXECUTION_FAILED",
            ),
            (
                "metadata",
                "METADATA_VALIDATION_FAILED",
            ),
            (
                "audit",
                "AUDIT_VALIDATION_FAILED",
            ),
        ),
    )
    def test_public_error_sanitization(
        self,
        operation,
        failure_boundary,
        code,
        source,
        monkeypatch,
    ):
        snapshot = source.copy(deep=True)
        operation_snapshot = operation.model_dump()

        private_path = (
            r"C:\private\customer_records.csv"
        )

        private_value = "PRIVATE_REPLACEMENT_76129"

        original_error = RuntimeError(
            f"{PRIVATE_MARKER}; "
            f"{private_path}; "
            f"{private_value}"
        )

        failure = Mock(
            side_effect=original_error
        )

        if failure_boundary == "engine":
            monkeypatch.setattr(
                service.cleaning_engines,
                operation.operation,
                failure,
            )

        elif failure_boundary == "metadata":
            monkeypatch.setattr(
                service,
                "build_operation_metadata",
                failure,
            )

        else:
            monkeypatch.setattr(
                service,
                "CleaningOperationAudit",
                failure,
            )

        with pytest.raises(
            service.CleaningExecutionError
        ) as captured:
            service.execute_cleaning_operation(
                source,
                operation,
            )

        detail = assert_failure(
            captured.value,
            operation,
            code,
        )

        public_payload = detail.model_dump_json()

        for sensitive_value in (
            PRIVATE_MARKER,
            private_path,
            private_value,
            "customer_records.csv",
            "RuntimeError",
        ):
            assert sensitive_value not in public_payload
            assert sensitive_value not in detail.message

        assert captured.value.__cause__ is original_error

        assert PRIVATE_MARKER in str(
            captured.value.__cause__
        )

        failure.assert_called_once()

        assert_frame(source, snapshot)

        assert operation.model_dump() == (
            operation_snapshot
        )
