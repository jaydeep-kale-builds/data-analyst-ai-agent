"""Sequential failure isolation and recovery contracts."""

from unittest.mock import Mock

import pandas as pd
import pytest

from app.schemas.cleaning import (
    CleaningPlan,
    DropColumnsOperation,
    CleanTextOperation,
    ReplaceValuesOperation,
    HandleInfinityOperation,
)

from app.schemas.cleaning_error import (
    CleaningErrorDetail,
)

from app.schemas.cleaning_execution import (
    CleaningExecutionAudit,
)

from app.services import cleaning_service as service


PRIVATE_MARKER = "PRIVATE_SEQUENTIAL_FAILURE_83921"


OPERATIONS = (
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

POSITIONS = tuple(range(len(OPERATIONS)))


INVALID_OPERATIONS = (
    DropColumnsOperation(
        columns=("unknown_column",),
    ),
    CleanTextOperation(
        column="order_id",
        case="lower",
    ),
    ReplaceValuesOperation(
        column="order_id",
        old_value=101,
        new_value=PRIVATE_MARKER,
    ),
    HandleInfinityOperation(
        column="region",
    ),
)


PUBLIC_MESSAGES = {
    "OPERATION_EXECUTION_FAILED":
        "Cleaning operation execution failed.",
    "METADATA_VALIDATION_FAILED":
        "Cleaning operation metadata validation failed.",
    "AUDIT_VALIDATION_FAILED":
        "Cleaning execution audit validation failed.",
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
                    "DELHI",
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
                ["A", "B", "C", "D", "E"],
                dtype="str",
            ),
        }
    )

    frame.index = pd.Index(
        [10, 10, 20, 30, 40],
        name="transaction_id",
    )

    return frame


def expected_result():
    frame = pd.DataFrame(
        {
            "order_id": pd.Series(
                [101, 102, 103, 104, 105],
                dtype="Int64",
            ),
            "region": pd.Series(
                [
                    "mumbai",
                    "mumbai",
                    "pune",
                    "delhi",
                    "mumbai",
                ],
                dtype="str",
            ),
            "sales": pd.Series(
                [100.0, 0.0, 250.0, 0.0, 500.0],
                dtype="Float64",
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


def valid_plan():
    return CleaningPlan(
        operations=OPERATIONS,
    )


def invalid_plan(position):
    operations = list(OPERATIONS)

    operations[position] = (
        INVALID_OPERATIONS[position]
    )

    return CleaningPlan(
        operations=tuple(operations),
    )


def assert_plan_failure(
    error,
    position,
    code,
):
    assert type(error) is (
        service.CleaningExecutionError
    )

    expected_stage = (
        "execution"
        if code == "OPERATION_EXECUTION_FAILED"
        else "audit"
    )

    assert error.error_code == code
    assert error.operation_index == position
    assert error.operation == NAMES[position]
    assert error.stage == expected_stage

    detail = error.to_detail()

    assert type(detail) is CleaningErrorDetail
    assert detail.schema_version == "1.0"
    assert detail.status == "failed"
    assert detail.error_code == code
    assert detail.operation_index == position
    assert detail.operation == NAMES[position]
    assert detail.stage == expected_stage
    assert detail.message == PUBLIC_MESSAGES[code]

    serialized = detail.model_dump_json()

    assert PRIVATE_MARKER not in serialized

    restored = CleaningErrorDetail.model_validate_json(
        serialized,
        strict=True,
    )

    assert restored == detail

    assert error.__cause__ is not None


def cause_chain(error):
    chain = []
    visited = set()

    current = error

    while current is not None:
        assert id(current) not in visited

        visited.add(id(current))
        chain.append(current)

        current = current.__cause__

    return chain


def install_engine_spies(
    monkeypatch,
    *,
    failure_position=None,
    failure=None,
):
    calls = []
    spies = {}

    def make_wrapper(name, original):
        def wrapped(*args, **kwargs):
            calls.append(name)

            if (
                failure_position is not None
                and name == NAMES[failure_position]
            ):
                return failure(*args, **kwargs)

            return original(*args, **kwargs)

        return wrapped

    for name in NAMES:
        original = getattr(
            service.cleaning_engines,
            name,
        )

        spy = Mock(
            side_effect=make_wrapper(
                name,
                original,
            )
        )

        monkeypatch.setattr(
            service.cleaning_engines,
            name,
            spy,
        )

        spies[name] = spy

    return calls, spies


def assert_engine_prefix(
    calls,
    spies,
    position,
):
    assert calls == list(
        NAMES[:position + 1]
    )

    for index, name in enumerate(NAMES):
        if index <= position:
            spies[name].assert_called_once()

        else:
            spies[name].assert_not_called()


def stable_audit(audit):
    def remove_timing(value):
        if isinstance(value, dict):
            return {
                key: remove_timing(item)
                for key, item in value.items()
                if key != "execution_duration_ms"
            }

        if isinstance(value, tuple):
            return tuple(
                remove_timing(item)
                for item in value
            )

        if isinstance(value, list):
            return [
                remove_timing(item)
                for item in value
            ]

        return value

    return remove_timing(
        audit.model_dump()
    )


def assert_success(result):
    assert type(result) is (
        service.CleaningExecutionResult
    )

    assert_frame(
        result.dataframe,
        expected_result(),
    )

    audit = result.audit

    assert type(audit) is CleaningExecutionAudit

    assert audit.status == "completed"
    assert audit.operation_count == 4

    assert audit.rows_before == 5
    assert audit.rows_after == 5

    assert audit.columns_before == 4
    assert audit.columns_after == 3

    assert audit.rows_removed == 0
    assert audit.columns_removed == 1

    assert tuple(
        item.operation
        for item in audit.operations
    ) == NAMES

    assert tuple(
        item.operation_index
        for item in audit.operations
    ) == POSITIONS

    assert tuple(
        (
            item.rows_before,
            item.columns_before,
            item.rows_after,
            item.columns_after,
        )
        for item in audit.operations
    ) == (
        (5, 4, 5, 3),
        (5, 3, 5, 3),
        (5, 3, 5, 3),
        (5, 3, 5, 3),
    )

    for item in audit.operations:
        assert item.metadata is not None

        assert (
            item.metadata.operation
            == item.operation
        )

    assert audit.operations[0].metadata.columns_removed == 1
    assert audit.operations[1].metadata.values_changed == 5
    assert audit.operations[2].metadata.values_replaced == 1
    assert audit.operations[3].metadata.values_replaced == 2

    assert audit.operations[3].metadata.infinity_after == 0

    assert result.dataframe["sales"].sum() == 850.0

    assert not result.dataframe.isna().any().any()

    restored = CleaningExecutionAudit.model_validate_json(
        audit.model_dump_json(),
        strict=True,
    )

    assert restored == audit


class TestRealSequentialFailures:

    @pytest.mark.parametrize(
        "position",
        POSITIONS,
        ids=NAMES,
    )
    def test_real_failure_isolation(
        self,
        position,
        source,
        monkeypatch,
    ):
        plan = invalid_plan(position)

        source_snapshot = source.copy(deep=True)
        plan_snapshot = plan.model_dump()

        calls, spies = install_engine_spies(
            monkeypatch,
        )

        with pytest.raises(
            service.CleaningExecutionError
        ) as captured:
            service.execute_cleaning_plan(
                source,
                plan,
            )

        assert_plan_failure(
            captured.value,
            position,
            "OPERATION_EXECUTION_FAILED",
        )

        assert_engine_prefix(
            calls,
            spies,
            position,
        )

        assert_frame(source, source_snapshot)

        assert plan.model_dump() == plan_snapshot


class TestInjectedSequentialEngineFailures:

    @pytest.mark.parametrize(
        "position",
        POSITIONS,
        ids=NAMES,
    )
    def test_injected_engine_failure(
        self,
        position,
        source,
        monkeypatch,
    ):
        plan = valid_plan()

        source_snapshot = source.copy(deep=True)
        plan_snapshot = plan.model_dump()

        original_error = RuntimeError(
            PRIVATE_MARKER
        )

        failure = Mock(
            side_effect=original_error
        )

        calls, spies = install_engine_spies(
            monkeypatch,
            failure_position=position,
            failure=failure,
        )

        with pytest.raises(
            service.CleaningExecutionError
        ) as captured:
            service.execute_cleaning_plan(
                source,
                plan,
            )

        assert_plan_failure(
            captured.value,
            position,
            "OPERATION_EXECUTION_FAILED",
        )

        assert_engine_prefix(
            calls,
            spies,
            position,
        )

        assert any(
            item is original_error
            for item in cause_chain(
                captured.value
            )
        )

        failure.assert_called_once()

        assert_frame(source, source_snapshot)

        assert plan.model_dump() == plan_snapshot


class TestInjectedSequentialMetadataFailures:

    @pytest.mark.parametrize(
        "position",
        POSITIONS,
        ids=NAMES,
    )
    def test_injected_metadata_failure(
        self,
        position,
        source,
        monkeypatch,
    ):
        plan = valid_plan()

        source_snapshot = source.copy(deep=True)
        plan_snapshot = plan.model_dump()

        calls, spies = install_engine_spies(
            monkeypatch,
        )

        original_builder = (
            service.build_operation_metadata
        )

        original_error = ValueError(
            PRIVATE_MARKER
        )

        metadata_calls = []

        def metadata_wrapper(*args, **kwargs):
            index = len(metadata_calls)

            metadata_calls.append(index)

            if index == position:
                raise original_error

            return original_builder(
                *args,
                **kwargs,
            )

        metadata_spy = Mock(
            side_effect=metadata_wrapper
        )

        monkeypatch.setattr(
            service,
            "build_operation_metadata",
            metadata_spy,
        )

        with pytest.raises(
            service.CleaningExecutionError
        ) as captured:
            service.execute_cleaning_plan(
                source,
                plan,
            )

        assert_plan_failure(
            captured.value,
            position,
            "METADATA_VALIDATION_FAILED",
        )

        assert_engine_prefix(
            calls,
            spies,
            position,
        )

        assert metadata_calls == list(
            range(position + 1)
        )

        assert metadata_spy.call_count == (
            position + 1
        )

        assert any(
            item is original_error
            for item in cause_chain(
                captured.value
            )
        )

        assert_frame(source, source_snapshot)

        assert plan.model_dump() == plan_snapshot


class TestInjectedSequentialAuditFailures:

    @pytest.mark.parametrize(
        "position",
        POSITIONS,
        ids=NAMES,
    )
    def test_injected_audit_failure(
        self,
        position,
        source,
        monkeypatch,
    ):
        plan = valid_plan()

        source_snapshot = source.copy(deep=True)
        plan_snapshot = plan.model_dump()

        calls, spies = install_engine_spies(
            monkeypatch,
        )

        original_error = ValueError(
            PRIVATE_MARKER
        )

        original_audit = (
            service.CleaningOperationAudit
        )

        class FailingAuditMeta(type(original_audit)):

            def __call__(cls, *args, **kwargs):
                if (
                    kwargs.get("operation")
                    == NAMES[position]
                ):
                    raise original_error

                return original_audit(
                    *args,
                    **kwargs,
                )

            def __instancecheck__(cls, instance):
                return isinstance(
                    instance,
                    original_audit,
                )

        class AuditProxy(
            original_audit,
            metaclass=FailingAuditMeta,
        ):
            pass

        monkeypatch.setattr(
            service,
            "CleaningOperationAudit",
            AuditProxy,
        )

        with pytest.raises(
            service.CleaningExecutionError
        ) as captured:
            service.execute_cleaning_plan(
                source,
                plan,
            )

        assert_plan_failure(
            captured.value,
            position,
            "AUDIT_VALIDATION_FAILED",
        )

        assert_engine_prefix(
            calls,
            spies,
            position,
        )

        assert any(
            item is original_error
            for item in cause_chain(
                captured.value
            )
        )

        assert_frame(source, source_snapshot)

        assert plan.model_dump() == plan_snapshot


class TestCorrectedPlanRecovery:

    @pytest.mark.parametrize(
        "position",
        POSITIONS,
        ids=NAMES,
    )
    def test_recovery_after_real_failure(
        self,
        position,
        source,
    ):
        source_snapshot = source.copy(deep=True)

        rejected = invalid_plan(position)
        corrected = valid_plan()

        rejected_snapshot = rejected.model_dump()
        corrected_snapshot = corrected.model_dump()

        with pytest.raises(
            service.CleaningExecutionError
        ) as captured:
            service.execute_cleaning_plan(
                source,
                rejected,
            )

        assert_plan_failure(
            captured.value,
            position,
            "OPERATION_EXECUTION_FAILED",
        )

        assert_frame(source, source_snapshot)

        result = service.execute_cleaning_plan(
            source,
            corrected,
        )

        assert_success(result)

        assert result.dataframe is not source

        assert_frame(source, source_snapshot)

        assert rejected.model_dump() == (
            rejected_snapshot
        )

        assert corrected.model_dump() == (
            corrected_snapshot
        )


class TestRepeatedExecutionIndependence:

    @pytest.mark.parametrize(
        "position",
        POSITIONS,
        ids=NAMES,
    )
    def test_repeated_execution_after_failure(
        self,
        position,
        source,
    ):
        source_snapshot = source.copy(deep=True)

        rejected = invalid_plan(position)
        corrected = valid_plan()

        corrected_snapshot = corrected.model_dump()

        first = service.execute_cleaning_plan(
            source,
            corrected,
        )

        assert_success(first)

        with pytest.raises(
            service.CleaningExecutionError
        ) as captured:
            service.execute_cleaning_plan(
                source,
                rejected,
            )

        assert_plan_failure(
            captured.value,
            position,
            "OPERATION_EXECUTION_FAILED",
        )

        second = service.execute_cleaning_plan(
            source,
            corrected,
        )

        assert_success(second)

        assert first is not second

        assert first.dataframe is not (
            second.dataframe
        )

        assert_frame(
            first.dataframe,
            second.dataframe,
        )

        assert stable_audit(first.audit) == (
            stable_audit(second.audit)
        )

        first.dataframe.iloc[0, 0] = 999

        assert second.dataframe.iloc[0, 0] == 101

        assert_frame(
            second.dataframe,
            expected_result(),
        )

        assert_frame(source, source_snapshot)

        assert corrected.model_dump() == (
            corrected_snapshot
        )


class TestIntermediateMutationIsolation:

    @pytest.mark.parametrize(
        "position",
        POSITIONS,
        ids=NAMES,
    )
    def test_mutating_engine_failure(
        self,
        position,
        source,
        monkeypatch,
    ):
        plan = valid_plan()

        source_snapshot = source.copy(deep=True)
        plan_snapshot = plan.model_dump()

        original_error = RuntimeError(
            PRIVATE_MARKER
        )

        mutated_frames = []

        def mutate_and_fail(frame, operation):
            assert frame is not source

            frame.iloc[0, 0] = 999

            mutated_frames.append(frame)

            raise original_error

        with monkeypatch.context() as patch:
            calls, spies = install_engine_spies(
                patch,
                failure_position=position,
                failure=mutate_and_fail,
            )

            with pytest.raises(
                service.CleaningExecutionError
            ) as captured:
                service.execute_cleaning_plan(
                    source,
                    plan,
                )

            assert_plan_failure(
                captured.value,
                position,
                "OPERATION_EXECUTION_FAILED",
            )

            assert_engine_prefix(
                calls,
                spies,
                position,
            )

            assert len(mutated_frames) == 1

            assert (
                mutated_frames[0].iloc[0, 0]
                == 999
            )

            assert any(
                item is original_error
                for item in cause_chain(
                    captured.value
                )
            )

            assert_frame(
                source,
                source_snapshot,
            )

        recovered = service.execute_cleaning_plan(
            source,
            plan,
        )

        assert_success(recovered)

        assert_frame(source, source_snapshot)

        assert plan.model_dump() == plan_snapshot
