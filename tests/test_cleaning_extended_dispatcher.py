"""Permanent dispatcher contracts for extended cleaning operations."""

from unittest.mock import Mock

import pandas as pd
import pytest

from app.schemas.cleaning import (
    CleaningPlan,
    NormalizeColumnsOperation,
    RemoveDuplicatesOperation,
    FillMissingOperation,
    DropMissingOperation,
    ConvertNumericOperation,
    ConvertDatetimeOperation,
    DropColumnsOperation,
    CleanTextOperation,
    ReplaceValuesOperation,
    HandleInfinityOperation,
)

from app.schemas.cleaning_execution import (
    CleaningExecutionAudit,
)

from app.schemas.cleaning_metadata import (
    DropColumnsMetadata,
    CleanTextMetadata,
    ReplaceValuesMetadata,
    HandleInfinityMetadata,
)

from app.services import cleaning_service as service


ALL_OPERATIONS = (
    NormalizeColumnsOperation(),
    RemoveDuplicatesOperation(),
    FillMissingOperation(
        column="sales",
        strategy="constant",
        value=0,
    ),
    DropMissingOperation(
        subset=("sales",),
    ),
    ConvertNumericOperation(
        column="sales",
    ),
    ConvertDatetimeOperation(
        column="order_date",
    ),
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

EXTENDED_OPERATIONS = ALL_OPERATIONS[6:]

EXTENDED_NAMES = tuple(
    operation.operation
    for operation in EXTENDED_OPERATIONS
)

ENGINE_NAMES = (
    "drop_columns",
    "clean_text",
    "replace_values",
    "handle_infinity",
)

METADATA_TYPES = (
    DropColumnsMetadata,
    CleanTextMetadata,
    ReplaceValuesMetadata,
    HandleInfinityMetadata,
)


def assert_frame(actual, expected):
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


def expected_frame(source, name):
    expected = source.copy(deep=True)

    if name == "drop_columns":
        expected = expected.iloc[:, :3].copy(deep=True)

    elif name == "clean_text":
        expected["region"] = pd.array(
            [
                "mumbai",
                "bombay",
                "pune",
                "delhi",
                "mumbai",
            ],
            dtype="str",
        )

    elif name == "replace_values":
        expected["region"] = pd.array(
            [
                " Mumbai ",
                "Mumbai",
                "Pune",
                "Delhi",
                "Mumbai",
            ],
            dtype="str",
        )

    elif name == "handle_infinity":
        expected["sales"] = pd.array(
            [100.0, 0.0, 250.0, 0.0, 500.0],
            dtype="Float64",
        )

    else:
        raise AssertionError(
            f"Unexpected operation: {name}"
        )

    return expected


def assert_error(error, code, index=None):
    detail = error.to_detail()

    assert error.error_code == code
    assert detail.error_code == code
    assert detail.stage == "validation"
    assert detail.status == "failed"
    assert detail.operation_index == index

    restored = type(detail).model_validate_json(
        detail.model_dump_json(),
        strict=True,
    )

    assert restored == detail


class TestExactOperationValidation:

    @pytest.mark.parametrize(
        "operation",
        ALL_OPERATIONS,
        ids=lambda operation: operation.operation,
    )
    def test_exact_type_reconstruction(
        self,
        operation,
    ):
        original = operation.model_dump()

        validated = service.validate_dispatch_operation(
            operation
        )

        assert type(validated) is type(operation)
        assert validated is not operation
        assert validated == operation
        assert validated.model_dump() == original
        assert operation.model_dump() == original

    @pytest.mark.parametrize(
        "operation",
        ALL_OPERATIONS,
        ids=lambda operation: operation.operation,
    )
    def test_unsupported_subclass(
        self,
        operation,
        source,
        monkeypatch,
    ):
        subclass = type(
            f"Unsupported{type(operation).__name__}",
            (type(operation),),
            {},
        )

        candidate = subclass.model_validate(
            operation.model_dump(),
            strict=True,
        )

        snapshot = source.copy(deep=True)

        dispatch = Mock(
            side_effect=AssertionError(
                "Unsupported operation reached dispatch."
            )
        )

        monkeypatch.setattr(
            service,
            "_dispatch_cleaning_engine",
            dispatch,
        )

        with pytest.raises(
            service.CleaningExecutionError
        ) as captured:
            service.execute_cleaning_operation(
                source,
                candidate,
            )

        assert_error(
            captured.value,
            "UNSUPPORTED_OPERATION",
        )

        assert captured.value.operation is None
        dispatch.assert_not_called()

        assert_frame(source, snapshot)


class TestExtendedEngineRouting:

    @pytest.mark.parametrize(
        "operation,engine_name,metadata_type",
        tuple(
            zip(
                EXTENDED_OPERATIONS,
                ENGINE_NAMES,
                METADATA_TYPES,
                strict=True,
            )
        ),
        ids=EXTENDED_NAMES,
    )
    def test_exact_engine_route(
        self,
        operation,
        engine_name,
        metadata_type,
        source,
        monkeypatch,
    ):
        snapshot = source.copy(deep=True)
        operation_snapshot = operation.model_dump()

        expected = expected_frame(
            source,
            operation.operation,
        )

        spies = {}

        for name in ENGINE_NAMES:
            original_engine = getattr(
                service.cleaning_engines,
                name,
            )

            spy = Mock(wraps=original_engine)

            monkeypatch.setattr(
                service.cleaning_engines,
                name,
                spy,
            )

            spies[name] = spy

        result = service.execute_cleaning_operation(
            source,
            operation,
        )

        assert type(result) is (
            service.CleaningExecutionResult
        )

        spies[engine_name].assert_called_once()

        for name, spy in spies.items():
            if name != engine_name:
                spy.assert_not_called()

        args, kwargs = spies[engine_name].call_args

        assert len(args) == 2
        assert kwargs == {}

        engine_source, validated = args

        assert engine_source is not source
        assert_frame(engine_source, snapshot)

        assert type(validated) is type(operation)
        assert validated is not operation
        assert validated == operation

        assert result.dataframe is not source
        assert result.dataframe is not engine_source

        assert_frame(result.dataframe, expected)
        assert_frame(source, snapshot)

        assert operation.model_dump() == (
            operation_snapshot
        )

        audit = result.audit

        assert audit.operation_count == 1
        assert audit.status == "completed"

        entry = audit.operations[0]

        assert entry.operation_index == 0
        assert entry.operation == operation.operation

        assert type(entry.metadata) is metadata_type

        assert entry.metadata.operation == (
            operation.operation
        )

        assert entry.metadata.status == "completed"

        assert (
            entry.rows_before,
            entry.columns_before,
        ) == snapshot.shape

        assert (
            entry.rows_after,
            entry.columns_after,
        ) == expected.shape

        assert entry.execution_duration_ms >= 0

        restored = (
            CleaningExecutionAudit.model_validate_json(
                audit.model_dump_json(),
                strict=True,
            )
        )

        assert restored == audit


class TestCorruptedOperationFields:

    @pytest.mark.parametrize(
        "operation",
        EXTENDED_OPERATIONS,
        ids=EXTENDED_NAMES,
    )
    @pytest.mark.parametrize(
        "corruption",
        (
            "missing-field",
            "extra-field",
            "wrong-discriminator",
            "non-string-discriminator",
        ),
    )
    def test_corrupted_fields_rejected(
        self,
        operation,
        corruption,
        source,
        monkeypatch,
    ):
        candidate = operation.model_copy(deep=True)

        if corruption == "missing-field":
            vars(candidate).pop("operation")

        elif corruption == "extra-field":
            vars(candidate)["unexpected_field"] = True

        elif corruption == "wrong-discriminator":
            vars(candidate)["operation"] = (
                "normalize_columns"
            )

        elif corruption == "non-string-discriminator":
            vars(candidate)["operation"] = 123

        snapshot = source.copy(deep=True)
        candidate_snapshot = dict(vars(candidate))

        dispatch = Mock(
            side_effect=AssertionError(
                "Invalid fields reached dispatch."
            )
        )

        monkeypatch.setattr(
            service,
            "_dispatch_cleaning_engine",
            dispatch,
        )

        with pytest.raises(
            service.CleaningExecutionError
        ) as captured:
            service.execute_cleaning_operation(
                source,
                candidate,
            )

        assert_error(
            captured.value,
            "INVALID_OPERATION",
        )

        assert captured.value.operation is None

        dispatch.assert_not_called()

        assert_frame(source, snapshot)

        assert vars(candidate) == candidate_snapshot


INVALID_CONFIGURATIONS = (
    pytest.param(
        EXTENDED_OPERATIONS[0],
        {"columns": ()},
        id="drop-empty-columns",
    ),
    pytest.param(
        EXTENDED_OPERATIONS[0],
        {"columns": ["notes"]},
        id="drop-mutable-columns",
    ),
    pytest.param(
        EXTENDED_OPERATIONS[0],
        {"columns": ("notes", "notes")},
        id="drop-duplicate-columns",
    ),
    pytest.param(
        EXTENDED_OPERATIONS[1],
        {"case": "unsupported"},
        id="text-invalid-case",
    ),
    pytest.param(
        EXTENDED_OPERATIONS[1],
        {"strip_whitespace": 1},
        id="text-non-boolean-strip",
    ),
    pytest.param(
        EXTENDED_OPERATIONS[1],
        {
            "strip_whitespace": False,
            "collapse_whitespace": False,
            "case": "preserve",
        },
        id="text-no-transformation",
    ),
    pytest.param(
        EXTENDED_OPERATIONS[2],
        {"old_value": None},
        id="replace-missing-old-value",
    ),
    pytest.param(
        EXTENDED_OPERATIONS[2],
        {"new_value": "BOMBAY"},
        id="replace-identical-values",
    ),
    pytest.param(
        EXTENDED_OPERATIONS[2],
        {"new_value": ["Mumbai"]},
        id="replace-invalid-scalar",
    ),
    pytest.param(
        EXTENDED_OPERATIONS[3],
        {"strategy": "unsupported"},
        id="infinity-invalid-strategy",
    ),
    pytest.param(
        EXTENDED_OPERATIONS[3],
        {"value": None},
        id="infinity-missing-constant",
    ),
    pytest.param(
        EXTENDED_OPERATIONS[3],
        {"strategy": "drop_rows"},
        id="infinity-forbidden-constant",
    ),
)


class TestInvalidOperationConfigurations:

    @pytest.mark.parametrize(
        "operation,updates",
        INVALID_CONFIGURATIONS,
    )
    def test_strict_revalidation(
        self,
        operation,
        updates,
        source,
        monkeypatch,
    ):
        candidate = operation.model_copy(
            update=updates,
            deep=True,
        )

        snapshot = source.copy(deep=True)

        dispatch = Mock(
            side_effect=AssertionError(
                "Invalid configuration reached dispatch."
            )
        )

        monkeypatch.setattr(
            service,
            "_dispatch_cleaning_engine",
            dispatch,
        )

        with pytest.raises(
            service.CleaningExecutionError
        ) as captured:
            service.execute_cleaning_operation(
                source,
                candidate,
            )

        assert_error(
            captured.value,
            "INVALID_OPERATION",
        )

        assert captured.value.operation == (
            operation.operation
        )

        assert captured.value.__cause__ is not None

        dispatch.assert_not_called()

        assert_frame(source, snapshot)


class TestExtendedResultIndependence:

    @pytest.mark.parametrize(
        "operation",
        EXTENDED_OPERATIONS,
        ids=EXTENDED_NAMES,
    )
    def test_independent_public_results(
        self,
        operation,
        source,
    ):
        snapshot = source.copy(deep=True)

        expected = expected_frame(
            source,
            operation.operation,
        )

        first = service.execute_cleaning_operation(
            source,
            operation,
        )

        second = service.execute_cleaning_operation(
            source,
            operation,
        )

        assert first is not second
        assert first.dataframe is not second.dataframe

        assert_frame(first.dataframe, expected)
        assert_frame(second.dataframe, expected)

        first.dataframe.iloc[0, 0] = 999

        assert first.dataframe.iloc[0, 0] == 999
        assert second.dataframe.iloc[0, 0] == 101

        assert_frame(second.dataframe, expected)
        assert_frame(source, snapshot)


class TestExtendedNoChangeExecution:

    @pytest.mark.parametrize(
        "operation",
        (
            CleanTextOperation(
                column="region",
                case="lower",
            ),
            ReplaceValuesOperation(
                column="region",
                old_value="absent",
                new_value="Mumbai",
            ),
            HandleInfinityOperation(
                column="sales",
                strategy="replace_with_missing",
            ),
        ),
        ids=lambda operation: operation.operation,
    )
    def test_no_change_result(self, operation):
        source = pd.DataFrame(
            {
                "region": pd.Series(
                    ["mumbai", "pune", None],
                    dtype="str",
                ),
                "sales": pd.Series(
                    [100.0, 200.0, pd.NA],
                    dtype="Float64",
                ),
            }
        )

        snapshot = source.copy(deep=True)

        result = service.execute_cleaning_operation(
            source,
            operation,
        )

        assert result.dataframe is not source
        assert_frame(result.dataframe, snapshot)
        assert_frame(source, snapshot)

        assert result.audit.status == "completed"

        entry = result.audit.operations[0]

        assert entry.metadata.status == "no_change"
        assert entry.rows_removed == 0
        assert entry.columns_removed == 0

        assert (
            entry.rows_before,
            entry.columns_before,
        ) == source.shape

        assert (
            entry.rows_after,
            entry.columns_after,
        ) == source.shape


class TestExtendedPlanPreflight:

    @pytest.mark.parametrize(
        "operation",
        EXTENDED_OPERATIONS,
        ids=EXTENDED_NAMES,
    )
    def test_invalid_later_operation_blocks_all_execution(
        self,
        operation,
        source,
        monkeypatch,
    ):
        valid_plan = CleaningPlan(
            operations=(
                NormalizeColumnsOperation(),
                operation,
            ),
        )

        corrupted = operation.model_copy(
            update={"operation": "invalid-operation"},
            deep=True,
        )

        plan = valid_plan.model_copy(
            update={
                "operations": (
                    NormalizeColumnsOperation(),
                    corrupted,
                )
            }
        )

        snapshot = source.copy(deep=True)

        execute = Mock(
            side_effect=AssertionError(
                "Execution started before full preflight."
            )
        )

        dispatch = Mock(
            side_effect=AssertionError(
                "Engine invoked before full preflight."
            )
        )

        monkeypatch.setattr(
            service,
            "execute_cleaning_operation",
            execute,
        )

        monkeypatch.setattr(
            service,
            "_dispatch_cleaning_engine",
            dispatch,
        )

        with pytest.raises(
            service.CleaningExecutionError
        ) as captured:
            service.execute_cleaning_plan(
                source,
                plan,
            )

        assert_error(
            captured.value,
            "INVALID_OPERATION",
            index=1,
        )

        assert captured.value.__cause__ is not None

        execute.assert_not_called()
        dispatch.assert_not_called()

        assert_frame(source, snapshot)

        assert (
            plan.operations[1].operation
            == "invalid-operation"
        )

        assert valid_plan.operations[1] == operation
