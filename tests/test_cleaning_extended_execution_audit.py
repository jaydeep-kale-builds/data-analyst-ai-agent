"""Permanent execution audit contracts for extended cleaning operations."""

import json

import pytest

from pydantic import ValidationError

from app.schemas.cleaning_execution import (
    CleaningExecutionAudit,
    CleaningOperationAudit,
)

from app.schemas.cleaning_metadata import (
    CleanTextMetadata,
    DropColumnsMetadata,
    HandleInfinityMetadata,
    ReplaceValuesMetadata,
)


OPERATIONS = (
    "drop_columns",
    "clean_text",
    "replace_values",
    "handle_infinity",
)


VALID_CASES = (
    "drop_columns",
    "clean_text_completed",
    "clean_text_no_change",
    "replace_values_completed",
    "replace_values_missing",
    "replace_values_no_change",
    "infinity_missing",
    "infinity_constant",
    "infinity_drop",
    "infinity_no_change",
    "infinity_drop_no_change",
)


IDENTITY_CASES = tuple(
    (source, target)
    for source in OPERATIONS
    for target in OPERATIONS
    if source != target
)


def build_metadata(
    case,
    *,
    rows=10,
    columns=4,
):
    """Construct independently specified metadata evidence."""

    if case == "drop_columns":
        return DropColumnsMetadata(
            columns=("notes",),
            rows_before=rows,
            rows_after=rows,
            columns_before=columns,
            columns_after=columns - 1,
            columns_removed=1,
            removal_percentage=100.0 / columns,
            status="completed",
        )

    if case.startswith("clean_text_"):
        changed = (
            0
            if case == "clean_text_no_change"
            else 3
        )

        return CleanTextMetadata(
            column="region",
            strip_whitespace=True,
            collapse_whitespace=True,
            case="lower",
            rows_before=rows,
            rows_after=rows,
            missing_before=1,
            missing_after=1,
            values_changed=changed,
            dtype_before="str",
            dtype_after="str",
            status=(
                "completed"
                if changed
                else "no_change"
            ),
        )

    if case.startswith("replace_values_"):
        replaced = (
            0
            if case == "replace_values_no_change"
            else 2
        )

        replace_missing = (
            case == "replace_values_missing"
        )

        return ReplaceValuesMetadata(
            column="region",
            rows_before=rows,
            rows_after=rows,
            missing_before=1,
            missing_after=(
                1 + replaced
                if replace_missing
                else 1
            ),
            values_replaced=replaced,
            replacement_with_missing=replace_missing,
            dtype_before="str",
            dtype_after="str",
            status=(
                "completed"
                if replaced
                else "no_change"
            ),
        )

    infinity_strategies = {
        "infinity_missing": "replace_with_missing",
        "infinity_constant": "replace_with_constant",
        "infinity_drop": "drop_rows",
        "infinity_no_change": "replace_with_missing",
        "infinity_drop_no_change": "drop_rows",
    }

    if case not in infinity_strategies:
        raise AssertionError(
            f"Unknown fixture case: {case}"
        )

    strategy = infinity_strategies[case]

    count = (
        0
        if case.endswith("no_change")
        else 2
    )

    removed = (
        count
        if strategy == "drop_rows"
        else 0
    )

    replaced = count - removed

    return HandleInfinityMetadata(
        column="sales",
        strategy=strategy,
        rows_before=rows,
        rows_after=rows - removed,
        positive_infinity_count=count // 2,
        negative_infinity_count=count // 2,
        infinity_before=count,
        infinity_after=0,
        values_replaced=replaced,
        rows_removed=removed,
        missing_before=1,
        missing_after=(
            1 + replaced
            if strategy == "replace_with_missing"
            else 1
        ),
        dtype_before="Float64",
        dtype_after="Float64",
        status=(
            "completed"
            if count
            else "no_change"
        ),
    )


REPRESENTATIVE_CASES = {
    "drop_columns": "drop_columns",
    "clean_text": "clean_text_completed",
    "replace_values": "replace_values_completed",
    "handle_infinity": "infinity_drop",
}


def operation_payload(
    case,
    *,
    index=0,
    rows=10,
    columns=4,
):
    metadata = build_metadata(
        case,
        rows=rows,
        columns=columns,
    )

    return {
        "operation_index": index,
        "operation": metadata.operation,
        "rows_before": rows,
        "rows_after": (
            rows - 2
            if case == "infinity_drop"
            else rows
        ),
        "columns_before": columns,
        "columns_after": (
            columns - 1
            if case == "drop_columns"
            else columns
        ),
        "execution_duration_ms": 1.25,
        "metadata": metadata,
    }


def validate_operation(payload):
    return CleaningOperationAudit.model_validate(
        payload,
        strict=True,
    )


def build_chain():
    """Independent four-operation audit chain."""

    specifications = (
        ("drop_columns", 10, 4),
        ("clean_text_completed", 10, 3),
        ("replace_values_completed", 10, 3),
        ("infinity_drop", 10, 3),
    )

    return tuple(
        validate_operation(
            operation_payload(
                case,
                index=index,
                rows=rows,
                columns=columns,
            )
        )
        for index, (case, rows, columns)
        in enumerate(specifications)
    )


def execution_payload():
    return {
        "schema_version": "1.0",
        "status": "completed",
        "rows_before": 10,
        "rows_after": 8,
        "columns_before": 4,
        "columns_after": 3,
        "operations": build_chain(),
        "execution_duration_ms": 6.0,
    }


def validate_execution(payload):
    return CleaningExecutionAudit.model_validate(
        payload,
        strict=True,
    )


class TestExtendedOperationAudit:

    @pytest.mark.parametrize("case", VALID_CASES)
    def test_valid_metadata(self, case):
        payload = operation_payload(case)

        metadata = payload["metadata"]
        snapshot = metadata.model_dump()

        audit = validate_operation(payload)

        assert audit.operation == metadata.operation
        assert audit.operation_index == 0

        assert audit.rows_before == 10
        assert audit.columns_before == 4

        expected_rows = (
            8 if case == "infinity_drop" else 10
        )

        expected_columns = (
            3 if case == "drop_columns" else 4
        )

        assert audit.rows_after == expected_rows
        assert audit.columns_after == expected_columns

        assert audit.rows_removed == (
            10 - expected_rows
        )

        assert audit.columns_removed == (
            4 - expected_columns
        )

        assert type(audit.metadata) is type(metadata)
        assert audit.metadata == metadata

        assert audit.execution_duration_ms == 1.25
        assert metadata.model_dump() == snapshot

    @pytest.mark.parametrize("case", VALID_CASES)
    def test_strict_serialization(self, case):
        audit = validate_operation(
            operation_payload(case)
        )

        encoded = audit.model_dump_json()

        json.dumps(
            json.loads(encoded),
            allow_nan=False,
        )

        restored = (
            CleaningOperationAudit.model_validate_json(
                encoded,
                strict=True,
            )
        )

        assert restored == audit

        assert type(restored.metadata) is type(
            audit.metadata
        )

        python_restored = validate_operation(
            audit.model_dump()
        )

        assert python_restored == audit


class TestMetadataIdentity:

    @pytest.mark.parametrize(
        "source,target",
        IDENTITY_CASES,
    )
    def test_reject_wrong_operation_metadata(
        self,
        source,
        target,
    ):
        payload = operation_payload(
            REPRESENTATIVE_CASES[target]
        )

        wrong_metadata = build_metadata(
            REPRESENTATIVE_CASES[source]
        )

        # Both components must be independently valid.
        validate_operation(payload)

        type(wrong_metadata).model_validate(
            wrong_metadata,
            strict=True,
        )

        payload["metadata"] = wrong_metadata

        with pytest.raises(
            ValidationError,
            match="Operation metadata identity mismatch",
        ):
            validate_operation(payload)


class TestMetadataDimensions:

    @pytest.mark.parametrize("case", VALID_CASES)
    @pytest.mark.parametrize(
        "direction",
        ("input", "output"),
    )
    def test_reject_row_contradiction(
        self,
        case,
        direction,
    ):
        payload = operation_payload(case)

        validate_operation(payload)

        metadata = payload["metadata"]

        if direction == "input":
            # Shift both audit counts so dimension rules
            # remain valid while input evidence disagrees.
            payload["rows_before"] += 1
            payload["rows_after"] += 1

            expected_message = (
                "Metadata input row count mismatch"
            )

        elif metadata.operation == "handle_infinity":
            # Infinity operations permit row removal.
            payload["rows_after"] -= 1

            expected_message = (
                "Metadata output row count mismatch"
            )

        else:
            # Row-preserving operations reject an output
            # row contradiction at the dimension boundary.
            payload["rows_after"] -= 1

            expected_message = (
                "Operation must preserve row count"
            )

        with pytest.raises(
            ValidationError,
            match=expected_message,
        ):
            validate_operation(payload)

    @pytest.mark.parametrize(
        "overrides,message",
        (
            (
                {
                    "columns_before": 5,
                    "columns_after": 4,
                },
                "Metadata input column count mismatch",
            ),
            (
                {"columns_after": 2},
                "Metadata output column count mismatch",
            ),
            (
                {"columns_after": 4},
                "Metadata output column count mismatch",
            ),
            (
                {
                    "columns_before": 3,
                    "columns_after": 2,
                },
                "Metadata input column count mismatch",
            ),
        ),
    )
    def test_reject_column_contradiction(
        self,
        overrides,
        message,
    ):
        payload = operation_payload("drop_columns")

        validate_operation(payload)

        payload.update(overrides)

        # Demonstrate that the audit dimensions alone
        # are valid before attaching contradictory evidence.
        validate_operation(
            {**payload, "metadata": None}
        )

        with pytest.raises(
            ValidationError,
            match=message,
        ):
            validate_operation(payload)


DIMENSION_CASES = (
    (
        "drop_columns",
        {"rows_after": 9},
        "Operation must preserve row count",
    ),
    (
        "drop_columns",
        {"rows_after": 11},
        "Cleaning operation cannot increase row count",
    ),
    (
        "drop_columns",
        {"columns_after": 5},
        "Cleaning operation cannot increase column count",
    ),
    (
        "clean_text_completed",
        {"rows_after": 9},
        "Operation must preserve row count",
    ),
    (
        "clean_text_completed",
        {"columns_after": 3},
        "Operation must preserve column count",
    ),
    (
        "replace_values_completed",
        {"rows_after": 9},
        "Operation must preserve row count",
    ),
    (
        "replace_values_completed",
        {"columns_after": 3},
        "Operation must preserve column count",
    ),
    (
        "infinity_drop",
        {"columns_after": 3},
        "Operation must preserve column count",
    ),
    (
        "infinity_drop",
        {"rows_after": 11},
        "Cleaning operation cannot increase row count",
    ),
    (
        "infinity_constant",
        {"columns_after": 5},
        "Cleaning operation cannot increase column count",
    ),
)


class TestOperationDimensionRestrictions:

    @pytest.mark.parametrize(
        "case,overrides,message",
        DIMENSION_CASES,
    )
    def test_reject_invalid_dimensions(
        self,
        case,
        overrides,
        message,
    ):
        payload = operation_payload(case)

        payload["metadata"] = None
        payload.update(overrides)

        with pytest.raises(
            ValidationError,
            match=message,
        ):
            validate_operation(payload)


CORRUPTED_METADATA_CASES = (
    (
        "drop_columns",
        {"columns_removed": 2},
        "Removed column count mismatch",
    ),
    (
        "clean_text_completed",
        {"values_changed": 100},
        "Changed count exceeds non-missing values",
    ),
    (
        "replace_values_completed",
        {"missing_after": 9},
        "Replacement missing count mismatch",
    ),
    (
        "infinity_drop",
        {"infinity_after": 1},
        "Successful infinity treatment must remove all infinity",
    ),
)


class TestNestedMetadataDefense:

    @pytest.mark.parametrize(
        "case,updates,message",
        CORRUPTED_METADATA_CASES,
    )
    def test_revalidate_corrupted_metadata(
        self,
        case,
        updates,
        message,
    ):
        payload = operation_payload(case)

        original = payload["metadata"]
        snapshot = original.model_dump()

        corrupted = original.model_copy(
            update=updates
        )

        # model_copy(update=...) intentionally does not
        # validate updates. The audit must revalidate.
        payload["metadata"] = corrupted

        with pytest.raises(
            ValidationError,
            match=message,
        ):
            validate_operation(payload)

        assert original.model_dump() == snapshot

        validate_operation(
            {**payload, "metadata": original}
        )


class TestOperationCompatibility:

    @pytest.mark.parametrize(
        "operation",
        OPERATIONS,
    )
    def test_frozen_operation_audit(
        self,
        operation,
    ):
        audit = validate_operation(
            operation_payload(
                REPRESENTATIVE_CASES[operation]
            )
        )

        snapshot = audit.model_dump()

        with pytest.raises(
            ValidationError,
            match="frozen",
        ):
            audit.rows_before = 99

        assert audit.model_dump() == snapshot

    @pytest.mark.parametrize(
        "operation",
        OPERATIONS,
    )
    def test_legacy_audit_without_metadata(
        self,
        operation,
    ):
        payload = operation_payload(
            REPRESENTATIVE_CASES[operation]
        )

        del payload["metadata"]

        audit = validate_operation(payload)

        assert audit.metadata is None
        assert audit.operation == operation

        restored = (
            CleaningOperationAudit.model_validate_json(
                audit.model_dump_json(),
                strict=True,
            )
        )

        assert restored == audit
        assert restored.metadata is None


CHAIN_CASES = (
    (
        "initial_rows",
        "Operation row continuity failed",
    ),
    (
        "initial_columns",
        "Operation column continuity failed",
    ),
    (
        "final_rows",
        "Final execution row count mismatch",
    ),
    (
        "final_columns",
        "Final execution column count mismatch",
    ),
    (
        "reversed",
        "Invalid operation execution order",
    ),
    (
        "duplicate_index",
        "Invalid operation execution order",
    ),
    (
        "skipped_index",
        "Invalid operation execution order",
    ),
    (
        "intermediate_rows",
        "Operation row continuity failed",
    ),
    (
        "intermediate_columns",
        "Operation column continuity failed",
    ),
)


class TestExtendedExecutionAudit:

    def test_valid_execution_chain(self):
        audit = validate_execution(
            execution_payload()
        )

        assert audit.schema_version == "1.0"
        assert audit.status == "completed"

        assert audit.operation_count == 4
        assert audit.rows_removed == 2
        assert audit.columns_removed == 1

        assert (
            audit.rows_before,
            audit.columns_before,
        ) == (10, 4)

        assert (
            audit.rows_after,
            audit.columns_after,
        ) == (8, 3)

        assert tuple(
            operation.operation
            for operation in audit.operations
        ) == OPERATIONS

        assert tuple(
            operation.operation_index
            for operation in audit.operations
        ) == (0, 1, 2, 3)

        assert tuple(
            (
                operation.rows_before,
                operation.columns_before,
                operation.rows_after,
                operation.columns_after,
            )
            for operation in audit.operations
        ) == (
            (10, 4, 10, 3),
            (10, 3, 10, 3),
            (10, 3, 10, 3),
            (10, 3, 8, 3),
        )

        assert tuple(
            type(operation.metadata)
            for operation in audit.operations
        ) == (
            DropColumnsMetadata,
            CleanTextMetadata,
            ReplaceValuesMetadata,
            HandleInfinityMetadata,
        )

    def test_strict_execution_serialization(self):
        audit = validate_execution(
            execution_payload()
        )

        encoded = audit.model_dump_json()

        payload = json.loads(encoded)

        json.dumps(
            payload,
            allow_nan=False,
        )

        restored = (
            CleaningExecutionAudit.model_validate_json(
                encoded,
                strict=True,
            )
        )

        assert restored == audit

        assert validate_execution(
            audit.model_dump()
        ) == audit

        for original, reconstructed in zip(
            audit.operations,
            restored.operations,
            strict=True,
        ):
            assert type(reconstructed.metadata) is type(
                original.metadata
            )

            assert reconstructed.metadata == (
                original.metadata
            )

    @pytest.mark.parametrize(
        "case,message",
        CHAIN_CASES,
    )
    def test_reject_invalid_execution_chain(
        self,
        case,
        message,
    ):
        payload = execution_payload()

        original = validate_execution(payload)
        snapshot = original.model_dump()

        operations = list(payload["operations"])

        if case == "initial_rows":
            payload["rows_before"] = 11

        elif case == "initial_columns":
            payload["columns_before"] = 5

        elif case == "final_rows":
            payload["rows_after"] = 7

        elif case == "final_columns":
            payload["columns_after"] = 2

        elif case == "reversed":
            operations.reverse()

        elif case == "duplicate_index":
            fields = operations[1].model_dump()
            fields["operation_index"] = 0

            operations[1] = validate_operation(fields)

        elif case == "skipped_index":
            fields = operations[1].model_dump()
            fields["operation_index"] = 2

            operations[1] = validate_operation(fields)

        elif case == "intermediate_rows":
            operations[1] = validate_operation(
                operation_payload(
                    "clean_text_completed",
                    index=1,
                    rows=11,
                    columns=3,
                )
            )

        elif case == "intermediate_columns":
            operations[1] = validate_operation(
                operation_payload(
                    "clean_text_completed",
                    index=1,
                    rows=10,
                    columns=4,
                )
            )

        else:
            raise AssertionError(case)

        # Every individual operation remains valid.
        for operation in operations:
            CleaningOperationAudit.model_validate(
                operation,
                strict=True,
            )

        payload["operations"] = tuple(operations)

        with pytest.raises(
            ValidationError,
            match=message,
        ):
            validate_execution(payload)

        assert original.model_dump() == snapshot

    @pytest.mark.parametrize(
        "index,updates,message",
        (
            (
                0,
                {"columns_after": 2},
                "Metadata output column count mismatch",
            ),
            (
                1,
                {"rows_after": 9},
                "Operation must preserve row count",
            ),
            (
                2,
                {"operation": "clean_text"},
                "Operation metadata identity mismatch",
            ),
            (
                3,
                {"rows_after": 7},
                "Metadata output row count mismatch",
            ),
        ),
    )
    def test_revalidate_corrupted_operation(
        self,
        index,
        updates,
        message,
    ):
        payload = execution_payload()

        original = validate_execution(payload)
        snapshot = original.model_dump()

        operations = list(payload["operations"])

        operations[index] = operations[index].model_copy(
            update=updates
        )

        payload["operations"] = tuple(operations)

        with pytest.raises(
            ValidationError,
            match=message,
        ):
            validate_execution(payload)

        assert original.model_dump() == snapshot

    def test_frozen_execution_audit(self):
        audit = validate_execution(
            execution_payload()
        )

        snapshot = audit.model_dump()

        with pytest.raises(
            ValidationError,
            match="frozen",
        ):
            audit.rows_after = 1

        with pytest.raises(
            ValidationError,
            match="frozen",
        ):
            audit.operations = ()

        assert audit.model_dump() == snapshot
