"""Evidence validation tests for extended cleaning metadata."""

import copy
import json

import numpy as np
import pandas as pd
import pytest

from pydantic import TypeAdapter, ValidationError

from app.schemas.cleaning import (
    CleanTextOperation,
    DropColumnsOperation,
    HandleInfinityOperation,
    ReplaceValuesOperation,
)

from app.schemas.cleaning_metadata import (
    CleaningOperationMetadata,
    CleanTextMetadata,
    DropColumnsMetadata,
    HandleInfinityMetadata,
    ReplaceValuesMetadata,
)

from app.services.cleaning_metadata import (
    build_operation_metadata,
)

from app.tools import cleaning as engines


ADAPTER = TypeAdapter(CleaningOperationMetadata)

CASES = (
    "drop_columns",
    "clean_text",
    "replace_values",
    "infinity_missing",
    "infinity_constant",
    "infinity_drop",
)


def make_source():
    """Create a typed fixture with duplicate index labels."""

    frame = pd.DataFrame({
        "order_id": pd.Series(
            [101, 102, 103, 104, 105],
            dtype="Int64",
        ),
        "region": pd.Series(
            [" Mumbai ", "PUNE", "Mumbai", None, "Delhi"],
            dtype="string",
        ),
        "sales": pd.Series(
            [100.0, np.inf, -np.inf, pd.NA, 500.0],
            dtype="Float64",
        ),
        "notes": pd.Series(
            ["A", "B", "C", "D", "E"],
            dtype="string",
        ),
    })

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
    )


def assign_values(frame, column, values):
    """Assign positionally without duplicate-index alignment."""

    position = frame.columns.get_loc(column)

    series = pd.Series(
        values,
        index=frame.index,
        name=column,
        dtype=frame[column].dtype,
    )

    frame.isetitem(position, series)


def make_evidence(case):
    """Construct expected evidence independently of the engines."""

    before = make_source()
    after = before.copy(deep=True)

    if case == "drop_columns":
        operation = DropColumnsOperation(
            columns=("notes",),
        )

        after = before.iloc[:, :3].copy(deep=True)

        raw = {
            "operation": "drop_columns",
            "columns": ["notes"],
            "rows_before": 5,
            "rows_after": 5,
            "columns_before": 4,
            "columns_after": 3,
            "columns_removed": 1,
            "removal_percentage": 25.0,
            "status": "completed",
        }

        return operation, raw, before, after

    if case == "clean_text":
        operation = CleanTextOperation(
            column="region",
            strip_whitespace=True,
            collapse_whitespace=True,
            case="lower",
        )

        assign_values(
            after,
            "region",
            ["mumbai", "pune", "mumbai", None, "delhi"],
        )

        raw = {
            "operation": "clean_text",
            "column": "region",
            "strip_whitespace": True,
            "collapse_whitespace": True,
            "case": "lower",
            "rows_before": 5,
            "rows_after": 5,
            "missing_before": 1,
            "missing_after": 1,
            "values_changed": 4,
            "dtype_before": str(before["region"].dtype),
            "dtype_after": str(after["region"].dtype),
            "status": "completed",
        }

        return operation, raw, before, after

    if case == "replace_values":
        operation = ReplaceValuesOperation(
            column="region",
            old_value="Mumbai",
            new_value="Bombay",
        )

        assign_values(
            after,
            "region",
            [" Mumbai ", "PUNE", "Bombay", None, "Delhi"],
        )

        raw = {
            "operation": "replace_values",
            "column": "region",
            "rows_before": 5,
            "rows_after": 5,
            "missing_before": 1,
            "missing_after": 1,
            "values_replaced": 1,
            "replacement_with_missing": False,
            "dtype_before": str(before["region"].dtype),
            "dtype_after": str(after["region"].dtype),
            "status": "completed",
        }

        return operation, raw, before, after

    if case == "infinity_missing":
        operation = HandleInfinityOperation(
            column="sales",
            strategy="replace_with_missing",
        )

        assign_values(
            after,
            "sales",
            [100.0, pd.NA, pd.NA, pd.NA, 500.0],
        )

        replaced = 2
        removed = 0
        missing_after = 3

    elif case == "infinity_constant":
        operation = HandleInfinityOperation(
            column="sales",
            strategy="replace_with_constant",
            value=0.0,
        )

        assign_values(
            after,
            "sales",
            [100.0, 0.0, 0.0, pd.NA, 500.0],
        )

        replaced = 2
        removed = 0
        missing_after = 1

    elif case == "infinity_drop":
        operation = HandleInfinityOperation(
            column="sales",
            strategy="drop_rows",
        )

        after = before.iloc[[0, 3, 4]].copy(deep=True)

        replaced = 0
        removed = 2
        missing_after = 1

    else:
        raise AssertionError(f"Unknown case: {case}")

    raw = {
        "operation": "handle_infinity",
        "column": "sales",
        "strategy": operation.strategy,
        "rows_before": 5,
        "rows_after": len(after),
        "positive_infinity_count": 1,
        "negative_infinity_count": 1,
        "infinity_before": 2,
        "infinity_after": 0,
        "values_replaced": replaced,
        "rows_removed": removed,
        "missing_before": 1,
        "missing_after": missing_after,
        "dtype_before": str(before["sales"].dtype),
        "dtype_after": str(after["sales"].dtype),
        "status": "completed",
    }

    return operation, raw, before, after


def assert_schema_valid(raw):
    """Prove evidence is structurally valid before rejection."""

    payload = copy.deepcopy(raw)

    if payload["operation"] == "drop_columns":
        payload["columns"] = tuple(payload["columns"])

    return ADAPTER.validate_python(
        payload,
        strict=True,
    )


def validate_preserving_inputs(
    operation,
    raw,
    before,
    after,
):
    before_snapshot = before.copy(deep=True)
    after_snapshot = after.copy(deep=True)

    raw_snapshot = copy.deepcopy(raw)

    operation_snapshot = operation.model_dump(
        mode="python"
    )

    try:
        return build_operation_metadata(
            operation,
            raw,
            before,
            after,
        )

    finally:
        assert_frame(before, before_snapshot)
        assert_frame(after, after_snapshot)

        assert raw == raw_snapshot

        assert operation.model_dump(
            mode="python"
        ) == operation_snapshot


def reject_evidence(
    operation,
    raw,
    before,
    after,
    *,
    schema_valid=True,
):
    if schema_valid:
        assert_schema_valid(raw)

    before_snapshot = before.copy(deep=True)
    after_snapshot = after.copy(deep=True)

    raw_snapshot = copy.deepcopy(raw)

    operation_snapshot = operation.model_dump(
        mode="python"
    )

    try:
        with pytest.raises(
            (ValueError, AssertionError)
        ):
            build_operation_metadata(
                operation,
                raw,
                before,
                after,
            )

    finally:
        assert_frame(before, before_snapshot)
        assert_frame(after, after_snapshot)

        assert raw == raw_snapshot

        assert operation.model_dump(
            mode="python"
        ) == operation_snapshot


class TestValidExtendedEvidence:

    @pytest.mark.parametrize("case", CASES)
    def test_independent_evidence(self, case):
        operation, raw, before, after = make_evidence(case)

        expected = assert_schema_valid(raw)

        result = validate_preserving_inputs(
            operation,
            raw,
            before,
            after,
        )

        assert type(result) is type(expected)
        assert result == expected

    @pytest.mark.parametrize("case", CASES)
    def test_engine_evidence_matches_independent_fixture(
        self,
        case,
    ):
        operation, raw, before, expected = make_evidence(case)

        source_snapshot = before.copy(deep=True)

        routes = {
            "drop_columns": engines.drop_columns,
            "clean_text": engines.clean_text,
            "replace_values": engines.replace_values,
            "handle_infinity": engines.handle_infinity,
        }

        actual, actual_raw = routes[
            operation.operation
        ](before, operation)

        assert_frame(actual, expected)
        assert_frame(before, source_snapshot)

        assert actual_raw == raw

        result = validate_preserving_inputs(
            operation,
            actual_raw,
            before,
            actual,
        )

        assert result == assert_schema_valid(raw)

    @pytest.mark.parametrize("case", CASES)
    def test_strict_json_round_trip(self, case):
        operation, raw, before, after = make_evidence(case)

        result = validate_preserving_inputs(
            operation,
            raw,
            before,
            after,
        )

        serialized = result.model_dump_json()

        decoded = json.loads(serialized)

        json.dumps(decoded, allow_nan=False)

        restored = ADAPTER.validate_json(
            serialized,
            strict=True,
        )

        assert type(restored) is type(result)
        assert restored == result


class TestDropColumnsEvidence:

    def test_tuple_payload_supported(self):
        operation, raw, before, after = make_evidence(
            "drop_columns"
        )

        raw["columns"] = ("notes",)

        result = validate_preserving_inputs(
            operation,
            raw,
            before,
            after,
        )

        assert type(result) is DropColumnsMetadata
        assert result.columns == ("notes",)

    @pytest.mark.parametrize(
        "corruption",
        [
            "incorrect_removed_name",
            "incorrect_column_counts",
            "incorrect_row_counts",
            "wrong_retained_columns",
            "reordered_columns",
            "modified_retained_value",
            "changed_index",
            "changed_dtype",
            "changed_row_order",
        ],
    )
    def test_reject_false_drop_evidence(self, corruption):
        operation, raw, before, after = make_evidence(
            "drop_columns"
        )

        if corruption == "incorrect_removed_name":
            raw["columns"] = ["region"]

        elif corruption == "incorrect_column_counts":
            raw.update(
                columns_before=5,
                columns_after=4,
                removal_percentage=20.0,
            )

        elif corruption == "incorrect_row_counts":
            raw.update(rows_before=6, rows_after=6)

        elif corruption == "wrong_retained_columns":
            after = before.iloc[:, [0, 2, 3]].copy()

        elif corruption == "reordered_columns":
            after = after.iloc[:, [1, 0, 2]].copy()

        elif corruption == "modified_retained_value":
            after.iloc[0, 0] = 999

        elif corruption == "changed_index":
            after.index = pd.RangeIndex(len(after))

        elif corruption == "changed_dtype":
            after["order_id"] = after["order_id"].astype(
                "int64"
            )

        elif corruption == "changed_row_order":
            after = after.iloc[::-1].copy()

        reject_evidence(operation, raw, before, after)


class TestCleanTextEvidence:

    @pytest.mark.parametrize(
        "corruption",
        [
            "incorrect_column",
            "incorrect_case",
            "incorrect_strip_policy",
            "incorrect_collapse_policy",
            "incorrect_changed_count",
            "false_no_change",
            "incorrect_missing_counts",
            "incorrect_dtype",
            "incorrect_row_counts",
            "incorrect_transformed_value",
            "untransformed_value",
            "moved_missing_value",
            "changed_other_column",
            "changed_index",
            "reordered_columns",
            "changed_target_dtype",
        ],
    )
    def test_reject_false_text_evidence(self, corruption):
        operation, raw, before, after = make_evidence(
            "clean_text"
        )

        if corruption == "incorrect_column":
            raw["column"] = "notes"

        elif corruption == "incorrect_case":
            raw["case"] = "upper"

        elif corruption == "incorrect_strip_policy":
            raw["strip_whitespace"] = False

        elif corruption == "incorrect_collapse_policy":
            raw["collapse_whitespace"] = False

        elif corruption == "incorrect_changed_count":
            raw["values_changed"] = 3

        elif corruption == "false_no_change":
            raw.update(
                values_changed=0,
                status="no_change",
            )

        elif corruption == "incorrect_missing_counts":
            raw.update(
                missing_before=0,
                missing_after=0,
            )

        elif corruption == "incorrect_dtype":
            raw.update(
                dtype_before="object",
                dtype_after="object",
            )

        elif corruption == "incorrect_row_counts":
            raw.update(rows_before=6, rows_after=6)

        elif corruption == "incorrect_transformed_value":
            after.iloc[0, 1] = "incorrect"

        elif corruption == "untransformed_value":
            after.iloc[0, 1] = " Mumbai "

        elif corruption == "moved_missing_value":
            after.iloc[3, 1] = "mumbai"
            after.iloc[0, 1] = pd.NA

        elif corruption == "changed_other_column":
            after.iloc[0, 0] = 999

        elif corruption == "changed_index":
            after.index = pd.RangeIndex(len(after))

        elif corruption == "reordered_columns":
            after = after.iloc[:, [1, 0, 2, 3]].copy()

        elif corruption == "changed_target_dtype":
            after["region"] = after["region"].astype(
                object
            )

        reject_evidence(operation, raw, before, after)

    def test_valid_no_change(self):
        operation, raw, before, after = make_evidence(
            "clean_text"
        )

        before = after.copy(deep=True)

        raw.update(
            values_changed=0,
            status="no_change",
        )

        result = validate_preserving_inputs(
            operation,
            raw,
            before,
            after,
        )

        assert type(result) is CleanTextMetadata
        assert result.values_changed == 0
        assert result.status == "no_change"


class TestReplaceValuesEvidence:

    @pytest.mark.parametrize(
        "corruption",
        [
            "incorrect_column",
            "incorrect_replacement_count",
            "false_no_change",
            "incorrect_missing_counts",
            "incorrect_dtype",
            "incorrect_row_counts",
            "wrong_replacement",
            "unreplaced_match",
            "changed_nonmatching_value",
            "moved_missing_value",
            "changed_other_column",
            "changed_index",
            "changed_target_dtype",
            "reordered_columns",
            "incorrect_missing_policy",
        ],
    )
    def test_reject_false_replacement_evidence(
        self,
        corruption,
    ):
        operation, raw, before, after = make_evidence(
            "replace_values"
        )

        if corruption == "incorrect_column":
            raw["column"] = "notes"

        elif corruption == "incorrect_replacement_count":
            raw["values_replaced"] = 2

        elif corruption == "false_no_change":
            raw.update(
                values_replaced=0,
                status="no_change",
            )

        elif corruption == "incorrect_missing_counts":
            raw.update(
                missing_before=0,
                missing_after=0,
            )

        elif corruption == "incorrect_dtype":
            raw.update(
                dtype_before="object",
                dtype_after="object",
            )

        elif corruption == "incorrect_row_counts":
            raw.update(rows_before=6, rows_after=6)

        elif corruption == "wrong_replacement":
            after.iloc[2, 1] = "incorrect"

        elif corruption == "unreplaced_match":
            after.iloc[2, 1] = "Mumbai"

        elif corruption == "changed_nonmatching_value":
            after.iloc[0, 1] = "Bombay"

        elif corruption == "moved_missing_value":
            after.iloc[3, 1] = "PUNE"
            after.iloc[1, 1] = pd.NA

        elif corruption == "changed_other_column":
            after.iloc[0, 0] = 999

        elif corruption == "changed_index":
            after.index = pd.RangeIndex(len(after))

        elif corruption == "changed_target_dtype":
            after["region"] = after["region"].astype(
                object
            )

        elif corruption == "reordered_columns":
            after = after.iloc[:, [1, 0, 2, 3]].copy()

        elif corruption == "incorrect_missing_policy":
            raw.update(
                replacement_with_missing=True,
                missing_after=2,
            )

        reject_evidence(operation, raw, before, after)

    def test_valid_replacement_with_missing(self):
        _, raw, before, after = make_evidence(
            "replace_values"
        )

        operation = ReplaceValuesOperation(
            column="region",
            old_value="Mumbai",
            new_value=None,
        )

        after.iloc[2, 1] = pd.NA

        raw.update(
            replacement_with_missing=True,
            missing_after=2,
        )

        result = validate_preserving_inputs(
            operation,
            raw,
            before,
            after,
        )

        assert type(result) is ReplaceValuesMetadata
        assert result.values_replaced == 1
        assert result.missing_after == 2

    def test_valid_no_match(self):
        _, raw, before, _ = make_evidence(
            "replace_values"
        )

        operation = ReplaceValuesOperation(
            column="region",
            old_value="Chennai",
            new_value="Madras",
        )

        after = before.copy(deep=True)

        raw.update(
            values_replaced=0,
            status="no_change",
        )

        result = validate_preserving_inputs(
            operation,
            raw,
            before,
            after,
        )

        assert result.values_replaced == 0
        assert result.status == "no_change"

    def test_type_aware_object_matching(self):
        before = pd.DataFrame({
            "mixed": pd.Series(
                [1, 1.0, True, "1", None],
                dtype=object,
            ),
        })

        after = before.copy(deep=True)

        after.iloc[0, 0] = "integer"

        operation = ReplaceValuesOperation(
            column="mixed",
            old_value=1,
            new_value="integer",
        )

        raw = {
            "operation": "replace_values",
            "column": "mixed",
            "rows_before": 5,
            "rows_after": 5,
            "missing_before": 1,
            "missing_after": 1,
            "values_replaced": 1,
            "replacement_with_missing": False,
            "dtype_before": "object",
            "dtype_after": "object",
            "status": "completed",
        }

        result = validate_preserving_inputs(
            operation,
            raw,
            before,
            after,
        )

        assert result.values_replaced == 1

        assert type(after.iloc[1, 0]) is float
        assert type(after.iloc[2, 0]) is bool

        corrupted = after.copy(deep=True)

        corrupted.iloc[2, 0] = 1

        reject_evidence(
            operation,
            raw,
            before,
            corrupted,
        )


class TestInfinityEvidence:

    @pytest.mark.parametrize(
        "case",
        [
            "infinity_missing",
            "infinity_constant",
            "infinity_drop",
        ],
    )
    @pytest.mark.parametrize(
        "corruption",
        [
            "incorrect_column",
            "incorrect_sign_counts",
            "incorrect_dtype",
            "changed_index",
            "changed_other_column",
            "changed_finite_value",
            "changed_target_dtype",
            "reordered_columns",
        ],
    )
    def test_reject_false_infinity_evidence(
        self,
        case,
        corruption,
    ):
        operation, raw, before, after = make_evidence(case)

        if corruption == "incorrect_column":
            raw["column"] = "order_id"

        elif corruption == "incorrect_sign_counts":
            raw.update(
                positive_infinity_count=2,
                negative_infinity_count=0,
            )

        elif corruption == "incorrect_dtype":
            raw.update(
                dtype_before="float64",
                dtype_after="float64",
            )

        elif corruption == "changed_index":
            after.index = pd.RangeIndex(len(after))

        elif corruption == "changed_other_column":
            after.iloc[0, 0] = 999

        elif corruption == "changed_finite_value":
            after.iloc[0, 2] = 999.0

        elif corruption == "changed_target_dtype":
            after["sales"] = after["sales"].astype(
                "float64"
            )

        elif corruption == "reordered_columns":
            after = after.iloc[:, [2, 0, 1, 3]].copy()

        reject_evidence(operation, raw, before, after)

    @pytest.mark.parametrize(
        "case",
        ["infinity_missing", "infinity_constant"],
    )
    def test_reject_remaining_infinity(self, case):
        operation, raw, before, after = make_evidence(case)

        after.iloc[1, 2] = np.inf

        reject_evidence(operation, raw, before, after)

    def test_reject_incorrect_constant(self):
        operation, raw, before, after = make_evidence(
            "infinity_constant"
        )

        after.iloc[1, 2] = 1.0

        reject_evidence(operation, raw, before, after)

    def test_reject_moved_missing_mask(self):
        operation, raw, before, after = make_evidence(
            "infinity_missing"
        )

        after.iloc[0, 2] = pd.NA
        after.iloc[1, 2] = 100.0

        reject_evidence(operation, raw, before, after)

    def test_reject_wrong_retained_rows(self):
        operation, raw, before, _ = make_evidence(
            "infinity_drop"
        )

        after = before.iloc[[1, 3, 4]].copy()

        after.iloc[0, 2] = 100.0

        reject_evidence(operation, raw, before, after)

    def test_reject_reordered_retained_rows(self):
        operation, raw, before, after = make_evidence(
            "infinity_drop"
        )

        after = after.iloc[::-1].copy()

        reject_evidence(operation, raw, before, after)

    def test_reject_incorrect_strategy(self):
        operation, raw, before, after = make_evidence(
            "infinity_constant"
        )

        raw.update(
            strategy="replace_with_missing",
            missing_after=3,
        )

        reject_evidence(operation, raw, before, after)

    @pytest.mark.parametrize(
        "case",
        [
            "infinity_missing",
            "infinity_constant",
            "infinity_drop",
        ],
    )
    def test_valid_no_change(self, case):
        operation, raw, before, _ = make_evidence(case)

        assign_values(
            before,
            "sales",
            [100.0, 200.0, 300.0, pd.NA, 500.0],
        )

        after = before.copy(deep=True)

        raw.update(
            rows_after=5,
            positive_infinity_count=0,
            negative_infinity_count=0,
            infinity_before=0,
            infinity_after=0,
            values_replaced=0,
            rows_removed=0,
            missing_after=1,
            status="no_change",
        )

        result = validate_preserving_inputs(
            operation,
            raw,
            before,
            after,
        )

        assert type(result) is HandleInfinityMetadata
        assert result.infinity_before == 0
        assert result.status == "no_change"


class TestExtendedEvidenceBoundary:

    @pytest.mark.parametrize("case", CASES)
    @pytest.mark.parametrize(
        "corruption",
        [
            "missing_operation",
            "incorrect_operation",
            "unexpected_field",
            "invalid_row_type",
            "missing_required_field",
        ],
    )
    def test_reject_invalid_raw_metadata(
        self,
        case,
        corruption,
    ):
        operation, raw, before, after = make_evidence(case)

        if corruption == "missing_operation":
            raw.pop("operation")

        elif corruption == "incorrect_operation":
            raw["operation"] = "unknown_operation"

        elif corruption == "unexpected_field":
            raw["unexpected_field"] = "private"

        elif corruption == "invalid_row_type":
            raw["rows_before"] = "5"

        elif corruption == "missing_required_field":
            raw.pop("rows_before")

        reject_evidence(
            operation,
            raw,
            before,
            after,
            schema_valid=False,
        )

    @pytest.mark.parametrize("case", CASES)
    @pytest.mark.parametrize(
        "invalid_raw",
        [None, [], (), "invalid"],
    )
    def test_reject_non_dictionary_payload(
        self,
        case,
        invalid_raw,
    ):
        operation, _, before, after = make_evidence(case)

        with pytest.raises(
            TypeError,
            match=r"^Cleaning engine metadata must be a dictionary\.$",
        ):
            validate_preserving_inputs(
                operation,
                invalid_raw,
                before,
                after,
            )

    @pytest.mark.parametrize("case", CASES)
    @pytest.mark.parametrize(
        "invalid_side",
        ["before", "after"],
    )
    def test_reject_non_dataframe_evidence(
        self,
        case,
        invalid_side,
    ):
        operation, raw, before, after = make_evidence(case)

        if invalid_side == "before":
            before = before.to_dict()
        else:
            after = after.to_dict()

        with pytest.raises(
            TypeError,
            match=r"^Metadata verification requires DataFrames\.$",
        ):
            build_operation_metadata(
                operation,
                raw,
                before,
                after,
            )

    @pytest.mark.parametrize(
        "case",
        [
            "replace_values",
            "infinity_constant",
        ],
    )
    @pytest.mark.parametrize(
        "private_field",
        [
            "old_value",
            "new_value",
            "value",
            "replacement_value",
        ],
    )
    def test_reject_raw_private_values(
        self,
        case,
        private_field,
    ):
        operation, raw, before, after = make_evidence(case)

        raw[private_field] = "PRIVATE_TEST_VALUE"

        reject_evidence(
            operation,
            raw,
            before,
            after,
            schema_valid=False,
        )
