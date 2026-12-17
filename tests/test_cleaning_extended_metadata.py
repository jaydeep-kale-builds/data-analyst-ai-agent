"""Permanent schema tests for extended cleaning metadata."""

import json

import pytest

from pydantic import TypeAdapter, ValidationError

from app.schemas.cleaning_metadata import (
    CleaningOperationMetadata,
    CleanTextMetadata,
    DropColumnsMetadata,
    HandleInfinityMetadata,
    ReplaceValuesMetadata,
)


MODELS = {
    "drop_columns": DropColumnsMetadata,
    "clean_text": CleanTextMetadata,
    "replace_values": ReplaceValuesMetadata,
    "handle_infinity": HandleInfinityMetadata,
}

OPERATION_NAMES = tuple(MODELS)

ADAPTER = TypeAdapter(CleaningOperationMetadata)


def valid_payload(operation):
    """Return independent, deterministic metadata evidence."""

    if operation == "drop_columns":
        return {
            "operation": operation,
            "columns": ("notes",),
            "rows_before": 5,
            "rows_after": 5,
            "columns_before": 4,
            "columns_after": 3,
            "columns_removed": 1,
            "removal_percentage": 25.0,
            "status": "completed",
        }

    if operation == "clean_text":
        return {
            "operation": operation,
            "column": "region",
            "strip_whitespace": True,
            "collapse_whitespace": True,
            "case": "lower",
            "rows_before": 5,
            "rows_after": 5,
            "missing_before": 1,
            "missing_after": 1,
            "values_changed": 2,
            "dtype_before": "string",
            "dtype_after": "string",
            "status": "completed",
        }

    if operation == "replace_values":
        return {
            "operation": operation,
            "column": "region",
            "rows_before": 5,
            "rows_after": 5,
            "missing_before": 1,
            "missing_after": 1,
            "values_replaced": 2,
            "replacement_with_missing": False,
            "dtype_before": "string",
            "dtype_after": "string",
            "status": "completed",
        }

    if operation == "handle_infinity":
        return {
            "operation": operation,
            "column": "sales",
            "strategy": "replace_with_missing",
            "rows_before": 5,
            "rows_after": 5,
            "positive_infinity_count": 1,
            "negative_infinity_count": 1,
            "infinity_before": 2,
            "infinity_after": 0,
            "values_replaced": 2,
            "rows_removed": 0,
            "missing_before": 1,
            "missing_after": 3,
            "dtype_before": "Float64",
            "dtype_after": "Float64",
            "status": "completed",
        }

    raise AssertionError(
        f"Unknown test operation: {operation}"
    )


def validate_metadata(operation, **updates):
    payload = valid_payload(operation)
    payload.update(updates)

    return MODELS[operation].model_validate(
        payload,
        strict=True,
    )


def reject_metadata(operation, updates, message=None):
    payload = valid_payload(operation)
    payload.update(updates)

    with pytest.raises(
        ValidationError,
        match=message,
    ):
        MODELS[operation].model_validate(
            payload,
            strict=True,
        )


class TestExtendedMetadataContracts:

    @pytest.mark.parametrize(
        "operation",
        OPERATION_NAMES,
    )
    def test_valid_metadata_contract(self, operation):
        payload = valid_payload(operation)

        result = MODELS[operation].model_validate(
            payload,
            strict=True,
        )

        assert type(result) is MODELS[operation]

        assert result.model_dump(
            mode="python"
        ) == payload

        assert result.operation == operation

    @pytest.mark.parametrize(
        "operation",
        OPERATION_NAMES,
    )
    def test_discriminated_union_resolution(
        self,
        operation,
    ):
        payload = valid_payload(operation)

        result = ADAPTER.validate_python(
            payload,
            strict=True,
        )

        assert type(result) is MODELS[operation]
        assert result.model_dump() == payload

    @pytest.mark.parametrize(
        "operation",
        OPERATION_NAMES,
    )
    def test_default_operation_identity(
        self,
        operation,
    ):
        payload = valid_payload(operation)
        payload.pop("operation")

        result = MODELS[operation].model_validate(
            payload,
            strict=True,
        )

        assert result.operation == operation

    def test_union_contains_all_ten_operations(self):
        expected = {
            "normalize_columns",
            "remove_duplicates",
            "fill_missing",
            "drop_missing",
            "convert_numeric",
            "convert_datetime",
            "drop_columns",
            "clean_text",
            "replace_values",
            "handle_infinity",
        }

        schema = ADAPTER.json_schema()

        assert len(schema["oneOf"]) == 10

        discriminator = schema["discriminator"]

        assert discriminator["propertyName"] == (
            "operation"
        )

        assert set(discriminator["mapping"]) == expected

    @pytest.mark.parametrize(
        "operation",
        OPERATION_NAMES,
    )
    def test_missing_union_discriminator(
        self,
        operation,
    ):
        payload = valid_payload(operation)
        payload.pop("operation")

        with pytest.raises(ValidationError):
            ADAPTER.validate_python(
                payload,
                strict=True,
            )

    def test_unknown_union_discriminator(self):
        payload = valid_payload("clean_text")
        payload["operation"] = "unknown_operation"

        with pytest.raises(ValidationError):
            ADAPTER.validate_python(
                payload,
                strict=True,
            )


class TestDropColumnsMetadata:

    @pytest.mark.parametrize(
        "updates",
        [
            pytest.param(
                {
                    "rows_before": 1,
                    "rows_after": 1,
                    "columns_before": 2,
                    "columns_after": 1,
                    "removal_percentage": 50.0,
                },
                id="minimum-dimensions",
            ),
            pytest.param(
                {
                    "columns_before": 3,
                    "columns_after": 2,
                    "removal_percentage": 100.0 / 3,
                },
                id="fractional-percentage",
            ),
            pytest.param(
                {
                    "columns": ("notes", "comments"),
                    "columns_before": 3,
                    "columns_after": 1,
                    "columns_removed": 2,
                    "removal_percentage": 200.0 / 3,
                },
                id="multiple-columns",
            ),
        ],
    )
    def test_valid_boundaries(self, updates):
        result = validate_metadata(
            "drop_columns",
            **updates,
        )

        assert result.rows_before == result.rows_after

        assert result.columns_removed == len(
            result.columns
        )

        assert result.columns_removed == (
            result.columns_before
            - result.columns_after
        )

        assert result.removal_percentage == pytest.approx(
            result.columns_removed
            / result.columns_before
            * 100.0
        )

    @pytest.mark.parametrize(
        "updates,message",
        [
            pytest.param(
                {
                    "columns": ("notes", "notes"),
                    "columns_removed": 2,
                    "columns_after": 2,
                    "removal_percentage": 50.0,
                },
                "Removed column names must be unique",
                id="duplicate-names",
            ),
            pytest.param(
                {"rows_after": 4},
                "Column removal must preserve rows",
                id="row-loss",
            ),
            pytest.param(
                {"columns_after": 4},
                "Column removal must reduce column count",
                id="unchanged-column-count",
            ),
            pytest.param(
                {"columns_after": 5},
                "Column removal must reduce column count",
                id="increased-column-count",
            ),
            pytest.param(
                {"columns_removed": 2},
                "Removed column count mismatch",
                id="incorrect-removed-count",
            ),
            pytest.param(
                {"columns": ("notes", "comments")},
                "Removed column names count mismatch",
                id="incorrect-name-count",
            ),
            pytest.param(
                {"removal_percentage": 26.0},
                "Column removal percentage mismatch",
                id="incorrect-percentage",
            ),
        ],
    )
    def test_reject_contradictory_counts(
        self,
        updates,
        message,
    ):
        reject_metadata(
            "drop_columns",
            updates,
            message,
        )

    @pytest.mark.parametrize(
        "updates",
        [
            pytest.param(
                {"columns": ()},
                id="empty-columns",
            ),
            pytest.param(
                {"columns": ["notes"]},
                id="list-instead-of-tuple",
            ),
            pytest.param(
                {"columns": ("",)},
                id="empty-column-name",
            ),
            pytest.param(
                {"columns": (123,)},
                id="non-string-column-name",
            ),
            pytest.param(
                {"columns_after": 0},
                id="empty-output-schema",
            ),
            pytest.param(
                {"columns_removed": 0},
                id="zero-removals",
            ),
            pytest.param(
                {"status": "no_change"},
                id="invalid-no-change",
            ),
            pytest.param(
                {"removal_percentage": -1.0},
                id="negative-percentage",
            ),
            pytest.param(
                {"removal_percentage": 101.0},
                id="percentage-above-100",
            ),
            pytest.param(
                {"removal_percentage": float("nan")},
                id="nan-percentage",
            ),
            pytest.param(
                {"removal_percentage": float("inf")},
                id="positive-infinite-percentage",
            ),
            pytest.param(
                {"removal_percentage": float("-inf")},
                id="negative-infinite-percentage",
            ),
            pytest.param(
                {"removal_percentage": "25.0"},
                id="string-percentage",
            ),
        ],
    )
    def test_reject_invalid_fields(self, updates):
        reject_metadata("drop_columns", updates)


class TestCleanTextMetadata:

    @pytest.mark.parametrize(
        "updates",
        [
            pytest.param(
                {
                    "strip_whitespace": True,
                    "collapse_whitespace": False,
                    "case": "preserve",
                },
                id="strip-only",
            ),
            pytest.param(
                {
                    "strip_whitespace": False,
                    "collapse_whitespace": True,
                    "case": "preserve",
                },
                id="collapse-only",
            ),
            pytest.param(
                {
                    "strip_whitespace": False,
                    "collapse_whitespace": False,
                    "case": "lower",
                },
                id="lower-only",
            ),
            pytest.param(
                {"case": "upper"},
                id="uppercase",
            ),
            pytest.param(
                {"case": "title"},
                id="title-case",
            ),
            pytest.param(
                {
                    "values_changed": 0,
                    "status": "no_change",
                },
                id="no-change",
            ),
            pytest.param(
                {
                    "missing_before": 5,
                    "missing_after": 5,
                    "values_changed": 0,
                    "status": "no_change",
                },
                id="all-missing",
            ),
            pytest.param(
                {"values_changed": 4},
                id="all-nonmissing-changed",
            ),
        ],
    )
    def test_valid_transformations(self, updates):
        result = validate_metadata(
            "clean_text",
            **updates,
        )

        assert result.rows_before == result.rows_after
        assert result.missing_before == result.missing_after
        assert result.dtype_before == result.dtype_after

        assert result.values_changed <= (
            result.rows_before - result.missing_before
        )

        assert result.status == (
            "completed"
            if result.values_changed
            else "no_change"
        )

    @pytest.mark.parametrize(
        "updates,message",
        [
            pytest.param(
                {
                    "strip_whitespace": False,
                    "collapse_whitespace": False,
                    "case": "preserve",
                },
                "At least one text transformation is required",
                id="no-transformation",
            ),
            pytest.param(
                {"rows_after": 4},
                "Text cleaning must preserve rows",
                id="row-loss",
            ),
            pytest.param(
                {"missing_before": 6},
                "Original missing count exceeds row count",
                id="excessive-original-missing",
            ),
            pytest.param(
                {"missing_after": 2},
                "Text cleaning must preserve missing count",
                id="changed-missing-count",
            ),
            pytest.param(
                {"values_changed": 5},
                "Changed count exceeds non-missing values",
                id="excessive-changed-count",
            ),
            pytest.param(
                {"dtype_after": "object"},
                "Text cleaning must preserve dtype",
                id="changed-dtype",
            ),
            pytest.param(
                {"status": "no_change"},
                "Text cleaning status mismatch",
                id="changes-reported-as-no-change",
            ),
            pytest.param(
                {"values_changed": 0},
                "Text cleaning status mismatch",
                id="zero-changes-reported-completed",
            ),
        ],
    )
    def test_reject_contradictory_metadata(
        self,
        updates,
        message,
    ):
        reject_metadata(
            "clean_text",
            updates,
            message,
        )

    @pytest.mark.parametrize(
        "updates",
        [
            {"column": ""},
            {"strip_whitespace": 1},
            {"collapse_whitespace": "true"},
            {"case": "capitalize"},
            {"values_changed": -1},
            {"values_changed": True},
            {"dtype_before": ""},
        ],
    )
    def test_reject_invalid_fields(self, updates):
        reject_metadata("clean_text", updates)


class TestReplaceValuesMetadata:

    @pytest.mark.parametrize(
        "updates",
        [
            pytest.param(
                {},
                id="ordinary-replacement",
            ),
            pytest.param(
                {
                    "replacement_with_missing": True,
                    "missing_after": 3,
                },
                id="replace-with-missing",
            ),
            pytest.param(
                {
                    "values_replaced": 0,
                    "status": "no_change",
                },
                id="no-match",
            ),
            pytest.param(
                {
                    "values_replaced": 0,
                    "replacement_with_missing": True,
                    "status": "no_change",
                },
                id="no-match-missing-policy",
            ),
            pytest.param(
                {
                    "values_replaced": 4,
                    "replacement_with_missing": True,
                    "missing_after": 5,
                },
                id="all-nonmissing-replaced",
            ),
            pytest.param(
                {
                    "missing_before": 5,
                    "missing_after": 5,
                    "values_replaced": 0,
                    "status": "no_change",
                },
                id="all-missing",
            ),
        ],
    )
    def test_valid_replacement_metadata(
        self,
        updates,
    ):
        result = validate_metadata(
            "replace_values",
            **updates,
        )

        assert result.rows_before == result.rows_after
        assert result.dtype_before == result.dtype_after

        expected_missing = result.missing_before

        if result.replacement_with_missing:
            expected_missing += result.values_replaced

        assert result.missing_after == expected_missing

        assert result.status == (
            "completed"
            if result.values_replaced
            else "no_change"
        )

    @pytest.mark.parametrize(
        "updates,message",
        [
            pytest.param(
                {"rows_after": 4},
                "Value replacement must preserve rows",
                id="row-loss",
            ),
            pytest.param(
                {"missing_before": 6},
                "Original missing count exceeds row count",
                id="excessive-missing",
            ),
            pytest.param(
                {"values_replaced": 5},
                "Replacement count exceeds non-missing values",
                id="excessive-replacements",
            ),
            pytest.param(
                {"missing_after": 2},
                "Replacement missing count mismatch",
                id="unexpected-new-missing",
            ),
            pytest.param(
                {"replacement_with_missing": True},
                "Replacement missing count mismatch",
                id="missing-replacement-not-counted",
            ),
            pytest.param(
                {"dtype_after": "object"},
                "Value replacement must preserve dtype",
                id="changed-dtype",
            ),
            pytest.param(
                {"status": "no_change"},
                "Value replacement status mismatch",
                id="incorrect-no-change",
            ),
            pytest.param(
                {"values_replaced": 0},
                "Value replacement status mismatch",
                id="incorrect-completed",
            ),
        ],
    )
    def test_reject_contradictory_metadata(
        self,
        updates,
        message,
    ):
        reject_metadata(
            "replace_values",
            updates,
            message,
        )

    @pytest.mark.parametrize(
        "updates",
        [
            {"column": ""},
            {"values_replaced": -1},
            {"values_replaced": 2.0},
            {"replacement_with_missing": 1},
            {"replacement_with_missing": "false"},
            {"dtype_after": ""},
        ],
    )
    def test_reject_invalid_fields(self, updates):
        reject_metadata("replace_values", updates)


class TestHandleInfinityMetadata:

    @pytest.mark.parametrize(
        "updates",
        [
            pytest.param(
                {},
                id="replace-with-missing",
            ),
            pytest.param(
                {
                    "strategy": "replace_with_constant",
                    "missing_after": 1,
                },
                id="replace-with-constant",
            ),
            pytest.param(
                {
                    "strategy": "drop_rows",
                    "rows_after": 3,
                    "rows_removed": 2,
                    "values_replaced": 0,
                    "missing_after": 1,
                },
                id="drop-rows",
            ),
            pytest.param(
                {
                    "positive_infinity_count": 2,
                    "negative_infinity_count": 0,
                },
                id="positive-only",
            ),
            pytest.param(
                {
                    "positive_infinity_count": 0,
                    "negative_infinity_count": 2,
                },
                id="negative-only",
            ),
            pytest.param(
                {
                    "positive_infinity_count": 2,
                    "negative_infinity_count": 2,
                    "infinity_before": 4,
                    "values_replaced": 4,
                    "missing_after": 5,
                },
                id="all-nonmissing-infinite",
            ),
            pytest.param(
                {
                    "strategy": "drop_rows",
                    "positive_infinity_count": 2,
                    "negative_infinity_count": 2,
                    "infinity_before": 4,
                    "rows_removed": 4,
                    "values_replaced": 0,
                    "rows_after": 1,
                    "missing_after": 1,
                },
                id="retain-one-missing-row",
            ),
        ],
    )
    def test_valid_treatment_metadata(
        self,
        updates,
    ):
        result = validate_metadata(
            "handle_infinity",
            **updates,
        )

        assert result.infinity_before == (
            result.positive_infinity_count
            + result.negative_infinity_count
        )

        assert result.infinity_before == (
            result.values_replaced
            + result.rows_removed
        )

        assert result.infinity_after == 0

        assert result.rows_after == (
            result.rows_before
            - result.rows_removed
        )

        assert result.dtype_before == result.dtype_after

        expected_missing = result.missing_before

        if result.strategy == "replace_with_missing":
            expected_missing += result.values_replaced

        assert result.missing_after == expected_missing
        assert result.status == "completed"

    @pytest.mark.parametrize(
        "strategy",
        [
            "replace_with_missing",
            "replace_with_constant",
            "drop_rows",
        ],
    )
    @pytest.mark.parametrize(
        "missing_count",
        [0, 1, 5],
    )
    def test_valid_no_change(
        self,
        strategy,
        missing_count,
    ):
        result = validate_metadata(
            "handle_infinity",
            strategy=strategy,
            positive_infinity_count=0,
            negative_infinity_count=0,
            infinity_before=0,
            infinity_after=0,
            values_replaced=0,
            rows_removed=0,
            missing_before=missing_count,
            missing_after=missing_count,
            status="no_change",
        )

        assert result.status == "no_change"
        assert result.rows_before == result.rows_after
        assert result.missing_before == result.missing_after

    @pytest.mark.parametrize(
        "updates,message",
        [
            pytest.param(
                {"missing_before": 6},
                "Original missing count exceeds row count",
                id="excessive-original-missing",
            ),
            pytest.param(
                {"positive_infinity_count": 2},
                "Infinity category count mismatch",
                id="incorrect-sign-total",
            ),
            pytest.param(
                {
                    "positive_infinity_count": 3,
                    "negative_infinity_count": 2,
                    "infinity_before": 5,
                },
                "Infinity count exceeds non-missing values",
                id="excessive-infinity-count",
            ),
            pytest.param(
                {"infinity_after": 1},
                "Successful infinity treatment must remove all infinity",
                id="remaining-infinity",
            ),
            pytest.param(
                {"values_replaced": 1},
                "Infinity treatment count mismatch",
                id="incorrect-treatment-count",
            ),
            pytest.param(
                {"rows_after": 4},
                "Infinity treatment row count mismatch",
                id="incorrect-row-count",
            ),
            pytest.param(
                {
                    "strategy": "drop_rows",
                    "missing_after": 1,
                },
                "Infinity row removal cannot replace values",
                id="drop-strategy-reports-replacements",
            ),
            pytest.param(
                {
                    "rows_after": 4,
                    "rows_removed": 1,
                    "values_replaced": 1,
                },
                "Infinity replacement must preserve rows",
                id="replacement-strategy-removes-rows",
            ),
            pytest.param(
                {"missing_after": 2},
                "Infinity treatment missing count mismatch",
                id="incorrect-missing-count",
            ),
            pytest.param(
                {"dtype_after": "float64"},
                "Infinity treatment must preserve dtype",
                id="changed-dtype",
            ),
            pytest.param(
                {"status": "no_change"},
                "Infinity treatment status mismatch",
                id="incorrect-no-change",
            ),
            pytest.param(
                {
                    "positive_infinity_count": 0,
                    "negative_infinity_count": 0,
                    "infinity_before": 0,
                    "values_replaced": 0,
                    "missing_after": 1,
                },
                "Infinity treatment status mismatch",
                id="incorrect-completed",
            ),
        ],
    )
    def test_reject_contradictory_metadata(
        self,
        updates,
        message,
    ):
        reject_metadata(
            "handle_infinity",
            updates,
            message,
        )

    @pytest.mark.parametrize(
        "updates",
        [
            {"column": ""},
            {"strategy": "ignore"},
            {"positive_infinity_count": -1},
            {"negative_infinity_count": -1},
            {"infinity_before": True},
            {"infinity_after": 0.0},
            {"values_replaced": "2"},
            {"rows_removed": -1},
            {"rows_after": 0},
            {"missing_after": -1},
        ],
    )
    def test_reject_invalid_fields(self, updates):
        reject_metadata("handle_infinity", updates)


class TestExtendedMetadataStrictValidation:

    @pytest.mark.parametrize(
        "operation",
        OPERATION_NAMES,
    )
    @pytest.mark.parametrize(
        "updates",
        [
            pytest.param(
                {"rows_before": 0},
                id="zero-rows",
            ),
            pytest.param(
                {"rows_before": -1},
                id="negative-rows",
            ),
            pytest.param(
                {"rows_before": True},
                id="boolean-row-count",
            ),
            pytest.param(
                {"rows_before": 5.0},
                id="float-row-count",
            ),
            pytest.param(
                {"rows_before": "5"},
                id="string-row-count",
            ),
            pytest.param(
                {"rows_after": None},
                id="null-row-count",
            ),
            pytest.param(
                {"unexpected_field": "private"},
                id="unexpected-field",
            ),
            pytest.param(
                {"operation": "unknown_operation"},
                id="incorrect-operation",
            ),
            pytest.param(
                {"status": "failed"},
                id="invalid-status",
            ),
        ],
    )
    def test_strict_fields(
        self,
        operation,
        updates,
    ):
        reject_metadata(operation, updates)

    @pytest.mark.parametrize(
        "operation",
        OPERATION_NAMES,
    )
    def test_required_field_cannot_be_omitted(
        self,
        operation,
    ):
        payload = valid_payload(operation)
        payload.pop("rows_before")

        with pytest.raises(ValidationError):
            MODELS[operation].model_validate(
                payload,
                strict=True,
            )

    @pytest.mark.parametrize(
        "operation",
        OPERATION_NAMES,
    )
    def test_frozen_metadata(self, operation):
        result = validate_metadata(operation)

        original = result.model_dump()

        with pytest.raises(
            ValidationError,
            match="frozen",
        ):
            result.rows_before = 10

        assert result.model_dump() == original

    @pytest.mark.parametrize(
        "operation",
        OPERATION_NAMES,
    )
    def test_revalidate_corrupted_instance(
        self,
        operation,
    ):
        result = validate_metadata(operation)

        corrupted = result.model_copy(
            update={"rows_before": -1}
        )

        assert corrupted.rows_before == -1

        with pytest.raises(ValidationError):
            MODELS[operation].model_validate(
                corrupted,
                strict=True,
            )

        with pytest.raises(ValidationError):
            ADAPTER.validate_python(
                corrupted,
                strict=True,
            )

        assert result.rows_before == 5


class TestExtendedMetadataSerialization:

    @pytest.mark.parametrize(
        "operation",
        OPERATION_NAMES,
    )
    def test_strict_python_round_trip(
        self,
        operation,
    ):
        original = validate_metadata(operation)

        restored = MODELS[operation].model_validate(
            original.model_dump(mode="python"),
            strict=True,
        )

        assert type(restored) is type(original)
        assert restored == original

    @pytest.mark.parametrize(
        "operation",
        OPERATION_NAMES,
    )
    def test_strict_json_round_trip(
        self,
        operation,
    ):
        original = validate_metadata(operation)

        serialized = original.model_dump_json()

        def reject_nonfinite(token):
            raise AssertionError(
                f"Non-finite JSON token: {token}"
            )

        decoded = json.loads(
            serialized,
            parse_constant=reject_nonfinite,
        )

        assert decoded["operation"] == operation

        json.dumps(decoded, allow_nan=False)

        restored = MODELS[operation].model_validate_json(
            serialized,
            strict=True,
        )

        assert type(restored) is type(original)
        assert restored == original

    @pytest.mark.parametrize(
        "operation",
        OPERATION_NAMES,
    )
    def test_union_json_round_trip(
        self,
        operation,
    ):
        original = validate_metadata(operation)

        serialized = ADAPTER.dump_json(original)

        restored = ADAPTER.validate_json(
            serialized,
            strict=True,
        )

        assert type(restored) is type(original)
        assert restored == original

    def test_removed_columns_json_array_round_trip(self):
        original = validate_metadata("drop_columns")

        decoded = json.loads(
            original.model_dump_json()
        )

        assert decoded["columns"] == ["notes"]

        restored = ADAPTER.validate_json(
            json.dumps(decoded),
            strict=True,
        )

        assert type(restored.columns) is tuple
        assert restored.columns == ("notes",)

    @pytest.mark.parametrize(
        "operation",
        OPERATION_NAMES,
    )
    def test_exact_public_field_set(
        self,
        operation,
    ):
        result = validate_metadata(operation)

        expected_fields = set(
            valid_payload(operation)
        )

        assert set(result.model_dump()) == expected_fields

        assert set(
            json.loads(result.model_dump_json())
        ) == expected_fields


class TestExtendedMetadataPrivacy:

    @pytest.mark.parametrize(
        "operation",
        [
            "replace_values",
            "handle_infinity",
        ],
    )
    @pytest.mark.parametrize(
        "private_field",
        [
            "old_value",
            "new_value",
            "value",
            "replacement_value",
            "requested_replacement_value",
        ],
    )
    def test_raw_replacement_fields_rejected(
        self,
        operation,
        private_field,
    ):
        payload = valid_payload(operation)

        payload[private_field] = "PRIVATE_TEST_VALUE"

        with pytest.raises(ValidationError) as error:
            MODELS[operation].model_validate(
                payload,
                strict=True,
            )

        assert any(
            detail["type"] == "extra_forbidden"
            and detail["loc"] == (private_field,)
            for detail in error.value.errors()
        )

    @pytest.mark.parametrize(
        "operation",
        [
            "replace_values",
            "handle_infinity",
        ],
    )
    def test_public_metadata_excludes_raw_values(
        self,
        operation,
    ):
        result = validate_metadata(operation)

        forbidden = {
            "old_value",
            "new_value",
            "value",
            "replacement_value",
            "requested_replacement_value",
        }

        assert forbidden.isdisjoint(
            result.model_dump()
        )

        assert forbidden.isdisjoint(
            json.loads(result.model_dump_json())
        )
