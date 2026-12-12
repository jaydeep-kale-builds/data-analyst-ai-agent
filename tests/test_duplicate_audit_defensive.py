"""Defensive tests for duplicate audit report builders."""

import numpy as np
import pandas as pd
import pytest

from app.schemas.cleaning import RemoveDuplicatesOperation

from app.tools.cleaning import (
    DataCleaningError,
    build_duplicate_masks,
    collect_duplicate_evidence,
    remove_duplicate_rows,
    build_duplicate_detection_audit,
    build_duplicate_removal_audit,
)


BUILDERS = ("detection", "removal")

EVIDENCE_FIELDS = (
    "rows_before",
    "duplicate_groups",
    "duplicate_member_rows",
    "duplicate_excess_rows",
    "unique_rows",
    "rows_removed",
    "rows_after",
    "rows_with_missing_keys",
    "duplicate_members_with_missing_keys",
    "removed_rows_with_missing_keys",
)


@pytest.fixture
def audit_context():
    df = pd.DataFrame({
        "Order_ID": pd.Series(
            [101, 101, 102, pd.NA, pd.NA, 103],
            dtype="Int64",
        ),
        "Region": [
            "West",
            "West",
            None,
            "North",
            "North",
            "South",
        ],
        "Sales": [
            100, 200, 300, 400, 500, 600,
        ],
    })

    df.index = [10, 10, 20, 30, 30, 40]

    operation = RemoveDuplicatesOperation(
        subset=("Order_ID", "Region"),
        keep="first",
    )

    subset = list(operation.subset)

    masks = build_duplicate_masks(
        df,
        subset,
        operation.keep,
    )

    evidence = collect_duplicate_evidence(
        df,
        subset,
        operation.keep,
        *masks,
    )

    cleaned, _ = remove_duplicate_rows(
        df,
        operation,
    )

    return df, cleaned, operation, evidence


def invoke_builder(
    builder,
    df,
    cleaned,
    operation,
    evidence,
    duration=0.0,
):
    if builder == "detection":
        return build_duplicate_detection_audit(
            df,
            operation,
            evidence,
            duration,
        )

    return build_duplicate_removal_audit(
        df,
        cleaned,
        operation,
        evidence,
        duration,
    )


def assert_rejected(
    builder,
    df,
    cleaned,
    operation,
    evidence,
    duration=0.0,
    match=None,
):
    original_snapshot = df.copy(deep=True)
    cleaned_snapshot = cleaned.copy(deep=True)

    try:
        with pytest.raises(
            DataCleaningError,
            match=match,
        ):
            invoke_builder(
                builder,
                df,
                cleaned,
                operation,
                evidence,
                duration,
            )

    finally:
        pd.testing.assert_frame_equal(
            df,
            original_snapshot,
            check_exact=True,
        )

        pd.testing.assert_frame_equal(
            cleaned,
            cleaned_snapshot,
            check_exact=True,
        )


# INVALID EXECUTION DURATIONS


@pytest.mark.parametrize("builder", BUILDERS)
@pytest.mark.parametrize(
    "duration",
    [
        -1.0,
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        "10",
        None,
        10,
    ],
)
def test_invalid_execution_duration(
    audit_context,
    builder,
    duration,
):
    df, cleaned, operation, evidence = audit_context

    assert_rejected(
        builder,
        df,
        cleaned,
        operation,
        evidence,
        duration=duration,
        match="Execution duration",
    )


# CORRUPTED EVIDENCE


@pytest.mark.parametrize("builder", BUILDERS)
@pytest.mark.parametrize("field", EVIDENCE_FIELDS)
def test_corrupted_evidence_value(
    audit_context,
    builder,
    field,
):
    df, cleaned, operation, evidence = audit_context

    corrupted = evidence.copy()
    corrupted[field] += 1

    snapshot = corrupted.copy()

    assert_rejected(
        builder,
        df,
        cleaned,
        operation,
        corrupted,
        match=field,
    )

    assert corrupted == snapshot


# MISSING EVIDENCE


@pytest.mark.parametrize("builder", BUILDERS)
@pytest.mark.parametrize("field", EVIDENCE_FIELDS)
def test_missing_evidence_field(
    audit_context,
    builder,
    field,
):
    df, cleaned, operation, evidence = audit_context

    corrupted = evidence.copy()
    del corrupted[field]

    assert_rejected(
        builder,
        df,
        cleaned,
        operation,
        corrupted,
    )


# UNEXPECTED EVIDENCE


@pytest.mark.parametrize("builder", BUILDERS)
def test_unexpected_evidence_field(
    audit_context,
    builder,
):
    df, cleaned, operation, evidence = audit_context

    corrupted = evidence.copy()
    corrupted["fabricated_field"] = 100

    assert_rejected(
        builder,
        df,
        cleaned,
        operation,
        corrupted,
    )


# INVALID EVIDENCE VALUE TYPES


@pytest.mark.parametrize("builder", BUILDERS)
@pytest.mark.parametrize(
    "value",
    [
        True,
        6.0,
        "6",
        None,
        np.int64(6),
    ],
)
def test_invalid_evidence_value_type(
    audit_context,
    builder,
    value,
):
    df, cleaned, operation, evidence = audit_context

    corrupted = evidence.copy()
    corrupted["rows_before"] = value

    assert_rejected(
        builder,
        df,
        cleaned,
        operation,
        corrupted,
    )


# INVALID EVIDENCE CONTAINERS


@pytest.mark.parametrize("builder", BUILDERS)
@pytest.mark.parametrize(
    "invalid_evidence",
    [
        None,
        [],
        "invalid evidence",
        123,
    ],
)
def test_invalid_evidence_container(
    audit_context,
    builder,
    invalid_evidence,
):
    df, cleaned, operation, _ = audit_context

    assert_rejected(
        builder,
        df,
        cleaned,
        operation,
        invalid_evidence,
    )


# RETAINED DATA CORRUPTION


@pytest.mark.parametrize(
    "column, value",
    [
        ("Sales", 999999),
        ("Sales", -100),
        ("Region", "CORRUPTED"),
        ("Region", "East"),
        ("Order_ID", 999),
        ("Order_ID", pd.NA),
    ],
)
def test_corrupted_retained_data(
    audit_context,
    column,
    value,
):
    df, cleaned, operation, evidence = audit_context

    corrupted = cleaned.copy(deep=True)

    corrupted.iloc[
        0,
        corrupted.columns.get_loc(column),
    ] = value

    assert_rejected(
        "removal",
        df,
        corrupted,
        operation,
        evidence,
        match="Retained DataFrame",
    )


# INCORRECT RETENTION POLICY


@pytest.mark.parametrize(
    "wrong_keep",
    ["last", "none"],
)
def test_wrong_retention_policy(
    audit_context,
    wrong_keep,
):
    df, _, operation, evidence = audit_context

    wrong_operation = RemoveDuplicatesOperation(
        subset=operation.subset,
        keep=wrong_keep,
    )

    wrong_output, _ = remove_duplicate_rows(
        df,
        wrong_operation,
    )

    assert_rejected(
        "removal",
        df,
        wrong_output,
        operation,
        evidence,
        match="Retained DataFrame",
    )


# INCORRECT RETAINED ROW COUNTS


@pytest.mark.parametrize(
    "change",
    ["remove_row", "add_row"],
)
def test_incorrect_retained_row_count(
    audit_context,
    change,
):
    df, cleaned, operation, evidence = audit_context

    if change == "remove_row":
        corrupted = cleaned.iloc[:-1].copy()

    else:
        corrupted = pd.concat([
            cleaned,
            cleaned.iloc[[0]],
        ])

    assert_rejected(
        "removal",
        df,
        corrupted,
        operation,
        evidence,
        match="Retained DataFrame",
    )


# INVALID OPERATION CONTEXT


@pytest.mark.parametrize("builder", BUILDERS)
@pytest.mark.parametrize(
    "invalid_operation",
    [
        None,
        RemoveDuplicatesOperation(
            subset=("Unknown_Column",),
        ),
    ],
)
def test_invalid_operation_context(
    audit_context,
    builder,
    invalid_operation,
):
    df, cleaned, _, evidence = audit_context

    assert_rejected(
        builder,
        df,
        cleaned,
        invalid_operation,
        evidence,
    )

# DEPENDENCY FAILURE INJECTION

from unittest.mock import patch

from pydantic import ValidationError

from app.tools import cleaning


DEPENDENCY_EXCEPTIONS = (
    TypeError,
    ValueError,
    OverflowError,
    IndexError,
    KeyError,
)


@pytest.mark.parametrize(
    "error_type",
    DEPENDENCY_EXCEPTIONS,
)
def test_audit_removal_mask_dependency_failure(
    audit_context,
    error_type,
):
    df, cleaned, operation, evidence = audit_context

    original_duplicated = pd.DataFrame.duplicated

    def faulty_duplicated(self, *args, **kwargs):
        if self is df:
            raise error_type("Injected mask failure")

        return original_duplicated(
            self, *args, **kwargs
        )

    # Bypass only the previously tested context stage
    # to isolate the removal-mask verification stage.
    context = cleaning.prepare_duplicate_audit_context(
        df, operation, evidence, 0.0
    )

    with patch.object(
        cleaning,
        "prepare_duplicate_audit_context",
        return_value=context,
    ), patch.object(
        pd.DataFrame,
        "duplicated",
        faulty_duplicated,
    ):
        assert_rejected(
            "removal",
            df,
            cleaned,
            operation,
            evidence,
            match="Unable to verify audit removal mask",
        )


@pytest.mark.parametrize(
    "error_type",
    DEPENDENCY_EXCEPTIONS,
)
def test_audit_output_duplicate_dependency_failure(
    audit_context,
    error_type,
):
    df, cleaned, operation, evidence = audit_context

    original_duplicated = pd.DataFrame.duplicated

    def faulty_duplicated(self, *args, **kwargs):
        if self is cleaned:
            raise error_type("Injected output failure")

        return original_duplicated(
            self, *args, **kwargs
        )

    with patch.object(
        pd.DataFrame,
        "duplicated",
        faulty_duplicated,
    ):
        assert_rejected(
            "removal",
            df,
            cleaned,
            operation,
            evidence,
            match="Unable to verify audit output duplicates",
        )


def test_audit_incorrect_removal_mask_count(
    audit_context,
):
    df, cleaned, operation, evidence = audit_context

    context = cleaning.prepare_duplicate_audit_context(
        df, operation, evidence, 0.0
    )

    incorrect_mask = pd.Series(
        False,
        index=df.index,
        dtype=bool,
    )

    with patch.object(
        cleaning,
        "prepare_duplicate_audit_context",
        return_value=context,
    ), patch.object(
        pd.DataFrame,
        "duplicated",
        return_value=incorrect_mask,
    ):
        assert_rejected(
            "removal",
            df,
            cleaned,
            operation,
            evidence,
            match="Audit removal mask count differs",
        )


def test_audit_unexpected_remaining_duplicates(
    audit_context,
):
    df, cleaned, operation, evidence = audit_context

    original_duplicated = pd.DataFrame.duplicated

    def faulty_duplicated(self, *args, **kwargs):
        if self is cleaned:
            mask = pd.Series(
                False,
                index=self.index,
                dtype=bool,
            )

            mask.iloc[-1] = True

            return mask

        return original_duplicated(
            self, *args, **kwargs
        )

    with patch.object(
        pd.DataFrame,
        "duplicated",
        faulty_duplicated,
    ):
        assert_rejected(
            "removal",
            df,
            cleaned,
            operation,
            evidence,
            match="duplicate rows remain",
        )


def test_audit_incorrect_retained_missing_count(
    audit_context,
):
    df, cleaned, operation, evidence = audit_context

    original_builder = cleaning.build_missing_key_mask

    def faulty_missing_mask(frame, subset):
        if frame is cleaned:
            return np.zeros(
                len(frame),
                dtype=bool,
            )

        return original_builder(frame, subset)

    with patch.object(
        cleaning,
        "build_missing_key_mask",
        side_effect=faulty_missing_mask,
    ):
        assert_rejected(
            "removal",
            df,
            cleaned,
            operation,
            evidence,
            match="Actual retained missing-key count differs",
        )


@pytest.mark.parametrize(
    "builder, model_name",
    [
        ("detection", "DuplicateDetectionAudit"),
        ("removal", "DuplicateRemovalAudit"),
    ],
)
def test_audit_model_validation_failure(
    audit_context,
    builder,
    model_name,
):
    df, cleaned, operation, evidence = audit_context

    model = getattr(cleaning, model_name)

    # Generate a genuine Pydantic ValidationError.
    with pytest.raises(ValidationError) as captured:
        model.model_validate({})

    with patch.object(
        cleaning,
        model_name,
        side_effect=captured.value,
    ):
        assert_rejected(
            builder,
            df,
            cleaned,
            operation,
            evidence,
            match=f"Duplicate {builder} audit validation failed",
        )


def test_audit_complete_dataset_removal_rejected():
    df = pd.DataFrame({
        "Order_ID": [101, 101, 101],
        "Sales": [100, 200, 300],
    })

    operation = RemoveDuplicatesOperation(
        subset=("Order_ID",),
        keep="none",
    )

    subset = list(operation.subset)

    masks = build_duplicate_masks(
        df,
        subset,
        False,
    )

    evidence = collect_duplicate_evidence(
        df,
        subset,
        operation.keep,
        *masks,
    )

    assert evidence["rows_after"] == 0

    cleaned = df.iloc[0:0].copy()

    assert_rejected(
        "removal",
        df,
        cleaned,
        operation,
        evidence,
        match="complete dataset removal",
    )
