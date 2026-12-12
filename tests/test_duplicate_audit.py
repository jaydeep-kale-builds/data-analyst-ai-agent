"""Tests for validated duplicate audit report builders."""

import json

import pandas as pd
import pytest

from app.schemas.audit import (
    DuplicateDetectionAudit,
    DuplicateRemovalAudit,
)

from app.schemas.cleaning import (
    RemoveDuplicatesOperation,
)

from app.tools.cleaning import (
    DataCleaningError,
    build_duplicate_masks,
    collect_duplicate_evidence,
    detect_duplicates,
    remove_duplicate_rows,
    build_duplicate_detection_audit,
    build_duplicate_removal_audit,
)


POLICIES = ("first", "last", "none")


@pytest.fixture
def duplicate_df():
    """Composite duplicate keys with missing values."""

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

    return df


@pytest.fixture
def unique_df():
    return pd.DataFrame({
        "Order_ID": [1, 2, 3],
        "Sales": [100, 200, 300],
    })


def make_operation(keep="first"):
    return RemoveDuplicatesOperation(
        subset=("Order_ID", "Region"),
        keep=keep,
    )


def get_evidence(df, operation):

    subset = (
        list(df.columns)
        if operation.subset is None
        else list(operation.subset)
    )

    pandas_keep = (
        False
        if operation.keep == "none"
        else operation.keep
    )

    masks = build_duplicate_masks(
        df,
        subset,
        pandas_keep,
    )

    return collect_duplicate_evidence(
        df,
        subset,
        operation.keep,
        *masks,
    )


def legacy_metadata(audit):

    return audit.model_dump(
        mode="json",
        exclude={
            "schema_version",
            "execution_duration_ms",
        },
    )


@pytest.mark.parametrize(
    "keep, removed, retained, percentage",
    [
        ("first", 2, 4, 33.33),
        ("last", 2, 4, 33.33),
        ("none", 4, 2, 66.67),
    ],
)
def test_detection_audit_statistics(
    duplicate_df,
    keep,
    removed,
    retained,
    percentage,
):

    operation = make_operation(keep)

    evidence = get_evidence(
        duplicate_df,
        operation,
    )

    audit = build_duplicate_detection_audit(
        duplicate_df,
        operation,
        evidence,
        12.5,
    )

    assert isinstance(
        audit,
        DuplicateDetectionAudit,
    )

    assert audit.schema_version == "1.0"
    assert audit.operation == "remove_duplicates"
    assert audit.comparison_mode == "subset"
    assert audit.subset == ("Order_ID", "Region")
    assert audit.keep == keep
    assert audit.rows_before == 6
    assert audit.duplicate_groups == 2
    assert audit.duplicate_member_rows == 4
    assert audit.duplicate_excess_rows == 2
    assert audit.unique_rows == 2
    assert audit.duplicate_percentage == 33.33
    assert audit.duplicate_member_percentage == 66.67
    assert audit.rows_with_missing_keys == 3
    assert audit.duplicate_members_with_missing_keys == 2
    assert audit.projected_rows_removed == removed
    assert audit.projected_rows_after == retained
    assert audit.projected_removal_percentage == percentage
    assert audit.would_remove_all_rows is False
    assert audit.status == "duplicates_detected"
    assert audit.execution_duration_ms == 12.5


@pytest.mark.parametrize(
    "keep, expected_sales, removed_missing, remaining_missing",
    [
        ("first", [100, 300, 400, 600], 1, 2),
        ("last", [200, 300, 500, 600], 1, 2),
        ("none", [300, 600], 2, 1),
    ],
)
def test_removal_audit_statistics(
    duplicate_df,
    keep,
    expected_sales,
    removed_missing,
    remaining_missing,
):

    operation = make_operation(keep)

    evidence = get_evidence(
        duplicate_df,
        operation,
    )

    cleaned, _ = remove_duplicate_rows(
        duplicate_df,
        operation,
    )

    audit = build_duplicate_removal_audit(
        duplicate_df,
        cleaned,
        operation,
        evidence,
        20.5,
    )

    assert isinstance(
        audit,
        DuplicateRemovalAudit,
    )

    assert cleaned["Sales"].tolist() == expected_sales

    assert audit.schema_version == "1.0"
    assert audit.operation == "remove_duplicates"
    assert audit.comparison_mode == "subset"
    assert audit.subset == ("Order_ID", "Region")
    assert audit.keep == keep
    assert audit.rows_before == 6
    assert audit.rows_after == len(expected_sales)
    assert audit.rows_removed == 6 - len(expected_sales)

    expected_percentage = (
        66.67 if keep == "none" else 33.33
    )

    assert audit.removal_percentage == expected_percentage
    assert audit.duplicate_groups_before == 2
    assert audit.duplicate_member_rows_before == 4
    assert audit.duplicate_excess_rows_before == 2
    assert audit.duplicate_excess_rows_after == 0
    assert audit.rows_with_missing_keys_before == 3
    assert audit.duplicate_members_with_missing_keys == 2
    assert audit.removed_rows_with_missing_keys == removed_missing
    assert audit.rows_with_missing_keys_after == remaining_missing
    assert audit.status == "completed"
    assert audit.execution_duration_ms == 20.5


@pytest.mark.parametrize("keep", POLICIES)
def test_detection_backward_compatibility(
    duplicate_df,
    keep,
):

    operation = make_operation(keep)

    evidence = get_evidence(
        duplicate_df,
        operation,
    )

    expected = detect_duplicates(
        duplicate_df,
        operation,
    )

    audit = build_duplicate_detection_audit(
        duplicate_df,
        operation,
        evidence,
        0.0,
    )

    assert expected["schema_version"] == "1.0"

    duration = expected["execution_duration_ms"]

    assert type(duration) is float
    assert 0.0 <= duration < float("inf")

    expected_legacy = {
        key: value
        for key, value in expected.items()
        if key not in {
            "schema_version",
            "execution_duration_ms",
        }
    }

    assert legacy_metadata(audit) == expected_legacy

    assert set(expected) == (
        set(legacy_metadata(audit))
        | {"schema_version", "execution_duration_ms"}
    )


@pytest.mark.parametrize("keep", POLICIES)
def test_removal_backward_compatibility(
    duplicate_df,
    keep,
):

    operation = make_operation(keep)

    evidence = get_evidence(
        duplicate_df,
        operation,
    )

    cleaned, expected = remove_duplicate_rows(
        duplicate_df,
        operation,
    )

    audit = build_duplicate_removal_audit(
        duplicate_df,
        cleaned,
        operation,
        evidence,
        0.0,
    )

    assert expected["schema_version"] == "1.0"

    duration = expected["execution_duration_ms"]

    assert type(duration) is float
    assert 0.0 <= duration < float("inf")

    expected_legacy = {
        key: value
        for key, value in expected.items()
        if key not in {
            "schema_version",
            "execution_duration_ms",
        }
    }

    assert legacy_metadata(audit) == expected_legacy

    assert set(expected) == (
        set(legacy_metadata(audit))
        | {"schema_version", "execution_duration_ms"}
    )


@pytest.mark.parametrize("keep", POLICIES)
def test_detection_json_round_trip(
    duplicate_df,
    keep,
):

    operation = make_operation(keep)

    audit = build_duplicate_detection_audit(
        duplicate_df,
        operation,
        get_evidence(duplicate_df, operation),
        5.0,
    )

    payload = audit.model_dump_json()

    restored = (
        DuplicateDetectionAudit.model_validate_json(
            payload
        )
    )

    assert restored == audit

    assert type(restored.subset) is tuple

    json.dumps(
        audit.model_dump(mode="json"),
        allow_nan=False,
    )


@pytest.mark.parametrize("keep", POLICIES)
def test_removal_json_round_trip(
    duplicate_df,
    keep,
):

    operation = make_operation(keep)

    cleaned, _ = remove_duplicate_rows(
        duplicate_df,
        operation,
    )

    audit = build_duplicate_removal_audit(
        duplicate_df,
        cleaned,
        operation,
        get_evidence(duplicate_df, operation),
        5.0,
    )

    payload = audit.model_dump_json()

    restored = (
        DuplicateRemovalAudit.model_validate_json(
            payload
        )
    )

    assert restored == audit

    assert type(restored.subset) is tuple

    json.dumps(
        audit.model_dump(mode="json"),
        allow_nan=False,
    )


@pytest.mark.parametrize("keep", POLICIES)
def test_no_duplicate_detection_audit(
    unique_df,
    keep,
):

    operation = RemoveDuplicatesOperation(
        keep=keep,
    )

    audit = build_duplicate_detection_audit(
        unique_df,
        operation,
        get_evidence(unique_df, operation),
        0.0,
    )

    assert audit.status == "no_duplicates"
    assert audit.comparison_mode == "exact"
    assert audit.subset == tuple(unique_df.columns)
    assert audit.rows_before == 3
    assert audit.unique_rows == 3
    assert audit.duplicate_groups == 0
    assert audit.duplicate_member_rows == 0
    assert audit.duplicate_excess_rows == 0
    assert audit.duplicate_percentage == 0.0
    assert audit.duplicate_member_percentage == 0.0
    assert audit.projected_rows_removed == 0
    assert audit.projected_rows_after == 3
    assert audit.projected_removal_percentage == 0.0
    assert audit.would_remove_all_rows is False


@pytest.mark.parametrize("keep", POLICIES)
def test_no_change_removal_audit(
    unique_df,
    keep,
):

    operation = RemoveDuplicatesOperation(
        keep=keep,
    )

    cleaned, _ = remove_duplicate_rows(
        unique_df,
        operation,
    )

    audit = build_duplicate_removal_audit(
        unique_df,
        cleaned,
        operation,
        get_evidence(unique_df, operation),
        0.0,
    )

    assert audit.status == "no_change"
    assert audit.comparison_mode == "exact"
    assert audit.rows_before == 3
    assert audit.rows_after == 3
    assert audit.rows_removed == 0
    assert audit.removal_percentage == 0.0
    assert audit.duplicate_groups_before == 0
    assert audit.duplicate_member_rows_before == 0
    assert audit.duplicate_excess_rows_before == 0
    assert audit.duplicate_excess_rows_after == 0

    pd.testing.assert_frame_equal(
        unique_df,
        cleaned,
        check_exact=True,
    )

    assert cleaned is not unique_df


@pytest.mark.parametrize("keep", POLICIES)
def test_audit_builders_preserve_input_dataframes(
    duplicate_df,
    keep,
):

    operation = make_operation(keep)

    original_snapshot = duplicate_df.copy(
        deep=True,
    )

    cleaned, _ = remove_duplicate_rows(
        duplicate_df,
        operation,
    )

    cleaned_snapshot = cleaned.copy(
        deep=True,
    )

    evidence = get_evidence(
        duplicate_df,
        operation,
    )

    evidence_snapshot = evidence.copy()

    build_duplicate_detection_audit(
        duplicate_df,
        operation,
        evidence,
        0.0,
    )

    build_duplicate_removal_audit(
        duplicate_df,
        cleaned,
        operation,
        evidence,
        0.0,
    )

    pd.testing.assert_frame_equal(
        duplicate_df,
        original_snapshot,
        check_exact=True,
    )

    pd.testing.assert_frame_equal(
        cleaned,
        cleaned_snapshot,
        check_exact=True,
    )

    assert evidence == evidence_snapshot


def test_complete_removal_projection_allowed():

    df = pd.DataFrame({
        "Order_ID": [1, 1, 1],
    })

    operation = RemoveDuplicatesOperation(
        keep="none",
    )

    audit = build_duplicate_detection_audit(
        df,
        operation,
        get_evidence(df, operation),
        0.0,
    )

    assert audit.rows_before == 3
    assert audit.projected_rows_removed == 3
    assert audit.projected_rows_after == 0
    assert audit.projected_removal_percentage == 100.0
    assert audit.would_remove_all_rows is True


def test_complete_removal_success_audit_rejected():

    df = pd.DataFrame({
        "Order_ID": [1, 1, 1],
    })

    operation = RemoveDuplicatesOperation(
        keep="none",
    )

    with pytest.raises(
        DataCleaningError,
        match="complete dataset removal",
    ):

        build_duplicate_removal_audit(
            df,
            df.iloc[:0].copy(),
            operation,
            get_evidence(df, operation),
            0.0,
        )


@pytest.mark.parametrize(
    "subset",
    [
        None,
        ("Order_ID", "Sales"),
        ("Sales", "Order_ID"),
    ],
)
def test_exact_comparison_audit(
    subset,
):

    df = pd.DataFrame({
        "Order_ID": [1, 1, 2],
        "Sales": [100, 100, 200],
    })

    operation = RemoveDuplicatesOperation(
        subset=subset,
        keep="first",
    )

    evidence = get_evidence(
        df,
        operation,
    )

    detection = build_duplicate_detection_audit(
        df,
        operation,
        evidence,
        0.0,
    )

    cleaned, _ = remove_duplicate_rows(
        df,
        operation,
    )

    removal = build_duplicate_removal_audit(
        df,
        cleaned,
        operation,
        evidence,
        0.0,
    )

    expected_subset = (
        tuple(df.columns)
        if subset is None
        else subset
    )

    assert detection.comparison_mode == "exact"
    assert removal.comparison_mode == "exact"
    assert detection.subset == expected_subset
    assert removal.subset == expected_subset
    assert detection.projected_rows_removed == 1
    assert removal.rows_removed == 1
    assert removal.rows_after == 2
