"""Independent contract tests for duplicate audit schemas."""

import json

import numpy as np
import pytest

from pydantic import ValidationError

from app.schemas.audit import (
    DuplicateDetectionAudit,
    DuplicateRemovalAudit,
)


@pytest.fixture
def detection_payload():
    return {
        "schema_version": "1.0",
        "operation": "remove_duplicates",
        "comparison_mode": "subset",
        "subset": ("Order_ID", "Region"),
        "keep": "first",
        "rows_before": 6,
        "duplicate_members_with_missing_keys": 2,
        "execution_duration_ms": 1.25,
        "duplicate_groups": 2,
        "duplicate_member_rows": 4,
        "duplicate_excess_rows": 2,
        "unique_rows": 2,
        "duplicate_percentage": 33.33,
        "duplicate_member_percentage": 66.67,
        "rows_with_missing_keys": 3,
        "projected_rows_removed": 2,
        "projected_rows_after": 4,
        "projected_removal_percentage": 33.33,
        "would_remove_all_rows": False,
        "status": "duplicates_detected",
    }


@pytest.fixture
def removal_payload():
    return {
        "schema_version": "1.0",
        "operation": "remove_duplicates",
        "comparison_mode": "subset",
        "subset": ("Order_ID", "Region"),
        "keep": "first",
        "rows_before": 6,
        "duplicate_members_with_missing_keys": 2,
        "execution_duration_ms": 1.25,
        "rows_after": 4,
        "rows_removed": 2,
        "removal_percentage": 33.33,
        "duplicate_groups_before": 2,
        "duplicate_member_rows_before": 4,
        "duplicate_excess_rows_before": 2,
        "duplicate_excess_rows_after": 0,
        "rows_with_missing_keys_before": 3,
        "removed_rows_with_missing_keys": 1,
        "rows_with_missing_keys_after": 2,
        "status": "completed",
    }


# VALID CONTRACTS


@pytest.mark.parametrize("kind", ["detection", "removal"])
def test_valid_audit_contract(
    kind,
    detection_payload,
    removal_payload,
):
    if kind == "detection":
        model = DuplicateDetectionAudit
        payload = detection_payload
    else:
        model = DuplicateRemovalAudit
        payload = removal_payload

    audit = model.model_validate(payload)

    assert audit.model_dump() == payload

    serialized = audit.model_dump(mode="json")

    assert serialized["subset"] == [
        "Order_ID",
        "Region",
    ]

    json.dumps(serialized, allow_nan=False)

    restored = model.model_validate_json(
        audit.model_dump_json()
    )

    assert restored == audit


# SHARED MATHEMATICAL INVARIANTS


@pytest.mark.parametrize(
    "changes, message",
    [
        (
            {"duplicate_member_rows": 7},
            "Duplicate member count exceeds",
        ),
        (
            {"duplicate_groups": 1},
            "Duplicate group conservation failed",
        ),
        (
            {
                "duplicate_groups": 0,
                "duplicate_excess_rows": 4,
            },
            "Zero duplicate groups",
        ),
        (
            {
                "duplicate_groups": 3,
                "duplicate_excess_rows": 1,
            },
            "Each duplicate group",
        ),
        (
            {"rows_with_missing_keys": 7},
            "Missing-key count exceeds",
        ),
        (
            {"duplicate_members_with_missing_keys": 4},
            "Invalid duplicate members",
        ),
        (
            {"duplicate_members_with_missing_keys": 0},
            "Missing-key membership intersection",
        ),
        (
            {"subset": ("Order_ID", "   ")},
            "Comparison columns cannot be blank",
        ),
        (
            {"subset": ("Order_ID", "Order_ID")},
            "Comparison columns must be unique",
        ),
    ],
)
def test_shared_audit_invariants(
    detection_payload,
    changes,
    message,
):
    detection_payload.update(changes)

    with pytest.raises(
        ValidationError,
        match=message,
    ):
        DuplicateDetectionAudit.model_validate(
            detection_payload
        )


# DETECTION CONSISTENCY


@pytest.mark.parametrize(
    "changes, message",
    [
        (
            {"unique_rows": 3},
            "Unique row conservation failed",
        ),
        (
            {"projected_rows_removed": 3},
            "Projected removal violates retention policy",
        ),
        (
            {"projected_rows_after": 3},
            "Projected row conservation failed",
        ),
        (
            {"duplicate_percentage": 34.0},
            "Duplicate percentage is inconsistent",
        ),
        (
            {"duplicate_member_percentage": 67.0},
            "Duplicate member percentage is inconsistent",
        ),
        (
            {"projected_removal_percentage": 34.0},
            "Projected removal percentage is inconsistent",
        ),
        (
            {"would_remove_all_rows": True},
            "Complete-removal indicator is inconsistent",
        ),
        (
            {"status": "no_duplicates"},
            "Detection status is inconsistent",
        ),
    ],
)
def test_detection_consistency(
    detection_payload,
    changes,
    message,
):
    detection_payload.update(changes)

    with pytest.raises(
        ValidationError,
        match=message,
    ):
        DuplicateDetectionAudit.model_validate(
            detection_payload
        )


# REMOVAL CONSISTENCY


@pytest.mark.parametrize(
    "changes, message",
    [
        (
            {"rows_removed": 3},
            "Actual removal violates retention policy",
        ),
        (
            {"rows_after": 3},
            "Actual row conservation failed",
        ),
        (
            {"removal_percentage": 34.0},
            "Removal percentage is inconsistent",
        ),
        (
            {"removed_rows_with_missing_keys": 3},
            "Removed missing-key count is inconsistent",
        ),
        (
            {
                "duplicate_members_with_missing_keys": 3,
                "removed_rows_with_missing_keys": 0,
            },
            "Removed missing-key intersection is inconsistent",
        ),
        (
            {"rows_with_missing_keys_after": 3},
            "Missing-key conservation failed",
        ),
        (
            {"status": "no_change"},
            "Removal status is inconsistent",
        ),
    ],
)
def test_removal_consistency(
    removal_payload,
    changes,
    message,
):
    removal_payload.update(changes)

    with pytest.raises(
        ValidationError,
        match=message,
    ):
        DuplicateRemovalAudit.model_validate(
            removal_payload
        )


# STRICT ZERO-COUNT CONTRACT


@pytest.mark.parametrize(
    "value",
    [
        False,
        True,
        0.0,
        -0.0,
        1,
        -1,
        "0",
        None,
        np.int64(0),
    ],
)
def test_invalid_remaining_duplicate_count(
    removal_payload,
    value,
):
    removal_payload["duplicate_excess_rows_after"] = value

    with pytest.raises(
        ValidationError,
        match="duplicate_excess_rows_after",
    ):
        DuplicateRemovalAudit.model_validate(
            removal_payload
        )


def test_valid_remaining_duplicate_count(
    removal_payload,
):
    audit = DuplicateRemovalAudit.model_validate(
        removal_payload
    )

    assert audit.duplicate_excess_rows_after == 0

    assert type(
        audit.duplicate_excess_rows_after
    ) is int


# STRICT SHARED FIELD VALIDATION


@pytest.mark.parametrize(
    "field, value",
    [
        ("rows_before", True),
        ("rows_before", 6.0),
        ("rows_before", "6"),
        ("rows_before", 0),
        ("rows_before", -1),
        ("subset", ["Order_ID", "Region"]),
        ("subset", ()),
        ("subset", ("",)),
        ("keep", "invalid"),
        ("comparison_mode", "invalid"),
        ("schema_version", "2.0"),
        ("operation", "drop_columns"),
        ("execution_duration_ms", -1.0),
        ("execution_duration_ms", float("nan")),
        ("execution_duration_ms", float("inf")),
        ("execution_duration_ms", "1.25"),
        ("execution_duration_ms", True),
    ],
)
@pytest.mark.parametrize("kind", ["detection", "removal"])
def test_strict_shared_fields(
    kind,
    field,
    value,
    detection_payload,
    removal_payload,
):
    if kind == "detection":
        model = DuplicateDetectionAudit
        payload = detection_payload
    else:
        model = DuplicateRemovalAudit
        payload = removal_payload

    payload[field] = value

    with pytest.raises(
        ValidationError,
        match=field,
    ):
        model.model_validate(payload)


# IMMUTABILITY AND REVALIDATION


@pytest.mark.parametrize("kind", ["detection", "removal"])
def test_audit_is_frozen(
    kind,
    detection_payload,
    removal_payload,
):
    if kind == "detection":
        audit = DuplicateDetectionAudit.model_validate(
            detection_payload
        )
    else:
        audit = DuplicateRemovalAudit.model_validate(
            removal_payload
        )

    with pytest.raises(
        ValidationError,
        match="frozen",
    ):
        audit.rows_before = 999

    assert audit.rows_before == 6


@pytest.mark.parametrize("kind", ["detection", "removal"])
def test_corrupted_model_copy_rejected(
    kind,
    detection_payload,
    removal_payload,
):
    if kind == "detection":
        model = DuplicateDetectionAudit
        payload = detection_payload
    else:
        model = DuplicateRemovalAudit
        payload = removal_payload

    audit = model.model_validate(payload)

    corrupted = audit.model_copy(
        update={"rows_before": 999}
    )

    with pytest.raises(ValidationError):
        model.model_validate(corrupted)

    assert audit.rows_before == 6


@pytest.mark.parametrize("kind", ["detection", "removal"])
def test_extra_audit_field_rejected(
    kind,
    detection_payload,
    removal_payload,
):
    if kind == "detection":
        model = DuplicateDetectionAudit
        payload = detection_payload
    else:
        model = DuplicateRemovalAudit
        payload = removal_payload

    payload["fabricated_field"] = 100

    with pytest.raises(
        ValidationError,
        match="fabricated_field",
    ):
        model.model_validate(payload)


# VALID RETENTION POLICIES


@pytest.mark.parametrize("keep", ["first", "last", "none"])
def test_valid_detection_policies(
    detection_payload,
    keep,
):
    detection_payload["keep"] = keep

    if keep == "none":
        detection_payload.update({
            "projected_rows_removed": 4,
            "projected_rows_after": 2,
            "projected_removal_percentage": 66.67,
        })

    audit = DuplicateDetectionAudit.model_validate(
        detection_payload
    )

    assert audit.keep == keep


@pytest.mark.parametrize("keep", ["first", "last", "none"])
def test_valid_removal_policies(
    removal_payload,
    keep,
):
    removal_payload["keep"] = keep

    if keep == "none":
        removal_payload.update({
            "rows_removed": 4,
            "rows_after": 2,
            "removal_percentage": 66.67,
            "removed_rows_with_missing_keys": 2,
            "rows_with_missing_keys_after": 1,
        })

    audit = DuplicateRemovalAudit.model_validate(
        removal_payload
    )

    assert audit.keep == keep
