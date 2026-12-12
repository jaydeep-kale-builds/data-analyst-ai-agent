"""Strict audit contracts for duplicate cleaning operations."""

from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)


NonNegativeCount = Annotated[int, Field(ge=0)]

PositiveCount = Annotated[int, Field(gt=0)]

Percentage = Annotated[float, Field(ge=0, le=100)]

Duration = Annotated[float, Field(ge=0)]

AuditColumn = Annotated[str, Field(min_length=1)]

RetentionPolicy = Literal["first", "last", "none"]


def audit_percentage(count: int, total: int) -> float:
    """Calculate a percentage using the audit rounding convention."""

    return round(count / total * 100, 2)


def validate_duplicate_counts(
    rows: int,
    groups: int,
    members: int,
    excess: int,
) -> None:
    """Validate mathematical relationships between duplicate counts."""

    if members > rows:
        raise ValueError(
            "Duplicate member count exceeds dataset size."
        )

    if groups != members - excess:
        raise ValueError(
            "Duplicate group conservation failed."
        )

    if groups == 0 and members != 0:
        raise ValueError(
            "Zero duplicate groups must have zero members."
        )

    if members < 2 * groups:
        raise ValueError(
            "Each duplicate group must contain at least two rows."
        )


def validate_missing_key_counts(
    rows: int,
    members: int,
    missing_keys: int,
    missing_members: int,
) -> None:
    """Validate missing comparison-key statistics."""

    if missing_keys > rows:
        raise ValueError(
            "Missing-key count exceeds dataset size."
        )

    if missing_members > min(missing_keys, members):
        raise ValueError(
            "Invalid duplicate members with missing keys."
        )

    if missing_members < max(
        0,
        missing_keys + members - rows,
    ):
        raise ValueError(
            "Missing-key membership intersection is inconsistent."
        )


class DuplicateAuditBase(BaseModel):
    """Shared configuration and fields for duplicate audits."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        frozen=True,
        allow_inf_nan=False,
        revalidate_instances="always",
    )

    schema_version: Literal["1.0"] = "1.0"

    operation: Literal["remove_duplicates"]

    comparison_mode: Literal["exact", "subset"]

    subset: Annotated[
        tuple[AuditColumn, ...],
        Field(min_length=1),
    ]

    keep: RetentionPolicy

    rows_before: PositiveCount

    duplicate_members_with_missing_keys: NonNegativeCount

    execution_duration_ms: Duration

    @model_validator(mode="after")
    def validate_comparison_columns(self) -> Self:

        if any(
            not column.strip()
            for column in self.subset
        ):
            raise ValueError(
                "Comparison columns cannot be blank."
            )

        if len(self.subset) != len(set(self.subset)):
            raise ValueError(
                "Comparison columns must be unique."
            )

        return self


class DuplicateDetectionAudit(DuplicateAuditBase):
    """Validated report describing projected duplicate removal."""

    duplicate_groups: NonNegativeCount

    duplicate_member_rows: NonNegativeCount

    duplicate_excess_rows: NonNegativeCount

    unique_rows: NonNegativeCount

    duplicate_percentage: Percentage

    duplicate_member_percentage: Percentage

    rows_with_missing_keys: NonNegativeCount

    projected_rows_removed: NonNegativeCount

    projected_rows_after: NonNegativeCount

    projected_removal_percentage: Percentage

    would_remove_all_rows: bool

    status: Literal[
        "duplicates_detected",
        "no_duplicates",
    ]

    @model_validator(mode="after")
    def validate_consistency(self) -> Self:

        n = self.rows_before
        g = self.duplicate_groups
        m = self.duplicate_member_rows
        e = self.duplicate_excess_rows
        r = self.projected_rows_removed

        validate_duplicate_counts(n, g, m, e)

        validate_missing_key_counts(
            n,
            m,
            self.rows_with_missing_keys,
            self.duplicate_members_with_missing_keys,
        )

        if self.unique_rows != n - m:
            raise ValueError(
                "Unique row conservation failed."
            )

        expected_removal = (
            m if self.keep == "none" else e
        )

        if r != expected_removal:
            raise ValueError(
                "Projected removal violates retention policy."
            )

        if self.projected_rows_after != n - r:
            raise ValueError(
                "Projected row conservation failed."
            )

        percentage_checks = (
            (
                self.duplicate_percentage,
                e,
                "Duplicate percentage",
            ),
            (
                self.duplicate_member_percentage,
                m,
                "Duplicate member percentage",
            ),
            (
                self.projected_removal_percentage,
                r,
                "Projected removal percentage",
            ),
        )

        for actual, count, label in percentage_checks:

            if actual != audit_percentage(count, n):
                raise ValueError(
                    f"{label} is inconsistent."
                )

        if self.would_remove_all_rows != (
            self.projected_rows_after == 0
        ):
            raise ValueError(
                "Complete-removal indicator is inconsistent."
            )

        expected_status = (
            "duplicates_detected"
            if e > 0
            else "no_duplicates"
        )

        if self.status != expected_status:
            raise ValueError(
                "Detection status is inconsistent."
            )

        return self


class DuplicateRemovalAudit(DuplicateAuditBase):
    """Validated report describing completed duplicate removal."""

    rows_after: PositiveCount

    rows_removed: NonNegativeCount

    removal_percentage: Percentage

    duplicate_groups_before: NonNegativeCount

    duplicate_member_rows_before: NonNegativeCount

    duplicate_excess_rows_before: NonNegativeCount

    duplicate_excess_rows_after: Annotated[
        int,
        Field(strict=True, ge=0, le=0),
    ]

    rows_with_missing_keys_before: NonNegativeCount

    removed_rows_with_missing_keys: NonNegativeCount

    rows_with_missing_keys_after: NonNegativeCount

    status: Literal["completed", "no_change"]

    @model_validator(mode="after")
    def validate_consistency(self) -> Self:

        n = self.rows_before
        g = self.duplicate_groups_before
        m = self.duplicate_member_rows_before
        e = self.duplicate_excess_rows_before
        r = self.rows_removed

        k = self.rows_with_missing_keys_before
        d = self.duplicate_members_with_missing_keys
        x = self.removed_rows_with_missing_keys

        validate_duplicate_counts(n, g, m, e)

        validate_missing_key_counts(
            n,
            m,
            k,
            d,
        )

        expected_removal = (
            m if self.keep == "none" else e
        )

        if r != expected_removal:
            raise ValueError(
                "Actual removal violates retention policy."
            )

        if n != self.rows_after + r:
            raise ValueError(
                "Actual row conservation failed."
            )

        if self.removal_percentage != audit_percentage(r, n):
            raise ValueError(
                "Removal percentage is inconsistent."
            )

        if x > min(d, r):
            raise ValueError(
                "Removed missing-key count is inconsistent."
            )

        if x < max(0, d + r - m):
            raise ValueError(
                "Removed missing-key intersection is inconsistent."
            )

        if self.keep == "none" and x != d:
            raise ValueError(
                "Remove-all missing-key count is inconsistent."
            )

        if self.rows_with_missing_keys_after != k - x:
            raise ValueError(
                "Missing-key conservation failed."
            )

        if self.rows_with_missing_keys_after > self.rows_after:
            raise ValueError(
                "Retained missing-key count exceeds retained rows."
            )

        expected_status = (
            "no_change"
            if r == 0
            else "completed"
        )

        if self.status != expected_status:
            raise ValueError(
                "Removal status is inconsistent."
            )

        return self
