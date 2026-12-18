"""Validated contracts for approved cleaning workflows."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.schemas.cleaning_policy import (
    CleaningPolicy,
    CleaningPlanningResult,
)

from app.schemas.data_quality import DataQualityReport


Fingerprint = Annotated[
    str,
    Field(pattern=r"^[0-9a-f]{64}$"),
]


class WorkflowSchema(BaseModel):
    model_config = ConfigDict(
        strict=True,
        frozen=True,
        extra="forbid",
        allow_inf_nan=False,
        revalidate_instances="always",
    )


class CleaningProposal(WorkflowSchema):
    """A cleaning proposal bound to its observed source."""

    schema_version: Literal["1.0"] = "1.0"

    source_fingerprint: Fingerprint
    policy: CleaningPolicy
    quality_before: DataQualityReport
    planning: CleaningPlanningResult


class CleaningApproval(WorkflowSchema):
    """Explicit approval of one specific proposal."""

    proposal_fingerprint: Fingerprint


class QualityComparison(WorkflowSchema):
    """Observed quality measurements before and after cleaning.

    Positive deltas represent increases, not necessarily improvements.
    Duplicate measurements remain unknown when evidence is unavailable.
    """

    rows_before: Annotated[int, Field(ge=0)]
    rows_after: Annotated[int, Field(ge=0)]

    columns_before: Annotated[int, Field(ge=0)]
    columns_after: Annotated[int, Field(ge=0)]

    missing_before: Annotated[int, Field(ge=0)] | None
    missing_after: Annotated[int, Field(ge=0)] | None

    infinity_before: Annotated[int, Field(ge=0)] | None
    infinity_after: Annotated[int, Field(ge=0)] | None

    duplicate_excess_before: Annotated[int, Field(ge=0)] | None
    duplicate_excess_after: Annotated[int, Field(ge=0)] | None

    @model_validator(mode="after")
    def validate_counts(self):
        for suffix in ("before", "after"):
            rows = getattr(self, "rows_" + suffix)
            columns = getattr(self, "columns_" + suffix)

            missing = getattr(self, "missing_" + suffix)
            infinity = getattr(self, "infinity_" + suffix)
            duplicates = getattr(
                self,
                "duplicate_excess_" + suffix,
            )

            cells = rows * columns

            if missing is not None and missing > cells:
                raise ValueError("Missing count exceeds cell count.")

            if infinity is not None and infinity > cells:
                raise ValueError("Infinity count exceeds cell count.")

            if (
                missing is not None
                and infinity is not None
                and missing + infinity > cells
            ):
                raise ValueError("Quality counts exceed cell count.")

            if duplicates is not None and duplicates > max(0, rows - 1):
                raise ValueError("Duplicate excess exceeds row bounds.")

        return self

    @property
    def row_delta(self) -> int:
        return self.rows_after - self.rows_before

    @property
    def column_delta(self) -> int:
        return self.columns_after - self.columns_before

    @property
    def missing_delta(self) -> int | None:
        if self.missing_before is None or self.missing_after is None:
            return None

        return self.missing_after - self.missing_before

    @property
    def infinity_delta(self) -> int | None:
        if self.infinity_before is None or self.infinity_after is None:
            return None

        return self.infinity_after - self.infinity_before

    @property
    def duplicate_excess_delta(self) -> int | None:
        if (
            self.duplicate_excess_before is None
            or self.duplicate_excess_after is None
        ):
            return None

        return self.duplicate_excess_after - self.duplicate_excess_before
