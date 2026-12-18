"""Policy-controlled cleaning recommendations."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, model_validator

from app.schemas.cleaning import CleaningOperation, CleaningPlan


class PlannerSchema(BaseModel):
    model_config = ConfigDict(
        strict=True,
        frozen=True,
        extra="forbid",
        allow_inf_nan=False,
        revalidate_instances="always",
    )


class CleaningPolicy(PlannerSchema):
    """Explicit permission to include operations in a proposed plan.

    Permission to plan does not authorize execution.
    """

    strip_whitespace: bool = False
    collapse_whitespace: bool = False
    replace_infinity_with_missing: bool = False
    remove_exact_duplicates: bool = False


class CleaningRecommendation(PlannerSchema):
    """One evidence-driven recommendation or review finding."""

    issue: Literal[
        "unsupported_structure",
        "missing_values",
        "entirely_missing",
        "constant_column",
        "unknown_distinct",
        "outer_whitespace",
        "internal_whitespace",
        "empty_strings",
        "infinity",
        "exact_duplicates",
        "unavailable_duplicates",
        "normalization_collision",
        "column_normalization",
        "mixed_types",
    ]

    column: str | None = None

    disposition: Literal[
        "proposed",
        "review_required",
    ]

    affected_count: int | None = None

    operation: CleaningOperation | None = None

    @model_validator(mode="after")
    def validate_recommendation(self):
        if self.column is not None and not self.column.strip():
            raise ValueError("Column cannot be blank.")

        if self.affected_count is not None and self.affected_count <= 0:
            raise ValueError("Affected count must be positive.")

        if self.disposition == "proposed":
            if self.operation is None:
                raise ValueError("Proposed recommendation requires an operation.")
        elif self.operation is not None:
            raise ValueError("Review findings cannot contain executable operations.")

        if self.operation is not None:
            expected = {
                "outer_whitespace": "clean_text",
                "internal_whitespace": "clean_text",
                "infinity": "handle_infinity",
                "exact_duplicates": "remove_duplicates",
            }

            if expected.get(self.issue) != self.operation.operation:
                raise ValueError("Recommendation operation mismatch.")

            if getattr(self.operation, "column", None) != self.column:
                raise ValueError("Recommendation column mismatch.")

        return self


class CleaningPlanningResult(PlannerSchema):
    """Validated result of deterministic cleaning planning."""

    schema_version: Literal["1.0"] = "1.0"

    status: Literal[
        "blocked",
        "no_action",
        "review_required",
        "plan_available",
    ]

    recommendations: tuple[CleaningRecommendation, ...]

    plan: CleaningPlan | None = None

    @model_validator(mode="after")
    def validate_result(self):
        operations = tuple(
            item.operation
            for item in self.recommendations
            if item.disposition == "proposed"
        )

        blocked = any(
            item.issue == "unsupported_structure"
            for item in self.recommendations
        )

        if blocked:
            if operations or self.plan is not None:
                raise ValueError("Blocked result cannot contain operations.")
            expected = "blocked"

        elif operations:
            if self.plan is None:
                raise ValueError("Proposed operations require a plan.")

            if self.plan.operations != operations:
                raise ValueError("Plan and recommendations disagree.")

            expected = "plan_available"

        else:
            if self.plan is not None:
                raise ValueError("Unexpected cleaning plan.")

            expected = (
                "review_required"
                if self.recommendations
                else "no_action"
            )

        if self.status != expected:
            raise ValueError("Planning status mismatch.")

        return self
