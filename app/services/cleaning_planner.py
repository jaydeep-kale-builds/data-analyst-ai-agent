"""Generate cleaning plans from validated quality evidence."""

from app.schemas.cleaning import (
    CleaningPlan,
    CleanTextOperation,
    HandleInfinityOperation,
    RemoveDuplicatesOperation,
)

from app.schemas.cleaning_policy import (
    CleaningPolicy,
    CleaningRecommendation,
    CleaningPlanningResult,
)

from app.schemas.data_quality import DataQualityReport


class CleaningPlanningError(ValueError):
    """Invalid input or unsupported cleaning planning request."""


def build_cleaning_plan(
    report: DataQualityReport,
    *,
    policy: CleaningPolicy | None = None,
) -> CleaningPlanningResult:
    """Generate recommendations without modifying or executing data."""

    if type(report) is not DataQualityReport:
        raise CleaningPlanningError("Expected an exact DataQualityReport.")

    report = DataQualityReport.model_validate(report)

    if policy is None:
        policy = CleaningPolicy()

    if type(policy) is not CleaningPolicy:
        raise CleaningPlanningError("Expected an exact CleaningPolicy.")

    policy = CleaningPolicy.model_validate(policy)

    findings = []

    def add(issue, column=None, count=None, operation=None):
        findings.append(
            CleaningRecommendation(
                issue=issue,
                column=column,
                affected_count=count,
                disposition=(
                    "proposed"
                    if operation is not None
                    else "review_required"
                ),
                operation=operation,
            )
        )

    if not report.has_full_assessment:
        add("unsupported_structure")

        return CleaningPlanningResult(
            status="blocked",
            recommendations=tuple(findings),
        )

    if report.normalization.collision_names:
        add(
            "normalization_collision",
            count=len(report.normalization.collision_names),
        )

    changed_names = sum(
        candidate.status == "changed"
        for candidate in report.normalization.candidates
    )

    if changed_names:
        add("column_normalization", count=changed_names)

    for evidence in report.columns:
        name = evidence.column
        text = evidence.text_evidence
        physical = evidence.type_evidence
        infinity = evidence.infinity_evidence

        if evidence.is_entirely_missing:
            add("entirely_missing", name, evidence.missing_count)

        elif evidence.missing_count:
            add("missing_values", name, evidence.missing_count)

        if evidence.is_constant is True:
            add("constant_column", name)

        if evidence.distinct_non_missing_count is None:
            add("unknown_distinct", name)

        physical_counts = (
            physical.string_count,
            physical.integer_count,
            physical.float_count,
            physical.boolean_count,
            physical.datetime_count,
            physical.date_count,
            physical.other_count,
        )

        if sum(count > 0 for count in physical_counts) > 1:
            add("mixed_types", name)

        # Automatic text planning is limited to columns whose
        # non-missing observations are all strings.
        pure_text = (
            physical.string_count > 0
            and physical.string_count == evidence.non_missing_count
        )

        strip = (
            pure_text
            and policy.strip_whitespace
            and text.outer_whitespace_count > 0
        )

        collapse = (
            pure_text
            and policy.collapse_whitespace
            and text.repeated_internal_whitespace_count > 0
        )

        text_operation = None

        if strip or collapse:
            text_operation = CleanTextOperation(
                column=name,
                strip_whitespace=strip,
                collapse_whitespace=collapse,
                case="preserve",
            )

        if text.outer_whitespace_count:
            add(
                "outer_whitespace",
                name,
                text.outer_whitespace_count,
                text_operation if strip else None,
            )

        if text.repeated_internal_whitespace_count:
            add(
                "internal_whitespace",
                name,
                text.repeated_internal_whitespace_count,
                text_operation if collapse and not strip else None,
            )

        if text.empty_string_count:
            add("empty_strings", name, text.empty_string_count)

        if infinity.infinity_count:
            operation = None

            # Restrict automatic proposals to float storage.
            # Mixed object columns require explicit review.
            float_storage = evidence.dtype.lower() in {
                "float16", "float32", "float64"
            }

            if (
                policy.replace_infinity_with_missing
                and float_storage
                and physical.float_count == evidence.non_missing_count
            ):
                operation = HandleInfinityOperation(
                    column=name,
                    strategy="replace_with_missing",
                )

            add(
                "infinity",
                name,
                infinity.infinity_count,
                operation,
            )

    duplicate = report.duplicates

    if not duplicate.is_available:
        add("unavailable_duplicates")

    elif duplicate.counts.duplicate_excess_rows:
        operation = None

        # Do not combine duplicate removal with transformations
        # that could change row equality in the same plan.
        # Reassess the transformed dataset first.
        prior_operations = any(
            item.operation is not None
            for item in findings
        )

        if (
            policy.remove_exact_duplicates
            and duplicate.has_exact_comparison
            and duplicate.counts.rows_with_missing_keys == 0
            and not prior_operations
        ):
            operation = RemoveDuplicatesOperation(
                subset=None,
                keep="first",
            )

        add(
            "exact_duplicates",
            count=duplicate.counts.duplicate_excess_rows,
            operation=operation,
        )

    operations = tuple(
        item.operation
        for item in findings
        if item.operation is not None
    )

    if operations:
        plan = CleaningPlan(
            operations=operations,
            description="Quality-driven cleaning proposal; execution requires approval.",
        )

        status = "plan_available"

    else:
        plan = None
        status = "review_required" if findings else "no_action"

    return CleaningPlanningResult(
        status=status,
        recommendations=tuple(findings),
        plan=plan,
    )
