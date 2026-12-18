"""Explicitly approved, dataset-bound cleaning workflows."""

import hashlib
import json
import pickle

from dataclasses import dataclass

import pandas as pd

from app.schemas.cleaning_policy import (
    CleaningPolicy,
    CleaningPlanningResult,
)

from app.schemas.cleaning_workflow import (
    CleaningApproval,
    CleaningProposal,
    QualityComparison,
)

from app.schemas.data_quality import DataQualityReport

from app.services.cleaning_planner import build_cleaning_plan

from app.services.cleaning_service import (
    CleaningExecutionResult,
    execute_cleaning_plan,
    validate_cleaning_plan,
)

from app.services.data_quality_service import assess_data_quality


class CleaningWorkflowError(ValueError):
    """Invalid or unapproved cleaning workflow."""


def _validate_source(df: pd.DataFrame) -> None:
    if type(df) is not pd.DataFrame:
        raise CleaningWorkflowError("Expected an exact pandas DataFrame.")


def fingerprint_dataset(df: pd.DataFrame) -> str:
    """Fingerprint trusted, local pandas data.

    This fingerprint is environment-specific and is not intended
    as a portable interchange format or an authentication mechanism.

    No pickle deserialization is performed.
    """

    _validate_source(df)

    try:
        payload = pickle.dumps(
            df.copy(deep=True),
            protocol=5,
        )
    except Exception as exc:
        raise CleaningWorkflowError(
            "Dataset cannot be fingerprinted."
        ) from exc

    return hashlib.sha256(payload).hexdigest()


def fingerprint_proposal(proposal: CleaningProposal) -> str:
    """Produce a deterministic digest of the proposal contract."""

    if type(proposal) is not CleaningProposal:
        raise CleaningWorkflowError("Expected an exact CleaningProposal.")

    proposal = CleaningProposal.model_validate(proposal)

    payload = json.dumps(
        proposal.model_dump(mode="json"),
        sort_keys=True,
        ensure_ascii=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")

    return hashlib.sha256(payload).hexdigest()


def prepare_cleaning_proposal(
    df: pd.DataFrame,
    *,
    policy: CleaningPolicy | None = None,
) -> CleaningProposal:
    """Assess and plan without executing cleaning operations."""

    _validate_source(df)

    if policy is None:
        policy = CleaningPolicy()

    if type(policy) is not CleaningPolicy:
        raise CleaningWorkflowError("Expected an exact CleaningPolicy.")

    policy = CleaningPolicy.model_validate(policy)

    source_fingerprint = fingerprint_dataset(df)

    report = assess_data_quality(df)

    planning = build_cleaning_plan(
        report,
        policy=policy,
    )

    if fingerprint_dataset(df) != source_fingerprint:
        raise CleaningWorkflowError(
            "Source changed during proposal preparation."
        )

    return CleaningProposal(
        source_fingerprint=source_fingerprint,
        policy=policy,
        quality_before=report,
        planning=planning,
    )


def compare_quality(
    before: DataQualityReport,
    after: DataQualityReport,
) -> QualityComparison:
    """Compare actual evidence without treating unknown counts as zero."""

    if type(before) is not DataQualityReport:
        raise CleaningWorkflowError("Invalid before-quality report.")

    if type(after) is not DataQualityReport:
        raise CleaningWorkflowError("Invalid after-quality report.")

    before = DataQualityReport.model_validate(before)
    after = DataQualityReport.model_validate(after)

    def missing(report):
        if report.summary is None:
            return None

        return report.summary.missing_cell_count

    def infinity(report):
        if not report.has_full_assessment:
            return None

        return sum(
            column.infinity_evidence.infinity_count
            for column in report.columns
        )

    def duplicates(report):
        evidence = report.duplicates

        if not evidence.is_available:
            return None

        if not evidence.has_exact_comparison:
            return None

        return evidence.counts.duplicate_excess_rows

    return QualityComparison(
        rows_before=before.structure.rows,
        rows_after=after.structure.rows,
        columns_before=before.structure.columns,
        columns_after=after.structure.columns,
        missing_before=missing(before),
        missing_after=missing(after),
        infinity_before=infinity(before),
        infinity_after=infinity(after),
        duplicate_excess_before=duplicates(before),
        duplicate_excess_after=duplicates(after),
    )


@dataclass(frozen=True, slots=True, eq=False)
class CleaningWorkflowResult:
    """Runtime cleaning result and observed post-cleaning evidence.

    The contained DataFrame remains mutable.
    """

    proposal: CleaningProposal
    execution: CleaningExecutionResult
    quality_after: DataQualityReport
    comparison: QualityComparison
    remaining_planning: CleaningPlanningResult

    def __post_init__(self):
        if type(self.proposal) is not CleaningProposal:
            raise TypeError("Invalid proposal.")

        if type(self.execution) is not CleaningExecutionResult:
            raise TypeError("Invalid execution result.")

        if type(self.quality_after) is not DataQualityReport:
            raise TypeError("Invalid post-cleaning report.")

        if type(self.comparison) is not QualityComparison:
            raise TypeError("Invalid quality comparison.")

        if type(self.remaining_planning) is not CleaningPlanningResult:
            raise TypeError("Invalid remaining planning result.")

        expected = compare_quality(
            self.proposal.quality_before,
            self.quality_after,
        )

        if self.comparison != expected:
            raise ValueError("Quality comparison mismatch.")

        if self.dataframe.shape != (
            self.comparison.rows_after,
            self.comparison.columns_after,
        ):
            raise ValueError("Post-cleaning shape mismatch.")

    @property
    def dataframe(self) -> pd.DataFrame:
        return self.execution.dataframe

    @property
    def audit(self):
        return self.execution.audit

    @property
    def introduced_findings(self):
        previous = {
            (item.issue, item.column)
            for item in self.proposal.planning.recommendations
        }

        return tuple(
            item
            for item in self.remaining_planning.recommendations
            if (item.issue, item.column) not in previous
        )

    @property
    def resolved_findings(self):
        remaining = {
            (item.issue, item.column)
            for item in self.remaining_planning.recommendations
        }

        return tuple(
            item
            for item in self.proposal.planning.recommendations
            if (item.issue, item.column) not in remaining
        )


def execute_approved_cleaning(
    df: pd.DataFrame,
    proposal: CleaningProposal,
    *,
    approval: CleaningApproval,
) -> CleaningWorkflowResult:
    """Execute only the explicitly approved, current cleaning proposal."""

    _validate_source(df)

    if type(proposal) is not CleaningProposal:
        raise CleaningWorkflowError("Expected an exact CleaningProposal.")

    if type(approval) is not CleaningApproval:
        raise CleaningWorkflowError("Explicit approval is required.")

    proposal = CleaningProposal.model_validate(proposal)
    approval = CleaningApproval.model_validate(approval)

    if approval.proposal_fingerprint != fingerprint_proposal(proposal):
        raise CleaningWorkflowError("Approval does not match proposal.")

    if proposal.planning.status != "plan_available":
        raise CleaningWorkflowError("Proposal has no executable plan.")

    if proposal.planning.plan is None:
        raise CleaningWorkflowError("Cleaning plan is missing.")

    source_fingerprint = fingerprint_dataset(df)

    if source_fingerprint != proposal.source_fingerprint:
        raise CleaningWorkflowError("Source changed after proposal creation.")

    # Recompute the proposal to reject forged or inconsistent evidence.
    current = prepare_cleaning_proposal(
        df,
        policy=proposal.policy,
    )

    if current != proposal:
        raise CleaningWorkflowError("Proposal does not match current evidence.")

    plan = validate_cleaning_plan(proposal.planning.plan)

    # Pass a separate DataFrame to the existing execution engine.
    working = df.copy(deep=True)

    execution = execute_cleaning_plan(
        working,
        plan,
    )

    if type(execution) is not CleaningExecutionResult:
        raise CleaningWorkflowError("Unexpected execution result.")

    if execution.dataframe is df:
        raise CleaningWorkflowError("Execution returned the original source.")

    quality_after = assess_data_quality(execution.dataframe)

    comparison = compare_quality(
        proposal.quality_before,
        quality_after,
    )

    remaining = build_cleaning_plan(
        quality_after,
        policy=proposal.policy,
    )

    if fingerprint_dataset(df) != source_fingerprint:
        raise CleaningWorkflowError("Original source changed during execution.")

    return CleaningWorkflowResult(
        proposal=proposal,
        execution=execution,
        quality_after=quality_after,
        comparison=comparison,
        remaining_planning=remaining,
    )
