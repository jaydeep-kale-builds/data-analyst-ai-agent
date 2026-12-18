"""Permanent tests for approved cleaning workflows."""

from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from pydantic import ValidationError

from app.schemas.cleaning_policy import CleaningPolicy

from app.schemas.cleaning_workflow import (
    CleaningApproval,
    CleaningProposal,
    QualityComparison,
)

from app.services.cleaning_workflow import (
    CleaningWorkflowError,
    compare_quality,
    execute_approved_cleaning,
    fingerprint_dataset,
    fingerprint_proposal,
    prepare_cleaning_proposal,
)

from app.services.data_quality_service import assess_data_quality


SERVICE = "app.services.cleaning_workflow"


def text_frame():
    return pd.DataFrame(
        {"customer": [" Alice ", "Bob", "Charlie"]}
    )


def text_proposal(frame):
    return prepare_cleaning_proposal(
        frame,
        policy=CleaningPolicy(strip_whitespace=True),
    )


def approve(proposal):
    return CleaningApproval(
        proposal_fingerprint=fingerprint_proposal(proposal)
    )


def execute(frame, proposal):
    original = frame.copy(deep=True)

    result = execute_approved_cleaning(
        frame,
        proposal,
        approval=approve(proposal),
    )

    pd.testing.assert_frame_equal(frame, original)

    assert result.dataframe is not frame

    return result


def test_prepare_does_not_execute():
    frame = text_frame()
    original = frame.copy(deep=True)

    with patch(SERVICE + ".execute_cleaning_plan") as engine:
        proposal = text_proposal(frame)

    engine.assert_not_called()

    assert proposal.planning.status == "plan_available"

    pd.testing.assert_frame_equal(frame, original)


def test_proposal_json_roundtrip():
    proposal = text_proposal(text_frame())

    restored = CleaningProposal.model_validate_json(
        proposal.model_dump_json()
    )

    assert restored == proposal

    assert fingerprint_proposal(restored) == fingerprint_proposal(proposal)


def test_deterministic_proposal():
    frame = text_frame()

    assert text_proposal(frame) == text_proposal(frame)


def test_default_policy_report_only():
    proposal = prepare_cleaning_proposal(text_frame())

    assert proposal.planning.plan is None
    assert proposal.planning.status == "review_required"


def test_clean_dataset_no_action():
    frame = pd.DataFrame({"sales": [1, 2, 3]})

    proposal = prepare_cleaning_proposal(frame)

    assert proposal.planning.status == "no_action"


def test_blocked_dataset():
    proposal = prepare_cleaning_proposal(pd.DataFrame())

    assert proposal.planning.status == "blocked"


def test_approved_text_execution():
    frame = text_frame()

    result = execute(frame, text_proposal(frame))

    assert result.dataframe["customer"].tolist() == [
        "Alice", "Bob", "Charlie"
    ]

    assert result.comparison.row_delta == 0
    assert result.comparison.column_delta == 0

    assert any(
        item.issue == "outer_whitespace"
        for item in result.resolved_findings
    )


def test_approved_duplicate_execution():
    frame = pd.DataFrame({"sales": [10, 10, 20]})

    proposal = prepare_cleaning_proposal(
        frame,
        policy=CleaningPolicy(remove_exact_duplicates=True),
    )

    result = execute(frame, proposal)

    assert result.dataframe["sales"].tolist() == [10, 20]
    assert result.comparison.row_delta == -1
    assert result.comparison.duplicate_excess_before == 1
    assert result.comparison.duplicate_excess_after == 0
    assert result.comparison.duplicate_excess_delta == -1


def test_approved_infinity_execution():
    frame = pd.DataFrame({"sales": [1.0, np.inf, -np.inf]})

    proposal = prepare_cleaning_proposal(
        frame,
        policy=CleaningPolicy(
            replace_infinity_with_missing=True
        ),
    )

    result = execute(frame, proposal)

    assert result.dataframe["sales"].isna().sum() == 2

    assert result.comparison.infinity_before == 2
    assert result.comparison.infinity_after == 0
    assert result.comparison.infinity_delta == -2

    assert result.comparison.missing_delta == 2

    assert any(
        item.issue == "missing_values"
        for item in result.introduced_findings
    )


def test_new_duplicates_after_text_cleaning():
    frame = pd.DataFrame(
        {"customer": [" Alice ", "Alice", "Bob"]}
    )

    proposal = prepare_cleaning_proposal(
        frame,
        policy=CleaningPolicy(
            strip_whitespace=True,
            remove_exact_duplicates=True,
        ),
    )

    result = execute(frame, proposal)

    assert result.comparison.row_delta == 0
    assert result.comparison.duplicate_excess_before == 0
    assert result.comparison.duplicate_excess_after == 1

    assert any(
        item.issue == "exact_duplicates"
        for item in result.introduced_findings
    )

    assert result.remaining_planning.plan is not None


def test_duplicate_removal_requires_second_approval():
    frame = pd.DataFrame(
        {"customer": [" Alice ", "Alice", "Bob"]}
    )

    policy = CleaningPolicy(
        strip_whitespace=True,
        remove_exact_duplicates=True,
    )

    first = prepare_cleaning_proposal(frame, policy=policy)

    first_result = execute(frame, first)

    second = prepare_cleaning_proposal(
        first_result.dataframe,
        policy=policy,
    )

    with pytest.raises(CleaningWorkflowError):
        execute_approved_cleaning(
            first_result.dataframe,
            second,
            approval=approve(first),
        )

    second_result = execute(first_result.dataframe, second)

    assert len(second_result.dataframe) == 2


def test_missing_approval():
    frame = text_frame()
    proposal = text_proposal(frame)

    with pytest.raises(TypeError):
        execute_approved_cleaning(frame, proposal)


@pytest.mark.parametrize("approval", [None, True, {}, "approved"])
def test_invalid_approval(approval):
    frame = text_frame()
    proposal = text_proposal(frame)

    with patch(SERVICE + ".execute_cleaning_plan") as engine:
        with pytest.raises(CleaningWorkflowError):
            execute_approved_cleaning(
                frame,
                proposal,
                approval=approval,
            )

    engine.assert_not_called()


def test_wrong_approval_digest():
    frame = text_frame()
    proposal = text_proposal(frame)

    with patch(SERVICE + ".execute_cleaning_plan") as engine:
        with pytest.raises(
            CleaningWorkflowError,
            match="Approval does not match",
        ):
            execute_approved_cleaning(
                frame,
                proposal,
                approval=CleaningApproval(
                    proposal_fingerprint="0" * 64
                ),
            )

    engine.assert_not_called()


@pytest.mark.parametrize(
    "change",
    [
        "value",
        "index",
        "column",
        "row_order",
        "row_count",
        "dtype",
        "attrs",
    ],
)
def test_stale_source_rejected(change):
    frame = text_frame()
    proposal = text_proposal(frame)

    if change == "value":
        frame.iloc[0, 0] = "Different"

    elif change == "index":
        frame.index = [10, 11, 12]

    elif change == "column":
        frame.columns = ["name"]

    elif change == "row_order":
        frame = frame.iloc[::-1].copy()

    elif change == "row_count":
        frame = frame.iloc[:2].copy()

    elif change == "dtype":
        frame = frame.astype("object")

        if fingerprint_dataset(frame) == proposal.source_fingerprint:
            frame = frame.astype("category")

    elif change == "attrs":
        frame.attrs["version"] = 2

    with patch(SERVICE + ".execute_cleaning_plan") as engine:
        with pytest.raises(
            CleaningWorkflowError,
            match="Source changed",
        ):
            execute_approved_cleaning(
                frame,
                proposal,
                approval=approve(proposal),
            )

    engine.assert_not_called()


def test_forged_quality_report_rejected():
    frame = text_frame()
    proposal = text_proposal(frame)

    other_report = assess_data_quality(
        pd.DataFrame(
            {"customer": ["Alice", "Bob", "Charlie"]}
        )
    )

    forged = proposal.model_copy(
        update={"quality_before": other_report}
    )

    with patch(SERVICE + ".execute_cleaning_plan") as engine:
        with pytest.raises(
            CleaningWorkflowError,
            match="current evidence",
        ):
            execute_approved_cleaning(
                frame,
                forged,
                approval=approve(forged),
            )

    engine.assert_not_called()


@pytest.mark.parametrize(
    "frame",
    [
        pd.DataFrame(),
        pd.DataFrame({"sales": [1, 2, 3]}),
        pd.DataFrame({"customer": [" Alice ", "Bob"]}),
    ],
)
def test_non_executable_proposal_rejected(frame):
    proposal = prepare_cleaning_proposal(frame)

    with patch(SERVICE + ".execute_cleaning_plan") as engine:
        with pytest.raises(CleaningWorkflowError):
            execute_approved_cleaning(
                frame,
                proposal,
                approval=approve(proposal),
            )

    engine.assert_not_called()


def test_execution_failure_propagates():
    frame = text_frame()
    original = frame.copy(deep=True)
    proposal = text_proposal(frame)

    failure = RuntimeError("Simulated execution failure")

    with patch(
        SERVICE + ".execute_cleaning_plan",
        side_effect=failure,
    ):
        with pytest.raises(RuntimeError) as caught:
            execute_approved_cleaning(
                frame,
                proposal,
                approval=approve(proposal),
            )

    assert caught.value is failure

    pd.testing.assert_frame_equal(frame, original)


def test_unknown_duplicate_evidence_preserved():
    frame = pd.DataFrame({"value": [[1], [2]]})

    report = assess_data_quality(frame)

    comparison = compare_quality(report, report)

    assert comparison.duplicate_excess_before is None
    assert comparison.duplicate_excess_after is None
    assert comparison.duplicate_excess_delta is None


def test_structural_only_comparison():
    report = assess_data_quality(pd.DataFrame())

    comparison = compare_quality(report, report)

    assert comparison.rows_before == 0
    assert comparison.missing_before is None
    assert comparison.infinity_before is None
    assert comparison.missing_delta is None


def test_quality_comparison_json_roundtrip():
    report = assess_data_quality(text_frame())

    comparison = compare_quality(report, report)

    restored = QualityComparison.model_validate_json(
        comparison.model_dump_json()
    )

    assert restored == comparison


def test_invalid_quality_counts():
    with pytest.raises(ValidationError):
        QualityComparison(
            rows_before=1,
            rows_after=1,
            columns_before=1,
            columns_after=1,
            missing_before=2,
            missing_after=0,
            infinity_before=0,
            infinity_after=0,
            duplicate_excess_before=0,
            duplicate_excess_after=0,
        )


@pytest.mark.parametrize("value", [None, [], {}, "data", 10])
def test_invalid_dataset(value):
    with pytest.raises(CleaningWorkflowError):
        prepare_cleaning_proposal(value)


@pytest.mark.parametrize("value", ["", "invalid", "A" * 64])
def test_invalid_approval_fingerprint(value):
    with pytest.raises(ValidationError):
        CleaningApproval(proposal_fingerprint=value)


def test_duplicate_index_preserved():
    frame = text_frame()
    frame.index = [7, 7, 9]

    result = execute(frame, text_proposal(frame))

    assert result.dataframe.index.tolist() == [7, 7, 9]


def test_unicode_text():
    frame = pd.DataFrame(
        {"customer": [" मुंबई ", "पुणे", " दिल्ली "]}
    )

    result = execute(frame, text_proposal(frame))

    assert result.dataframe["customer"].tolist() == [
        "मुंबई", "पुणे", "दिल्ली"
    ]


def test_fingerprint_changes_with_values():
    frame = text_frame()

    first = fingerprint_dataset(frame)

    frame.iloc[0, 0] = "Changed"

    assert fingerprint_dataset(frame) != first
