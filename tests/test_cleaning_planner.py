"""Permanent tests for quality-driven cleaning planning."""

import numpy as np
import pandas as pd
import pytest

from pydantic import ValidationError

from app.schemas.cleaning_policy import (
    CleaningPolicy,
    CleaningRecommendation,
    CleaningPlanningResult,
)

from app.services.cleaning_planner import (
    CleaningPlanningError,
    build_cleaning_plan,
)

from app.services.data_quality_service import assess_data_quality


def plan(frame, policy=None):
    original = frame.copy(deep=True)

    report = assess_data_quality(frame)

    result = build_cleaning_plan(report, policy=policy)

    pd.testing.assert_frame_equal(frame, original)

    restored = CleaningPlanningResult.model_validate_json(
        result.model_dump_json()
    )

    assert restored == result

    return result


def test_clean_dataset():
    result = plan(pd.DataFrame({"sales": [10, 20, 30]}))

    assert result.status == "no_action"
    assert result.plan is None
    assert result.recommendations == ()


@pytest.mark.parametrize(
    "frame",
    [
        pd.DataFrame(),
        pd.DataFrame(columns=["sales"]),
        pd.DataFrame([[1, 2]], columns=["a", "a"]),
        pd.DataFrame([[1]], columns=[" "]),
        pd.DataFrame([[1]], columns=[1]),
    ],
)
def test_invalid_structure(frame):
    result = plan(frame)

    assert result.status == "blocked"
    assert result.plan is None
    assert result.recommendations[0].issue == "unsupported_structure"


def test_default_policy_does_not_propose_operations():
    frame = pd.DataFrame({"sales": [10, 10, 20]})

    result = plan(frame)

    assert result.status == "review_required"
    assert result.plan is None


def test_exact_duplicate_proposal():
    frame = pd.DataFrame({"sales": [10, 10, 20]})

    result = plan(
        frame,
        CleaningPolicy(remove_exact_duplicates=True),
    )

    assert result.status == "plan_available"
    assert len(result.plan.operations) == 1

    operation = result.plan.operations[0]

    assert operation.operation == "remove_duplicates"
    assert operation.keep == "first"
    assert operation.subset is None


def test_missing_keys_block_duplicate_proposal():
    frame = pd.DataFrame({"sales": [10, 10, None]})

    result = plan(
        frame,
        CleaningPolicy(remove_exact_duplicates=True),
    )

    assert result.plan is None


def test_missing_values_require_review():
    result = plan(pd.DataFrame({"sales": [10, None, 20]}))

    assert result.plan is None

    finding = next(
        item for item in result.recommendations
        if item.issue == "missing_values"
    )

    assert finding.affected_count == 1


def test_entirely_missing_column():
    result = plan(pd.DataFrame({"sales": [None, None]}))

    assert any(
        item.issue == "entirely_missing"
        for item in result.recommendations
    )

    assert result.plan is None


def test_constant_column_preserved():
    result = plan(pd.DataFrame({"sales": [10, 10]}))

    assert any(
        item.issue == "constant_column"
        for item in result.recommendations
    )

    assert result.plan is None


def test_text_stripping_proposal():
    frame = pd.DataFrame({"name": [" Alice ", "Bob"]})

    result = plan(
        frame,
        CleaningPolicy(strip_whitespace=True),
    )

    assert len(result.plan.operations) == 1

    operation = result.plan.operations[0]

    assert operation.operation == "clean_text"
    assert operation.strip_whitespace is True
    assert operation.collapse_whitespace is False
    assert operation.case == "preserve"


def test_internal_whitespace_proposal():
    frame = pd.DataFrame({"name": ["Alice  Smith", "Bob"]})

    result = plan(
        frame,
        CleaningPolicy(collapse_whitespace=True),
    )

    operation = result.plan.operations[0]

    assert operation.strip_whitespace is False
    assert operation.collapse_whitespace is True


def test_combined_text_operation_not_duplicated():
    frame = pd.DataFrame({"name": [" Alice  Smith ", "Bob"]})

    result = plan(
        frame,
        CleaningPolicy(
            strip_whitespace=True,
            collapse_whitespace=True,
        ),
    )

    assert len(result.plan.operations) == 1

    operation = result.plan.operations[0]

    assert operation.strip_whitespace
    assert operation.collapse_whitespace


def test_mixed_text_column_requires_review():
    frame = pd.DataFrame(
        {"value": pd.Series([" Alice ", 10], dtype=object)}
    )

    result = plan(
        frame,
        CleaningPolicy(strip_whitespace=True),
    )

    assert result.plan is None

    assert any(
        item.issue == "mixed_types"
        for item in result.recommendations
    )


def test_empty_string_not_automatically_replaced():
    result = plan(pd.DataFrame({"name": ["", "Alice"]}))

    assert result.plan is None

    assert any(
        item.issue == "empty_strings"
        for item in result.recommendations
    )


def test_infinity_proposal():
    frame = pd.DataFrame({"sales": [10.0, np.inf, -np.inf]})

    result = plan(
        frame,
        CleaningPolicy(replace_infinity_with_missing=True),
    )

    operation = result.plan.operations[0]

    assert operation.operation == "handle_infinity"
    assert operation.strategy == "replace_with_missing"


def test_infinity_requires_policy():
    result = plan(pd.DataFrame({"sales": [10.0, np.inf]}))

    assert result.plan is None

    assert any(
        item.issue == "infinity"
        for item in result.recommendations
    )


def test_duplicate_removal_deferred_after_text_change():
    frame = pd.DataFrame({"name": [" Alice ", " Alice ", "Bob"]})

    result = plan(
        frame,
        CleaningPolicy(
            strip_whitespace=True,
            remove_exact_duplicates=True,
        ),
    )

    assert len(result.plan.operations) == 1
    assert result.plan.operations[0].operation == "clean_text"

    duplicate = next(
        item for item in result.recommendations
        if item.issue == "exact_duplicates"
    )

    assert duplicate.disposition == "review_required"


def test_normalization_collision_requires_review():
    frame = pd.DataFrame(
        {"Sales": [1, 2], "sales": [3, 4]}
    )

    result = plan(frame)

    assert result.plan is None

    assert any(
        item.issue == "normalization_collision"
        for item in result.recommendations
    )


def test_unavailable_distinct_and_duplicate_evidence():
    frame = pd.DataFrame({"value": [[1], [2]]})

    result = plan(frame)

    assert result.plan is None

    issues = {item.issue for item in result.recommendations}

    assert "unknown_distinct" in issues
    assert "unavailable_duplicates" in issues


def test_duplicate_index_preserved():
    frame = pd.DataFrame(
        {"name": [" Alice ", "Bob"]},
        index=[7, 7],
    )

    result = plan(
        frame,
        CleaningPolicy(strip_whitespace=True),
    )

    assert result.plan is not None


def test_deterministic_output():
    frame = pd.DataFrame(
        {"name": [" Alice ", "Bob"], "sales": [1.0, np.inf]}
    )

    policy = CleaningPolicy(
        strip_whitespace=True,
        replace_infinity_with_missing=True,
    )

    assert plan(frame, policy) == plan(frame, policy)


@pytest.mark.parametrize("value", [None, {}, [], 1, "report"])
def test_invalid_report(value):
    with pytest.raises(CleaningPlanningError):
        build_cleaning_plan(value)


@pytest.mark.parametrize("value", [{}, [], 1, "policy"])
def test_invalid_policy(value):
    report = assess_data_quality(
        pd.DataFrame({"sales": [10, 20]})
    )

    with pytest.raises(CleaningPlanningError):
        build_cleaning_plan(report, policy=value)


@pytest.mark.parametrize("value", [1, "true", None])
def test_strict_policy_boolean(value):
    with pytest.raises(ValidationError):
        CleaningPolicy(strip_whitespace=value)


def test_unknown_policy_field():
    with pytest.raises(ValidationError):
        CleaningPolicy(drop_all_rows=True)


def test_policy_is_frozen():
    policy = CleaningPolicy()

    with pytest.raises(ValidationError):
        policy.strip_whitespace = True


def test_invalid_recommendation():
    with pytest.raises(ValidationError):
        CleaningRecommendation(
            issue="missing_values",
            disposition="proposed",
        )


def test_invalid_result_status():
    with pytest.raises(ValidationError):
        CleaningPlanningResult(
            status="plan_available",
            recommendations=(),
        )


def test_nonpositive_affected_count():
    with pytest.raises(ValidationError):
        CleaningRecommendation(
            issue="missing_values",
            disposition="review_required",
            affected_count=0,
        )
