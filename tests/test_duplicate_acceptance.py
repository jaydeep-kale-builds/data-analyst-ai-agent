"""Independent production acceptance tests for duplicate auditing."""

import json
import math

import pandas as pd
import pytest

from app.schemas.cleaning import RemoveDuplicatesOperation
from app.tools.cleaning import (
    DataCleaningError,
    detect_duplicates,
    remove_duplicate_rows,
)


@pytest.fixture
def acceptance_df():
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
        "Sales": [100, 200, 300, 400, 500, 600],
    })

    df.index = [10, 10, 20, 30, 30, 40]

    return df


POLICY_CASES = [
    ("first", 2, 4, 33.33, 1, 2, [0, 2, 3, 5], 1400),
    ("last", 2, 4, 33.33, 1, 2, [1, 2, 4, 5], 1600),
    ("none", 4, 2, 66.67, 2, 1, [2, 5], 900),
]


def assert_complete_report(actual, expected):
    assert type(actual) is dict

    assert set(actual) == (
        set(expected) | {"execution_duration_ms"}
    )

    duration = actual["execution_duration_ms"]

    assert type(duration) is float
    assert math.isfinite(duration)
    assert duration >= 0.0

    for key, expected_value in expected.items():
        assert type(actual[key]) is type(expected_value), key
        assert actual[key] == expected_value, key

    serialized = json.dumps(actual, allow_nan=False)

    assert json.loads(serialized) == actual


@pytest.mark.parametrize(
    (
        "keep, removed, retained, percentage, "
        "missing_removed, missing_retained, "
        "positions, retained_sales"
    ),
    POLICY_CASES,
)
def test_independent_production_audit(
    acceptance_df,
    keep,
    removed,
    retained,
    percentage,
    missing_removed,
    missing_retained,
    positions,
    retained_sales,
):
    original = acceptance_df.copy(deep=True)

    operation = RemoveDuplicatesOperation(
        subset=("Order_ID", "Region"),
        keep=keep,
    )

    expected_detection = {
        "schema_version": "1.0",
        "operation": "remove_duplicates",
        "comparison_mode": "subset",
        "subset": ["Order_ID", "Region"],
        "keep": keep,
        "rows_before": 6,
        "duplicate_members_with_missing_keys": 2,
        "duplicate_groups": 2,
        "duplicate_member_rows": 4,
        "duplicate_excess_rows": 2,
        "unique_rows": 2,
        "duplicate_percentage": 33.33,
        "duplicate_member_percentage": 66.67,
        "rows_with_missing_keys": 3,
        "projected_rows_removed": removed,
        "projected_rows_after": retained,
        "projected_removal_percentage": percentage,
        "would_remove_all_rows": False,
        "status": "duplicates_detected",
    }

    expected_removal = {
        "schema_version": "1.0",
        "operation": "remove_duplicates",
        "comparison_mode": "subset",
        "subset": ["Order_ID", "Region"],
        "keep": keep,
        "rows_before": 6,
        "duplicate_members_with_missing_keys": 2,
        "rows_after": retained,
        "rows_removed": removed,
        "removal_percentage": percentage,
        "duplicate_groups_before": 2,
        "duplicate_member_rows_before": 4,
        "duplicate_excess_rows_before": 2,
        "duplicate_excess_rows_after": 0,
        "rows_with_missing_keys_before": 3,
        "removed_rows_with_missing_keys": missing_removed,
        "rows_with_missing_keys_after": missing_retained,
        "status": "completed",
    }

    detection = detect_duplicates(
        acceptance_df,
        operation,
    )

    cleaned, removal = remove_duplicate_rows(
        acceptance_df,
        operation,
    )

    assert_complete_report(
        detection,
        expected_detection,
    )

    assert_complete_report(
        removal,
        expected_removal,
    )

    expected_df = original.iloc[positions]

    pd.testing.assert_frame_equal(
        cleaned,
        expected_df,
        check_exact=True,
    )

    assert cleaned is not acceptance_df

    assert int(cleaned["Sales"].sum()) == retained_sales

    assert int(original["Sales"].sum()) == 2100

    pd.testing.assert_frame_equal(
        acceptance_df,
        original,
        check_exact=True,
    )


@pytest.mark.parametrize("keep", ["first", "last", "none"])
def test_independent_no_change_audit(keep):
    df = pd.DataFrame({
        "Order_ID": [101, 102, 103],
        "Sales": [100, 200, 300],
    })

    original = df.copy(deep=True)

    operation = RemoveDuplicatesOperation(keep=keep)

    detection = detect_duplicates(df, operation)

    cleaned, removal = remove_duplicate_rows(
        df,
        operation,
    )

    expected_detection = {
        "schema_version": "1.0",
        "operation": "remove_duplicates",
        "comparison_mode": "exact",
        "subset": ["Order_ID", "Sales"],
        "keep": keep,
        "rows_before": 3,
        "duplicate_members_with_missing_keys": 0,
        "duplicate_groups": 0,
        "duplicate_member_rows": 0,
        "duplicate_excess_rows": 0,
        "unique_rows": 3,
        "duplicate_percentage": 0.0,
        "duplicate_member_percentage": 0.0,
        "rows_with_missing_keys": 0,
        "projected_rows_removed": 0,
        "projected_rows_after": 3,
        "projected_removal_percentage": 0.0,
        "would_remove_all_rows": False,
        "status": "no_duplicates",
    }

    expected_removal = {
        "schema_version": "1.0",
        "operation": "remove_duplicates",
        "comparison_mode": "exact",
        "subset": ["Order_ID", "Sales"],
        "keep": keep,
        "rows_before": 3,
        "duplicate_members_with_missing_keys": 0,
        "rows_after": 3,
        "rows_removed": 0,
        "removal_percentage": 0.0,
        "duplicate_groups_before": 0,
        "duplicate_member_rows_before": 0,
        "duplicate_excess_rows_before": 0,
        "duplicate_excess_rows_after": 0,
        "rows_with_missing_keys_before": 0,
        "removed_rows_with_missing_keys": 0,
        "rows_with_missing_keys_after": 0,
        "status": "no_change",
    }

    assert_complete_report(
        detection,
        expected_detection,
    )

    assert_complete_report(
        removal,
        expected_removal,
    )

    assert cleaned is not df

    pd.testing.assert_frame_equal(
        cleaned,
        original,
        check_exact=True,
    )

    cleaned.iloc[0, 1] = 999999

    pd.testing.assert_frame_equal(
        df,
        original,
        check_exact=True,
    )


def test_independent_complete_removal_protection():
    df = pd.DataFrame({
        "Order_ID": [101, 101, 101],
    })

    original = df.copy(deep=True)

    operation = RemoveDuplicatesOperation(keep="none")

    detection = detect_duplicates(df, operation)

    expected = {
        "schema_version": "1.0",
        "operation": "remove_duplicates",
        "comparison_mode": "exact",
        "subset": ["Order_ID"],
        "keep": "none",
        "rows_before": 3,
        "duplicate_members_with_missing_keys": 0,
        "duplicate_groups": 1,
        "duplicate_member_rows": 3,
        "duplicate_excess_rows": 2,
        "unique_rows": 0,
        "duplicate_percentage": 66.67,
        "duplicate_member_percentage": 100.0,
        "rows_with_missing_keys": 0,
        "projected_rows_removed": 3,
        "projected_rows_after": 0,
        "projected_removal_percentage": 100.0,
        "would_remove_all_rows": True,
        "status": "duplicates_detected",
    }

    assert_complete_report(detection, expected)

    with pytest.raises(
        DataCleaningError,
        match="remove every row",
    ):
        remove_duplicate_rows(df, operation)

    pd.testing.assert_frame_equal(
        df,
        original,
        check_exact=True,
    )
