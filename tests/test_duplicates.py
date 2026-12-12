"""Tests for duplicate detection and retention strategies."""

import json
import random

import numpy as np
import pandas as pd
import pytest

from pandas.testing import assert_frame_equal

from app.schemas.cleaning import (
    RemoveDuplicatesOperation,
)

from app.tools.cleaning import (
    DataCleaningError,
    build_duplicate_masks,
    detect_duplicates,
    validate_duplicate_operation,
)


# ==========================================================
# INDEPENDENT REFERENCE ALGORITHM
# ==========================================================


def reference_duplicate_masks(keys, keep):
    """Build expected masks using Python dictionaries."""

    groups = {}

    for position, key in enumerate(keys):
        groups.setdefault(key, []).append(position)

    excess = [False] * len(keys)
    members = [False] * len(keys)
    removal = [False] * len(keys)

    for positions in groups.values():

        if len(positions) < 2:
            continue

        for position in positions:
            members[position] = True

        for position in positions[1:]:
            excess[position] = True

        if keep == "first":
            selected = positions[1:]

        elif keep == "last":
            selected = positions[:-1]

        elif keep == "none":
            selected = positions

        else:
            raise ValueError("Invalid reference strategy.")

        for position in selected:
            removal[position] = True

    return excess, members, removal


# ==========================================================
# EXACT RETENTION POSITION TESTS
# ==========================================================


@pytest.mark.parametrize(
    "keep, expected_removed",
    [
        ("first", [2, 4, 5]),
        ("last", [0, 1, 2]),
        ("none", [0, 1, 2, 4, 5]),
    ],
)
def test_exact_retention_positions(
    keep,
    expected_removed,
):

    df = pd.DataFrame({
        "Customer_ID": [101, 102, 101, 103, 102, 101],
        "Revenue": [500, 800, 900, 600, 1200, 1500],
    })

    original = df.copy(deep=True)

    operation = RemoveDuplicatesOperation(
        subset=("Customer_ID",),
        keep=keep,
    )

    subset, resolved_keep = validate_duplicate_operation(
        df,
        operation,
    )

    excess, members, removal = build_duplicate_masks(
        df,
        subset,
        resolved_keep,
    )

    assert np.flatnonzero(excess).tolist() == [2, 4, 5]

    assert np.flatnonzero(members).tolist() == [
        0, 1, 2, 4, 5
    ]

    assert (
        np.flatnonzero(removal).tolist()
        == expected_removed
    )

    assert_frame_equal(df, original, check_exact=True)


# ==========================================================
# INDEPENDENT REFERENCE VERIFICATION
# ==========================================================


@pytest.mark.parametrize(
    "keep",
    ["first", "last", "none"],
)
@pytest.mark.parametrize(
    "seed",
    range(20),
)
def test_randomized_single_column_reference(
    keep,
    seed,
):

    rng = random.Random(seed)

    size = rng.randint(1, 250)

    keys = [
        rng.randint(1, 30)
        for _ in range(size)
    ]

    df = pd.DataFrame({
        "ID": keys,
        "Revenue": list(range(size)),
    })

    original = df.copy(deep=True)

    operation = RemoveDuplicatesOperation(
        subset=("ID",),
        keep=keep,
    )

    subset, resolved_keep = validate_duplicate_operation(
        df,
        operation,
    )

    actual = build_duplicate_masks(
        df,
        subset,
        resolved_keep,
    )

    expected = reference_duplicate_masks(
        keys,
        keep,
    )

    for actual_mask, expected_mask in zip(
        actual,
        expected,
        strict=True,
    ):
        assert actual_mask.dtype == np.dtype("bool")
        assert actual_mask.tolist() == expected_mask

    report = detect_duplicates(df, operation)

    excess_count = sum(expected[0])
    member_count = sum(expected[1])
    removal_count = sum(expected[2])

    assert report["duplicate_excess_rows"] == excess_count
    assert report["duplicate_member_rows"] == member_count

    assert (
        report["duplicate_groups"]
        == member_count - excess_count
    )

    assert report["unique_rows"] == size - member_count

    assert (
        report["projected_rows_removed"]
        == removal_count
    )

    assert (
        report["projected_rows_after"]
        == size - removal_count
    )

    assert report["duplicate_percentage"] == round(
        excess_count / size * 100,
        2,
    )

    assert report["duplicate_member_percentage"] == round(
        member_count / size * 100,
        2,
    )

    assert report["projected_removal_percentage"] == round(
        removal_count / size * 100,
        2,
    )

    assert report["would_remove_all_rows"] == (
        size == removal_count
    )

    json.dumps(report, allow_nan=False)

    assert_frame_equal(df, original, check_exact=True)


@pytest.mark.parametrize(
    "keep",
    ["first", "last", "none"],
)
@pytest.mark.parametrize(
    "seed",
    range(10),
)
def test_randomized_composite_key_reference(
    keep,
    seed,
):

    rng = random.Random(seed)

    size = rng.randint(1, 200)

    keys = [
        (
            rng.randint(1, 10),
            rng.choice(["North", "South", "West"]),
        )
        for _ in range(size)
    ]

    df = pd.DataFrame({
        "ID": [key[0] for key in keys],
        "Region": [key[1] for key in keys],
        "Revenue": list(range(size)),
    })

    original = df.copy(deep=True)

    operation = RemoveDuplicatesOperation(
        subset=("ID", "Region"),
        keep=keep,
    )

    subset, resolved_keep = validate_duplicate_operation(
        df,
        operation,
    )

    actual = build_duplicate_masks(
        df,
        subset,
        resolved_keep,
    )

    expected = reference_duplicate_masks(keys, keep)

    for actual_mask, expected_mask in zip(
        actual,
        expected,
        strict=True,
    ):
        assert actual_mask.tolist() == expected_mask

    assert_frame_equal(df, original, check_exact=True)


# ==========================================================
# MISSING COMPARISON KEY TESTS
# ==========================================================


@pytest.mark.parametrize(
    "keep, expected_removed",
    [
        ("first", [2]),
        ("last", [1]),
        ("none", [1, 2]),
    ],
)
def test_nullable_integer_duplicate_keys(
    keep,
    expected_removed,
):

    df = pd.DataFrame({
        "ID": pd.Series(
            [1, pd.NA, pd.NA, 2],
            dtype="Int64",
        ),
    })

    original = df.copy(deep=True)

    operation = RemoveDuplicatesOperation(keep=keep)

    subset, resolved_keep = validate_duplicate_operation(
        df,
        operation,
    )

    _, _, removal = build_duplicate_masks(
        df,
        subset,
        resolved_keep,
    )

    report = detect_duplicates(df, operation)

    assert (
        np.flatnonzero(removal).tolist()
        == expected_removed
    )

    assert report["duplicate_groups"] == 1
    assert report["rows_with_missing_keys"] == 2
    assert report["duplicate_members_with_missing_keys"] == 2

    assert_frame_equal(df, original, check_exact=True)


# ==========================================================
# EDGE CASE TESTS
# ==========================================================


@pytest.mark.parametrize(
    "keep",
    ["first", "last", "none"],
)
def test_unique_dataset(keep):

    df = pd.DataFrame({"ID": [1, 2, 3]})

    report = detect_duplicates(
        df,
        RemoveDuplicatesOperation(keep=keep),
    )

    assert report["duplicate_groups"] == 0
    assert report["duplicate_member_rows"] == 0
    assert report["duplicate_excess_rows"] == 0
    assert report["projected_rows_removed"] == 0
    assert report["projected_rows_after"] == 3
    assert report["status"] == "no_duplicates"


@pytest.mark.parametrize(
    "keep, expected_removed, expected_remaining",
    [
        ("first", 3, 1),
        ("last", 3, 1),
        ("none", 4, 0),
    ],
)
def test_all_identical_records(
    keep,
    expected_removed,
    expected_remaining,
):

    df = pd.DataFrame({"ID": [1, 1, 1, 1]})

    original = df.copy(deep=True)

    report = detect_duplicates(
        df,
        RemoveDuplicatesOperation(keep=keep),
    )

    assert report["duplicate_groups"] == 1
    assert report["duplicate_member_rows"] == 4
    assert report["duplicate_excess_rows"] == 3

    assert (
        report["projected_rows_removed"]
        == expected_removed
    )

    assert (
        report["projected_rows_after"]
        == expected_remaining
    )

    assert report["would_remove_all_rows"] == (
        expected_remaining == 0
    )

    assert_frame_equal(df, original, check_exact=True)


@pytest.mark.parametrize(
    "keep",
    ["first", "last", "none"],
)
def test_duplicate_index_labels(keep):

    df = pd.DataFrame(
        {"ID": [1, 2, 1, 3]},
        index=[5, 5, 5, 8],
    )

    original = df.copy(deep=True)

    operation = RemoveDuplicatesOperation(keep=keep)

    subset, resolved_keep = validate_duplicate_operation(
        df,
        operation,
    )

    actual = build_duplicate_masks(
        df,
        subset,
        resolved_keep,
    )

    expected = reference_duplicate_masks(
        [1, 2, 1, 3],
        keep,
    )

    for actual_mask, expected_mask in zip(
        actual,
        expected,
        strict=True,
    ):
        assert actual_mask.tolist() == expected_mask

    assert_frame_equal(df, original, check_exact=True)


@pytest.mark.parametrize(
    "values",
    [
        [1, True, 2],
        [1, 1.0, 2],
        [1, "1", 2],
        [[1], [1], [2]],
        [{"id": 1}, {"id": 1}],
    ],
)
def test_unsafe_comparison_values_rejected(values):

    df = pd.DataFrame({
        "Value": pd.Series(values, dtype="object"),
    })

    with pytest.raises(DataCleaningError):
        detect_duplicates(
            df,
            RemoveDuplicatesOperation(),
        )


def test_unknown_comparison_column():

    df = pd.DataFrame({"ID": [1, 2]})

    with pytest.raises(DataCleaningError):
        detect_duplicates(
            df,
            RemoveDuplicatesOperation(
                subset=("Unknown",),
            ),
        )


def test_nested_objects_outside_subset():

    df = pd.DataFrame({
        "ID": [1, 1, 2],
        "Value": [[1], [2], [3]],
    })

    original = df.copy(deep=True)

    report = detect_duplicates(
        df,
        RemoveDuplicatesOperation(
            subset=("ID",),
        ),
    )

    assert report["duplicate_groups"] == 1
    assert report["projected_rows_removed"] == 1
    assert report["comparison_mode"] == "subset"

    assert_frame_equal(df, original, check_exact=True)


def test_exact_and_subset_comparison_modes():

    df = pd.DataFrame({
        "ID": [1, 1, 2],
        "Product": ["A", "B", "C"],
    })

    exact = detect_duplicates(
        df,
        RemoveDuplicatesOperation(),
    )

    subset = detect_duplicates(
        df,
        RemoveDuplicatesOperation(
            subset=("ID",),
        ),
    )

    assert exact["comparison_mode"] == "exact"
    assert exact["duplicate_groups"] == 0

    assert subset["comparison_mode"] == "subset"
    assert subset["duplicate_groups"] == 1


def test_independent_mask_storage():

    df = pd.DataFrame({"ID": [1, 1, 2]})

    excess, members, removal = build_duplicate_masks(
        df,
        ["ID"],
        "first",
    )

    assert not np.shares_memory(excess, removal)
    assert not np.shares_memory(members, removal)

    removal[:] = False

    assert excess.tolist() == [False, True, False]
    assert members.tolist() == [True, True, False]
