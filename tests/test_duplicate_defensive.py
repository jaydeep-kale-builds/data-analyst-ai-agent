
"""Defensive tests for duplicate comparison and removal."""

from datetime import date
from decimal import Decimal
from uuid import UUID

import numpy as np
import pandas as pd
import pytest

from pandas.testing import assert_frame_equal

import app.tools.cleaning as cleaning

from app.schemas.cleaning import (
    RemoveDuplicatesOperation,
)

from app.tools.cleaning import (
    DataCleaningError,
)


@pytest.fixture
def duplicate_frame():
    """Return a dataset containing one duplicate ID group."""

    return pd.DataFrame(
        {
            "Order_ID": [1001, 1001, 1002],
            "Product": ["Laptop", "Laptop", "Mouse"],
            "Sales": [50000, 75000, 25000],
        }
    )


# ============================================================
# 1. SCALAR CLASSIFICATION
# ============================================================


@pytest.mark.parametrize(
    "value, expected",
    [
        (
            pd.Timestamp("2026-01-01"),
            "datetime",
        ),
        (
            np.datetime64("2026-01-01"),
            "datetime",
        ),
        (
            pd.Timedelta(days=2),
            "timedelta",
        ),
        (
            np.timedelta64(2, "D"),
            "timedelta",
        ),
    ],
)
def test_temporal_scalar_classification(
    value,
    expected,
):
    assert (
        cleaning.get_duplicate_scalar_kind(value)
        == expected
    )


@pytest.mark.parametrize(
    "value",
    [
        Decimal("10.25"),
        complex(1, 2),
        date(2026, 1, 1),
        UUID("12345678-1234-5678-1234-567812345678"),
    ],
)
def test_unsupported_duplicate_scalar(value):

    with pytest.raises(
        DataCleaningError,
        match="Unsupported duplicate comparison scalar type",
    ):
        cleaning.get_duplicate_scalar_kind(value)


# ============================================================
# 2. COMPARISON COLUMN VALIDATION
# ============================================================


@pytest.mark.parametrize(
    "value",
    [
        None,
        [1001, 1002],
        pd.DataFrame({"Order_ID": [1001]}),
    ],
)
def test_duplicate_column_requires_series(value):

    with pytest.raises(
        DataCleaningError,
        match="must be a Pandas Series",
    ):
        cleaning.validate_duplicate_column(value)


# ============================================================
# 3. OPERATION VALIDATION
# ============================================================


@pytest.mark.parametrize(
    "operation",
    [
        None,
        {},
        "remove_duplicates",
    ],
)
def test_invalid_duplicate_operation_object(
    duplicate_frame,
    operation,
):

    original = duplicate_frame.copy(deep=True)

    with pytest.raises(
        DataCleaningError,
        match="Expected a RemoveDuplicatesOperation",
    ):
        cleaning.validate_duplicate_operation(
            duplicate_frame,
            operation,
        )

    assert_frame_equal(
        duplicate_frame,
        original,
        check_exact=True,
    )


@pytest.mark.parametrize(
    "subset, keep, error_match",
    [
        (
            ("Order_ID",),
            "invalid",
            "Unsupported duplicate retention strategy",
        ),
        (
            ["Order_ID"],
            "first",
            "subset must be a tuple",
        ),
        (
            (),
            "first",
            "At least one duplicate comparison column",
        ),
        (
            (" ",),
            "first",
            "non-blank strings",
        ),
        (
            (123,),
            "first",
            "non-blank strings",
        ),
        (
            ("Order_ID", "Order_ID"),
            "first",
            "Duplicate comparison columns are not allowed",
        ),
    ],
)
def test_schema_bypassed_duplicate_operation(
    duplicate_frame,
    subset,
    keep,
    error_match,
):

    original = duplicate_frame.copy(deep=True)

    operation = RemoveDuplicatesOperation.model_construct(
        subset=subset,
        keep=keep,
    )

    with pytest.raises(
        DataCleaningError,
        match=error_match,
    ):
        cleaning.validate_duplicate_operation(
            duplicate_frame,
            operation,
        )

    assert_frame_equal(
        duplicate_frame,
        original,
        check_exact=True,
    )


# ============================================================
# 4. MASK CONSTRUCTION VALIDATION
# ============================================================


@pytest.mark.parametrize(
    "keep",
    [
        "invalid",
        True,
    ],
)
def test_mask_builder_invalid_retention_policy(
    duplicate_frame,
    keep,
):

    with pytest.raises(
        DataCleaningError,
        match="Unsupported duplicate retention strategy",
    ):
        cleaning.build_duplicate_masks(
            duplicate_frame,
            ["Order_ID"],
            keep,
        )


@pytest.mark.parametrize(
    "exception_type",
    [
        TypeError,
        ValueError,
        OverflowError,
    ],
)
def test_mask_builder_dependency_failure(
    duplicate_frame,
    monkeypatch,
    exception_type,
):

    original = duplicate_frame.copy(deep=True)

    injected_error = exception_type(
        "Injected duplicate calculation failure"
    )

    def failing_duplicated(
        self,
        *args,
        **kwargs,
    ):
        raise injected_error

    with monkeypatch.context() as patch:

        patch.setattr(
            pd.DataFrame,
            "duplicated",
            failing_duplicated,
        )

        with pytest.raises(
            DataCleaningError,
            match="Unable to calculate duplicate comparison masks",
        ) as captured:

            cleaning.build_duplicate_masks(
                duplicate_frame,
                ["Order_ID"],
                "first",
            )

        assert (
            captured.value.__cause__
            is injected_error
        )

    assert_frame_equal(
        duplicate_frame,
        original,
        check_exact=True,
    )


@pytest.mark.parametrize(
    "keep, excess, members, last, error_match",
    [
        pytest.param(
            "first",
            [False, True],
            [True, True, False],
            None,
            "Unexpected duplicate mask dimensions",
            id="invalid-mask-length",
        ),
        pytest.param(
            "first",
            [False, True, False],
            [True, False, False],
            None,
            "Excess duplicate rows must belong",
            id="excess-outside-members",
        ),
        pytest.param(
            "last",
            [False, True, False],
            [True, True, False],
            [False, False, True],
            "Removal mask contains non-duplicate rows",
            id="removal-outside-members",
        ),
        pytest.param(
            "first",
            [False, False, False],
            [True, True, False],
            None,
            "Invalid duplicate group statistics",
            id="too-many-groups",
        ),
        pytest.param(
            "first",
            [True, True, False],
            [True, True, False],
            None,
            "Invalid duplicate group statistics",
            id="zero-groups-with-members",
        ),
        pytest.param(
            "last",
            [False, True, False],
            [True, True, False],
            [True, True, False],
            "Duplicate removal count does not match",
            id="incorrect-removal-count",
        ),
    ],
)
def test_mask_builder_inconsistent_results(
    duplicate_frame,
    monkeypatch,
    keep,
    excess,
    members,
    last,
    error_match,
):

    original = duplicate_frame.copy(deep=True)

    masks = {
        "first": excess,
        False: members,
        "last": last,
    }

    calls = []

    def corrupted_duplicated(
        self,
        subset=None,
        keep="first",
    ):

        calls.append(keep)

        values = masks[keep]

        assert values is not None

        return pd.Series(
            values,
            dtype=bool,
        )

    with monkeypatch.context() as patch:

        patch.setattr(
            pd.DataFrame,
            "duplicated",
            corrupted_duplicated,
        )

        with pytest.raises(
            DataCleaningError,
            match=error_match,
        ):
            cleaning.build_duplicate_masks(
                duplicate_frame,
                ["Order_ID"],
                keep,
            )

    expected_calls = ["first", False]

    if keep == "last":
        expected_calls.append("last")

    assert calls == expected_calls

    assert_frame_equal(
        duplicate_frame,
        original,
        check_exact=True,
    )


# ============================================================
# 5. COMPLETE DATASET REMOVAL PROTECTION
# ============================================================


@pytest.mark.parametrize(
    "row_count",
    [2, 3, 10],
)
def test_duplicate_removal_rejects_empty_result(
    row_count,
):

    df = pd.DataFrame(
        {
            "Order_ID": [1001] * row_count,
            "Sales": [50000] * row_count,
        }
    )

    original = df.copy(deep=True)

    operation = RemoveDuplicatesOperation(
        keep="none",
    )

    detection = cleaning.detect_duplicates(
        df,
        operation,
    )

    assert detection["would_remove_all_rows"] is True
    assert detection["projected_rows_after"] == 0

    with pytest.raises(
        DataCleaningError,
        match="Duplicate removal would remove every row",
    ):
        cleaning.remove_duplicate_rows(
            df,
            operation,
        )

    assert_frame_equal(
        df,
        original,
        check_exact=True,
    )

# ============================================================
# BATCH B - INDEPENDENT VERIFICATION
# ============================================================


def test_mask_validator_rejects_zero_group_count(
    duplicate_frame,
):
    original = duplicate_frame.copy(deep=True)

    invalid = np.array(
        [True, True, False],
        dtype=bool,
    )

    with pytest.raises(
        DataCleaningError,
        match="Duplicate group count is inconsistent",
    ):
        cleaning.validate_duplicate_masks(
            duplicate_frame,
            ["Order_ID"],
            "first",
            invalid.copy(),
            invalid.copy(),
            invalid.copy(),
        )

    assert_frame_equal(
        duplicate_frame,
        original,
        check_exact=True,
    )


@pytest.mark.parametrize(
    "exception_type",
    [
        TypeError,
        ValueError,
        OverflowError,
        IndexError,
    ],
)
def test_independent_mask_verification_failure(
    duplicate_frame,
    monkeypatch,
    exception_type,
):
    original = duplicate_frame.copy(deep=True)

    excess = np.array(
        [False, True, False],
        dtype=bool,
    )

    members = np.array(
        [True, True, False],
        dtype=bool,
    )

    injected_error = exception_type(
        "Independent verification failure"
    )

    def failing_duplicated(self, *args, **kwargs):
        raise injected_error

    with monkeypatch.context() as patch:
        patch.setattr(
            pd.DataFrame,
            "duplicated",
            failing_duplicated,
        )

        with pytest.raises(
            DataCleaningError,
            match="Unable to independently verify duplicate masks",
        ) as captured:
            cleaning.validate_duplicate_masks(
                duplicate_frame,
                ["Order_ID"],
                "first",
                excess,
                members,
                excess.copy(),
            )

        assert captured.value.__cause__ is injected_error

    assert_frame_equal(
        duplicate_frame,
        original,
        check_exact=True,
    )


def test_mask_validator_rejects_wrong_membership(
    duplicate_frame,
):
    original = duplicate_frame.copy(deep=True)

    excess = np.array(
        [False, True, False],
        dtype=bool,
    )

    incorrect_members = np.array(
        [False, True, True],
        dtype=bool,
    )

    with pytest.raises(
        DataCleaningError,
        match="Duplicate membership mask differs",
    ):
        cleaning.validate_duplicate_masks(
            duplicate_frame,
            ["Order_ID"],
            "first",
            excess,
            incorrect_members,
            excess.copy(),
        )

    assert_frame_equal(
        duplicate_frame,
        original,
        check_exact=True,
    )


# ============================================================
# OBJECT SCALAR TYPE PRESERVATION
# ============================================================


def test_valid_retained_object_column():
    expected = pd.DataFrame(
        {
            "Payload": pd.Series(
                [1, True, 1.0, "1", None],
                dtype=object,
            ),
            "Sales": [10, 20, 30, 40, 50],
        }
    )

    actual = expected.copy(deep=True)

    cleaning.validate_retained_object_types(
        expected,
        actual,
    )

    assert_frame_equal(
        actual,
        expected,
        check_exact=True,
    )

    for before, after in zip(
        expected["Payload"],
        actual["Payload"],
        strict=True,
    ):
        assert type(before) is type(after)


@pytest.mark.parametrize(
    "labels",
    [
        ["a", "b", "c"],
        [1, 2, 3],
        [1, "2", 3.0],
    ],
)
def test_valid_retained_object_index(labels):
    expected = pd.DataFrame(
        {"Sales": [100, 200, 300]},
        index=pd.Index(
            labels,
            dtype=object,
            name="Record",
        ),
    )

    actual = expected.copy(deep=True)

    assert pd.api.types.is_object_dtype(
        expected.index.dtype
    )

    cleaning.validate_retained_object_types(
        expected,
        actual,
    )

    assert_frame_equal(
        actual,
        expected,
        check_exact=True,
    )

    for before, after in zip(
        expected.index,
        actual.index,
        strict=True,
    ):
        assert type(before) is type(after)


def test_retained_object_index_type_corruption():
    expected = pd.DataFrame(
        {"Sales": [100, 200]},
        index=pd.Index(
            [1, 2],
            dtype=object,
            name="Record",
        ),
    )

    actual = expected.copy(deep=True)

    actual.index = pd.Index(
        [True, 2],
        dtype=object,
        name="Record",
    )

    assert expected.index[0] == actual.index[0]

    assert (
        type(expected.index[0])
        is not type(actual.index[0])
    )

    with pytest.raises(
        DataCleaningError,
        match="Retained index scalar type changed",
    ):
        cleaning.validate_retained_object_types(
            expected,
            actual,
        )


# ============================================================
# FINAL DUPLICATE VERIFICATION
# ============================================================


@pytest.mark.parametrize(
    "exception_type",
    [
        TypeError,
        ValueError,
        OverflowError,
    ],
)
def test_remaining_duplicate_verification_failure(
    duplicate_frame,
    monkeypatch,
    exception_type,
):
    original = duplicate_frame.copy(deep=True)

    original_duplicated = pd.DataFrame.duplicated

    injected_error = exception_type(
        "Final duplicate verification failure"
    )

    calls = []

    def failing_final_verification(
        self,
        *args,
        **kwargs,
    ):
        if len(self) == 2:
            calls.append(len(self))
            raise injected_error

        return original_duplicated(
            self,
            *args,
            **kwargs,
        )

    operation = RemoveDuplicatesOperation(
        subset=("Order_ID",),
        keep="first",
    )

    with monkeypatch.context() as patch:
        patch.setattr(
            pd.DataFrame,
            "duplicated",
            failing_final_verification,
        )

        with pytest.raises(
            DataCleaningError,
            match="Unable to verify remaining duplicate rows",
        ) as captured:
            cleaning.remove_duplicate_rows(
                duplicate_frame,
                operation,
            )

        assert captured.value.__cause__ is injected_error

    assert calls == [2]

    assert_frame_equal(
        duplicate_frame,
        original,
        check_exact=True,
    )


def test_remaining_duplicates_are_rejected(
    duplicate_frame,
    monkeypatch,
):
    original = duplicate_frame.copy(deep=True)

    original_duplicated = pd.DataFrame.duplicated

    calls = []

    def corrupted_final_verification(
        self,
        *args,
        **kwargs,
    ):
        if len(self) == 2:
            calls.append(len(self))

            return pd.Series(
                [False, True],
                index=self.index,
                dtype=bool,
            )

        return original_duplicated(
            self,
            *args,
            **kwargs,
        )

    operation = RemoveDuplicatesOperation(
        subset=("Order_ID",),
        keep="first",
    )

    with monkeypatch.context() as patch:
        patch.setattr(
            pd.DataFrame,
            "duplicated",
            corrupted_final_verification,
        )

        with pytest.raises(
            DataCleaningError,
            match="Duplicate rows remain after removal",
        ):
            cleaning.remove_duplicate_rows(
                duplicate_frame,
                operation,
            )

    assert calls == [2]

    assert_frame_equal(
        duplicate_frame,
        original,
        check_exact=True,
    )
