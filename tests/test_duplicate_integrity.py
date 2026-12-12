import numpy as np
import pandas as pd
import pytest

from pandas.testing import assert_frame_equal

import app.tools.cleaning as cleaning

from app.schemas.cleaning import RemoveDuplicatesOperation

from app.tools.cleaning import (
    DataCleaningError,
    detect_duplicates,
    remove_duplicate_rows,
)


# ==========================================================
# SHARED TEST FIXTURES
# ==========================================================


@pytest.fixture
def duplicate_frame():
    return pd.DataFrame({
        "Order_ID": [1001, 1001, 1002],
        "Product": ["Laptop", "Laptop", "Mouse"],
        "Sales": [50000, 75000, 25000],
    })


@pytest.fixture
def duplicate_masks():
    return {
        "excess": np.array(
            [False, True, False],
            dtype=bool,
        ),
        "members": np.array(
            [True, True, False],
            dtype=bool,
        ),
        "first": np.array(
            [False, True, False],
            dtype=bool,
        ),
        "last": np.array(
            [True, False, False],
            dtype=bool,
        ),
        "zero": np.zeros(3, dtype=bool),
    }


# ==========================================================
# INTEGRATED MASK FAULT INJECTION
# ==========================================================


MASK_FAULT_CASES = [
    pytest.param(
        "first",
        "excess",
        "members",
        "last",
        "Keep-first removal mask",
        id="F01-wrong-first",
    ),
    pytest.param(
        "last",
        "excess",
        "members",
        "first",
        "retention policy",
        id="F02-wrong-last",
    ),
    pytest.param(
        "none",
        "excess",
        "members",
        "first",
        "Remove-all mask",
        id="F03-wrong-remove-all",
    ),
    pytest.param(
        "first",
        "excess",
        "members",
        "unique_row",
        "Removal mask contains unique rows",
        id="F04-unique-row-removal",
    ),
    pytest.param(
        "first",
        "excess",
        "members",
        "zero",
        "Removal count",
        id="F05-incorrect-no-change",
    ),
    pytest.param(
        "first",
        "zero",
        "members",
        "first",
        "membership count",
        id="F06-incorrect-excess",
    ),
    pytest.param(
        "first",
        "excess",
        "zero",
        "first",
        "excess mask contains non-member",
        id="F07-incorrect-membership",
    ),
    pytest.param(
        "first",
        "excess",
        "members",
        "integer",
        "Boolean dtype",
        id="F08-integer-mask",
    ),
    pytest.param(
        "first",
        "excess",
        "members",
        "short",
        "mask length",
        id="F09-incorrect-length",
    ),
    pytest.param(
        "first",
        "excess",
        "members",
        "multidimensional",
        "one-dimensional",
        id="F10-multidimensional",
    ),
]


@pytest.mark.parametrize(
    "engine",
    [
        pytest.param(
            detect_duplicates,
            id="detection",
        ),
        pytest.param(
            remove_duplicate_rows,
            id="removal",
        ),
    ],
)
@pytest.mark.parametrize(
    "keep,excess_key,member_key,removal_key,error_match",
    MASK_FAULT_CASES,
)
def test_integrated_mask_fault_rejection(
    engine,
    keep,
    excess_key,
    member_key,
    removal_key,
    error_match,
    duplicate_frame,
    duplicate_masks,
    monkeypatch,
):
    original = duplicate_frame.copy(deep=True)

    duplicate_masks.update({
        "unique_row": np.array(
            [False, True, True],
            dtype=bool,
        ),
        "integer": np.array(
            [0, 1, 0],
            dtype=int,
        ),
        "short": np.array(
            [False, True],
            dtype=bool,
        ),
        "multidimensional": np.array(
            [[False, True, False]],
            dtype=bool,
        ),
    })

    injected_masks = (
        duplicate_masks[excess_key].copy(),
        duplicate_masks[member_key].copy(),
        duplicate_masks[removal_key].copy(),
    )

    operation = RemoveDuplicatesOperation(
        subset=("Order_ID",),
        keep=keep,
    )

    calls = []

    def corrupted_mask_builder(
        df,
        subset,
        pandas_keep,
    ):
        calls.append((df, subset, pandas_keep))
        return injected_masks

    monkeypatch.setattr(
        cleaning,
        "build_duplicate_masks",
        corrupted_mask_builder,
    )

    with pytest.raises(
        DataCleaningError,
        match=error_match,
    ):
        engine(
            duplicate_frame,
            operation,
        )

    assert len(calls) == 1

    received_df, received_subset, received_keep = calls[0]

    assert received_df is duplicate_frame
    assert received_subset == ["Order_ID"]

    if keep == "none":
        assert received_keep is False
    else:
        assert received_keep == keep

    assert_frame_equal(
        duplicate_frame,
        original,
        check_exact=True,
        check_dtype=True,
        check_index_type=True,
        check_column_type=True,
    )

# ==========================================================
# INTEGRATED OUTPUT CORRUPTION TESTS
# ==========================================================


@pytest.mark.parametrize(
    "keep,positions",
    [
        pytest.param("first", [0, 2], id="first"),
        pytest.param("last", [1, 2], id="last"),
        pytest.param("none", [2], id="none"),
    ],
)
@pytest.mark.parametrize(
    "column,replacement",
    [
        pytest.param(
            "Sales",
            999999,
            id="F11-numerical",
        ),
        pytest.param(
            "Product",
            "CORRUPTED",
            id="F12-text",
        ),
    ],
)
def test_partial_removal_output_corruption(
    keep,
    positions,
    column,
    replacement,
    duplicate_frame,
    monkeypatch,
):
    original = duplicate_frame.copy(deep=True)

    expected = original.iloc[positions].copy(deep=True)

    original_copy = pd.DataFrame.copy

    injections = []

    def corrupted_copy(self, *args, **kwargs):

        result = original_copy(
            self,
            *args,
            **kwargs,
        )

        if (
            result.shape == expected.shape
            and result.columns.identical(expected.columns)
            and result.index.identical(expected.index)
            and result.equals(expected)
        ):
            position = result.columns.get_loc(column)

            previous = result.iat[0, position]

            result.iat[0, position] = replacement

            injections.append(
                (previous, result.iat[0, position])
            )

        return result

    operation = RemoveDuplicatesOperation(
        subset=("Order_ID",),
        keep=keep,
    )

    with monkeypatch.context() as context:

        context.setattr(
            pd.DataFrame,
            "copy",
            corrupted_copy,
        )

        with pytest.raises(
            DataCleaningError,
            match="Retained DataFrame integrity validation failed",
        ):
            remove_duplicate_rows(
                duplicate_frame,
                operation,
            )

    assert injections, "Corruption was not injected."

    for previous, current in injections:
        assert previous != replacement
        assert current == replacement

    assert_frame_equal(
        duplicate_frame,
        original,
        check_exact=True,
        check_dtype=True,
        check_index_type=True,
        check_column_type=True,
    )


@pytest.mark.parametrize(
    "column,replacement",
    [
        pytest.param(
            "Sales",
            999999,
            id="F13-numerical",
        ),
        pytest.param(
            "Product",
            "CORRUPTED",
            id="F13-text",
        ),
    ],
)
def test_no_change_output_corruption(
    column,
    replacement,
    monkeypatch,
):
    df = pd.DataFrame({
        "Order_ID": [1001, 1002, 1003],
        "Product": ["Laptop", "Mouse", "Keyboard"],
        "Sales": [50000, 25000, 10000],
    })

    original = df.copy(deep=True)

    original_copy = pd.DataFrame.copy

    injections = []

    def corrupted_copy(self, *args, **kwargs):

        result = original_copy(
            self,
            *args,
            **kwargs,
        )

        if (
            self is df
            and result.shape == original.shape
            and result.columns.identical(original.columns)
            and result.equals(original)
        ):
            position = result.columns.get_loc(column)

            previous = result.iat[0, position]

            result.iat[0, position] = replacement

            injections.append(
                (previous, result.iat[0, position])
            )

        return result

    with monkeypatch.context() as context:

        context.setattr(
            pd.DataFrame,
            "copy",
            corrupted_copy,
        )

        with pytest.raises(
            DataCleaningError,
            match="Retained DataFrame integrity validation failed",
        ):
            remove_duplicate_rows(
                df,
                RemoveDuplicatesOperation(),
            )

    assert injections, "Corruption was not injected."

    for previous, current in injections:
        assert previous != replacement
        assert current == replacement

    assert_frame_equal(
        df,
        original,
        check_exact=True,
        check_dtype=True,
        check_index_type=True,
        check_column_type=True,
    )

# ==========================================================
# STANDALONE BOOLEAN MASK VALIDATION
# ==========================================================


@pytest.mark.parametrize(
    "mask",
    [
        pytest.param(
            np.array([False, True, False]),
            id="mixed",
        ),
        pytest.param(
            np.zeros(3, dtype=bool),
            id="all-false",
        ),
        pytest.param(
            np.ones(3, dtype=bool),
            id="all-true",
        ),
        pytest.param(
            np.array([True], dtype=bool),
            id="single-element",
        ),
    ],
)
def test_valid_boolean_mask(mask):
    original = mask.copy()

    cleaning.validate_boolean_mask(
        mask,
        len(mask),
        "Test mask",
    )

    np.testing.assert_array_equal(
        mask,
        original,
    )

    assert mask.dtype == np.dtype(bool)


@pytest.mark.parametrize(
    "mask",
    [
        pytest.param(
            [False, True, False],
            id="python-list",
        ),
        pytest.param(
            (False, True, False),
            id="python-tuple",
        ),
        pytest.param(
            np.array([0, 1, 0], dtype=int),
            id="integer-array",
        ),
        pytest.param(
            np.array([0.0, 1.0, 0.0]),
            id="float-array",
        ),
        pytest.param(
            np.array([True, False, True], dtype=object),
            id="object-array",
        ),
        pytest.param(
            np.array(True),
            id="zero-dimensional",
        ),
        pytest.param(
            np.array([[False, True, False]]),
            id="two-dimensional",
        ),
        pytest.param(
            np.array([False, True]),
            id="incorrect-length",
        ),
    ],
)
def test_invalid_boolean_mask(mask):
    with pytest.raises(DataCleaningError):
        cleaning.validate_boolean_mask(
            mask,
            3,
            "Test mask",
        )


# ==========================================================
# STANDALONE DUPLICATE MASK VALIDATION
# ==========================================================


@pytest.mark.parametrize(
    "keep",
    ["first", "last", "none"],
)
@pytest.mark.parametrize(
    "values,excess,members,first,last,none",
    [
        pytest.param(
            [1, 1, 2],
            [False, True, False],
            [True, True, False],
            [False, True, False],
            [True, False, False],
            [True, True, False],
            id="one-duplicate-group",
        ),
        pytest.param(
            [1, 2, 3],
            [False, False, False],
            [False, False, False],
            [False, False, False],
            [False, False, False],
            [False, False, False],
            id="all-unique",
        ),
        pytest.param(
            [1, 1, 1],
            [False, True, True],
            [True, True, True],
            [False, True, True],
            [True, True, False],
            [True, True, True],
            id="all-identical",
        ),
    ],
)
def test_valid_duplicate_masks(
    keep,
    values,
    excess,
    members,
    first,
    last,
    none,
):
    df = pd.DataFrame({
        "Order_ID": values,
    })

    original = df.copy(deep=True)

    policies = {
        "first": first,
        "last": last,
        "none": none,
    }

    masks = (
        np.array(excess, dtype=bool),
        np.array(members, dtype=bool),
        np.array(policies[keep], dtype=bool),
    )

    snapshots = tuple(
        mask.copy()
        for mask in masks
    )

    cleaning.validate_duplicate_masks(
        df,
        ["Order_ID"],
        keep,
        *masks,
    )

    assert_frame_equal(
        df,
        original,
        check_exact=True,
    )

    for actual, expected in zip(masks, snapshots):
        np.testing.assert_array_equal(
            actual,
            expected,
        )


@pytest.mark.parametrize(
    "keep,excess,members,removal",
    [
        pytest.param(
            "first",
            [False, True, False],
            [True, True, False],
            [True, False, False],
            id="incorrect-first",
        ),
        pytest.param(
            "last",
            [False, True, False],
            [True, True, False],
            [False, True, False],
            id="incorrect-last",
        ),
        pytest.param(
            "none",
            [False, True, False],
            [True, True, False],
            [False, True, False],
            id="incorrect-none",
        ),
        pytest.param(
            "first",
            [False, True, False],
            [True, True, False],
            [False, True, True],
            id="unique-row-removal",
        ),
        pytest.param(
            "first",
            [False, True, False],
            [True, True, False],
            [False, False, False],
            id="incorrect-no-change",
        ),
        pytest.param(
            "first",
            [False, False, False],
            [True, True, False],
            [False, True, False],
            id="incorrect-excess-count",
        ),
        pytest.param(
            "first",
            [False, True, False],
            [False, False, False],
            [False, True, False],
            id="incorrect-membership",
        ),
        pytest.param(
            "first",
            [False, False, False],
            [False, False, False],
            [False, False, False],
            id="false-unique-dataset",
        ),
        pytest.param(
            "first",
            [False, False, True],
            [True, False, True],
            [False, False, True],
            id="wrong-group-consistent-counts",
        ),
        pytest.param(
            "first",
            [True, False, False],
            [True, True, False],
            [True, False, False],
            id="wrong-excess-consistent-counts",
        ),
    ],
)
def test_invalid_duplicate_mask_relationships(
    keep,
    excess,
    members,
    removal,
    duplicate_frame,
):
    original = duplicate_frame.copy(deep=True)

    masks = tuple(
        np.array(values, dtype=bool)
        for values in (excess, members, removal)
    )

    snapshots = tuple(
        mask.copy()
        for mask in masks
    )

    with pytest.raises(DataCleaningError):
        cleaning.validate_duplicate_masks(
            duplicate_frame,
            ["Order_ID"],
            keep,
            *masks,
        )

    assert_frame_equal(
        duplicate_frame,
        original,
        check_exact=True,
    )

    for actual, expected in zip(masks, snapshots):
        np.testing.assert_array_equal(
            actual,
            expected,
        )


# ==========================================================
# INVALID VALIDATION CONTEXT
# ==========================================================


@pytest.mark.parametrize(
    "subset,keep",
    [
        pytest.param(
            [],
            "first",
            id="empty-subset",
        ),
        pytest.param(
            ["Unknown_Column"],
            "first",
            id="unknown-column",
        ),
        pytest.param(
            ["Order_ID", "Order_ID"],
            "first",
            id="repeated-column",
        ),
        pytest.param(
            ["Order_ID"],
            "invalid",
            id="invalid-retention-policy",
        ),
        pytest.param(
            ["Order_ID"],
            False,
            id="pandas-policy-instead-of-schema-policy",
        ),
    ],
)
def test_invalid_duplicate_validation_context(
    subset,
    keep,
    duplicate_frame,
    duplicate_masks,
):
    original = duplicate_frame.copy(deep=True)

    masks = (
        duplicate_masks["excess"].copy(),
        duplicate_masks["members"].copy(),
        duplicate_masks["first"].copy(),
    )

    with pytest.raises(DataCleaningError):
        cleaning.validate_duplicate_masks(
            duplicate_frame,
            subset,
            keep,
            *masks,
        )

    assert_frame_equal(
        duplicate_frame,
        original,
        check_exact=True,
    )

# ==========================================================
# STANDALONE RETAINED DATAFRAME VALIDATION
# ==========================================================


@pytest.mark.parametrize(
    "mask,positions",
    [
        pytest.param(
            [False, True, False],
            [0, 2],
            id="retain-first",
        ),
        pytest.param(
            [True, False, False],
            [1, 2],
            id="retain-last",
        ),
        pytest.param(
            [True, True, False],
            [2],
            id="retain-single-row",
        ),
        pytest.param(
            [False, False, False],
            [0, 1, 2],
            id="retain-all-rows",
        ),
        pytest.param(
            [False, True, True],
            [0],
            id="retain-first-row-only",
        ),
    ],
)
def test_retained_validator_valid_output(
    mask,
    positions,
    duplicate_frame,
):
    original = duplicate_frame.copy(deep=True)

    removal_mask = np.array(mask, dtype=bool)

    mask_snapshot = removal_mask.copy()

    if removal_mask.any():
        retained = duplicate_frame.iloc[
            positions
        ].copy(deep=True)
    else:
        retained = duplicate_frame.copy(deep=True)

    retained_snapshot = retained.copy(deep=True)

    cleaning.validate_retained_dataframe(
        duplicate_frame,
        retained,
        removal_mask,
    )

    assert retained is not duplicate_frame

    assert_frame_equal(
        duplicate_frame,
        original,
        check_exact=True,
    )

    assert_frame_equal(
        retained,
        retained_snapshot,
        check_exact=True,
    )

    np.testing.assert_array_equal(
        removal_mask,
        mask_snapshot,
    )


@pytest.mark.parametrize(
    "mask",
    [
        pytest.param(
            [False, True, False],
            id="python-list",
        ),
        pytest.param(
            np.array([0, 1, 0]),
            id="integer-mask",
        ),
        pytest.param(
            np.array([[False, True, False]]),
            id="two-dimensional-mask",
        ),
        pytest.param(
            np.array([False, True]),
            id="incorrect-length",
        ),
        pytest.param(
            np.ones(3, dtype=bool),
            id="remove-every-row",
        ),
    ],
)
def test_retained_validator_invalid_mask(
    mask,
    duplicate_frame,
):
    original = duplicate_frame.copy(deep=True)

    retained = duplicate_frame.iloc[
        [0, 2]
    ].copy(deep=True)

    with pytest.raises(DataCleaningError):
        cleaning.validate_retained_dataframe(
            duplicate_frame,
            retained,
            mask,
        )

    assert_frame_equal(
        duplicate_frame,
        original,
        check_exact=True,
    )


@pytest.mark.parametrize(
    "corruption",
    [
        "missing-row",
        "extra-row",
        "missing-column",
        "extra-column",
        "renamed-column",
        "reordered-columns",
        "reordered-rows",
        "changed-index",
    ],
)
def test_retained_validator_structural_corruption(
    corruption,
    duplicate_frame,
):
    original = duplicate_frame.copy(deep=True)

    mask = np.array(
        [False, True, False],
        dtype=bool,
    )

    retained = duplicate_frame.iloc[
        [0, 2]
    ].copy(deep=True)

    if corruption == "missing-row":
        retained = retained.iloc[[0]].copy()

    elif corruption == "extra-row":
        retained = pd.concat(
            [retained, retained.iloc[[0]]]
        )

    elif corruption == "missing-column":
        retained = retained.drop(
            columns=["Sales"]
        )

    elif corruption == "extra-column":
        retained["Unexpected"] = 1

    elif corruption == "renamed-column":
        retained = retained.rename(
            columns={"Sales": "Revenue"}
        )

    elif corruption == "reordered-columns":
        retained = retained.iloc[:, ::-1].copy()

    elif corruption == "reordered-rows":
        retained = retained.iloc[::-1].copy()

    elif corruption == "changed-index":
        retained.index = pd.Index([100, 200])

    with pytest.raises(DataCleaningError):
        cleaning.validate_retained_dataframe(
            duplicate_frame,
            retained,
            mask,
        )

    assert_frame_equal(
        duplicate_frame,
        original,
        check_exact=True,
    )


@pytest.mark.parametrize(
    "corruption",
    [
        "numeric-value",
        "text-value",
        "identifier-value",
        "numeric-dtype",
        "unexpected-missing-value",
        "index-name",
    ],
)
def test_retained_validator_value_corruption(
    corruption,
    duplicate_frame,
):
    original = duplicate_frame.copy(deep=True)

    mask = np.array(
        [False, True, False],
        dtype=bool,
    )

    retained = duplicate_frame.iloc[
        [0, 2]
    ].copy(deep=True)

    if corruption == "numeric-value":
        position = retained.columns.get_loc("Sales")
        retained.iat[0, position] = 999999

    elif corruption == "text-value":
        position = retained.columns.get_loc("Product")
        retained.iat[0, position] = "CORRUPTED"

    elif corruption == "identifier-value":
        position = retained.columns.get_loc("Order_ID")
        retained.iat[0, position] = 9999

    elif corruption == "numeric-dtype":
        retained["Sales"] = retained["Sales"].astype(
            "float64"
        )

    elif corruption == "unexpected-missing-value":
        position = retained.columns.get_loc("Product")
        retained.iat[0, position] = None

    elif corruption == "index-name":
        retained.index = retained.index.rename(
            "corrupted_index"
        )

    with pytest.raises(DataCleaningError):
        cleaning.validate_retained_dataframe(
            duplicate_frame,
            retained,
            mask,
        )

    assert_frame_equal(
        duplicate_frame,
        original,
        check_exact=True,
    )


@pytest.mark.parametrize(
    "invalid_input",
    [
        "invalid-original",
        "invalid-retained",
        "empty-retained",
        "same-object",
    ],
)
def test_retained_validator_invalid_input(
    invalid_input,
    duplicate_frame,
):
    snapshot = duplicate_frame.copy(deep=True)

    original = duplicate_frame

    retained = duplicate_frame.iloc[
        [0, 2]
    ].copy(deep=True)

    mask = np.array(
        [False, True, False],
        dtype=bool,
    )

    if invalid_input == "invalid-original":
        original = None

    elif invalid_input == "invalid-retained":
        retained = ["invalid", "output"]

    elif invalid_input == "empty-retained":
        retained = duplicate_frame.iloc[:0].copy()

    elif invalid_input == "same-object":
        retained = original
        mask = np.zeros(3, dtype=bool)

    with pytest.raises(DataCleaningError):
        cleaning.validate_retained_dataframe(
            original,
            retained,
            mask,
        )

    assert_frame_equal(
        duplicate_frame,
        snapshot,
        check_exact=True,
    )


@pytest.mark.parametrize(
    "replacement",
    [
        pytest.param(
            True,
            id="integer-to-boolean",
        ),
        pytest.param(
            1.0,
            id="integer-to-float",
        ),
    ],
)
def test_retained_validator_object_type_corruption(
    replacement,
):
    original = pd.DataFrame({
        "Order_ID": [1001, 1001, 1002],
        "Value": pd.Series(
            [1, 2, 3],
            dtype=object,
        ),
    })

    snapshot = original.copy(deep=True)

    mask = np.array(
        [False, True, False],
        dtype=bool,
    )

    retained = original.iloc[
        [0, 2]
    ].copy(deep=True)

    position = retained.columns.get_loc("Value")

    retained.iat[0, position] = replacement

    assert retained["Value"].dtype == object

    assert retained.iat[0, position] == 1

    assert type(retained.iat[0, position]) is not type(
        original.iat[0, position]
    )

    with pytest.raises(DataCleaningError):
        cleaning.validate_retained_dataframe(
            original,
            retained,
            mask,
        )

    assert_frame_equal(
        original,
        snapshot,
        check_exact=True,
    )

# ==========================================================
# ADVANCED DATA TYPE AND INDEX PRESERVATION
# ==========================================================

from app.schemas.cleaning import (
    RemoveDuplicatesOperation as AdvancedDuplicateOperation,
)


def make_advanced_dtype_series(dtype_name):
    """Construct deterministic specialized Pandas columns."""

    if dtype_name == "Int64":
        return pd.Series(
            [10, pd.NA, 30, pd.NA, 50],
            dtype="Int64",
        )

    if dtype_name == "UInt64":
        return pd.Series(
            [
                2**63 + 1,
                2**63 + 2,
                pd.NA,
                2**64 - 1,
                2**63 + 5,
            ],
            dtype="UInt64",
        )

    if dtype_name == "Float64":
        return pd.Series(
            [1.25, pd.NA, -3.5, 4.75, 0.0],
            dtype="Float64",
        )

    if dtype_name == "float32":
        return pd.Series(
            [0.1, 0.2, np.nan, -0.4, 0.5],
            dtype="float32",
        )

    if dtype_name == "boolean":
        return pd.Series(
            [True, False, pd.NA, True, False],
            dtype="boolean",
        )

    if dtype_name == "string":
        return pd.Series(
            ["Laptop", "Mouse", pd.NA, "", "Keyboard"],
            dtype="string",
        )

    if dtype_name == "category":
        return pd.Series(
            pd.Categorical(
                ["High", "Low", None, "Medium", "High"],
                categories=[
                    "Low",
                    "Medium",
                    "High",
                    "Critical",
                ],
                ordered=True,
            )
        )

    if dtype_name == "datetime":
        return pd.Series(
            pd.to_datetime(
                [
                    "2026-01-01",
                    "2026-01-02",
                    None,
                    "2026-01-04",
                    "2026-01-05",
                ]
            )
        )

    if dtype_name == "timezone-aware":
        return pd.Series(
            pd.date_range(
                "2026-01-01",
                periods=5,
                freq="h",
                tz="Asia/Kolkata",
            )
        )

    if dtype_name == "timedelta":
        return pd.Series(
            pd.to_timedelta(
                [1, 2, None, 4, 5],
                unit="D",
            )
        )

    raise AssertionError(
        f"Unknown test dtype: {dtype_name}"
    )


def make_advanced_index(index_name):
    """Construct deterministic specialized indexes."""

    if index_name == "range":
        return pd.RangeIndex(
            start=10,
            stop=20,
            step=2,
            name="source_row",
        )

    if index_name == "named":
        return pd.Index(
            [100, 200, 300, 400, 500],
            name="transaction_row",
        )

    if index_name == "duplicate":
        return pd.Index(
            [10, 10, 20, 20, 30],
            name="repeated_index",
        )

    if index_name == "datetime":
        return pd.date_range(
            "2026-01-01",
            periods=5,
            freq="D",
            name="transaction_date",
        )

    if index_name == "timezone-aware":
        return pd.date_range(
            "2026-01-01",
            periods=5,
            freq="h",
            tz="Asia/Kolkata",
            name="transaction_time",
        )

    if index_name == "multiindex":
        return pd.MultiIndex.from_tuples(
            [
                ("West", 1),
                ("West", 2),
                ("North", 1),
                ("North", 2),
                ("South", 1),
            ],
            names=["Region", "Row"],
        )

    raise AssertionError(
        f"Unknown test index: {index_name}"
    )


@pytest.mark.parametrize(
    "keep,positions",
    [
        pytest.param(
            "first",
            [0, 2, 4],
            id="first",
        ),
        pytest.param(
            "last",
            [1, 3, 4],
            id="last",
        ),
        pytest.param(
            "none",
            [4],
            id="none",
        ),
    ],
)
@pytest.mark.parametrize(
    "dtype_name",
    [
        "Int64",
        "UInt64",
        "Float64",
        "float32",
        "boolean",
        "string",
        "category",
        "datetime",
        "timezone-aware",
        "timedelta",
    ],
)
def test_advanced_dtype_preservation(
    dtype_name,
    keep,
    positions,
):
    original = pd.DataFrame({
        "Order_ID": [101, 101, 102, 102, 103],
        "Payload": make_advanced_dtype_series(dtype_name),
    })

    snapshot = original.copy(deep=True)

    expected = snapshot.iloc[positions].copy(deep=True)

    operation = AdvancedDuplicateOperation(
        subset=("Order_ID",),
        keep=keep,
    )

    cleaned, metadata = cleaning.remove_duplicate_rows(
        original,
        operation,
    )

    assert cleaned is not original

    assert_frame_equal(
        cleaned,
        expected,
        check_dtype=True,
        check_exact=True,
        check_index_type=True,
        check_column_type=True,
        check_categorical=True,
        check_names=True,
        check_freq=True,
    )

    assert cleaned["Payload"].dtype == snapshot["Payload"].dtype

    assert metadata["rows_before"] == 5
    assert metadata["rows_after"] == len(positions)
    assert metadata["rows_removed"] == 5 - len(positions)
    assert metadata["duplicate_excess_rows_after"] == 0
    assert metadata["status"] == "completed"

    assert_frame_equal(
        original,
        snapshot,
        check_dtype=True,
        check_exact=True,
    )


@pytest.mark.parametrize(
    "keep,positions",
    [
        pytest.param("first", [0, 2, 4], id="first"),
        pytest.param("last", [1, 3, 4], id="last"),
        pytest.param("none", [4], id="none"),
    ],
)
@pytest.mark.parametrize(
    "index_name",
    [
        "range",
        "named",
        "duplicate",
        "datetime",
        "timezone-aware",
        "multiindex",
    ],
)
def test_advanced_index_preservation(
    index_name,
    keep,
    positions,
):
    original = pd.DataFrame(
        {
            "Order_ID": [101, 101, 102, 102, 103],
            "Sales": [100, 200, 300, 400, 500],
        },
        index=make_advanced_index(index_name),
    )

    snapshot = original.copy(deep=True)

    expected = snapshot.iloc[positions].copy(deep=True)

    operation = AdvancedDuplicateOperation(
        subset=("Order_ID",),
        keep=keep,
    )

    cleaned, metadata = cleaning.remove_duplicate_rows(
        original,
        operation,
    )

    assert cleaned is not original

    assert_frame_equal(
        cleaned,
        expected,
        check_dtype=True,
        check_exact=True,
        check_index_type=True,
        check_column_type=True,
        check_names=True,
        check_freq=True,
    )

    assert cleaned.index.identical(expected.index)

    assert metadata["rows_after"] == len(positions)
    assert metadata["rows_removed"] == 5 - len(positions)

    assert_frame_equal(
        original,
        snapshot,
        check_exact=True,
        check_index_type=True,
        check_names=True,
        check_freq=True,
    )


@pytest.mark.parametrize(
    "corruption",
    [
        "categorical-order",
        "categorical-unused-category",
        "timezone-conversion",
        "nullable-integer-dtype",
        "multiindex-level-name",
        "multiindex-level-value",
    ],
)
def test_advanced_metadata_corruption(corruption):
    original = pd.DataFrame({
        "Order_ID": [101, 101, 102, 102, 103],
        "Category": make_advanced_dtype_series("category"),
        "Timestamp": make_advanced_dtype_series(
            "timezone-aware"
        ),
        "Nullable": make_advanced_dtype_series("Int64"),
    })

    original.index = make_advanced_index("multiindex")

    snapshot = original.copy(deep=True)

    removal_mask = np.array(
        [False, True, False, True, False],
        dtype=bool,
    )

    retained = original.iloc[[0, 2, 4]].copy(deep=True)

    if corruption == "categorical-order":
        retained["Category"] = (
            retained["Category"].cat.as_unordered()
        )

    elif corruption == "categorical-unused-category":
        retained["Category"] = (
            retained["Category"].cat.remove_unused_categories()
        )

    elif corruption == "timezone-conversion":
        retained["Timestamp"] = (
            retained["Timestamp"].dt.tz_convert("UTC")
        )

    elif corruption == "nullable-integer-dtype":
        retained["Nullable"] = (
            retained["Nullable"].astype("int64")
        )

    elif corruption == "multiindex-level-name":
        retained.index = retained.index.set_names(
            ["Incorrect_Region", "Row"]
        )

    elif corruption == "multiindex-level-value":
        retained.index = pd.MultiIndex.from_tuples(
            [
                ("Incorrect", 1),
                ("North", 1),
                ("South", 1),
            ],
            names=["Region", "Row"],
        )

    with pytest.raises(DataCleaningError):
        cleaning.validate_retained_dataframe(
            original,
            retained,
            removal_mask,
        )

    assert_frame_equal(
        original,
        snapshot,
        check_dtype=True,
        check_exact=True,
        check_index_type=True,
        check_categorical=True,
        check_names=True,
    )

# ==========================================================
# NO-CHANGE OPERATIONS AND DATAFRAME ISOLATION
# ==========================================================


def assert_no_change_metadata(metadata, expected_rows):
    """Verify the audit contract for a no-change operation."""

    assert metadata["status"] == "no_change"
    assert metadata["rows_before"] == expected_rows
    assert metadata["rows_after"] == expected_rows
    assert metadata["rows_removed"] == 0
    assert metadata["removal_percentage"] == 0.0

    assert metadata["duplicate_groups_before"] == 0
    assert metadata["duplicate_member_rows_before"] == 0
    assert metadata["duplicate_excess_rows_before"] == 0
    assert metadata["duplicate_excess_rows_after"] == 0

    assert metadata["removed_rows_with_missing_keys"] == 0

    assert (
        metadata["rows_with_missing_keys_before"]
        == metadata["rows_with_missing_keys_after"]
    )


def assert_isolated_cell_assignments(original, cleaned):
    """Verify ordinary cell assignment isolation in both directions."""

    assert cleaned is not original

    original_snapshot = original.copy(deep=True)

    sales_position = cleaned.columns.get_loc("Sales")
    product_position = cleaned.columns.get_loc("Product")

    # Modify the cleaned dataset.

    cleaned.iat[0, sales_position] = -999999
    cleaned.iat[0, product_position] = "CLEANED_ONLY"

    assert cleaned.iat[0, sales_position] == -999999

    assert (
        cleaned.iat[0, product_position]
        == "CLEANED_ONLY"
    )

    # The original dataset must remain unchanged.

    assert_frame_equal(
        original,
        original_snapshot,
        check_dtype=True,
        check_exact=True,
    )

    cleaned_snapshot = cleaned.copy(deep=True)

    original_sales_position = original.columns.get_loc(
        "Sales"
    )

    original_product_position = original.columns.get_loc(
        "Product"
    )

    # Modify the original dataset independently.

    original.iat[0, original_sales_position] = 888888

    original.iat[
        0,
        original_product_position,
    ] = "ORIGINAL_ONLY"

    assert (
        original.iat[0, original_sales_position]
        == 888888
    )

    assert (
        original.iat[0, original_product_position]
        == "ORIGINAL_ONLY"
    )

    # The cleaned dataset must remain unchanged.

    assert_frame_equal(
        cleaned,
        cleaned_snapshot,
        check_dtype=True,
        check_exact=True,
    )


@pytest.mark.parametrize(
    "keep",
    ["first", "last", "none"],
)
@pytest.mark.parametrize(
    "dtype_name",
    [
        "Int64",
        "UInt64",
        "Float64",
        "float32",
        "boolean",
        "string",
        "category",
        "datetime",
        "timezone-aware",
        "timedelta",
    ],
)
def test_no_change_dtype_preservation(dtype_name, keep):
    original = pd.DataFrame({
        "Order_ID": [101, 102, 103, 104, 105],
        "Payload": make_advanced_dtype_series(dtype_name),
    })

    snapshot = original.copy(deep=True)

    operation = AdvancedDuplicateOperation(
        subset=("Order_ID",),
        keep=keep,
    )

    cleaned, metadata = cleaning.remove_duplicate_rows(
        original,
        operation,
    )

    assert cleaned is not original

    assert_frame_equal(
        cleaned,
        snapshot,
        check_dtype=True,
        check_exact=True,
        check_index_type=True,
        check_column_type=True,
        check_categorical=True,
        check_names=True,
        check_freq=True,
    )

    assert (
        cleaned["Payload"].dtype
        == snapshot["Payload"].dtype
    )

    assert_no_change_metadata(metadata, 5)

    assert_frame_equal(
        original,
        snapshot,
        check_dtype=True,
        check_exact=True,
    )


@pytest.mark.parametrize(
    "keep",
    ["first", "last", "none"],
)
@pytest.mark.parametrize(
    "index_name",
    [
        "range",
        "named",
        "duplicate",
        "datetime",
        "timezone-aware",
        "multiindex",
    ],
)
def test_no_change_index_preservation(index_name, keep):
    original = pd.DataFrame(
        {
            "Order_ID": [101, 102, 103, 104, 105],
            "Sales": [100, 200, 300, 400, 500],
        },
        index=make_advanced_index(index_name),
    )

    snapshot = original.copy(deep=True)

    operation = AdvancedDuplicateOperation(
        subset=("Order_ID",),
        keep=keep,
    )

    cleaned, metadata = cleaning.remove_duplicate_rows(
        original,
        operation,
    )

    assert cleaned is not original

    assert_frame_equal(
        cleaned,
        snapshot,
        check_dtype=True,
        check_exact=True,
        check_index_type=True,
        check_column_type=True,
        check_names=True,
        check_freq=True,
    )

    assert cleaned.index.identical(snapshot.index)

    assert_no_change_metadata(metadata, 5)

    assert_frame_equal(
        original,
        snapshot,
        check_exact=True,
        check_index_type=True,
        check_names=True,
        check_freq=True,
    )


@pytest.mark.parametrize(
    "keep",
    ["first", "last", "none"],
)
def test_no_change_bidirectional_isolation(keep):
    original = pd.DataFrame({
        "Order_ID": [101, 102, 103],
        "Product": ["Laptop", "Mouse", "Keyboard"],
        "Sales": [50000, 2500, 4500],
    })

    snapshot = original.copy(deep=True)

    operation = AdvancedDuplicateOperation(
        subset=("Order_ID",),
        keep=keep,
    )

    cleaned, metadata = cleaning.remove_duplicate_rows(
        original,
        operation,
    )

    assert_no_change_metadata(metadata, 3)

    assert_frame_equal(
        cleaned,
        snapshot,
        check_exact=True,
    )

    assert_frame_equal(
        original,
        snapshot,
        check_exact=True,
    )

    assert_isolated_cell_assignments(
        original,
        cleaned,
    )


@pytest.mark.parametrize(
    "keep,positions",
    [
        pytest.param("first", [0, 2, 4], id="first"),
        pytest.param("last", [1, 3, 4], id="last"),
        pytest.param("none", [4], id="none"),
    ],
)
def test_partial_removal_bidirectional_isolation(
    keep,
    positions,
):
    original = pd.DataFrame(
        {
            "Order_ID": [101, 101, 102, 102, 103],
            "Product": [
                "Laptop",
                "Laptop",
                "Mouse",
                "Mouse",
                "Keyboard",
            ],
            "Sales": [50000, 75000, 2500, 3500, 4500],
        },
        index=pd.Index(
            [10, 10, 20, 20, 30],
            name="source_row",
        ),
    )

    snapshot = original.copy(deep=True)

    expected = snapshot.iloc[positions].copy(deep=True)

    operation = AdvancedDuplicateOperation(
        subset=("Order_ID",),
        keep=keep,
    )

    cleaned, metadata = cleaning.remove_duplicate_rows(
        original,
        operation,
    )

    assert metadata["status"] == "completed"

    assert metadata["rows_removed"] == (
        5 - len(positions)
    )

    assert_frame_equal(
        cleaned,
        expected,
        check_dtype=True,
        check_exact=True,
    )

    assert_frame_equal(
        original,
        snapshot,
        check_exact=True,
    )

    assert_isolated_cell_assignments(
        original,
        cleaned,
    )


@pytest.mark.parametrize(
    "keep",
    ["first", "last", "none"],
)
def test_no_change_single_row(keep):
    original = pd.DataFrame({
        "Order_ID": [101],
        "Product": ["Laptop"],
        "Sales": [50000],
    })

    original.index = pd.Index(
        [100],
        name="source_row",
    )

    snapshot = original.copy(deep=True)

    operation = AdvancedDuplicateOperation(
        keep=keep,
    )

    cleaned, metadata = cleaning.remove_duplicate_rows(
        original,
        operation,
    )

    assert cleaned is not original

    assert_no_change_metadata(metadata, 1)

    assert_frame_equal(
        cleaned,
        snapshot,
        check_dtype=True,
        check_exact=True,
        check_index_type=True,
        check_names=True,
    )

    assert_isolated_cell_assignments(
        original,
        cleaned,
    )


@pytest.mark.parametrize(
    "keep,positions",
    [
        pytest.param("first", [0, 2, 4], id="first"),
        pytest.param("last", [1, 3, 4], id="last"),
        pytest.param("none", [4], id="none"),
    ],
)
def test_duplicate_removal_idempotence(keep, positions):
    original = pd.DataFrame({
        "Order_ID": [101, 101, 102, 102, 103],
        "Product": [
            "Laptop",
            "Laptop",
            "Mouse",
            "Mouse",
            "Keyboard",
        ],
        "Sales": [50000, 75000, 2500, 3500, 4500],
    })

    snapshot = original.copy(deep=True)

    expected = snapshot.iloc[positions].copy(deep=True)

    operation = AdvancedDuplicateOperation(
        subset=("Order_ID",),
        keep=keep,
    )

    first_result, first_metadata = (
        cleaning.remove_duplicate_rows(
            original,
            operation,
        )
    )

    second_result, second_metadata = (
        cleaning.remove_duplicate_rows(
            first_result,
            operation,
        )
    )

    assert first_result is not original
    assert second_result is not first_result
    assert second_result is not original

    assert first_metadata["status"] == "completed"

    assert first_metadata["rows_removed"] == (
        5 - len(positions)
    )

    assert_no_change_metadata(
        second_metadata,
        len(positions),
    )

    assert_frame_equal(
        first_result,
        expected,
        check_exact=True,
        check_dtype=True,
    )

    assert_frame_equal(
        second_result,
        expected,
        check_exact=True,
        check_dtype=True,
    )

    # Modifying the second result must not change
    # the first result or the original dataset.

    sales_position = second_result.columns.get_loc(
        "Sales"
    )

    second_result.iat[0, sales_position] = -123456

    assert_frame_equal(
        first_result,
        expected,
        check_exact=True,
    )

    assert_frame_equal(
        original,
        snapshot,
        check_exact=True,
    )
