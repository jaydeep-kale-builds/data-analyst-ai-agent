"""Permanent tests for safe numeric conversion feasibility."""

from dataclasses import replace
from decimal import Decimal

import pandas as pd
import pytest

import app.tools.numeric_conversion as numeric

from app.tools.numeric_conversion import (
    NumericSafetyError,
    analyze_numeric_column,
    select_numeric_storage,
    validate_numeric_analysis,
    validate_numeric_storage_plan,
    build_verified_numeric_plan,
)


def make_series(values):
    """Construct a source Series without implicit numeric coercion."""

    return pd.Series(
        values,
        name="Sales",
        dtype=object,
    )


@pytest.fixture
def verified_case():
    """Provide a verified plan with missing and invalid values."""

    series = pd.Series(
        ["100", "0.1", None, "invalid", "25.75"],
        name="Sales",
        index=[10, 10, 20, 30, 30],
        dtype=object,
    )

    analysis, plan = build_verified_numeric_plan(
        series,
        errors="coerce",
    )

    return series, analysis, plan


# ---------------------------------------------------------
# LEVEL 1: SAFE STORAGE SELECTION
# ---------------------------------------------------------


@pytest.mark.parametrize(
    "raw, expected_dtype, expected_values, expected_rounded",
    [
        pytest.param(
            ["100", "-200", None],
            "Int64",
            (100, -200, None),
            (),
            id="signed-integers",
        ),
        pytest.param(
            [str(-(2**63)), "0"],
            "Int64",
            (-(2**63), 0),
            (),
            id="signed-minimum",
        ),
        pytest.param(
            [str(2**63 - 1)],
            "Int64",
            (2**63 - 1,),
            (),
            id="signed-maximum",
        ),
        pytest.param(
            [str(2**63)],
            "UInt64",
            (2**63,),
            (),
            id="unsigned-lower-boundary",
        ),
        pytest.param(
            [str(2**64 - 1), None],
            "UInt64",
            (2**64 - 1, None),
            (),
            id="unsigned-maximum",
        ),
        pytest.param(
            ["9007199254740993"],
            "Int64",
            (9007199254740993,),
            (),
            id="large-exact-integer",
        ),
        pytest.param(
            ["100.00", "200.0"],
            "Int64",
            (100, 200),
            (),
            id="integral-decimals",
        ),
        pytest.param(
            ["1e3", "2e2"],
            "Int64",
            (1000, 200),
            (),
            id="scientific-integers",
        ),
        pytest.param(
            ["25.75", "0.5", None],
            "Float64",
            (25.75, 0.5, None),
            (),
            id="exact-fractions",
        ),
        pytest.param(
            ["0.1", "0.2", "0.5"],
            "Float64",
            (0.1, 0.2, 0.5),
            (0, 1),
            id="ordinary-binary-rounding",
        ),
        pytest.param(
            ["9007199254740994", "0.5"],
            "Float64",
            (9007199254740994.0, 0.5),
            (),
            id="exact-large-float-integer",
        ),
        pytest.param(
            [100.0, 200.5, None],
            "Float64",
            (100.0, 200.5, None),
            (),
            id="native-floats",
        ),
        pytest.param(
            [-0.0, 0.5],
            "Float64",
            (-0.0, 0.5),
            (),
            id="native-negative-zero",
        ),
        pytest.param(
            [Decimal("-0.00"), "0.5"],
            "Float64",
            (-0.0, 0.5),
            (),
            id="decimal-negative-zero",
        ),
        pytest.param(
            ["1e-300", "0.5"],
            "Float64",
            (1e-300, 0.5),
            (0,),
            id="small-scientific-decimal",
        ),
    ],
)
def test_verified_storage_selection(
    raw,
    expected_dtype,
    expected_values,
    expected_rounded,
):
    series = make_series(raw)
    original = series.copy(deep=True)

    analysis, plan = build_verified_numeric_plan(series)

    assert plan.target_dtype == expected_dtype
    assert plan.storage_values == expected_values
    assert plan.rounded_positions == expected_rounded
    assert plan.rounded_count == len(expected_rounded)
    assert analysis.total_count == len(raw)

    for actual, expected in zip(
        plan.storage_values,
        expected_values,
    ):
        assert type(actual) is type(expected)

        if type(expected) is float:
            assert actual.hex() == expected.hex()

    pd.testing.assert_series_equal(
        series,
        original,
        check_exact=True,
    )


# ---------------------------------------------------------
# LEVEL 2: UNSAFE STORAGE REJECTION
# ---------------------------------------------------------


@pytest.mark.parametrize(
    "raw",
    [
        pytest.param(
            [str(-(2**63) - 1)],
            id="below-signed-minimum",
        ),
        pytest.param(
            [str(2**64)],
            id="above-unsigned-maximum",
        ),
        pytest.param(
            ["-1", str(2**64 - 1)],
            id="incompatible-integer-ranges",
        ),
        pytest.param(
            ["9007199254740993", "0.5"],
            id="large-integer-precision-loss",
        ),
        pytest.param(
            ["0.1234567890123456789"],
            id="decimal-significant-digit-loss",
        ),
        pytest.param(
            ["9007199254740993.25"],
            id="large-fractional-precision-loss",
        ),
        pytest.param(
            ["1e309", "0.5"],
            id="positive-overflow",
        ),
        pytest.param(
            ["-1e309", "0.5"],
            id="negative-overflow",
        ),
        pytest.param(
            ["1e-400"],
            id="positive-underflow",
        ),
        pytest.param(
            ["-1e-400"],
            id="negative-underflow",
        ),
        pytest.param(
            [Decimal("9007199254740993"), "0.5"],
            id="integral-decimal-precision-loss",
        ),
        pytest.param(
            ["1e1000000"],
            id="huge-scientific-integer",
        ),
    ],
)
@pytest.mark.parametrize("errors", ["raise", "coerce"])
def test_unsafe_storage_rejected(raw, errors):
    series = make_series(raw)
    original = series.copy(deep=True)

    # Safety failures must not be silently coerced.
    analysis = analyze_numeric_column(
        series,
        errors=errors,
    )

    with pytest.raises(NumericSafetyError):
        select_numeric_storage(analysis)

    with pytest.raises(NumericSafetyError):
        build_verified_numeric_plan(
            series,
            errors=errors,
        )

    pd.testing.assert_series_equal(
        series,
        original,
        check_exact=True,
    )


# ---------------------------------------------------------
# LEVEL 3A: ANALYSIS EVIDENCE VALIDATION
# ---------------------------------------------------------


@pytest.mark.parametrize(
    "changes",
    [
        {"column": "Profit"},
        {"source_dtype": "int64"},
        {"errors": "raise"},
        {"total_count": 999},
        {"valid_count": 999},
        {"original_missing_count": 0},
        {"invalid_count": 0},
        {"invalid_count": True},
        {"invalid_count": -1},
        {"coerced_positions": (2,)},
        {"coerced_positions": (3, 3)},
        {"coerced_positions": (3.0,)},
        {"coerced_positions": [3]},
        {"coerced_positions": (True,)},
        {"coerced_positions": (-1,)},
        {"coerced_positions": (999,)},
        {
            "original_missing_count": 2,
            "valid_count": 2,
        },
    ],
)
def test_corrupted_analysis_metadata(
    verified_case,
    changes,
):
    series, analysis, _ = verified_case

    corrupted = replace(analysis, **changes)

    with pytest.raises(NumericSafetyError):
        validate_numeric_analysis(
            series,
            "coerce",
            corrupted,
        )


@pytest.mark.parametrize(
    "position, changes",
    [
        (0, {"value": 999}),
        (0, {"value": True}),
        (0, {"value": 100.0}),
        (0, {"kind": "missing"}),
        (1, {"value": Decimal("0.10")}),
        (1, {"value": Decimal("0.2")}),
        (2, {"value": 0}),
        (3, {"value": 0}),
    ],
)
def test_corrupted_parsed_values(
    verified_case,
    position,
    changes,
):
    series, analysis, _ = verified_case

    values = list(analysis.parsed_values)

    values[position] = replace(
        values[position],
        **changes,
    )

    corrupted = replace(
        analysis,
        parsed_values=tuple(values),
    )

    with pytest.raises(NumericSafetyError):
        validate_numeric_analysis(
            series,
            "coerce",
            corrupted,
        )


@pytest.mark.parametrize(
    "container_type",
    ["short", "list", "invalid-item"],
)
def test_invalid_parsed_container(
    verified_case,
    container_type,
):
    series, analysis, _ = verified_case

    if container_type == "short":
        values = analysis.parsed_values[:-1]

    elif container_type == "list":
        values = list(analysis.parsed_values)

    else:
        values = (None,) + analysis.parsed_values[1:]

    corrupted = replace(
        analysis,
        parsed_values=values,
    )

    with pytest.raises(NumericSafetyError):
        validate_numeric_analysis(
            series,
            "coerce",
            corrupted,
        )


# ---------------------------------------------------------
# LEVEL 3B: STORAGE EVIDENCE VALIDATION
# ---------------------------------------------------------


@pytest.mark.parametrize(
    "changes",
    [
        {"target_dtype": "object"},
        {"target_dtype": "Int64"},
        {"target_dtype": "UInt64"},
        {"target_dtype": None},
        {"rounded_positions": ()},
        {"rounded_positions": (0,)},
        {"rounded_positions": (1, 1)},
        {"rounded_positions": (True,)},
        {"rounded_positions": (1.0,)},
        {"rounded_positions": [1]},
        {"rounded_positions": (-1,)},
        {"rounded_positions": (999,)},
    ],
)
def test_corrupted_storage_metadata(
    verified_case,
    changes,
):
    _, analysis, plan = verified_case

    corrupted = replace(plan, **changes)

    with pytest.raises(NumericSafetyError):
        validate_numeric_storage_plan(
            analysis,
            corrupted,
        )


@pytest.mark.parametrize(
    "position, replacement",
    [
        (0, 999.0),
        (0, 100),
        (0, True),
        (0, float("inf")),
        (0, float("-inf")),
        (0, float("nan")),
        (0, 0.0),
        (0, None),
        (1, 0.2),
        (1, 0.0),
        (2, 0.0),
        (3, 0.0),
        (4, 25.0),
    ],
)
def test_corrupted_storage_values(
    verified_case,
    position,
    replacement,
):
    _, analysis, plan = verified_case

    values = list(plan.storage_values)
    values[position] = replacement

    corrupted = replace(
        plan,
        storage_values=tuple(values),
    )

    with pytest.raises(NumericSafetyError):
        validate_numeric_storage_plan(
            analysis,
            corrupted,
        )


@pytest.mark.parametrize(
    "container_type",
    ["short", "long", "list"],
)
def test_invalid_storage_container(
    verified_case,
    container_type,
):
    _, analysis, plan = verified_case

    if container_type == "short":
        values = plan.storage_values[:-1]

    elif container_type == "long":
        values = plan.storage_values + (None,)

    else:
        values = list(plan.storage_values)

    corrupted = replace(
        plan,
        storage_values=values,
    )

    with pytest.raises(NumericSafetyError):
        validate_numeric_storage_plan(
            analysis,
            corrupted,
        )


@pytest.mark.parametrize(
    "raw, replacement",
    [
        (["9007199254740993"], 9007199254740992),
        ([str(2**64 - 1)], 2**64 - 2),
        (["100"], 100.0),
        (["1"], True),
        ([-0.0, 0.5], 0.0),
        ([Decimal("-0.00"), "0.5"], 0.0),
        ([0.0, 0.5], -0.0),
        (["0.0", "0.5"], -0.0),
    ],
)
def test_advanced_precision_corruption(
    raw,
    replacement,
):
    series = make_series(raw)

    analysis, plan = build_verified_numeric_plan(series)

    corrupted = replace(
        plan,
        storage_values=(
            replacement,
        ) + plan.storage_values[1:],
    )

    with pytest.raises(NumericSafetyError):
        validate_numeric_storage_plan(
            analysis,
            corrupted,
        )


# ---------------------------------------------------------
# LEVEL 4: PIPELINE INTEGRATION
# ---------------------------------------------------------


def test_complete_coercion_evidence(verified_case):
    series, analysis, plan = verified_case

    assert analysis.column == "Sales"
    assert analysis.source_dtype == "object"
    assert analysis.errors == "coerce"

    assert analysis.total_count == 5
    assert analysis.original_missing_count == 1
    assert analysis.valid_count == 3
    assert analysis.invalid_count == 1
    assert analysis.projected_missing_count == 2
    assert analysis.coerced_positions == (3,)

    assert plan.target_dtype == "Float64"

    assert plan.storage_values == (
        100.0,
        0.1,
        None,
        None,
        25.75,
    )

    assert plan.rounded_positions == (1,)
    assert plan.rounded_count == 1

    assert series.tolist() == [
        "100",
        "0.1",
        None,
        "invalid",
        "25.75",
    ]

    assert series.index.tolist() == [
        10, 10, 20, 30, 30,
    ]


def test_pipeline_rejects_corrupted_analysis(
    monkeypatch,
):
    series = make_series(["100", "200"])
    original = series.copy(deep=True)

    analysis = analyze_numeric_column(series)

    corrupted = replace(
        analysis,
        valid_count=999,
    )

    monkeypatch.setattr(
        numeric,
        "analyze_numeric_column",
        lambda *args, **kwargs: corrupted,
    )

    with pytest.raises(NumericSafetyError):
        build_verified_numeric_plan(series)

    pd.testing.assert_series_equal(
        series,
        original,
        check_exact=True,
    )


def test_pipeline_rejects_corrupted_storage(
    monkeypatch,
):
    series = make_series(["100", "200"])
    original = series.copy(deep=True)

    analysis = analyze_numeric_column(series)
    plan = select_numeric_storage(analysis)

    corrupted = replace(
        plan,
        storage_values=(999, 200),
    )

    monkeypatch.setattr(
        numeric,
        "select_numeric_storage",
        lambda *args, **kwargs: corrupted,
    )

    with pytest.raises(NumericSafetyError):
        build_verified_numeric_plan(series)

    pd.testing.assert_series_equal(
        series,
        original,
        check_exact=True,
    )


def test_invalid_analysis_stops_storage_selection(
    monkeypatch,
):
    series = make_series(["100", "200"])

    analysis = analyze_numeric_column(series)

    corrupted = replace(
        analysis,
        valid_count=999,
    )

    monkeypatch.setattr(
        numeric,
        "analyze_numeric_column",
        lambda *args, **kwargs: corrupted,
    )

    def forbidden_selector(*args, **kwargs):
        pytest.fail(
            "Storage selection ran after invalid analysis."
        )

    monkeypatch.setattr(
        numeric,
        "select_numeric_storage",
        forbidden_selector,
    )

    with pytest.raises(NumericSafetyError):
        build_verified_numeric_plan(series)


def test_storage_validator_does_not_call_selector(
    verified_case,
    monkeypatch,
):
    _, analysis, plan = verified_case

    def forbidden_selector(*args, **kwargs):
        pytest.fail(
            "Validator must not call the storage selector."
        )

    monkeypatch.setattr(
        numeric,
        "select_numeric_storage",
        forbidden_selector,
    )

    validate_numeric_storage_plan(
        analysis,
        plan,
    )


@pytest.mark.parametrize("invalid", [None, {}, [], 1])
def test_invalid_analysis_object(
    verified_case,
    invalid,
):
    series, _, _ = verified_case

    with pytest.raises(NumericSafetyError):
        validate_numeric_analysis(
            series,
            "coerce",
            invalid,
        )


@pytest.mark.parametrize("invalid", [None, {}, [], 1])
def test_invalid_storage_object(
    verified_case,
    invalid,
):
    _, analysis, _ = verified_case

    with pytest.raises(NumericSafetyError):
        validate_numeric_storage_plan(
            analysis,
            invalid,
        )
