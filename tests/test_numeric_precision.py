"""Regression tests for numerical precision and overflow policies."""

from dataclasses import replace
from decimal import Decimal
import sys

import pandas as pd
import pytest

from app.schemas.cleaning import ConvertNumericOperation

from app.tools.numeric_conversion import (
    NumericSafetyError,
    NumericStoragePlan,
    analyze_numeric_column,
    build_verified_numeric_plan,
    convert_numeric_column,
    is_large_scientific_value,
    parse_numeric_scalar,
    prepare_float_storage,
    validate_exact_integer_range,
    validate_numeric_storage_plan,
)


INT64_MIN = -(2**63)
INT64_MAX = 2**63 - 1
UINT64_MAX = 2**64 - 1


def make_source(values):
    """Preserve original scalar representations."""

    return pd.DataFrame({
        "Sales": pd.array(values, dtype=object)
    })


# ---------------------------------------------------------
# 1. Accepted numerical boundary conversions
# ---------------------------------------------------------


@pytest.mark.parametrize("errors", ["raise", "coerce"])
@pytest.mark.parametrize(
    "raw,dtype,expected,rounded",
    [
        pytest.param(
            ["1e308"],
            "Float64",
            (1e308,),
            (0,),
            id="large-scientific",
        ),
        pytest.param(
            ["1e308", "0.5"],
            "Float64",
            (1e308, 0.5),
            (0,),
            id="large-scientific-mixed",
        ),
        pytest.param(
            ["-1e308"],
            "Float64",
            (-1e308,),
            (0,),
            id="negative-large-scientific",
        ),
        pytest.param(
            [str(sys.float_info.max)],
            "Float64",
            (sys.float_info.max,),
            (0,),
            id="maximum-finite-float-text",
        ),
        pytest.param(
            ["1e3"],
            "Int64",
            (1000,),
            (),
            id="small-scientific-integer",
        ),
        pytest.param(
            ["9.007199254740993e15"],
            "Int64",
            (9007199254740993,),
            (),
            id="exact-scientific-integer",
        ),
        pytest.param(
            ["9007199254740994", "0.5"],
            "Float64",
            (9007199254740994.0, 0.5),
            (),
            id="exact-mixed-integer",
        ),
        pytest.param(
            [str(UINT64_MAX)],
            "UInt64",
            (UINT64_MAX,),
            (),
            id="unsigned-maximum",
        ),
        pytest.param(
            [str(INT64_MIN)],
            "Int64",
            (INT64_MIN,),
            (),
            id="signed-minimum",
        ),
        pytest.param(
            [str(INT64_MAX)],
            "Int64",
            (INT64_MAX,),
            (),
            id="signed-maximum",
        ),
        pytest.param(
            ["0.1", "0.5"],
            "Float64",
            (0.1, 0.5),
            (0,),
            id="ordinary-decimal-rounding",
        ),
        pytest.param(
            ["-0e10", "0.5"],
            "Float64",
            (-0.0, 0.5),
            (),
            id="scientific-negative-zero",
        ),
        pytest.param(
            ["5e-324"],
            "Float64",
            (5e-324,),
            (0,),
            id="minimum-subnormal",
        ),
        pytest.param(
            ["9007199254740993", None],
            "Int64",
            (9007199254740993, None),
            (),
            id="large-integer-with-missing",
        ),
        pytest.param(
            ["1e-300"],
            "Float64",
            (1e-300,),
            (0,),
            id="small-finite-scientific",
        ),
        pytest.param(
            ["1e308", None, "0.1"],
            "Float64",
            (1e308, None, 0.1),
            (0, 2),
            id="scientific-missing-rounding",
        ),
        pytest.param(
            [sys.float_info.max],
            "Float64",
            (sys.float_info.max,),
            (),
            id="native-maximum-float",
        ),
        pytest.param(
            ["1e20"],
            "Float64",
            (1e20,),
            (),
            id="exact-large-scientific-float",
        ),
    ],
)
def test_safe_boundary_conversion(
    raw,
    dtype,
    expected,
    rounded,
    errors,
):
    source = make_source(raw)
    snapshot = source.copy(deep=True)

    converted, analysis, plan = convert_numeric_column(
        source,
        ConvertNumericOperation(
            column="Sales",
            errors=errors,
        ),
    )

    assert converted is not source
    assert converted.shape == source.shape

    assert str(converted["Sales"].dtype) == dtype
    assert plan.target_dtype == dtype
    assert plan.rounded_positions == rounded

    assert len(plan.storage_values) == len(expected)

    for actual, planned, wanted in zip(
        converted["Sales"],
        plan.storage_values,
        expected,
    ):
        if wanted is None:
            assert actual is pd.NA
            assert planned is None

        elif type(wanted) is float:
            assert type(planned) is float
            assert planned.hex() == wanted.hex()
            assert float(actual).hex() == wanted.hex()

        else:
            assert type(planned) is int
            assert planned == wanted
            assert int(actual) == wanted

    expected_missing = sum(
        value is None for value in expected
    )

    assert analysis.projected_missing_count == expected_missing
    assert int(converted["Sales"].isna().sum()) == expected_missing

    pd.testing.assert_frame_equal(
        source,
        snapshot,
        check_exact=True,
    )


# ---------------------------------------------------------
# 2. Unsafe numerical boundary conversions
# ---------------------------------------------------------


@pytest.mark.parametrize("errors", ["raise", "coerce"])
@pytest.mark.parametrize(
    "raw",
    [
        pytest.param(
            [str(UINT64_MAX + 1)],
            id="unsigned-overflow",
        ),
        pytest.param(
            [str(UINT64_MAX + 1), "0.5"],
            id="unsigned-overflow-mixed",
        ),
        pytest.param(
            [str(-(2**64)), "0.5"],
            id="negative-overflow-mixed",
        ),
        pytest.param(
            [str(INT64_MIN - 1)],
            id="signed-underflow",
        ),
        pytest.param(
            [str(INT64_MIN - 1), "0.5"],
            id="signed-underflow-mixed",
        ),
        pytest.param(
            ["18446744073709551616.0", "0.5"],
            id="integral-decimal-overflow",
        ),
        pytest.param(
            [Decimal("1e308")],
            id="native-decimal-overflow",
        ),
        pytest.param(
            [Decimal("1e308"), "0.5"],
            id="native-decimal-overflow-mixed",
        ),
        pytest.param(
            ["9007199254740993", "0.5"],
            id="integer-precision-loss",
        ),
        pytest.param(
            ["9.007199254740993e15", "0.5"],
            id="scientific-integer-precision-loss",
        ),
        pytest.param(
            ["1e309"],
            id="scientific-overflow",
        ),
        pytest.param(
            ["-1e309"],
            id="negative-scientific-overflow",
        ),
        pytest.param(
            ["1e-400"],
            id="scientific-underflow",
        ),
        pytest.param(
            ["-1e-400"],
            id="negative-scientific-underflow",
        ),
        pytest.param(
            ["3e-324"],
            id="subnormal-precision-loss",
        ),
        pytest.param(
            ["0.1234567890123456789012345"],
            id="decimal-precision-loss",
        ),
        pytest.param(
            ["-1", str(UINT64_MAX)],
            id="incompatible-integer-ranges",
        ),
        pytest.param(
            [str(UINT64_MAX), "0.5"],
            id="unsigned-float-precision-loss",
        ),
        pytest.param(
            ["00123", "100"],
            id="leading-zero-protection",
        ),
        pytest.param(
            [float("inf"), 1.0],
            id="positive-infinity",
        ),
        pytest.param(
            [float("-inf"), 1.0],
            id="negative-infinity",
        ),
        pytest.param(
            [None, pd.NA],
            id="all-missing",
        ),
        pytest.param(
            ["1.234567890123456789e100"],
            id="large-scientific-precision-loss",
        ),
    ],
)
def test_unsafe_boundary_conversion(raw, errors):
    source = make_source(raw)
    snapshot = source.copy(deep=True)

    with pytest.raises(NumericSafetyError):
        convert_numeric_column(
            source,
            ConvertNumericOperation(
                column="Sales",
                errors=errors,
            ),
        )

    pd.testing.assert_frame_equal(
        source,
        snapshot,
        check_exact=True,
    )


# ---------------------------------------------------------
# 3. Independent validator overflow protection
# ---------------------------------------------------------


@pytest.mark.parametrize(
    "raw",
    [
        [str(2**64), "0.5"],
        [str(-(2**64)), "0.5"],
        ["18446744073709551616.0", "0.5"],
        [Decimal("1e308"), "0.5"],
    ],
)
def test_validator_rejects_forged_overflow_plan(raw):
    source = make_source(raw)

    analysis = analyze_numeric_column(source["Sales"])

    forged = NumericStoragePlan(
        target_dtype="Float64",
        storage_values=(float(raw[0]), 0.5),
        rounded_positions=(),
    )

    with pytest.raises(
        NumericSafetyError,
        match="Unsupported integer storage range",
    ):
        validate_numeric_storage_plan(
            analysis,
            forged,
        )


# ---------------------------------------------------------
# 4. Scientific storage evidence corruption
# ---------------------------------------------------------


@pytest.mark.parametrize(
    "changes",
    [
        pytest.param(
            {"rounded_positions": ()},
            id="missing-rounding-evidence",
        ),
        pytest.param(
            {"rounded_positions": (0, 1)},
            id="extra-rounding-evidence",
        ),
        pytest.param(
            {"rounded_positions": (0, 0)},
            id="duplicate-rounding-evidence",
        ),
        pytest.param(
            {"storage_values": (1e307, 0.5)},
            id="incorrect-scientific-value",
        ),
        pytest.param(
            {"storage_values": (float("inf"), 0.5)},
            id="infinite-storage",
        ),
        pytest.param(
            {"storage_values": (float("nan"), 0.5)},
            id="nan-storage",
        ),
        pytest.param(
            {"storage_values": (0.0, 0.5)},
            id="storage-underflow",
        ),
        pytest.param(
            {"storage_values": (None, 0.5)},
            id="unexpected-missing",
        ),
        pytest.param(
            {"target_dtype": "UInt64"},
            id="incorrect-storage-dtype",
        ),
        pytest.param(
            {"storage_values": (1e308,)},
            id="incorrect-storage-length",
        ),
    ],
)
def test_validator_rejects_corrupted_scientific_plan(changes):
    source = make_source(["1e308", "0.5"])

    analysis, plan = build_verified_numeric_plan(
        source["Sales"]
    )

    corrupted = replace(plan, **changes)

    with pytest.raises(NumericSafetyError):
        validate_numeric_storage_plan(
            analysis,
            corrupted,
        )


# ---------------------------------------------------------
# 5. Representation-aware classification
# ---------------------------------------------------------


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("1e308", True),
        ("-1e308", True),
        ("1e20", True),
        ("1e3", False),
        ("1e-300", False),
        ("-0e10", False),
        (Decimal("1e308"), False),
        (str(2**64), False),
        (1e308, False),
        (None, False),
    ],
)
def test_large_scientific_classification(raw, expected):
    parsed = parse_numeric_scalar(raw)

    assert is_large_scientific_value(parsed) is expected


# ---------------------------------------------------------
# 6. Exact integer range helper
# ---------------------------------------------------------


@pytest.mark.parametrize(
    "raw",
    [
        None,
        1e308,
        "0.5",
        "1e308",
        "-1e308",
        str(INT64_MIN),
        str(INT64_MAX),
        str(UINT64_MAX),
        Decimal("100.00"),
        "1e3",
    ],
)
def test_integer_range_helper_accepts_safe_values(raw):
    parsed = parse_numeric_scalar(raw)

    validate_exact_integer_range(
        parsed,
        position=0,
    )


@pytest.mark.parametrize(
    "raw",
    [
        str(UINT64_MAX + 1),
        str(INT64_MIN - 1),
        2**64,
        -(2**64),
        Decimal("1e308"),
        "18446744073709551616.0",
    ],
)
def test_integer_range_helper_rejects_overflow(raw):
    parsed = parse_numeric_scalar(raw)

    with pytest.raises(
        NumericSafetyError,
        match="row position 7",
    ):
        validate_exact_integer_range(
            parsed,
            position=7,
        )


# ---------------------------------------------------------
# 7. Direct Float64 preparation protection
# ---------------------------------------------------------


@pytest.mark.parametrize(
    "raw",
    [
        str(2**64),
        str(-(2**64)),
        Decimal("1e308"),
        "18446744073709551616.0",
    ],
)
def test_float_preparation_cannot_bypass_integer_range(raw):
    parsed = (
        parse_numeric_scalar(raw),
        parse_numeric_scalar("0.5"),
    )

    with pytest.raises(
        NumericSafetyError,
        match="Integer storage range exceeded",
    ):
        prepare_float_storage(parsed)


# ---------------------------------------------------------
# 8. Coercion and scientific rounding evidence
# ---------------------------------------------------------


def test_coercion_preserves_scientific_rounding_evidence():
    source = make_source([
        "1e308",
        "invalid",
        None,
        "0.1",
    ])

    snapshot = source.copy(deep=True)

    converted, analysis, plan = convert_numeric_column(
        source,
        ConvertNumericOperation(
            column="Sales",
            errors="coerce",
        ),
    )

    assert plan.target_dtype == "Float64"
    assert plan.rounded_positions == (0, 3)

    assert analysis.coerced_positions == (1,)
    assert analysis.original_missing_count == 1
    assert analysis.projected_missing_count == 2

    assert converted["Sales"].iloc[1] is pd.NA
    assert converted["Sales"].iloc[2] is pd.NA

    assert float(converted["Sales"].iloc[0]).hex() == (
        float("1e308").hex()
    )

    pd.testing.assert_frame_equal(
        source,
        snapshot,
        check_exact=True,
    )
