"""Permanent descriptive analytical tests."""

import json

from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from pydantic import ValidationError

from app.schemas.statistics import (
    CategoricalSummary,
    NumericalSummary,
)

from app.tools.statistics import (
    StatisticalAnalysisError,
    select_analysis_column,
    summarize_categorical,
    summarize_numerical,
)


def numerical(values, dtype=None):
    frame = pd.DataFrame(
        {"value": pd.Series(values, dtype=dtype)}
    )

    original = frame.copy(deep=True)

    result = summarize_numerical(frame, "value")

    pd.testing.assert_frame_equal(frame, original)

    assert NumericalSummary.model_validate_json(
        result.model_dump_json()
    ) == result

    json.dumps(result.model_dump(), allow_nan=False)

    return result


def categorical(values, top_n=10, dtype=None):
    frame = pd.DataFrame(
        {"value": pd.Series(values, dtype=dtype)}
    )

    original = frame.copy(deep=True)

    result = summarize_categorical(
        frame,
        "value",
        top_n=top_n,
    )

    pd.testing.assert_frame_equal(frame, original)

    assert CategoricalSummary.model_validate_json(
        result.model_dump_json()
    ) == result

    json.dumps(result.model_dump(), allow_nan=False)

    return result


def test_numerical_reference():
    result = numerical([1, 2, 3, 4, 5])

    assert result.count == 5
    assert result.sum == 15
    assert result.mean == 3
    assert result.median == 3
    assert result.std == pytest.approx(np.sqrt(2.5))
    assert result.min == 1
    assert result.max == 5
    assert result.range == 4
    assert result.q1 == 2
    assert result.q3 == 4
    assert result.iqr == 2


def test_missing_and_infinite_values():
    result = numerical([1.0, np.nan, np.inf, -np.inf, 3.0])

    assert result.row_count == 5
    assert result.missing_count == 1
    assert result.non_finite_count == 2
    assert result.count == 2
    assert result.sum == 4
    assert result.mean == 2


def test_all_missing_numeric():
    result = numerical([np.nan, np.nan])

    assert result.count == 0
    assert result.missing_count == 2
    assert result.sum is None
    assert result.mean is None
    assert result.std is None


def test_all_infinite_numeric():
    result = numerical([np.inf, -np.inf])

    assert result.count == 0
    assert result.non_finite_count == 2
    assert result.min is None


def test_single_observation():
    result = numerical([7])

    assert result.sum == 7
    assert result.std is None
    assert result.iqr == 0


def test_constant_column():
    result = numerical([4, 4, 4])

    assert result.std == 0
    assert result.range == 0
    assert result.iqr == 0


def test_exact_integer_sum():
    values = [2**62, 2**62, 2**62]

    result = numerical(values)

    assert type(result.sum) is int
    assert result.sum == 3 * 2**62


def test_exact_integer_extrema():
    result = numerical([-(2**62), 2**62])

    assert result.min == -(2**62)
    assert result.max == 2**62
    assert result.range == 2**63


def test_nullable_integer():
    result = numerical([1, pd.NA, 3], dtype="Int64")

    assert result.count == 2
    assert result.missing_count == 1
    assert result.sum == 4


def test_nullable_float():
    result = numerical(
        [1.5, pd.NA, np.inf, 2.5],
        dtype="Float64",
    )

    assert result.count == 2
    assert result.missing_count == 1
    assert result.non_finite_count == 1
    assert result.sum == 4


def test_extreme_float_overflow():
    result = numerical([1e308, 1e308])

    assert result.count == 2
    assert result.sum is None
    assert result.min == 1e308
    assert result.max == 1e308


def test_numerical_explicit_identifier_selection():
    frame = pd.DataFrame({"Order_ID": [1, 2, 3]})

    result = summarize_numerical(frame, "Order_ID")

    assert result.sum == 6


@pytest.mark.parametrize(
    "values",
    [
        [True, False],
        ["1", "2"],
        [1 + 2j, 3 + 4j],
        [1, "two"],
        [pd.Timestamp("2026-01-01")],
    ],
)
def test_unsupported_numeric_types(values):
    frame = pd.DataFrame({"value": values})

    with pytest.raises(StatisticalAnalysisError):
        summarize_numerical(frame, "value")


def test_reuses_profiling_engine():
    frame = pd.DataFrame({"value": [1, 2, 3]})

    from app.tools.profiling import profile_numeric_column

    with patch(
        "app.tools.statistics.profile_numeric_column",
        wraps=profile_numeric_column,
    ) as engine:
        summarize_numerical(frame, "value")

    engine.assert_called_once()


def test_categorical_reference():
    result = categorical(["B", "A", "B", "C", "A", None])

    assert result.row_count == 6
    assert result.missing_count == 1
    assert result.non_missing_count == 5
    assert result.distinct_count == 3

    assert [item.value for item in result.frequencies] == [
        "A", "B", "C"
    ]

    assert [item.count for item in result.frequencies] == [
        2, 2, 1
    ]

    assert result.frequencies[0].percentage == 40


def test_top_n_accounting():
    result = categorical(
        ["A", "A", "B", "C", "D", None],
        top_n=2,
    )

    assert result.distinct_count == 4
    assert result.omitted_category_count == 2
    assert result.omitted_observation_count == 2

    assert sum(item.count for item in result.frequencies) == 3

    assert sum(
        item.percentage for item in result.frequencies
    ) == pytest.approx(60)


def test_all_missing_categories():
    result = categorical([None, None], dtype="object")

    assert result.non_missing_count == 0
    assert result.distinct_count == 0
    assert result.frequencies == ()


def test_empty_strings_are_observed_labels():
    result = categorical(["", "", " ", None])

    assert result.distinct_count == 2
    assert result.frequencies[0].value == ""
    assert result.frequencies[0].count == 2


def test_case_and_whitespace_preserved():
    result = categorical(["A", "a", " A "])

    assert result.distinct_count == 3


def test_unicode_labels():
    result = categorical(["मुंबई", "पुणे", "मुंबई"])

    assert result.frequencies[0].value == "मुंबई"
    assert result.frequencies[0].count == 2


def test_unused_category_levels():
    dtype = pd.CategoricalDtype(["A", "B", "C"])

    result = categorical(["A", "B", "A"], dtype=dtype)

    assert result.distinct_count == 2


def test_deterministic_frequency_order():
    first = categorical(["B", "A", "C"])
    second = categorical(["C", "B", "A"])

    assert first == second


@pytest.mark.parametrize(
    "top_n",
    [0, -1, 1001, True, 1.5, "2", None],
)
def test_invalid_top_n(top_n):
    frame = pd.DataFrame({"value": ["A", "B"]})

    with pytest.raises(StatisticalAnalysisError):
        summarize_categorical(frame, "value", top_n=top_n)


@pytest.mark.parametrize(
    "values",
    [
        [1, 2],
        [True, False],
        ["A", 1],
        [[1], [2]],
        [{"x": 1}, {"x": 2}],
    ],
)
def test_unsupported_category_values(values):
    frame = pd.DataFrame(
        {"value": pd.Series(values, dtype="object")}
    )

    with pytest.raises(StatisticalAnalysisError):
        summarize_categorical(frame, "value")


@pytest.mark.parametrize(
    "frame",
    [
        None,
        [],
        {},
        pd.DataFrame(),
        pd.DataFrame(columns=["value"]),
        pd.DataFrame([[1, 2]], columns=["value", "value"]),
        pd.DataFrame([[1, 2]], columns=["value", 1]),
        pd.DataFrame([[1, 2]], columns=["value", " "]),
        pd.DataFrame(
            [[1]],
            columns=pd.MultiIndex.from_tuples([("value", "x")]),
        ),
    ],
)
def test_invalid_sources(frame):
    with pytest.raises(StatisticalAnalysisError):
        select_analysis_column(frame, "value")


@pytest.mark.parametrize(
    "column",
    [None, 1, "", " ", "unknown"],
)
def test_invalid_column_selection(column):
    frame = pd.DataFrame({"value": [1, 2]})

    with pytest.raises(StatisticalAnalysisError):
        select_analysis_column(frame, column)


def test_duplicate_row_index_supported():
    frame = pd.DataFrame(
        {"value": [1, 2, 3]},
        index=[7, 7, 9],
    )

    result = summarize_numerical(frame, "value")

    assert result.sum == 6


def test_invalid_numerical_counts():
    result = numerical([1, 2, 3])

    invalid = result.model_copy(update={"missing_count": 2})

    with pytest.raises(ValidationError):
        NumericalSummary.model_validate(invalid)


def test_invalid_category_counts():
    result = categorical(["A", "B"])

    invalid = result.model_copy(
        update={"omitted_observation_count": 1}
    )

    with pytest.raises(ValidationError):
        CategoricalSummary.model_validate(invalid)


def test_frozen_numerical_summary():
    result = numerical([1, 2, 3])

    with pytest.raises(ValidationError):
        result.count = 100


def test_sample_sales_reference():
    frame = pd.read_csv("data/samples/sample_sales.csv")

    sales = summarize_numerical(frame, "Sales")
    profit = summarize_numerical(frame, "Profit")
    region = summarize_categorical(frame, "Region")

    assert sales.sum == 258000
    assert sales.mean == 25800
    assert sales.median == 15000
    assert profit.sum == 33600
    assert region.distinct_count == 4
    assert region.non_missing_count == 10
