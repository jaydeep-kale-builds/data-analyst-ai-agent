"""Deterministic descriptive statistics for analytical workflows."""

from collections import Counter

import pandas as pd

from pandas.api.types import (
    is_bool_dtype,
    is_float_dtype,
    is_integer_dtype,
)

from app.schemas.statistics import (
    CategoryFrequency,
    CategoricalSummary,
    NumericalSummary,
)

from app.tools.profiling import profile_numeric_column


class StatisticalAnalysisError(ValueError):
    """Invalid or unsupported statistical analysis request."""


def select_analysis_column(
    df: pd.DataFrame,
    column: str,
) -> pd.Series:
    """Validate the source and select exactly one named column."""

    if type(df) is not pd.DataFrame:
        raise StatisticalAnalysisError("Expected an exact pandas DataFrame.")

    if df.empty:
        raise StatisticalAnalysisError("Cannot analyze an empty dataset.")

    if df.columns.nlevels != 1:
        raise StatisticalAnalysisError("Multi-level columns are unsupported.")

    if not df.columns.is_unique:
        raise StatisticalAnalysisError("Duplicate column labels.")

    if any(
        type(name) is not str or not name.strip()
        for name in df.columns
    ):
        raise StatisticalAnalysisError("Invalid dataset column labels.")

    if type(column) is not str or not column.strip():
        raise StatisticalAnalysisError("Invalid analysis column.")

    if column not in df.columns:
        raise StatisticalAnalysisError(f"Unknown column: {column}")

    return df[column]


def summarize_numerical(
    df: pd.DataFrame,
    column: str,
) -> NumericalSummary:
    """Summarize explicitly selected real numerical data.

    Existing profiling calculations are reused.
    Missing and infinite observations are accounted for separately.
    No type coercion or data modification is performed.
    """

    series = select_analysis_column(df, column)

    dtype = series.dtype

    if is_bool_dtype(dtype) or not (
        is_integer_dtype(dtype) or is_float_dtype(dtype)
    ):
        raise StatisticalAnalysisError(
            "Numerical analysis requires a real integer or float dtype."
        )

    statistics = profile_numeric_column(series)

    return NumericalSummary(
        column=column,
        dtype=str(dtype),
        row_count=len(series),
        missing_count=int(series.isna().sum()),
        **statistics,
    )


def summarize_categorical(
    df: pd.DataFrame,
    column: str,
    *,
    top_n: int = 10,
) -> CategoricalSummary:
    """Summarize observed text labels without implicit conversion.

    Frequency ties are ordered lexicographically by original label.
    Unused categorical levels are not counted as observations.
    Percentages use the full non-missing sample as denominator.
    """

    if type(top_n) is not int or not 1 <= top_n <= 1000:
        raise StatisticalAnalysisError(
            "top_n must be an integer between 1 and 1000."
        )

    series = select_analysis_column(df, column)

    non_missing = series.dropna()

    values = non_missing.tolist()

    if any(type(value) is not str for value in values):
        raise StatisticalAnalysisError(
            "Categorical analysis currently requires text labels."
        )

    counts = Counter(values)

    ordered = sorted(
        counts.items(),
        key=lambda item: (-item[1], item[0]),
    )

    selected = ordered[:top_n]

    total = len(values)

    frequencies = tuple(
        CategoryFrequency(
            value=value,
            count=count,
            percentage=count / total * 100,
        )
        for value, count in selected
    )

    return CategoricalSummary(
        column=column,
        dtype=str(series.dtype),
        row_count=len(series),
        missing_count=len(series) - total,
        non_missing_count=total,
        distinct_count=len(counts),
        top_n=top_n,
        frequencies=frequencies,
        omitted_category_count=len(counts) - len(selected),
        omitted_observation_count=(
            total - sum(item.count for item in frequencies)
        ),
    )
