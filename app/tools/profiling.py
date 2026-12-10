import math
import re
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
from pandas.api.types import (
    is_bool_dtype,
    is_datetime64_any_dtype,
    is_numeric_dtype,
    is_complex_dtype,
)

from app.utils.logger import get_logger


logger = get_logger(__name__)

DATE_SAMPLE_SIZE = 1000
DATE_MATCH_THRESHOLD = 0.90
CATEGORY_MAX_UNIQUE = 20
CATEGORY_UNIQUE_RATIO = 0.50
HIGH_MISSING_THRESHOLD = 50.0


class DataProfilingError(Exception):
    """Raised when a dataset cannot be profiled."""


def safe_number(value: Any) -> int | float | None:
    """Convert numeric scalars into JSON-compatible values."""

    if pd.isna(value):
        return None

    if isinstance(value, (int, np.integer)):
        return int(value)

    number = float(value)

    if not math.isfinite(number):
        return None

    return number

def safe_difference(
    left: int | float | None,
    right: int | float | None
) -> int | float | None:
    """
    Calculate a difference without returning
    non-finite or unavailable numerical results.
    """

    if left is None or right is None:
        return None

    try:
        return safe_number(left - right)

    except (OverflowError, TypeError, ValueError):
        return None

def calculate_percentage(
    count: int,
    total: int
) -> float:
    """Calculate a percentage safely."""

    if total == 0:
        return 0.0

    return round((count / total) * 100, 2)


def normalize_column_name(name: str) -> str:
    """Normalize column names for semantic detection."""

    name = re.sub(
        r"([a-z0-9])([A-Z])",
        r"\1_\2",
        str(name)
    )

    name = re.sub(
        r"[^a-zA-Z0-9]+",
        "_",
        name
    )

    return name.lower().strip("_")


def detect_semantic_type(
    series: pd.Series
) -> str:
    """
    Infer the likely semantic type of a column.

    The result is a heuristic classification,
    not a guaranteed business definition.
    """

    non_null = series.dropna()

    if non_null.empty:
        return "unknown"

    dtype = series.dtype

    column_name = normalize_column_name(
        str(series.name)
    )

    tokens = set(column_name.split("_"))

    unique_count = int(non_null.nunique())

    unique_ratio = (
        unique_count / len(non_null)
    )

    # Native datetime columns
    if is_datetime64_any_dtype(dtype):
        return "datetime"

    # Native boolean columns
    if is_bool_dtype(dtype):
        return "boolean"

    # Potential business identifiers
    identifier_tokens = {
        "id",
        "identifier",
        "uuid",
        "guid",
        "sku"
    }

    if tokens.intersection(identifier_tokens):
        return "identifier"

    # Numerical columns
    if is_numeric_dtype(dtype):
        if is_complex_dtype(dtype):
            return "unsupported"

        return "numerical"

    # Explicit categorical dtype
    if isinstance(dtype, pd.CategoricalDtype):
        return "categorical"

    # Sample text values for semantic analysis
    sample_size = min(
        len(non_null),
        DATE_SAMPLE_SIZE
    )

    sample = non_null.sample(
        n=sample_size,
        random_state=42
    ).astype(str).str.strip()

    # Potential date columns
    date_tokens = {
        "date",
        "datetime",
        "timestamp",
        "dob"
    }

    date_pattern = (
        r"^\d{4}-\d{2}-\d{2}"
        r"(?:[T ].*)?$"
    )

    date_like_ratio = float(
        sample.str.fullmatch(
            date_pattern
        ).mean()
    )

    if (
        tokens.intersection(date_tokens)
        or date_like_ratio >= DATE_MATCH_THRESHOLD
    ):
        parsed_dates = pd.to_datetime(
            sample,
            format="mixed",
            errors="coerce",
            utc=True
        )

        valid_date_ratio = float(
            parsed_dates.notna().mean()
        )

        if valid_date_ratio >= DATE_MATCH_THRESHOLD:
            return "datetime"

    # Potential boolean text values
    boolean_values = {
        "true",
        "false",
        "yes",
        "no"
    }

    observed_values = set(
        sample.str.lower().unique()
    )

    if observed_values.issubset(boolean_values):
        return "boolean"

    # Potential categorical columns
    category_tokens = {
        "category",
        "region",
        "product",
        "status",
        "department",
        "country",
        "city",
        "segment",
        "type"
    }

    if tokens.intersection(category_tokens):
        return "categorical"

    if (
        unique_count <= CATEGORY_MAX_UNIQUE
        and unique_ratio <= CATEGORY_UNIQUE_RATIO
    ):
        return "categorical"

    return "text"



def profile_numeric_column(
    series: pd.Series
) -> dict[str, Any]:
    """
    Calculate statistics using finite numeric values.

    Unavailable numerical results are represented as None
    to maintain strict JSON compatibility.
    """

    non_null = series.dropna()

    finite_mask = np.isfinite(non_null)

    finite_values = non_null[finite_mask]

    non_finite_count = int(
        len(non_null) - len(finite_values)
    )

    statistics = {
        "count": int(len(finite_values)),
        "non_finite_count": non_finite_count,
        "sum": None,
        "mean": None,
        "median": None,
        "std": None,
        "min": None,
        "max": None,
        "range": None,
        "q1": None,
        "q3": None,
        "iqr": None
    }

    if finite_values.empty:
        return statistics

    minimum = safe_number(finite_values.min())
    maximum = safe_number(finite_values.max())

    # Handle expected floating-point overflow locally.
    with np.errstate(
        over="ignore",
        invalid="ignore",
        under="ignore"
    ):

        q1 = safe_number(
            finite_values.quantile(0.25)
        )

        q3 = safe_number(
            finite_values.quantile(0.75)
        )

        # Preserve exact integer summation.
        if pd.api.types.is_integer_dtype(
            finite_values.dtype
        ):
            total = sum(
                int(value)
                for value in finite_values
            )
        else:
            total = safe_number(
                finite_values.sum()
            )

        mean = safe_number(
            finite_values.mean()
        )

        median = safe_number(
            finite_values.median()
        )

        standard_deviation = safe_number(
            finite_values.std()
        )

    statistics.update({
        "sum": total,
        "mean": mean,
        "median": median,
        "std": standard_deviation,
        "min": minimum,
        "max": maximum,
        "range": safe_difference(
            maximum,
            minimum
        ),
        "q1": q1,
        "q3": q3,
        "iqr": safe_difference(q3, q1)
    })

    return statistics



def profile_column(
    series: pd.Series
) -> dict[str, Any]:
    """Generate a structural and statistical column profile."""

    total_count = int(len(series))

    missing_count = int(
        series.isna().sum()
    )

    non_null_count = total_count - missing_count

    unique_count = int(
        series.nunique(dropna=True)
    )

    semantic_type = detect_semantic_type(series)

    column_profile = {
        "name": str(series.name),
        "physical_type": str(series.dtype),
        "semantic_type": semantic_type,
        "total_count": total_count,
        "non_null_count": non_null_count,
        "missing_count": missing_count,
        "missing_percentage": calculate_percentage(
            missing_count,
            total_count
        ),
        "unique_count": unique_count,
        "unique_percentage": calculate_percentage(
            unique_count,
            non_null_count
        ),
        "is_constant": (
            unique_count == 1
            and non_null_count > 0
        ),
        "is_all_missing": (
            missing_count == total_count
        ),
        "statistics": None
    }

    if (
        semantic_type == "numerical"
        and is_numeric_dtype(series.dtype)
        and not is_complex_dtype(series.dtype)
    ):
        column_profile["statistics"] = (
            profile_numeric_column(series)
        )

    return column_profile


def generate_quality_warnings(
    columns: list[dict[str, Any]],
    duplicate_rows: int
) -> list[dict[str, Any]]:
    """Generate evidence-based data quality warnings."""

    warnings = []

    if duplicate_rows > 0:
        warnings.append({
            "type": "duplicate_rows",
            "severity": "warning",
            "column": None,
            "count": duplicate_rows,
            "message": (
                f"Dataset contains {duplicate_rows} "
                "duplicate rows."
            )
        })

    for column in columns:

        name = column["name"]

        if column["is_all_missing"]:
            warnings.append({
                "type": "all_missing",
                "severity": "high",
                "column": name,
                "message": (
                    f"Column '{name}' contains "
                    "only missing values."
                )
            })

        elif (
            column["missing_percentage"]
            >= HIGH_MISSING_THRESHOLD
        ):
            warnings.append({
                "type": "high_missing",
                "severity": "high",
                "column": name,
                "message": (
                    f"Column '{name}' contains "
                    f"{column['missing_percentage']}% "
                    "missing values."
                )
            })

        elif column["missing_count"] > 0:
            warnings.append({
                "type": "missing_values",
                "severity": "warning",
                "column": name,
                "message": (
                    f"Column '{name}' contains "
                    f"{column['missing_count']} "
                    "missing values."
                )
            })

        if column["is_constant"]:
            warnings.append({
                "type": "constant_column",
                "severity": "info",
                "column": name,
                "message": (
                    f"Column '{name}' has only one "
                    "distinct non-missing value."
                )
            })

        statistics = column["statistics"]

        if (
            statistics is not None
            and statistics["non_finite_count"] > 0
        ):
            warnings.append({
                "type": "non_finite_values",
                "severity": "high",
                "column": name,
                "count": statistics["non_finite_count"],
                "message": (
                    f"Column '{name}' contains "
                    "positive or negative infinity."
                )
            })

    return warnings


def profile_dataset(
    df: pd.DataFrame
) -> dict[str, Any]:
    """
    Generate a complete initial dataset profile.

    The original DataFrame is not modified.
    """

    start_time = perf_counter()

    logger.info("Dataset profiling started")

    if not isinstance(df, pd.DataFrame):
        raise DataProfilingError(
            "Input must be a Pandas DataFrame."
        )

    if df.empty:
        raise DataProfilingError(
            "Cannot profile an empty dataset."
        )

    if not df.columns.is_unique:
        raise DataProfilingError(
            "Dataset contains duplicate column names."
        )

    row_count, column_count = df.shape

    row_count = int(row_count)
    column_count = int(column_count)

    total_cells = row_count * column_count

    missing_cells = int(
        df.isna().sum().sum()
    )

    duplicate_rows = int(
        df.duplicated().sum()
    )

    column_profiles = []

    semantic_type_counts = {}

    for column_name in df.columns:

        column = profile_column(
            df[column_name]
        )

        column_profiles.append(column)

        semantic_type = column["semantic_type"]

        semantic_type_counts[semantic_type] = (
            semantic_type_counts.get(
                semantic_type,
                0
            ) + 1
        )

    warnings = generate_quality_warnings(
        column_profiles,
        duplicate_rows
    )

    completeness = calculate_percentage(
        total_cells - missing_cells,
        total_cells
    )

    profile = {
        "dataset_summary": {
            "rows": row_count,
            "columns": column_count,
            "total_cells": total_cells,
            "memory_usage_bytes": int(
                df.memory_usage(deep=True).sum()
            )
        },
        "data_quality": {
            "missing_cells": missing_cells,
            "missing_percentage": calculate_percentage(
                missing_cells,
                total_cells
            ),
            "completeness_percentage": completeness,
            "duplicate_rows": duplicate_rows,
            "duplicate_percentage": calculate_percentage(
                duplicate_rows,
                row_count
            ),
            "columns_with_missing_values": sum(
                column["missing_count"] > 0
                for column in column_profiles
            ),
            "constant_columns": sum(
                column["is_constant"]
                for column in column_profiles
            ),
            "all_missing_columns": sum(
                column["is_all_missing"]
                for column in column_profiles
            )
        },
        "semantic_type_counts": semantic_type_counts,
        "columns": column_profiles,
        "warnings": warnings
    }

    elapsed_time = perf_counter() - start_time

    logger.info(
        "Dataset profiling completed | "
        "Rows: %d | Columns: %d | "
        "Warnings: %d | Time: %.4f seconds",
        row_count,
        column_count,
        len(warnings),
        elapsed_time
    )

    return profile
