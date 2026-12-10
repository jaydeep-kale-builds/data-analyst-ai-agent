import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.tools.ingestion import load_dataset
from app.tools.profiling import (
    DataProfilingError,
    safe_number,
    calculate_percentage,
    normalize_column_name,
    detect_semantic_type,
    profile_numeric_column,
    profile_column,
    generate_quality_warnings,
    profile_dataset,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

SAMPLE_DATA_DIR = PROJECT_ROOT / "data" / "samples"


# ============================================================
# TEST FIXTURES
# ============================================================

@pytest.fixture
def clean_dataframe():
    """Return a small dataset with known analytical results."""

    return pd.DataFrame({
        "Order_ID": [101, 102, 103, 104],
        "Product": ["Laptop", "Mouse", "Laptop", "Mouse"],
        "Sales": [100, 200, 300, 400],
        "Profit": [10, 20, 30, 40],
    })


@pytest.fixture
def dirty_dataframe():
    """Return a dataset containing known quality issues."""

    return pd.DataFrame({
        "Order_ID": [1, 2, 2, 3],
        "Region": ["West", None, None, "East"],
        "Sales": [100, 200, 200, np.nan],
        "Status": ["Active"] * 4,
        "Discount": [np.nan] * 4,
    })


# ============================================================
# HELPER FUNCTION TESTS
# ============================================================

@pytest.mark.parametrize(
    "value, expected",
    [
        (10, 10),
        (np.int64(20), 20),
        (12.5, 12.5),
        (np.float64(5.5), 5.5),
        (np.nan, None),
        (np.inf, None),
        (-np.inf, None),
        (None, None),
    ],
)
def test_safe_number(value, expected):
    """Verify JSON-compatible numerical conversion."""

    assert safe_number(value) == expected


@pytest.mark.parametrize(
    "count, total, expected",
    [
        (0, 10, 0.0),
        (5, 10, 50.0),
        (10, 10, 100.0),
        (1, 3, 33.33),
        (0, 0, 0.0),
    ],
)
def test_calculate_percentage(count, total, expected):
    """Verify percentage calculations and zero division."""

    assert calculate_percentage(count, total) == expected


@pytest.mark.parametrize(
    "name, expected",
    [
        ("Order_ID", "order_id"),
        ("OrderDate", "order_date"),
        ("Customer ID", "customer_id"),
        ("Total-Sales", "total_sales"),
        ("  Product Name  ", "product_name"),
        ("REGION", "region"),
    ],
)
def test_normalize_column_name(name, expected):
    """Verify column-name normalization."""

    assert normalize_column_name(name) == expected


# ============================================================
# SEMANTIC TYPE TESTS
# ============================================================

@pytest.mark.parametrize(
    "name, values, expected",
    [
        ("Customer_ID", [1, 2, 3], "identifier"),
        ("SKU", ["A1", "B2", "C3"], "identifier"),
        ("Sales", [100, 200, 300], "numerical"),
        ("Profit", [10.5, 20.5], "numerical"),
        ("Is_Active", [True, False], "boolean"),
        ("Status", ["yes", "no"], "boolean"),
        ("Region", ["West", "East"], "categorical"),
        ("Product", ["Laptop", "Mouse"], "categorical"),
        ("Label", ["A", "A", "B", "B"], "categorical"),
        (
            "Description",
            ["First message", "Second message", "Third message"],
            "text",
        ),
        (
            "Order_Date",
            ["2026-01-01", "2026-01-02"],
            "datetime",
        ),
        (
            "Recorded",
            ["2026-01-01", "2026-01-02"],
            "datetime",
        ),
        (
            "Unknown",
            [None, None],
            "unknown",
        ),
    ],
)
def test_semantic_type_detection(name, values, expected):
    """Verify semantic classification across common data types."""

    series = pd.Series(values, name=name)

    assert detect_semantic_type(series) == expected


def test_native_datetime_type():
    series = pd.Series(
        pd.date_range("2026-01-01", periods=3),
        name="Recorded",
    )

    assert detect_semantic_type(series) == "datetime"


def test_native_categorical_type():
    series = pd.Series(
        ["A", "B", "C"],
        dtype="category",
        name="Label",
    )

    assert detect_semantic_type(series) == "categorical"


def test_complex_type():
    series = pd.Series(
        [1 + 2j, 3 + 4j],
        name="Measurement",
    )

    assert detect_semantic_type(series) == "unsupported"


def test_invalid_date_values():
    series = pd.Series(
        ["not-a-date", "invalid", "unknown"],
        name="Order_Date",
    )

    assert detect_semantic_type(series) != "datetime"


# ============================================================
# NUMERICAL STATISTICS TESTS
# ============================================================

def test_numeric_statistics():
    series = pd.Series([10, 20, 30, 40, 50])

    result = profile_numeric_column(series)

    assert result["count"] == 5
    assert result["non_finite_count"] == 0
    assert result["sum"] == 150
    assert result["mean"] == 30
    assert result["median"] == 30
    assert result["min"] == 10
    assert result["max"] == 50
    assert result["range"] == 40
    assert result["q1"] == 20
    assert result["q3"] == 40
    assert result["iqr"] == 20

    assert result["std"] == pytest.approx(
        15.811388300841896
    )


def test_numeric_statistics_with_missing_values():
    series = pd.Series([10, np.nan, 30])

    result = profile_numeric_column(series)

    assert result["count"] == 2
    assert result["sum"] == 40
    assert result["mean"] == 20
    assert result["non_finite_count"] == 0


def test_numeric_statistics_with_infinity():
    series = pd.Series([
        100,
        200,
        np.inf,
        -np.inf,
        np.nan,
    ])

    result = profile_numeric_column(series)

    assert result["count"] == 2
    assert result["non_finite_count"] == 2
    assert result["sum"] == 300
    assert result["mean"] == 150
    assert result["min"] == 100
    assert result["max"] == 200


def test_all_non_finite_numeric_values():
    series = pd.Series([
        np.inf,
        -np.inf,
        np.nan,
    ])

    result = profile_numeric_column(series)

    assert result["count"] == 0
    assert result["non_finite_count"] == 2
    assert result["sum"] is None
    assert result["mean"] is None
    assert result["min"] is None
    assert result["max"] is None


def test_single_numeric_value():
    series = pd.Series([100])

    result = profile_numeric_column(series)

    assert result["count"] == 1
    assert result["sum"] == 100
    assert result["mean"] == 100
    assert result["median"] == 100
    assert result["std"] is None
    assert result["range"] == 0
    assert result["iqr"] == 0


def test_constant_numeric_values():
    series = pd.Series([50, 50, 50])

    result = profile_numeric_column(series)

    assert result["mean"] == 50
    assert result["std"] == 0
    assert result["range"] == 0
    assert result["iqr"] == 0


def test_large_integer_sum():
    """Verify that summation avoids int64 overflow."""

    series = pd.Series(
        [2**62, 2**62],
        dtype="int64",
    )

    result = profile_numeric_column(series)

    assert result["sum"] == 2**63


# ============================================================
# COLUMN PROFILING TESTS
# ============================================================

def test_column_missing_values():
    series = pd.Series(
        [10, None, 20, None],
        name="Sales",
    )

    result = profile_column(series)

    assert result["total_count"] == 4
    assert result["non_null_count"] == 2
    assert result["missing_count"] == 2
    assert result["missing_percentage"] == 50.0
    assert result["unique_count"] == 2
    assert result["unique_percentage"] == 100.0


def test_identifier_has_no_numeric_statistics():
    series = pd.Series(
        [101, 102, 103],
        name="Customer_ID",
    )

    result = profile_column(series)

    assert result["semantic_type"] == "identifier"
    assert result["statistics"] is None


def test_constant_column():
    series = pd.Series(
        ["Active", "Active", "Active"],
        name="Status",
    )

    result = profile_column(series)

    assert result["is_constant"] is True
    assert result["unique_count"] == 1


def test_all_missing_column():
    series = pd.Series(
        [None, None, None],
        name="Discount",
    )

    result = profile_column(series)

    assert result["is_all_missing"] is True
    assert result["is_constant"] is False
    assert result["missing_percentage"] == 100.0
    assert result["unique_count"] == 0
    assert result["statistics"] is None


# ============================================================
# DATASET VALIDATION TESTS
# ============================================================

@pytest.mark.parametrize(
    "invalid_input",
    [
        None,
        [],
        {},
        "invalid",
        pd.Series([1, 2, 3]),
    ],
)
def test_invalid_dataframe_input(invalid_input):

    with pytest.raises(
        DataProfilingError,
        match="Input must be a Pandas DataFrame",
    ):
        profile_dataset(invalid_input)


@pytest.mark.parametrize(
    "empty_dataframe",
    [
        pd.DataFrame(),
        pd.DataFrame(columns=["Sales"]),
        pd.DataFrame(index=[0, 1]),
    ],
)
def test_empty_dataframe(empty_dataframe):

    with pytest.raises(
        DataProfilingError,
        match="Cannot profile an empty dataset",
    ):
        profile_dataset(empty_dataframe)


def test_duplicate_column_names():
    df = pd.DataFrame(
        [[100, 200]],
        columns=["Sales", "Sales"],
    )

    with pytest.raises(
        DataProfilingError,
        match="duplicate column names",
    ):
        profile_dataset(df)


# ============================================================
# DATASET PROFILING TESTS
# ============================================================

def test_clean_dataset_summary(clean_dataframe):
    result = profile_dataset(clean_dataframe)

    summary = result["dataset_summary"]

    assert summary["rows"] == 4
    assert summary["columns"] == 4
    assert summary["total_cells"] == 16
    assert summary["memory_usage_bytes"] > 0


def test_clean_dataset_quality(clean_dataframe):
    result = profile_dataset(clean_dataframe)

    quality = result["data_quality"]

    assert quality["missing_cells"] == 0
    assert quality["missing_percentage"] == 0.0
    assert quality["completeness_percentage"] == 100.0
    assert quality["duplicate_rows"] == 0
    assert quality["constant_columns"] == 0
    assert quality["all_missing_columns"] == 0
    assert result["warnings"] == []


def test_semantic_type_counts(clean_dataframe):
    result = profile_dataset(clean_dataframe)

    assert result["semantic_type_counts"] == {
        "identifier": 1,
        "categorical": 1,
        "numerical": 2,
    }


def test_dirty_dataset_quality(dirty_dataframe):
    result = profile_dataset(dirty_dataframe)

    quality = result["data_quality"]

    assert quality["missing_cells"] == 7
    assert quality["missing_percentage"] == 35.0
    assert quality["completeness_percentage"] == 65.0
    assert quality["duplicate_rows"] == 1
    assert quality["duplicate_percentage"] == 25.0
    assert quality["columns_with_missing_values"] == 3
    assert quality["constant_columns"] == 1
    assert quality["all_missing_columns"] == 1


def test_duplicate_rows():
    df = pd.DataFrame({
        "Sales": [100, 100, 200, 100],
    })

    result = profile_dataset(df)

    assert result["data_quality"]["duplicate_rows"] == 2
    assert result["data_quality"]["duplicate_percentage"] == 50.0


def test_single_row_dataset():
    df = pd.DataFrame({
        "Sales": [100],
        "Region": ["West"],
    })

    result = profile_dataset(df)

    assert result["dataset_summary"]["rows"] == 1
    assert result["data_quality"]["constant_columns"] == 2


# ============================================================
# DATA QUALITY WARNING TESTS
# ============================================================

def test_no_quality_warnings():

    assert generate_quality_warnings([], 0) == []


def test_dirty_dataset_warnings(dirty_dataframe):
    result = profile_dataset(dirty_dataframe)

    warning_types = {
        (warning["type"], warning["column"])
        for warning in result["warnings"]
    }

    expected = {
        ("duplicate_rows", None),
        ("high_missing", "Region"),
        ("missing_values", "Sales"),
        ("constant_column", "Status"),
        ("all_missing", "Discount"),
    }

    assert warning_types == expected


def test_infinity_warning():
    df = pd.DataFrame({
        "Sales": [100, np.inf, -np.inf],
    })

    result = profile_dataset(df)

    warning = next(
        warning
        for warning in result["warnings"]
        if warning["type"] == "non_finite_values"
    )

    assert warning["column"] == "Sales"
    assert warning["severity"] == "high"
    assert warning["count"] == 2


def test_high_missing_threshold():
    df = pd.DataFrame({
        "Sales": [100, 200, None, None],
    })

    result = profile_dataset(df)

    assert any(
        warning["type"] == "high_missing"
        and warning["column"] == "Sales"
        for warning in result["warnings"]
    )


# ============================================================
# DATA INTEGRITY AND SERIALIZATION TESTS
# ============================================================

def test_original_dataframe_preserved(dirty_dataframe):
    original = dirty_dataframe.copy(deep=True)

    profile_dataset(dirty_dataframe)

    pd.testing.assert_frame_equal(
        dirty_dataframe,
        original,
    )


def test_strict_json_serialization():
    df = pd.DataFrame({
        "Sales": [100, np.inf, -np.inf, np.nan],
        "Region": ["West", None, "East", "North"],
    })

    result = profile_dataset(df)

    serialized = json.dumps(
        result,
        allow_nan=False,
    )

    restored = json.loads(serialized)

    assert restored == result


def test_deterministic_profiling(clean_dataframe):
    first_result = profile_dataset(clean_dataframe)
    second_result = profile_dataset(clean_dataframe)

    assert first_result == second_result


# ============================================================
# PROJECT DATASET INTEGRATION TESTS
# ============================================================

def test_sample_sales_dataset():
    file_path = SAMPLE_DATA_DIR / "sample_sales.csv"

    df = load_dataset(file_path)

    result = profile_dataset(df)

    assert result["dataset_summary"]["rows"] == 10
    assert result["dataset_summary"]["columns"] == 9
    assert result["data_quality"]["missing_cells"] == 0
    assert result["data_quality"]["duplicate_rows"] == 0

    columns = {
        column["name"]: column
        for column in result["columns"]
    }

    assert columns["Order_ID"]["semantic_type"] == "identifier"
    assert columns["Order_Date"]["semantic_type"] == "datetime"

    sales = columns["Sales"]["statistics"]

    assert sales["sum"] == 258000
    assert sales["mean"] == 25800
    assert sales["median"] == 15000
    assert sales["q1"] == 5250
    assert sales["q3"] == 33000
    assert sales["iqr"] == 27750

    assert columns["Profit"]["statistics"]["sum"] == 33600
    assert columns["Quantity"]["statistics"]["sum"] == 36


def test_dirty_sales_dataset():
    file_path = SAMPLE_DATA_DIR / "dirty_sales.csv"

    df = load_dataset(file_path)

    result = profile_dataset(df)

    summary = result["dataset_summary"]
    quality = result["data_quality"]

    assert summary["rows"] == 8
    assert summary["columns"] == 8
    assert summary["total_cells"] == 64

    assert quality["missing_cells"] == 12
    assert quality["missing_percentage"] == 18.75
    assert quality["completeness_percentage"] == 81.25
    assert quality["duplicate_rows"] == 1
    assert quality["duplicate_percentage"] == 12.5
    assert quality["columns_with_missing_values"] == 4
    assert quality["constant_columns"] == 1
    assert quality["all_missing_columns"] == 1

    assert len(result["warnings"]) == 6


# ============================================================
# NUMERICAL RELIABILITY TESTS
# ============================================================

from app.tools.profiling import safe_difference


@pytest.mark.parametrize(
    "left, right, expected",
    [
        (100, 30, 70),
        (20.5, 10.5, 10.0),
        (0, 0, 0),
        (-10, 5, -15),
        (None, 10, None),
        (10, None, None),
        (None, None, None),
        (1e308, -1e308, None),
        (float("inf"), 10, None),
        (float("nan"), 10, None),
        (2**63, -1, 2**63 + 1)
    ]
)
def test_safe_difference(
    left,
    right,
    expected
):
    assert safe_difference(
        left,
        right
    ) == expected


def test_extreme_float_range():

    series = pd.Series(
        [-1e308, 1e308]
    )

    statistics = profile_numeric_column(series)

    assert statistics["count"] == 2
    assert statistics["non_finite_count"] == 0

    assert statistics["min"] == -1e308
    assert statistics["max"] == 1e308

    assert statistics["range"] is None


def test_float_sum_overflow():

    series = pd.Series(
        [1e308, 1e308]
    )

    statistics = profile_numeric_column(series)

    assert statistics["count"] == 2
    assert statistics["sum"] is None
    assert statistics["range"] == 0.0


def test_negative_float_sum_overflow():

    series = pd.Series(
        [-1e308, -1e308]
    )

    statistics = profile_numeric_column(series)

    assert statistics["sum"] is None
    assert statistics["range"] == 0.0


def test_extreme_float_strict_json():

    series = pd.Series(
        [-1e308, 1e308]
    )

    statistics = profile_numeric_column(series)

    serialized = json.dumps(
        statistics,
        allow_nan=False
    )

    restored = json.loads(serialized)

    assert restored == statistics


def test_extreme_dataset_profile():

    df = pd.DataFrame({
        "Sales": [-1e308, 1e308]
    })

    profile = profile_dataset(df)

    statistics = profile["columns"][0]["statistics"]

    assert statistics["count"] == 2
    assert statistics["range"] is None

    json.dumps(
        profile,
        allow_nan=False
    )


def test_extreme_dataset_preserved():

    df = pd.DataFrame({
        "Sales": [-1e308, 1e308]
    })

    original = df.copy(deep=True)

    profile_dataset(df)

    pd.testing.assert_frame_equal(
        df,
        original
    )


def test_exact_integer_range():

    series = pd.Series(
        [-2**63, 2**63 - 1],
        dtype="int64"
    )

    statistics = profile_numeric_column(series)

    assert statistics["range"] == 2**64 - 1


def test_exact_large_integer_sum():

    series = pd.Series(
        [2**63 - 1, 1],
        dtype="int64"
    )

    statistics = profile_numeric_column(series)

    assert statistics["sum"] == 2**63


def test_nullable_integer_statistics():

    series = pd.Series(
        [10, 20, pd.NA],
        dtype="Int64"
    )

    statistics = profile_numeric_column(series)

    assert statistics["count"] == 2
    assert statistics["sum"] == 30
    assert statistics["mean"] == 15.0
    assert statistics["range"] == 10


def test_nullable_float_statistics():

    series = pd.Series(
        [10.5, 20.5, pd.NA],
        dtype="Float64"
    )

    statistics = profile_numeric_column(series)

    assert statistics["count"] == 2
    assert statistics["sum"] == 31.0
    assert statistics["mean"] == 15.5
    assert statistics["range"] == 10.0


def test_extreme_values_with_missing_data():

    series = pd.Series(
        [-1e308, 1e308, np.nan, np.inf]
    )

    statistics = profile_numeric_column(series)

    assert statistics["count"] == 2
    assert statistics["non_finite_count"] == 1
    assert statistics["range"] is None

    json.dumps(
        statistics,
        allow_nan=False
    )