
"""
Automated tests for the Data Cleaning Engine.

Covers column normalization, input validation,
collision detection, data integrity, idempotency
and dataset integration.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.tools.cleaning import (
    DataCleaningError,
    validate_cleaning_dataframe,
    normalize_column_name,
    normalize_columns,
)

from app.tools.ingestion import load_dataset


BASE_DIR = Path(__file__).resolve().parents[1]

SAMPLE_DATA_DIR = BASE_DIR / "data" / "samples"


# ============================================================
# FIXTURES
# ============================================================

@pytest.fixture
def sample_dataframe():
    """Create a reusable sales DataFrame."""

    return pd.DataFrame({
        "Order ID": [1001, 1002, 1003],
        "Product Name": ["Laptop", "Mouse", "Keyboard"],
        "Total Sales": [50000, 2500, 4500],
        "Profit (%)": [12.0, 20.0, 15.0],
        "OrderDate": pd.to_datetime([
            "2026-01-01",
            "2026-01-02",
            "2026-01-03"
        ])
    })


# ============================================================
# STANDARD COLUMN NORMALIZATION
# ============================================================

@pytest.mark.parametrize(
    "original, expected",
    [
        ("Order ID", "order_id"),
        ("Order_ID", "order_id"),
        ("Order-ID", "order_id"),
        ("Order.ID", "order_id"),
        ("Order/ID", "order_id"),
        ("Order   ID", "order_id"),
        ("Order___ID", "order_id"),
        ("  Order ID  ", "order_id"),
        ("CUSTOMER NAME", "customer_name"),
        ("Total Sales", "total_sales"),
        ("Profit (%)", "profit"),
        ("Unit-Price", "unit_price"),
        ("Sales & Revenue", "sales_revenue"),
        ("Price ($)", "price"),
        ("__Region__", "region"),
        ("Product\tName", "product_name"),
        ("Product\nName", "product_name"),
        ("sales", "sales"),
        ("total_sales", "total_sales"),
        ("A", "a"),
    ]
)
def test_standard_column_normalization(
    original,
    expected
):

    assert normalize_column_name(original) == expected


# ============================================================
# CAMELCASE, PASCALCASE AND ACRONYMS
# ============================================================

@pytest.mark.parametrize(
    "original, expected",
    [
        ("orderDate", "order_date"),
        ("OrderDate", "order_date"),
        ("customerName", "customer_name"),
        ("CustomerName", "customer_name"),
        ("HTTPStatusCode", "http_status_code"),
        ("XMLParser", "xml_parser"),
        ("APIResponse", "api_response"),
        ("URLValue", "url_value"),
        ("customerID", "customer_id"),
        ("ProductSKU", "product_sku"),
        ("SKU", "sku"),
        ("API", "api"),
    ]
)
def test_case_boundary_normalization(
    original,
    expected
):

    assert normalize_column_name(original) == expected


# ============================================================
# NUMERIC PREFIX HANDLING
# ============================================================

@pytest.mark.parametrize(
    "original, expected",
    [
        ("2026 Revenue", "col_2026_revenue"),
        ("123", "col_123"),
        ("1st Quarter", "col_1st_quarter"),
        ("2FAEnabled", "col_2_fa_enabled"),
        ("Sales 2026", "sales_2026"),
        ("Q1 Revenue", "q1_revenue"),
    ]
)
def test_numeric_prefix_normalization(
    original,
    expected
):

    assert normalize_column_name(original) == expected


# ============================================================
# UNICODE NORMALIZATION
# ============================================================

@pytest.mark.parametrize(
    "original, expected",
    [
        ("एकूण विक्री", "एकूण_विक्री"),
        ("ग्राहक नाव", "ग्राहक_नाव"),
        ("कुल बिक्री", "कुल_बिक्री"),
        ("客户 名称", "客户_名称"),
        ("Café Name", "café_name"),
        ("Straße", "strasse"),
        ("Ｃｕｓｔｏｍｅｒ", "customer"),
        ("Cafe\u0301", "café"),
    ]
)
def test_unicode_normalization(
    original,
    expected
):

    assert normalize_column_name(original) == expected


def test_unicode_equivalent_names():

    composed = "Café"

    decomposed = "Cafe\u0301"

    assert (
        normalize_column_name(composed)
        == normalize_column_name(decomposed)
    )


# ============================================================
# INVALID COLUMN NAMES
# ============================================================

@pytest.mark.parametrize(
    "invalid_name",
    [
        "",
        " ",
        "   ",
        "\t",
        "\n",
        "\r\n",
    ]
)
def test_blank_column_name_rejected(
    invalid_name
):

    with pytest.raises(
        DataCleaningError,
        match="Column name cannot be blank"
    ):

        normalize_column_name(invalid_name)


@pytest.mark.parametrize(
    "invalid_name",
    [
        None,
        100,
        12.5,
        True,
        [],
        {},
        ("Order", "ID"),
    ]
)
def test_non_string_column_name_rejected(
    invalid_name
):

    with pytest.raises(
        DataCleaningError,
        match="Column name must be a string"
    ):

        normalize_column_name(invalid_name)


@pytest.mark.parametrize(
    "invalid_name",
    [
        "!!!",
        "___",
        "---",
        "@#$%",
        "😀",
        "\u0301",
    ]
)
def test_unusable_column_name_rejected(
    invalid_name
):

    with pytest.raises(
        DataCleaningError,
        match="no usable characters"
    ):

        normalize_column_name(invalid_name)


# ============================================================
# DATAFRAME VALIDATION
# ============================================================

def test_valid_dataframe(sample_dataframe):

    assert (
        validate_cleaning_dataframe(
            sample_dataframe
        )
        is None
    )


@pytest.mark.parametrize(
    "invalid_input",
    [
        None,
        [],
        {},
        "invalid",
        100,
        pd.Series([1, 2, 3]),
        np.array([1, 2, 3]),
    ]
)
def test_invalid_dataframe_rejected(
    invalid_input
):

    with pytest.raises(
        DataCleaningError,
        match="Input must be a Pandas DataFrame"
    ):

        validate_cleaning_dataframe(
            invalid_input
        )


@pytest.mark.parametrize(
    "empty_dataframe",
    [
        pd.DataFrame(),
        pd.DataFrame(columns=["Sales"]),
        pd.DataFrame(index=[0, 1, 2]),
    ]
)
def test_empty_dataframe_rejected(
    empty_dataframe
):

    with pytest.raises(
        DataCleaningError,
        match="Cannot clean an empty dataset"
    ):

        validate_cleaning_dataframe(
            empty_dataframe
        )


def test_duplicate_original_columns_rejected():

    df = pd.DataFrame(
        [[100, 200]],
        columns=["Sales", "Sales"]
    )

    with pytest.raises(
        DataCleaningError,
        match="duplicate column names"
    ):

        validate_cleaning_dataframe(df)


def test_multiindex_columns_rejected():

    columns = pd.MultiIndex.from_tuples([
        ("Sales", "2025"),
        ("Sales", "2026")
    ])

    df = pd.DataFrame(
        [[100, 200]],
        columns=columns
    )

    with pytest.raises(
        DataCleaningError,
        match="MultiIndex columns are not supported"
    ):

        validate_cleaning_dataframe(df)


@pytest.mark.parametrize(
    "columns",
    [
        [100, 200],
        ["Sales", 100],
        ["Sales", None],
        ["Sales", 12.5],
    ]
)
def test_non_string_dataframe_columns_rejected(
    columns
):

    df = pd.DataFrame(
        [[100, 200]],
        columns=columns
    )

    with pytest.raises(
        DataCleaningError,
        match="All column names must be strings"
    ):

        validate_cleaning_dataframe(df)


# ============================================================
# COMPLETE DATAFRAME NORMALIZATION
# ============================================================

def test_normalize_dataframe(sample_dataframe):

    cleaned, mapping = normalize_columns(
        sample_dataframe
    )

    assert cleaned.columns.tolist() == [
        "order_id",
        "product_name",
        "total_sales",
        "profit",
        "order_date"
    ]

    assert len(mapping) == 5


def test_column_mapping(sample_dataframe):

    _, mapping = normalize_columns(
        sample_dataframe
    )

    assert mapping == {
        "Order ID": "order_id",
        "Product Name": "product_name",
        "Total Sales": "total_sales",
        "Profit (%)": "profit",
        "OrderDate": "order_date"
    }


def test_column_mapping_order(sample_dataframe):

    _, mapping = normalize_columns(
        sample_dataframe
    )

    assert list(mapping.keys()) == (
        sample_dataframe.columns.tolist()
    )


def test_dataframe_shape_preserved(
    sample_dataframe
):

    cleaned, _ = normalize_columns(
        sample_dataframe
    )

    assert cleaned.shape == sample_dataframe.shape


def test_original_dataframe_preserved(
    sample_dataframe
):

    original = sample_dataframe.copy(deep=True)

    normalize_columns(sample_dataframe)

    pd.testing.assert_frame_equal(
        sample_dataframe,
        original
    )


def test_cleaned_dataframe_is_new_object(
    sample_dataframe
):

    cleaned, _ = normalize_columns(
        sample_dataframe
    )

    assert cleaned is not sample_dataframe


def test_scalar_data_isolation(sample_dataframe):

    cleaned, _ = normalize_columns(
        sample_dataframe
    )

    cleaned.loc[0, "total_sales"] = 999999

    assert (
        sample_dataframe.loc[0, "Total Sales"]
        == 50000
    )


def test_all_data_values_preserved(
    sample_dataframe
):

    cleaned, mapping = normalize_columns(
        sample_dataframe
    )

    restored = cleaned.rename(
        columns={
            normalized: original
            for original, normalized
            in mapping.items()
        }
    )

    pd.testing.assert_frame_equal(
        restored,
        sample_dataframe
    )


def test_data_types_preserved(sample_dataframe):

    cleaned, _ = normalize_columns(
        sample_dataframe
    )

    assert (
        cleaned.dtypes.tolist()
        == sample_dataframe.dtypes.tolist()
    )


def test_row_index_preserved(sample_dataframe):

    sample_dataframe.index = pd.Index(
        [100, 50, 200],
        name="record_id"
    )

    cleaned, _ = normalize_columns(
        sample_dataframe
    )

    pd.testing.assert_index_equal(
        cleaned.index,
        sample_dataframe.index
    )


def test_column_index_name_preserved(
    sample_dataframe
):

    sample_dataframe.columns.name = "features"

    cleaned, _ = normalize_columns(
        sample_dataframe
    )

    assert cleaned.columns.name == "features"


def test_duplicate_row_index_preserved():

    df = pd.DataFrame(
        {"Total Sales": [100, 200, 300]},
        index=[1, 1, 2]
    )

    cleaned, _ = normalize_columns(df)

    pd.testing.assert_index_equal(
        cleaned.index,
        df.index
    )


def test_missing_values_preserved():

    df = pd.DataFrame({
        "Total Sales": [100.0, np.nan, 300.0],
        "Product Name": ["Laptop", None, "Mouse"]
    })

    cleaned, _ = normalize_columns(df)

    assert cleaned.isna().sum().tolist() == (
        df.isna().sum().tolist()
    )

    pd.testing.assert_series_equal(
        cleaned["total_sales"],
        df["Total Sales"],
        check_names=False
    )


def test_nullable_data_types_preserved():

    df = pd.DataFrame({
        "Order ID": pd.Series(
            [1001, pd.NA, 1003],
            dtype="Int64"
        ),
        "Is Active": pd.Series(
            [True, pd.NA, False],
            dtype="boolean"
        )
    })

    cleaned, _ = normalize_columns(df)

    pd.testing.assert_series_equal(
        cleaned["order_id"],
        df["Order ID"],
        check_names=False
    )

    pd.testing.assert_series_equal(
        cleaned["is_active"],
        df["Is Active"],
        check_names=False
    )


def test_categorical_data_preserved():

    df = pd.DataFrame({
        "Product Category": pd.Categorical(
            ["Electronics", "Furniture", "Electronics"]
        )
    })

    cleaned, _ = normalize_columns(df)

    pd.testing.assert_series_equal(
        cleaned["product_category"],
        df["Product Category"],
        check_names=False
    )


def test_timezone_aware_datetime_preserved():

    df = pd.DataFrame({
        "Order Date": pd.date_range(
            "2026-01-01",
            periods=3,
            tz="UTC"
        )
    })

    cleaned, _ = normalize_columns(df)

    pd.testing.assert_series_equal(
        cleaned["order_date"],
        df["Order Date"],
        check_names=False
    )


def test_single_row_single_column():

    df = pd.DataFrame({
        "Total Sales": [100]
    })

    cleaned, mapping = normalize_columns(df)

    assert cleaned.shape == (1, 1)

    assert cleaned.loc[0, "total_sales"] == 100

    assert mapping == {
        "Total Sales": "total_sales"
    }


# ============================================================
# COLLISION DETECTION
# ============================================================

@pytest.mark.parametrize(
    "columns",
    [
        ["Order ID", "Order-ID"],
        ["Sales", "sales"],
        ["Total Sales", "total_sales"],
        ["Product.Name", "Product/Name"],
        ["HTTPStatusCode", "http_status_code"],
        ["Café", "Cafe\u0301"],
        ["Straße", "STRASSE"],
        ["Ｓａｌｅｓ", "Sales"],
        ["2026 Revenue", "col_2026_revenue"],
        ["Profit", "Profit (%)"],
    ]
)
def test_normalization_collision_rejected(
    columns
):

    df = pd.DataFrame(
        [[100, 200]],
        columns=columns
    )

    with pytest.raises(
        DataCleaningError,
        match="would create duplicate names"
    ):

        normalize_columns(df)


def test_multiple_collisions_detected():

    df = pd.DataFrame(
        [[1, 2, 3, 4]],
        columns=[
            "Sales",
            "sales",
            "Order ID",
            "Order-ID"
        ]
    )

    with pytest.raises(
        DataCleaningError
    ) as error:

        normalize_columns(df)

    message = str(error.value)

    assert "order_id" in message

    assert "sales" in message


def test_collision_does_not_modify_original():

    df = pd.DataFrame(
        [[100, 200]],
        columns=["Order ID", "Order-ID"]
    )

    original = df.copy(deep=True)

    with pytest.raises(DataCleaningError):

        normalize_columns(df)

    pd.testing.assert_frame_equal(
        df,
        original
    )


def test_invalid_name_does_not_modify_original():

    df = pd.DataFrame(
        [[100, 200]],
        columns=["Total Sales", "!!!"]
    )

    original = df.copy(deep=True)

    with pytest.raises(DataCleaningError):

        normalize_columns(df)

    pd.testing.assert_frame_equal(
        df,
        original
    )


# ============================================================
# IDEMPOTENCY AND DETERMINISM
# ============================================================

@pytest.mark.parametrize(
    "name",
    [
        "Order ID",
        "HTTPStatusCode",
        "2026 Revenue",
        "Total Sales",
        "Product___Name",
        "एकूण विक्री",
        "Café Name",
        "Straße",
        "Ｃｕｓｔｏｍｅｒ",
        "sales",
    ]
)
def test_column_normalization_idempotency(name):

    first = normalize_column_name(name)

    second = normalize_column_name(first)

    assert first == second


def test_dataframe_normalization_idempotency(
    sample_dataframe
):

    first, _ = normalize_columns(
        sample_dataframe
    )

    second, mapping = normalize_columns(first)

    pd.testing.assert_frame_equal(
        first,
        second
    )

    assert all(
        original == normalized
        for original, normalized
        in mapping.items()
    )


def test_deterministic_normalization(
    sample_dataframe
):

    first, first_mapping = normalize_columns(
        sample_dataframe
    )

    second, second_mapping = normalize_columns(
        sample_dataframe
    )

    pd.testing.assert_frame_equal(
        first,
        second
    )

    assert first_mapping == second_mapping


def test_already_normalized_dataframe():

    df = pd.DataFrame({
        "order_id": [1, 2],
        "total_sales": [100, 200]
    })

    cleaned, mapping = normalize_columns(df)

    pd.testing.assert_frame_equal(
        cleaned,
        df
    )

    assert mapping == {
        "order_id": "order_id",
        "total_sales": "total_sales"
    }


# ============================================================
# DATASET INTEGRATION TESTS
# ============================================================

def test_sample_sales_dataset_normalization():

    df = load_dataset(
        SAMPLE_DATA_DIR / "sample_sales.csv"
    )

    cleaned, mapping = normalize_columns(df)

    assert cleaned.shape == (10, 9)

    assert len(mapping) == 9

    assert cleaned.columns.tolist() == [
        "order_id",
        "order_date",
        "product",
        "category",
        "region",
        "quantity",
        "unit_price",
        "sales",
        "profit"
    ]


def test_sample_sales_numerical_accuracy():

    df = load_dataset(
        SAMPLE_DATA_DIR / "sample_sales.csv"
    )

    cleaned, _ = normalize_columns(df)

    assert cleaned["sales"].sum() == 258000

    assert cleaned["profit"].sum() == 33600

    assert cleaned["quantity"].sum() == 36


def test_sample_sales_original_preserved():

    df = load_dataset(
        SAMPLE_DATA_DIR / "sample_sales.csv"
    )

    original = df.copy(deep=True)

    normalize_columns(df)

    pd.testing.assert_frame_equal(
        df,
        original
    )


def test_dirty_sales_dataset_normalization():

    df = load_dataset(
        SAMPLE_DATA_DIR / "dirty_sales.csv"
    )

    cleaned, _ = normalize_columns(df)

    assert cleaned.shape == (8, 8)

    assert cleaned.columns.tolist() == [
        "order_id",
        "product",
        "category",
        "region",
        "sales",
        "profit",
        "status",
        "discount"
    ]


def test_dirty_sales_missing_values_preserved():

    df = load_dataset(
        SAMPLE_DATA_DIR / "dirty_sales.csv"
    )

    cleaned, _ = normalize_columns(df)

    assert int(cleaned.isna().sum().sum()) == 12

    assert (
        cleaned.isna().sum().sum()
        == df.isna().sum().sum()
    )


def test_dirty_sales_duplicate_rows_preserved():

    df = load_dataset(
        SAMPLE_DATA_DIR / "dirty_sales.csv"
    )

    cleaned, _ = normalize_columns(df)

    assert int(cleaned.duplicated().sum()) == 1


def test_dirty_sales_original_preserved():

    df = load_dataset(
        SAMPLE_DATA_DIR / "dirty_sales.csv"
    )

    original = df.copy(deep=True)

    normalize_columns(df)

    pd.testing.assert_frame_equal(
        df,
        original
    )
