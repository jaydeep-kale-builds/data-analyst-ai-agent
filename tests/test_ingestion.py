from pathlib import Path

import pandas as pd
import pytest

from app.tools.ingestion import (
    DataIngestionError,
    validate_file,
    load_dataset,
    get_dataset_metadata,
)


# ==================================================
# TEST FIXTURES
# ==================================================

@pytest.fixture(autouse=True)
def configure_test_environment(monkeypatch):
    """Use a predictable file-size limit for every test."""
    monkeypatch.setenv("MAX_FILE_SIZE_MB", "100")


@pytest.fixture
def sample_dataframe():
    """Create a small, deterministic test dataset."""

    return pd.DataFrame({
        "Product": ["Laptop", "Mouse", "Keyboard"],
        "Quantity": [2, 5, 3],
        "Sales": [100000, 2500, 4500],
        "Profit": [12000, 500, 900]
    })


@pytest.fixture
def csv_file(tmp_path, sample_dataframe):
    """Create a temporary valid CSV file."""

    file_path = tmp_path / "sample.csv"

    sample_dataframe.to_csv(
        file_path,
        index=False
    )

    return file_path


@pytest.fixture
def excel_file(tmp_path, sample_dataframe):
    """Create a temporary Excel workbook."""

    file_path = tmp_path / "sample.xlsx"

    with pd.ExcelWriter(
        file_path,
        engine="openpyxl"
    ) as writer:

        sample_dataframe.to_excel(
            writer,
            sheet_name="Sales",
            index=False
        )

        pd.DataFrame({
            "Product": ["Laptop", "Mouse"],
            "Stock": [20, 100]
        }).to_excel(
            writer,
            sheet_name="Inventory",
            index=False
        )

    return file_path


# ==================================================
# FILE VALIDATION TESTS
# ==================================================

def test_validate_valid_file(csv_file):
    """A valid file should return an absolute path."""

    result = validate_file(csv_file)

    assert isinstance(result, Path)
    assert result.is_absolute()
    assert result.exists()
    assert result == csv_file.resolve()


def test_missing_file(tmp_path):
    """Reject a nonexistent dataset."""

    file_path = tmp_path / "missing.csv"

    with pytest.raises(FileNotFoundError):
        load_dataset(file_path)


def test_directory_instead_of_file(tmp_path):
    """Reject a directory passed as a dataset."""

    with pytest.raises(
        DataIngestionError,
        match="not a file"
    ):
        load_dataset(tmp_path)


def test_unsupported_file_format(tmp_path):
    """Reject unsupported file extensions."""

    file_path = tmp_path / "sample.txt"

    file_path.write_text(
        "Product,Sales\nLaptop,50000",
        encoding="utf-8"
    )

    with pytest.raises(
        DataIngestionError,
        match="Unsupported file format"
    ):
        load_dataset(file_path)


def test_empty_file(tmp_path):
    """Reject a zero-byte CSV file."""

    file_path = tmp_path / "empty.csv"

    file_path.touch()

    with pytest.raises(
        DataIngestionError,
        match="file is empty"
    ):
        load_dataset(file_path)


def test_uppercase_extension(
    tmp_path,
    sample_dataframe
):
    """Accept supported uppercase file extensions."""

    file_path = tmp_path / "SALES.CSV"

    sample_dataframe.to_csv(
        file_path,
        index=False
    )

    result = load_dataset(file_path)

    assert result.shape == (3, 4)


def test_file_size_limit(tmp_path, monkeypatch):
    """Reject a file larger than the configured limit."""

    monkeypatch.setenv("MAX_FILE_SIZE_MB", "1")

    file_path = tmp_path / "large.csv"

    with file_path.open("wb") as file:
        file.truncate((1024 * 1024) + 1)

    with pytest.raises(
        DataIngestionError,
        match="size limit"
    ):
        load_dataset(file_path)


def test_exact_file_size_limit(
    tmp_path,
    monkeypatch
):
    """Accept a file exactly at the size limit."""

    monkeypatch.setenv("MAX_FILE_SIZE_MB", "1")

    file_path = tmp_path / "boundary.csv"

    with file_path.open("wb") as file:
        file.truncate(1024 * 1024)

    result = validate_file(file_path)

    assert result == file_path.resolve()


@pytest.mark.parametrize(
    "invalid_limit",
    ["0", "-1", "invalid"]
)
def test_invalid_size_configuration(
    csv_file,
    monkeypatch,
    invalid_limit
):
    """Reject invalid file-size configurations."""

    monkeypatch.setenv(
        "MAX_FILE_SIZE_MB",
        invalid_limit
    )

    with pytest.raises(DataIngestionError):
        load_dataset(csv_file)


# ==================================================
# CSV INGESTION TESTS
# ==================================================

def test_load_valid_csv(
    csv_file,
    sample_dataframe
):
    """Load a CSV without changing its data."""

    result = load_dataset(csv_file)

    assert isinstance(result, pd.DataFrame)

    pd.testing.assert_frame_equal(
        result,
        sample_dataframe
    )


def test_header_only_csv(tmp_path):
    """Reject a CSV containing headers but no records."""

    file_path = tmp_path / "header_only.csv"

    file_path.write_text(
        "Product,Sales,Profit\n",
        encoding="utf-8"
    )

    with pytest.raises(
        DataIngestionError,
        match="no usable rows"
    ):
        load_dataset(file_path)


def test_whitespace_only_csv(tmp_path):
    """Reject a file containing only whitespace."""

    file_path = tmp_path / "whitespace.csv"

    file_path.write_text(
        "   \n\n   ",
        encoding="utf-8"
    )

    with pytest.raises(DataIngestionError):
        load_dataset(file_path)


def test_malformed_csv(tmp_path):
    """Reject CSV records with inconsistent fields."""

    file_path = tmp_path / "malformed.csv"

    file_path.write_text(
        "Product,Sales\n"
        "Laptop,50000\n"
        "Mouse,2500,unexpected\n",
        encoding="utf-8"
    )

    with pytest.raises(
        DataIngestionError,
        match="malformed CSV"
    ):
        load_dataset(file_path)


def test_invalid_encoding(tmp_path):
    """Reject a CSV that cannot be decoded."""

    file_path = tmp_path / "invalid_encoding.csv"

    file_path.write_bytes(
        b"Product,Sales\n\xff,50000\n"
    )

    with pytest.raises(
        DataIngestionError,
        match="Unable to decode"
    ):
        load_dataset(file_path)


def test_explicit_encoding(tmp_path):
    """Support an explicitly selected encoding."""

    file_path = tmp_path / "legacy.csv"

    file_path.write_text(
        "Product,Sales\nCafé,500\n",
        encoding="cp1252"
    )

    result = load_dataset(
        file_path,
        encoding="cp1252"
    )

    assert result.loc[0, "Product"] == "Café"
    assert result.loc[0, "Sales"] == 500


def test_utf8_bom_csv(
    tmp_path,
    sample_dataframe
):
    """Support UTF-8 CSV files containing a BOM."""

    file_path = tmp_path / "bom.csv"

    sample_dataframe.to_csv(
        file_path,
        index=False,
        encoding="utf-8-sig"
    )

    result = load_dataset(file_path)

    pd.testing.assert_frame_equal(
        result,
        sample_dataframe
    )


# ==================================================
# EXCEL INGESTION TESTS
# ==================================================

def test_load_valid_excel(
    excel_file,
    sample_dataframe
):
    """Load the first Excel worksheet."""

    result = load_dataset(excel_file)

    pd.testing.assert_frame_equal(
        result,
        sample_dataframe
    )


def test_excel_sheet_by_name(excel_file):
    """Load an Excel worksheet by its name."""

    result = load_dataset(
        excel_file,
        sheet_name="Inventory"
    )

    assert result.shape == (2, 2)
    assert result.columns.tolist() == [
        "Product",
        "Stock"
    ]

    assert result["Stock"].sum() == 120


def test_excel_sheet_by_index(excel_file):
    """Load an Excel worksheet by its index."""

    result = load_dataset(
        excel_file,
        sheet_name=1
    )

    assert result.shape == (2, 2)
    assert result["Stock"].sum() == 120


def test_invalid_excel_sheet(excel_file):
    """Reject a nonexistent Excel worksheet."""

    with pytest.raises(DataIngestionError):
        load_dataset(
            excel_file,
            sheet_name="MissingSheet"
        )


def test_corrupted_excel(tmp_path):
    """Reject a file that is not a valid workbook."""

    file_path = tmp_path / "corrupted.xlsx"

    file_path.write_text(
        "This is not an Excel workbook.",
        encoding="utf-8"
    )

    with pytest.raises(DataIngestionError):
        load_dataset(file_path)


# ==================================================
# METADATA TESTS
# ==================================================

def test_dataset_metadata(csv_file):
    """Verify structural metadata accuracy."""

    df = load_dataset(csv_file)

    metadata = get_dataset_metadata(df)

    assert metadata["rows"] == 3
    assert metadata["columns"] == 4

    assert metadata["column_names"] == [
        "Product",
        "Quantity",
        "Sales",
        "Profit"
    ]

    assert metadata["data_types"] == {
        str(column): str(dtype)
        for column, dtype in df.dtypes.items()
    }

    assert metadata["memory_usage_bytes"] > 0


# ==================================================
# NUMERICAL ACCURACY TESTS
# ==================================================

def test_numerical_accuracy(csv_file):
    """Verify that ingestion preserves numeric values."""

    df = load_dataset(csv_file)

    assert df["Sales"].sum() == 107000
    assert df["Profit"].sum() == 13400
    assert df["Quantity"].sum() == 10


def test_csv_excel_consistency(
    csv_file,
    excel_file
):
    """Verify equivalent CSV and Excel results."""

    csv_df = load_dataset(csv_file)

    excel_df = load_dataset(
        excel_file,
        sheet_name="Sales"
    )

    pd.testing.assert_frame_equal(
        csv_df,
        excel_df
    )


def test_project_sample_dataset():
    """Regression test using the project dataset."""

    base_dir = Path(__file__).resolve().parents[1]

    file_path = (
        base_dir
        / "data"
        / "samples"
        / "sample_sales.csv"
    )

    df = load_dataset(file_path)

    assert df.shape == (10, 9)
    assert df["Sales"].sum() == 258000
    assert df["Profit"].sum() == 33600
    assert df["Quantity"].sum() == 36

    profit_margin = (
        df["Profit"].sum()
        / df["Sales"].sum()
    ) * 100

    assert profit_margin == pytest.approx(
        13.023255813953488
    )