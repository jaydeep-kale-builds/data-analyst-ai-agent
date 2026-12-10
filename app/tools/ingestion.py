import os
from pathlib import Path
from time import perf_counter
from typing import Any
from zipfile import BadZipFile

import pandas as pd
from openpyxl.utils.exceptions import InvalidFileException

from app.utils.logger import get_logger


logger = get_logger(__name__)

SUPPORTED_FORMATS = {".csv", ".xlsx"}

DEFAULT_MAX_FILE_SIZE_MB = 100


class DataIngestionError(Exception):
    """Raised when a dataset cannot be loaded or validated."""


def validate_file(file_path: str | Path) -> Path:
    """
    Validate the existence, format and size of a dataset file.

    Args:
        file_path: Path to the dataset.

    Returns:
        Validated absolute file path.

    Raises:
        FileNotFoundError: If the file does not exist.
        DataIngestionError: If file validation fails.
    """

    path = Path(file_path).expanduser().resolve()

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset file does not exist: {path}"
        )

    if not path.is_file():
        raise DataIngestionError(
            "The provided path is not a file."
        )

    extension = path.suffix.lower()

    if extension not in SUPPORTED_FORMATS:
        raise DataIngestionError(
            f"Unsupported file format: {extension}. "
            f"Supported formats: {sorted(SUPPORTED_FORMATS)}"
        )

    file_size = path.stat().st_size

    if file_size == 0:
        raise DataIngestionError(
            "The dataset file is empty."
        )

    try:
        max_size_mb = int(
            os.getenv(
                "MAX_FILE_SIZE_MB",
                str(DEFAULT_MAX_FILE_SIZE_MB)
            )
        )
    except ValueError as exc:
        raise DataIngestionError(
            "MAX_FILE_SIZE_MB must be a positive integer."
        ) from exc

    if max_size_mb <= 0:
        raise DataIngestionError(
            "MAX_FILE_SIZE_MB must be greater than zero."
        )

    max_size_bytes = max_size_mb * 1024 * 1024

    if file_size > max_size_bytes:
        raise DataIngestionError(
            f"Dataset exceeds the {max_size_mb} MiB size limit."
        )

    return path


def load_dataset(
    file_path: str | Path,
    *,
    encoding: str = "utf-8-sig",
    sheet_name: str | int = 0
) -> pd.DataFrame:
    """
    Load and validate a CSV or XLSX dataset.

    Args:
        file_path: Path to the dataset.
        encoding: Character encoding for CSV files.
        sheet_name: Excel sheet name or zero-based index.

    Returns:
        Loaded Pandas DataFrame.

    Raises:
        FileNotFoundError: If the file does not exist.
        DataIngestionError: If ingestion fails.
    """

    start_time = perf_counter()

    logger.info("Dataset ingestion started")

    try:
        path = validate_file(file_path)

        extension = path.suffix.lower()

        logger.info(
            "Validated dataset format: %s",
            extension
        )

        if extension == ".csv":
            df = pd.read_csv(
                path,
                encoding=encoding,
                on_bad_lines="error"
            )

        elif extension == ".xlsx":
            df = pd.read_excel(
                path,
                sheet_name=sheet_name,
                engine="openpyxl"
            )

        else:
            raise DataIngestionError(
                f"No reader available for {extension}"
            )

        if not isinstance(df, pd.DataFrame):
            raise DataIngestionError(
                "Expected a single DataFrame."
            )

        if df.empty:
            raise DataIngestionError(
                "The dataset contains no usable rows or columns."
            )

        elapsed_time = perf_counter() - start_time

        logger.info(
            "Dataset loaded successfully | "
            "Rows: %d | Columns: %d | Time: %.4f seconds",
            df.shape[0],
            df.shape[1],
            elapsed_time
        )

        return df

    except FileNotFoundError:
        logger.error("Dataset file not found")
        raise

    except DataIngestionError:
        logger.error("Dataset validation failed")
        raise

    except pd.errors.EmptyDataError as exc:
        logger.error("Dataset contains no readable data")

        raise DataIngestionError(
            "The dataset contains no readable data."
        ) from exc

    except pd.errors.ParserError as exc:
        logger.error("Dataset parsing failed")

        raise DataIngestionError(
            "The dataset contains malformed CSV records."
        ) from exc

    except UnicodeDecodeError as exc:
        logger.error("Dataset encoding error")

        raise DataIngestionError(
            f"Unable to decode the dataset using {encoding}."
        ) from exc

    except (
        BadZipFile,
        InvalidFileException,
        OSError,
        ValueError,
        LookupError
    ) as exc:
        logger.error(
            "Dataset ingestion failed: %s",
            type(exc).__name__
        )

        raise DataIngestionError(
            "Unable to read the dataset. "
            "Check its format, encoding, sheet and permissions."
        ) from exc


def get_dataset_metadata(
    df: pd.DataFrame
) -> dict[str, Any]:
    """
    Extract basic structural metadata from a dataset.

    Args:
        df: Loaded Pandas DataFrame.

    Returns:
        Dictionary containing dataset metadata.
    """

    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "column_names": df.columns.tolist(),
        "data_types": {
            str(column): str(dtype)
            for column, dtype in df.dtypes.items()
        },
        "memory_usage_bytes": int(
            df.memory_usage(deep=True).sum()
        )
    }