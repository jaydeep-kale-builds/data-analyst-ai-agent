
"""
Data Cleaning Engine.

Provides deterministic and non-destructive
data cleaning operations.
"""
import math
import statistics

import numpy as np

from pandas.api.types import (
    is_bool_dtype,
    is_complex_dtype,
    is_numeric_dtype,
    is_integer_dtype,
)

from app.schemas.cleaning import (
    FillMissingOperation,
    DropMissingOperation,
)
from app.schemas.cleaning import RemoveDuplicatesOperation
import re
import unicodedata

from collections import Counter

import pandas as pd

from app.utils.logger import get_logger


logger = get_logger(__name__)


class DataCleaningError(Exception):
    """Raised when a cleaning operation cannot be completed."""


def validate_cleaning_dataframe(
    df: pd.DataFrame
) -> None:
    """Validate a DataFrame before cleaning."""

    if not isinstance(df, pd.DataFrame):
        raise DataCleaningError(
            "Input must be a Pandas DataFrame."
        )

    if df.empty:
        raise DataCleaningError(
            "Cannot clean an empty dataset."
        )

    if isinstance(df.columns, pd.MultiIndex):
        raise DataCleaningError(
            "MultiIndex columns are not supported."
        )

    if not df.columns.is_unique:
        raise DataCleaningError(
            "Dataset contains duplicate column names."
        )

    if not all(
        isinstance(column, str)
        for column in df.columns
    ):
        raise DataCleaningError(
            "All column names must be strings."
        )


def normalize_column_name(name: str) -> str:
    """Convert a column name into standardized snake_case."""

    if not isinstance(name, str):
        raise DataCleaningError(
            "Column name must be a string."
        )

    if not name.strip():
        raise DataCleaningError(
            "Column name cannot be blank."
        )

    # Normalize equivalent Unicode representations.
    normalized = unicodedata.normalize(
        "NFKC",
        name
    ).strip()

    # HTTPStatusCode -> HTTP_StatusCode
    normalized = re.sub(
        r"([A-Z]+)([A-Z][a-z])",
        r"\1_\2",
        normalized
    )

    # OrderDate -> Order_Date
    normalized = re.sub(
        r"([a-z0-9])([A-Z])",
        r"\1_\2",
        normalized
    )

    normalized = normalized.casefold()

    # Preserve Unicode letters, numbers and combining marks.
    normalized = "".join(
        character
        if (
            character.isalnum()
            or unicodedata.category(character).startswith("M")
        )
        else "_"
        for character in normalized
    )

    # Collapse repeated separators.
    normalized = re.sub(
        r"_+",
        "_",
        normalized
    ).strip("_")

    if not normalized or not any(
        character.isalnum()
        for character in normalized
    ):
        raise DataCleaningError(
            "Column name contains no usable characters."
        )

    # Avoid identifiers beginning with numbers.
    if not normalized[0].isalpha():
        normalized = f"col_{normalized}"

    return normalized


def normalize_columns(
    df: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, str]]:
    """
    Normalize all column names without modifying the input.

    Returns:
        A renamed DataFrame and a mapping of original
        column names to normalized column names.
    """

    validate_cleaning_dataframe(df)

    logger.info(
        "Column normalization started | Columns: %d",
        len(df.columns)
    )

    column_mapping = {
        column: normalize_column_name(column)
        for column in df.columns
    }

    name_counts = Counter(
        column_mapping.values()
    )

    collisions = sorted(
        name
        for name, count in name_counts.items()
        if count > 1
    )

    if collisions:
        logger.warning(
            "Column normalization rejected | Collisions: %d",
            len(collisions)
        )

        raise DataCleaningError(
            "Column normalization would create "
            f"duplicate names: {collisions}"
        )

    cleaned_df = df.copy(deep=True)

    cleaned_df.columns = pd.Index(
        list(column_mapping.values()),
        name=df.columns.name
    )

    renamed_count = sum(
        original != normalized
        for original, normalized
        in column_mapping.items()
    )

    logger.info(
        "Column normalization completed | Renamed: %d",
        renamed_count
    )

    return cleaned_df, column_mapping


# ============================================================
# MISSING VALUE TREATMENT
# ============================================================


def validate_target_column(
    df: pd.DataFrame,
    column: str
) -> None:
    """Ensure that the requested column exists."""

    if column not in df.columns:
        raise DataCleaningError(
            f"Column does not exist: {column!r}"
        )



def calculate_integer_replacement(
    observed: pd.Series,
    strategy: str
) -> int:
    """Calculate an exact integer mean or median."""

    count = len(observed)

    if count == 0:
        raise DataCleaningError(
            "Cannot calculate from an empty column."
        )

    if strategy == "mean":

        total = sum(int(value) for value in observed)

        replacement, remainder = divmod(total, count)

    elif strategy == "median":

        values = sorted(int(value) for value in observed)

        middle = count // 2

        if count % 2 == 1:
            return values[middle]

        replacement, remainder = divmod(
            values[middle - 1] + values[middle],
            2
        )

    else:
        raise DataCleaningError(
            f"Unsupported numerical strategy: {strategy}"
        )

    if remainder != 0:
        raise DataCleaningError(
            "Fractional replacement would change "
            "the integer column data type."
        )

    return replacement


def calculate_float_replacement(
    observed: pd.Series,
    strategy: str
) -> float:
    """Calculate a finite floating-point mean or median."""

    values = observed.to_numpy(dtype="float64")

    if not np.isfinite(values).all():
        raise DataCleaningError(
            "Numerical column contains non-finite "
            "values. Handle infinity before imputation."
        )

    if strategy == "mean":

        replacement = statistics.mean(
            float(value) for value in values
        )

    elif strategy == "median":

        sorted_values = np.sort(values)

        count = len(sorted_values)
        middle = count // 2

        if count % 2 == 1:

            replacement = float(
                sorted_values[middle]
            )

        else:

            replacement = statistics.mean([
                float(sorted_values[middle - 1]),
                float(sorted_values[middle]),
            ])

    else:
        raise DataCleaningError(
            f"Unsupported numerical strategy: {strategy}"
        )

    if not math.isfinite(replacement):
        raise DataCleaningError(
            "Calculated replacement is not finite."
        )

    return replacement


def calculate_fill_value(
    series: pd.Series,
    operation: FillMissingOperation
):
    """
    Calculate a replacement value using an explicitly
    selected missing value treatment strategy.
    """

    strategy = operation.strategy

    if strategy == "constant":
        return operation.value

    observed = series.dropna()

    if observed.empty:
        raise DataCleaningError(
            "Cannot calculate a replacement from "
            "an entirely missing column."
        )

    if strategy in ("mean", "median"):

        if (
            not is_numeric_dtype(series.dtype)
            or is_bool_dtype(series.dtype)
            or is_complex_dtype(series.dtype)
        ):
            raise DataCleaningError(
                f"{strategy.capitalize()} imputation "
                "requires a real numerical column."
            )

        try:

            if is_integer_dtype(series.dtype):

                return calculate_integer_replacement(
                    observed,
                    strategy
                )

            return calculate_float_replacement(
                observed,
                strategy
            )

        except (
            TypeError,
            ValueError,
            OverflowError,
            RuntimeWarning
        ) as error:

            raise DataCleaningError(
                "Unable to calculate numerical replacement."
            ) from error


    if strategy == "mode":

        try:
            modes = observed.mode()

        except (TypeError, ValueError) as error:

            raise DataCleaningError(
                "Unable to calculate column mode."
            ) from error

        if modes.empty:
            raise DataCleaningError(
                "No mode is available for this column."
            )

        if len(modes) != 1:
            raise DataCleaningError(
                "Mode imputation is ambiguous because "
                "multiple values share the highest frequency."
            )

        return modes.iloc[0]

    raise DataCleaningError(
        f"Unsupported missing value strategy: {strategy}"
    )


def validate_fill_value(
    series: pd.Series,
    value
) -> None:
    """Validate replacement compatibility."""

    if not pd.api.types.is_scalar(value):
        raise DataCleaningError(
            "Replacement must be a scalar value."
        )

    if pd.isna(value):
        raise DataCleaningError(
            "Replacement cannot be a missing value."
        )

    if isinstance(value, (float, np.floating)):

        if not math.isfinite(float(value)):
            raise DataCleaningError(
                "Replacement must be finite."
            )

    if is_bool_dtype(series.dtype):

        if not isinstance(value, (bool, np.bool_)):
            raise DataCleaningError(
                "Boolean columns require a boolean replacement."
            )

    elif is_numeric_dtype(series.dtype):

        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(
                value,
                (int, float, np.integer, np.floating)
            )
        ):
            raise DataCleaningError(
                "Numerical columns require a real "
                "numerical replacement."
            )

        if is_integer_dtype(series.dtype):

            if isinstance(value, (float, np.floating)):

                if not float(value).is_integer():
                    raise DataCleaningError(
                        "Fractional replacement would change "
                        "the integer column data type."
                    )

            dtype = getattr(
                series.dtype,
                "numpy_dtype",
                series.dtype
            )

            limits = np.iinfo(dtype)

            if not int(limits.min) <= int(value) <= int(limits.max):
                raise DataCleaningError(
                    "Replacement exceeds integer dtype limits."
                )


def prepare_storage_value(
    series: pd.Series,
    value
):
    """Validate and prepare a replacement for its target dtype."""

    validate_fill_value(series, value)

    if is_bool_dtype(series.dtype):
        return bool(value)

    if is_integer_dtype(series.dtype):
        return int(value)

    if not is_numeric_dtype(series.dtype):
        return value

    if is_complex_dtype(series.dtype):
        raise DataCleaningError(
            "Complex numerical columns are not supported."
        )

    try:
        dtype = np.dtype(
            getattr(
                series.dtype,
                "numpy_dtype",
                series.dtype
            )
        )

        if dtype.kind != "f" or dtype.itemsize > 8:
            raise DataCleaningError(
                "Unsupported numerical storage dtype."
            )

        numeric_value = float(value)

        if not math.isfinite(numeric_value):
            raise DataCleaningError(
                "Replacement must be finite."
            )

        limits = np.finfo(dtype)

        if abs(numeric_value) > float(limits.max):
            raise DataCleaningError(
                "Replacement exceeds floating-point dtype limits."
            )

        with np.errstate(
            over="raise",
            invalid="raise",
            under="ignore"
        ):
            stored_value = dtype.type(value).item()

    except (
        TypeError,
        ValueError,
        OverflowError,
        FloatingPointError,
        RuntimeWarning
    ) as error:
        raise DataCleaningError(
            "Replacement cannot be safely represented "
            "in the target numerical dtype."
        ) from error

    if not math.isfinite(stored_value):
        raise DataCleaningError(
            "Stored replacement must be finite."
        )

    if isinstance(value, (int, np.integer)):
        if stored_value != int(value):
            raise DataCleaningError(
                "Replacement would cause integer precision loss."
            )

    if numeric_value != 0 and stored_value == 0:
        raise DataCleaningError(
            "Replacement would underflow to zero."
        )

    return stored_value


def serialize_replacement(value):
    """Convert supported replacements to JSON-safe scalars."""

    if isinstance(value, (pd.Timestamp, pd.Timedelta)):
        return value.isoformat()

    if isinstance(value, np.generic):
        value = value.item()

    if isinstance(value, bool):
        return value

    if isinstance(value, int):
        return value

    if isinstance(value, float):

        if not math.isfinite(value):
            raise DataCleaningError(
                "Audit replacement must be finite."
            )

        return value

    if isinstance(value, str):
        return value

    raise DataCleaningError(
        "Unsupported replacement type for audit serialization."
    )


def validate_stored_replacement(
    original: pd.Series,
    filled: pd.Series,
    expected
):
    """Validate the type and value of every inserted replacement."""

    if len(original) != len(filled):
        raise DataCleaningError(
            "Stored replacement validation requires equal lengths."
        )

    missing_mask = original.isna().to_numpy(dtype=bool)

    inserted = filled.iloc[missing_mask]

    if inserted.empty:
        raise DataCleaningError(
            "No inserted replacement values found."
        )

    if bool(inserted.isna().any()):
        raise DataCleaningError(
            "Inserted replacement values are inconsistent: "
            "missing values remain."
        )

    expected_value = serialize_replacement(expected)

    def scalar_kind(value):
        """Preserve semantic scalar types before serialization."""

        if isinstance(value, (pd.Timestamp, np.datetime64)):
            return "datetime"

        if isinstance(value, (pd.Timedelta, np.timedelta64)):
            return "timedelta"

        if isinstance(value, (bool, np.bool_)):
            return "boolean"

        if isinstance(value, (int, np.integer)):
            return "integer"

        if isinstance(value, (float, np.floating)):
            return "float"

        if isinstance(value, str):
            return "string"

        return type(value)

    expected_kind = scalar_kind(expected)

    for position, value in enumerate(inserted):

        actual = serialize_replacement(value)

        if (
            scalar_kind(value) != expected_kind
            or type(actual) is not type(expected_value)
        ):
            if position == 0:
                raise DataCleaningError(
                    "Stored replacement type differs "
                    "from expected type."
                )

            raise DataCleaningError(
                "Inserted replacement values are inconsistent: "
                "replacement type mismatch."
            )

        if actual != expected_value:

            if position == 0:
                raise DataCleaningError(
                    "Stored replacement differs "
                    "from expected value."
                )

            raise DataCleaningError(
                "Inserted replacement values are inconsistent."
            )

    return serialize_replacement(inserted.iloc[0])


def fill_missing_values(
    df: pd.DataFrame,
    operation: FillMissingOperation
) -> tuple[pd.DataFrame, dict]:
    """Fill missing values without modifying the source dataset."""

    validate_cleaning_dataframe(df)

    if not isinstance(operation, FillMissingOperation):
        raise DataCleaningError(
            "Expected a FillMissingOperation instance."
        )

    column = operation.column

    validate_target_column(df, column)

    series = df[column]

    missing_before = int(series.isna().sum())

    logger.info(
        "Missing value treatment started | Strategy: %s "
        "| Missing values: %d",
        operation.strategy,
        missing_before
    )

    metadata = {
        "operation": "fill_missing",
        "column": column,
        "strategy": operation.strategy,
        "rows_before": len(df),
        "rows_after": len(df),
        "missing_before": missing_before,
        "missing_after": missing_before,
        "values_filled": 0,
        "replacement_value": None,
        "requested_replacement_value": None,
        "dtype_before": str(series.dtype),
        "dtype_after": str(series.dtype),
        "status": "no_change",
    }

    if missing_before == 0:

        logger.info(
            "Missing value treatment skipped | "
            "No missing values"
        )

        return df.copy(deep=True), metadata

    replacement = calculate_fill_value(
        series,
        operation
    )

    storage_value = prepare_storage_value(
        series,
        replacement
    )

    requested_replacement = serialize_replacement(
        replacement
    )

    try:

        filled_series = series.fillna(storage_value)

    except (
        TypeError,
        ValueError,
        OverflowError,
        FloatingPointError,
        RuntimeWarning
    ) as error:

        raise DataCleaningError(
            "Replacement is incompatible with the "
            "target column data type."
        ) from error

    if filled_series.dtype != series.dtype:
        raise DataCleaningError(
            "Imputation would change the column data type."
        )

    missing_after = int(filled_series.isna().sum())

    if missing_after != 0:
        raise DataCleaningError(
            "Missing value treatment did not fill "
            "all targeted missing values."
        )

    observed_mask = series.notna()

    if not filled_series[observed_mask].equals(
        series[observed_mask]
    ):
        raise DataCleaningError(
            "Imputation unexpectedly modified "
            "existing observations."
        )

    actual_replacement = validate_stored_replacement(
        series,
        filled_series,
        storage_value
    )

    cleaned_df = df.copy(deep=True)

    cleaned_df[column] = filled_series

    metadata.update({
        "missing_after": missing_after,
        "values_filled": missing_before - missing_after,
        "replacement_value": actual_replacement,
        "requested_replacement_value": requested_replacement,
        "dtype_after": str(cleaned_df[column].dtype),
        "status": "completed",
    })

    logger.info(
        "Missing value treatment completed | "
        "Values filled: %d",
        metadata["values_filled"]
    )

    return cleaned_df, metadata


# ============================================================
# MISSING ROW REMOVAL
# ============================================================


def drop_missing_rows(
    df: pd.DataFrame,
    operation: DropMissingOperation
) -> tuple[pd.DataFrame, dict]:
    """Remove rows with missing values without modifying the source."""

    validate_cleaning_dataframe(df)

    if not isinstance(operation, DropMissingOperation):
        raise DataCleaningError(
            "Expected a DropMissingOperation instance."
        )

    subset = list(operation.subset)
    how = operation.how

    if not subset:
        raise DataCleaningError(
            "At least one target column is required."
        )

    if len(subset) != len(set(subset)):
        raise DataCleaningError(
            "Duplicate target columns are not allowed."
        )

    if how not in ("any", "all"):
        raise DataCleaningError(
            f"Unsupported removal strategy: {how!r}"
        )

    for column in subset:
        validate_target_column(df, column)

    rows_before = len(df)

    logger.info(
        "Missing row removal started | "
        "Strategy: %s | Target columns: %d | Rows: %d",
        how,
        len(subset),
        rows_before
    )

    missing_mask = df.loc[:, subset].isna()

    if how == "any":
        removal_mask = missing_mask.any(axis=1)
    else:
        removal_mask = missing_mask.all(axis=1)

    rows_removed = int(removal_mask.sum())
    rows_after = rows_before - rows_removed

    if rows_after == 0:
        logger.warning(
            "Missing row removal rejected | "
            "Operation would remove all %d rows",
            rows_before
        )

        raise DataCleaningError(
            "Missing row removal would remove every row."
        )

    missing_before = int(
        missing_mask.to_numpy().sum()
    )

    metadata = {
        "operation": "drop_missing",
        "subset": subset,
        "how": how,
        "rows_before": rows_before,
        "rows_after": rows_after,
        "rows_removed": rows_removed,
        "removal_percentage": round(
            rows_removed / rows_before * 100,
            2
        ),
        "missing_before": missing_before,
        "missing_after": missing_before,
        "status": "no_change",
    }

    if rows_removed == 0:
        logger.info(
            "Missing row removal skipped | No matching rows"
        )

        return df.copy(deep=True), metadata

    keep_mask = ~removal_mask.to_numpy(dtype=bool)

    cleaned_df = df.iloc[keep_mask].copy(deep=True)

    if len(cleaned_df) != rows_after:
        raise DataCleaningError(
            "Unexpected row count after missing row removal."
        )

    if not cleaned_df.dtypes.equals(df.dtypes):
        raise DataCleaningError(
            "Missing row removal changed column data types."
        )

    missing_after = int(
        cleaned_df.loc[:, subset]
        .isna()
        .to_numpy()
        .sum()
    )

    metadata.update({
        "missing_after": missing_after,
        "status": "completed",
    })

    logger.info(
        "Missing row removal completed | "
        "Rows removed: %d | Rows retained: %d",
        rows_removed,
        rows_after
    )

    return cleaned_df, metadata


# ==========================================================
# DUPLICATE DETECTION AND REMOVAL VALIDATION
# ==========================================================


def get_duplicate_scalar_kind(value) -> str:
    """Classify supported duplicate comparison scalar values."""

    if not pd.api.types.is_scalar(value):
        raise DataCleaningError(
            "Nested or non-scalar comparison values "
            "are not supported."
        )

    if pd.isna(value):
        return "missing"

    if isinstance(value, (pd.Timestamp, np.datetime64)):
        return "datetime"

    if isinstance(value, (pd.Timedelta, np.timedelta64)):
        return "timedelta"

    if isinstance(value, (bool, np.bool_)):
        return "boolean"

    if isinstance(value, (int, np.integer)):
        return "integer"

    if isinstance(value, (float, np.floating)):
        return "float"

    if isinstance(value, str):
        return "string"

    raise DataCleaningError(
        "Unsupported duplicate comparison scalar type: "
        f"{type(value).__name__}"
    )


def validate_duplicate_column(series: pd.Series) -> None:
    """Reject unsupported or mixed-type comparison columns."""

    if not isinstance(series, pd.Series):
        raise DataCleaningError(
            "Duplicate comparison column must be a Pandas Series."
        )

    observed_kinds = set()

    for value in series:

        try:
            kind = get_duplicate_scalar_kind(value)

        except DataCleaningError as error:

            raise DataCleaningError(
                f"Invalid duplicate comparison column "
                f"{series.name!r}: {error}"
            ) from error

        if kind == "missing":
            continue

        observed_kinds.add(kind)

        if len(observed_kinds) > 1:

            raise DataCleaningError(
                f"Duplicate comparison column "
                f"{series.name!r} contains incompatible "
                f"mixed scalar types: "
                f"{sorted(observed_kinds)}"
            )


def validate_duplicate_operation(
    df: pd.DataFrame,
    operation: RemoveDuplicatesOperation,
) -> tuple[list[str], str | bool]:
    """Validate duplicate operation and resolve Pandas parameters."""

    validate_cleaning_dataframe(df)

    if not isinstance(operation, RemoveDuplicatesOperation):
        raise DataCleaningError(
            "Expected a RemoveDuplicatesOperation instance."
        )

    if operation.keep not in ("first", "last", "none"):
        raise DataCleaningError(
            f"Unsupported duplicate retention strategy: "
            f"{operation.keep!r}"
        )

    if operation.subset is None:

        subset = list(df.columns)

    else:

        if not isinstance(operation.subset, tuple):
            raise DataCleaningError(
                "Duplicate comparison subset must be a tuple."
            )

        subset = list(operation.subset)

    if not subset:
        raise DataCleaningError(
            "At least one duplicate comparison column "
            "is required."
        )

    if any(
        not isinstance(column, str) or not column.strip()
        for column in subset
    ):
        raise DataCleaningError(
            "Duplicate comparison column names must be "
            "non-blank strings."
        )

    if len(subset) != len(set(subset)):
        raise DataCleaningError(
            "Duplicate comparison columns are not allowed."
        )

    for column in subset:

        validate_target_column(df, column)

        validate_duplicate_column(df[column])

    keep = (
        False
        if operation.keep == "none"
        else operation.keep
    )

    logger.info(
        "Duplicate operation validated | "
        "Comparison columns: %d | Keep: %s",
        len(subset),
        operation.keep,
    )

    return subset, keep


# ==========================================================
# NON-DESTRUCTIVE DUPLICATE DETECTION
# ==========================================================


def build_duplicate_masks(
    df: pd.DataFrame,
    subset: list[str],
    keep: str | bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build positional duplicate masks for validated inputs."""

    try:

        excess_mask = df.duplicated(
            subset=subset,
            keep="first",
        ).to_numpy(dtype=bool)

        member_mask = df.duplicated(
            subset=subset,
            keep=False,
        ).to_numpy(dtype=bool)

        if keep == "first":

            removal_mask = excess_mask.copy()

        elif keep is False:

            removal_mask = member_mask.copy()

        elif keep == "last":

            removal_mask = df.duplicated(
                subset=subset,
                keep="last",
            ).to_numpy(dtype=bool)

        else:

            raise DataCleaningError(
                "Unsupported duplicate retention strategy."
            )

    except (TypeError, ValueError, OverflowError) as error:

        raise DataCleaningError(
            "Unable to calculate duplicate comparison masks."
        ) from error

    masks = (
        excess_mask,
        member_mask,
        removal_mask,
    )

    for mask in masks:

        if mask.shape != (len(df),):

            raise DataCleaningError(
                "Unexpected duplicate mask dimensions."
            )

    if np.any(excess_mask & ~member_mask):

        raise DataCleaningError(
            "Excess duplicate rows must belong "
            "to duplicate groups."
        )

    if np.any(removal_mask & ~member_mask):

        raise DataCleaningError(
            "Removal mask contains non-duplicate rows."
        )

    excess_count = int(excess_mask.sum())
    member_count = int(member_mask.sum())
    removal_count = int(removal_mask.sum())

    if member_count < excess_count:

        raise DataCleaningError(
            "Invalid duplicate member count."
        )

    group_count = member_count - excess_count

    if (
        group_count > excess_count
        or (member_count > 0 and group_count == 0)
    ):

        raise DataCleaningError(
            "Invalid duplicate group statistics."
        )

    expected_removal_count = (
        member_count
        if keep is False
        else excess_count
    )

    if removal_count != expected_removal_count:

        raise DataCleaningError(
            "Duplicate removal count does not match "
            "the selected retention strategy."
        )

    return excess_mask, member_mask, removal_mask


def detect_duplicates(
    df: pd.DataFrame,
    operation: RemoveDuplicatesOperation,
) -> dict:
    """Detect duplicates and return a validated audit report."""

    start_ns = start_timer()

    subset, keep = validate_duplicate_operation(
        df,
        operation,
    )

    logger.info(
        "Duplicate detection started | "
        "Rows: %d | Comparison columns: %d",
        len(df),
        len(subset),
    )

    (
        excess_mask,
        member_mask,
        removal_mask,
    ) = build_duplicate_masks(
        df,
        subset,
        keep,
    )

    evidence = collect_duplicate_evidence(
        df,
        subset,
        operation.keep,
        excess_mask,
        member_mask,
        removal_mask,
    )

    duration_ms = elapsed_milliseconds(start_ns)

    audit = build_duplicate_detection_audit(
        df,
        operation,
        evidence,
        duration_ms,
    )

    return audit.model_dump(mode="json")


# ==========================================================
# SAFE DUPLICATE REMOVAL
# ==========================================================


def remove_duplicate_rows(
    df: pd.DataFrame,
    operation: RemoveDuplicatesOperation,
) -> tuple[pd.DataFrame, dict]:
    """Remove duplicate rows and return a validated audit."""

    start_ns = start_timer()

    subset, keep = validate_duplicate_operation(
        df,
        operation,
    )

    logger.info(
        "Duplicate removal started | "
        "Rows: %d | Comparison columns: %d | Keep: %s",
        len(df),
        len(subset),
        operation.keep,
    )

    (
        excess_mask,
        member_mask,
        removal_mask,
    ) = build_duplicate_masks(
        df,
        subset,
        keep,
    )

    evidence = collect_duplicate_evidence(
        df,
        subset,
        operation.keep,
        excess_mask,
        member_mask,
        removal_mask,
    )

    rows_removed = evidence["rows_removed"]
    rows_after = evidence["rows_after"]

    if rows_after == 0:
        logger.warning(
            "Duplicate removal rejected | "
            "Operation would remove every row"
        )

        raise DataCleaningError(
            "Duplicate removal would remove every row."
        )

    if rows_removed == 0:
        cleaned_df = df.copy(deep=True)

    else:
        cleaned_df = df.iloc[
            ~removal_mask
        ].copy(deep=True)

    validate_retained_dataframe(
        df,
        cleaned_df,
        removal_mask,
    )

    if len(cleaned_df) != rows_after:
        raise DataCleaningError(
            "Unexpected row count after duplicate removal."
        )

    if not cleaned_df.columns.identical(df.columns):
        raise DataCleaningError(
            "Duplicate removal changed column labels."
        )

    if not cleaned_df.dtypes.equals(df.dtypes):
        raise DataCleaningError(
            "Duplicate removal changed column data types."
        )

    expected_index = df.index[~removal_mask]

    if not cleaned_df.index.equals(expected_index):
        raise DataCleaningError(
            "Duplicate removal changed retained index labels."
        )

    if cleaned_df.index.names != df.index.names:
        raise DataCleaningError(
            "Duplicate removal changed index names."
        )

    try:
        remaining_duplicates = int(
            cleaned_df.duplicated(
                subset=subset,
                keep="first",
            ).sum()
        )

    except (
        TypeError,
        ValueError,
        OverflowError,
    ) as error:
        raise DataCleaningError(
            "Unable to verify remaining duplicate rows."
        ) from error

    if remaining_duplicates != 0:
        raise DataCleaningError(
            "Duplicate rows remain after removal."
        )

    duration_ms = elapsed_milliseconds(start_ns)

    audit = build_duplicate_removal_audit(
        df,
        cleaned_df,
        operation,
        evidence,
        duration_ms,
    )

    return cleaned_df, audit.model_dump(mode="json")


# ==========================================================
# DUPLICATE MASK INTEGRITY VALIDATION
# ==========================================================


def validate_boolean_mask(
    mask: np.ndarray,
    expected_length: int,
    name: str,
) -> None:
    """Validate the structure of a positional Boolean mask."""

    if not isinstance(mask, np.ndarray):
        raise DataCleaningError(
            f"{name} mask must be a NumPy array."
        )

    if mask.dtype != np.dtype(bool):
        raise DataCleaningError(
            f"{name} mask must have Boolean dtype."
        )

    if mask.ndim != 1:
        raise DataCleaningError(
            f"{name} mask must be one-dimensional."
        )

    if len(mask) != expected_length:
        raise DataCleaningError(
            f"{name} mask length does not match "
            "the dataset row count."
        )


def validate_duplicate_masks(
    df: pd.DataFrame,
    subset: list[str],
    keep: str,
    excess_mask: np.ndarray,
    member_mask: np.ndarray,
    removal_mask: np.ndarray,
) -> None:
    """Verify duplicate masks against the original dataset."""

    validate_cleaning_dataframe(df)

    if keep not in ("first", "last", "none"):
        raise DataCleaningError(
            "Unsupported duplicate retention policy."
        )

    if not subset:
        raise DataCleaningError(
            "Duplicate comparison columns cannot be empty."
        )

    if len(subset) != len(set(subset)):
        raise DataCleaningError(
            "Duplicate comparison columns must be unique."
        )

    for column in subset:
        validate_target_column(df, column)

    rows = len(df)

    logger.info(
        "Duplicate mask integrity validation started | "
        "Rows: %d | Keep: %s",
        rows,
        keep,
    )

    # 1. Structural validation

    for name, mask in (
        ("Excess", excess_mask),
        ("Membership", member_mask),
        ("Removal", removal_mask),
    ):
        validate_boolean_mask(
            mask,
            rows,
            name,
        )

    # 2. Mathematical consistency

    if np.any(excess_mask & ~member_mask):
        raise DataCleaningError(
            "Duplicate excess mask contains "
            "non-member rows."
        )

    if np.any(removal_mask & ~member_mask):
        raise DataCleaningError(
            "Removal mask contains unique rows."
        )

    excess_count = int(excess_mask.sum())
    member_count = int(member_mask.sum())
    group_count = member_count - excess_count
    removal_count = int(removal_mask.sum())

    if member_count > 0 and group_count <= 0:
        raise DataCleaningError(
            "Duplicate group count is inconsistent."
        )

    if member_count < 2 * group_count:
        raise DataCleaningError(
            "Duplicate membership count is inconsistent."
        )

    if keep == "none":

        if not np.array_equal(
            removal_mask,
            member_mask,
        ):
            raise DataCleaningError(
                "Remove-all mask must match "
                "the duplicate membership mask."
            )

    else:

        if removal_count != excess_count:
            raise DataCleaningError(
                "Removal count does not match "
                "the duplicate excess count."
            )

    if keep == "first":

        if not np.array_equal(
            removal_mask,
            excess_mask,
        ):
            raise DataCleaningError(
                "Keep-first removal mask must match "
                "the duplicate excess mask."
            )

    # 3. Independent expected mask calculation

    try:

        expected_excess = df.duplicated(
            subset=subset,
            keep="first",
        ).to_numpy(dtype=bool)

        expected_members = df.duplicated(
            subset=subset,
            keep=False,
        ).to_numpy(dtype=bool)

        if keep == "first":

            expected_removal = expected_excess

        elif keep == "last":

            expected_removal = df.duplicated(
                subset=subset,
                keep="last",
            ).to_numpy(dtype=bool)

        else:

            expected_removal = expected_members

    except (
        TypeError,
        ValueError,
        OverflowError,
        IndexError,
    ) as error:

        raise DataCleaningError(
            "Unable to independently verify "
            "duplicate masks."
        ) from error

    # 4. Exact positional comparison

    if not np.array_equal(
        excess_mask,
        expected_excess,
    ):
        raise DataCleaningError(
            "Duplicate excess mask differs from "
            "the independently calculated mask."
        )

    if not np.array_equal(
        member_mask,
        expected_members,
    ):
        raise DataCleaningError(
            "Duplicate membership mask differs from "
            "the independently calculated mask."
        )

    if not np.array_equal(
        removal_mask,
        expected_removal,
    ):
        raise DataCleaningError(
            "Duplicate removal mask violates "
            "the requested retention policy."
        )

    logger.info(
        "Duplicate mask integrity validation completed | "
        "Groups: %d | Members: %d | Removal: %d",
        group_count,
        member_count,
        removal_count,
    )


# ==========================================================
# RETAINED DATAFRAME INTEGRITY VALIDATION
# ==========================================================


def validate_retained_object_types(
    expected: pd.DataFrame,
    actual: pd.DataFrame,
) -> None:
    """Verify scalar type preservation in object data."""

    for column in expected.columns:

        if not pd.api.types.is_object_dtype(
            expected[column].dtype
        ):
            continue

        expected_values = expected[column].to_numpy(
            dtype=object,
            copy=False,
        )

        actual_values = actual[column].to_numpy(
            dtype=object,
            copy=False,
        )

        for position, (before, after) in enumerate(
            zip(
                expected_values,
                actual_values,
                strict=True,
            )
        ):

            if type(before) is not type(after):
                raise DataCleaningError(
                    "Retained object scalar type changed "
                    f"in column {column!r} "
                    f"at retained position {position}."
                )

    # Verify object-valued index levels.

    for level in range(expected.index.nlevels):

        expected_level = (
            expected.index.get_level_values(level)
        )

        actual_level = (
            actual.index.get_level_values(level)
        )

        if not pd.api.types.is_object_dtype(
            expected_level.dtype
        ):
            continue

        for position, (before, after) in enumerate(
            zip(
                expected_level,
                actual_level,
                strict=True,
            )
        ):

            if type(before) is not type(after):
                raise DataCleaningError(
                    "Retained index scalar type changed "
                    f"at level {level}, "
                    f"position {position}."
                )


def validate_retained_dataframe(
    original_df: pd.DataFrame,
    cleaned_df: pd.DataFrame,
    removal_mask: np.ndarray,
) -> None:
    """Verify that retained rows remain unchanged."""

    validate_cleaning_dataframe(original_df)
    validate_cleaning_dataframe(cleaned_df)

    validate_boolean_mask(
        removal_mask,
        len(original_df),
        "Removal",
    )

    if cleaned_df is original_df:
        raise DataCleaningError(
            "Cleaning must return a separate DataFrame."
        )

    expected_rows = int((~removal_mask).sum())

    if expected_rows == 0:
        raise DataCleaningError(
            "Duplicate removal cannot produce "
            "an empty dataset."
        )

    logger.info(
        "Retained DataFrame validation started | "
        "Expected rows: %d",
        expected_rows,
    )

    if len(cleaned_df) != expected_rows:
        raise DataCleaningError(
            "Retained DataFrame row count is incorrect."
        )

    if cleaned_df.shape[1] != original_df.shape[1]:
        raise DataCleaningError(
            "Retained DataFrame column count changed."
        )

    try:

        # Use the original dataset directly when no
        # rows are removed. Avoid all-row indexing,
        # which may internally invoke DataFrame.copy().

        if expected_rows == len(original_df):

            expected_df = original_df

        else:

            expected_df = original_df.iloc[
                ~removal_mask
            ]

        pd.testing.assert_frame_equal(
            expected_df,
            cleaned_df,
            check_dtype=True,
            check_index_type=True,
            check_column_type=True,
            check_frame_type=True,
            check_names=True,
            check_exact=True,
            check_categorical=True,
            check_like=False,
            check_freq=True,
            check_flags=True,
        )

        validate_retained_object_types(
            expected_df,
            cleaned_df,
        )

    except (
        AssertionError,
        TypeError,
        ValueError,
        IndexError,
        OverflowError,
        RuntimeWarning,
    ) as error:

        raise DataCleaningError(
            "Retained DataFrame integrity validation "
            "failed: structure, values or metadata "
            "differ from the expected result."
        ) from error

    logger.info(
        "Retained DataFrame validation completed | "
        "Verified rows: %d | Columns: %d",
        len(cleaned_df),
        len(cleaned_df.columns),
    )

# ============================================================
# DUPLICATE AUDIT EVIDENCE
# ============================================================


def build_missing_key_mask(
    df: pd.DataFrame,
    subset: list[str],
) -> np.ndarray:
    """Identify rows containing missing comparison keys."""

    validate_cleaning_dataframe(df)

    if not subset:
        raise DataCleaningError(
            "Missing-key comparison columns cannot be empty."
        )

    if any(
        not isinstance(column, str)
        or not column.strip()
        for column in subset
    ):
        raise DataCleaningError(
            "Missing-key comparison columns must be non-blank strings."
        )

    if len(subset) != len(set(subset)):
        raise DataCleaningError(
            "Missing-key comparison columns must be unique."
        )

    for column in subset:
        validate_target_column(df, column)

    missing_mask = np.zeros(
        len(df),
        dtype=bool,
    )

    try:
        for column in subset:

            column_mask = df[column].isna().to_numpy(
                dtype=bool
            )

            validate_boolean_mask(
                column_mask,
                len(df),
                "Missing-key column",
            )

            np.logical_or(
                missing_mask,
                column_mask,
                out=missing_mask,
            )

    except (
        TypeError,
        ValueError,
        OverflowError,
        IndexError,
    ) as error:

        raise DataCleaningError(
            "Unable to calculate missing-key evidence."
        ) from error

    validate_boolean_mask(
        missing_mask,
        len(df),
        "Missing-key",
    )

    return missing_mask


def collect_duplicate_evidence(
    df: pd.DataFrame,
    subset: list[str],
    keep: str,
    excess_mask: np.ndarray,
    member_mask: np.ndarray,
    removal_mask: np.ndarray,
) -> dict[str, int]:
    """Collect validated statistics for duplicate audit reports."""

    validate_duplicate_masks(
        df,
        subset,
        keep,
        excess_mask,
        member_mask,
        removal_mask,
    )

    rows_before = len(df)

    member_rows = int(member_mask.sum())

    excess_rows = int(excess_mask.sum())

    groups = member_rows - excess_rows

    rows_removed = int(removal_mask.sum())

    missing_mask = build_missing_key_mask(
        df,
        subset,
    )

    return {
        "rows_before": rows_before,
        "duplicate_groups": groups,
        "duplicate_member_rows": member_rows,
        "duplicate_excess_rows": excess_rows,
        "unique_rows": rows_before - member_rows,
        "rows_removed": rows_removed,
        "rows_after": rows_before - rows_removed,
        "rows_with_missing_keys": int(
            missing_mask.sum()
        ),
        "duplicate_members_with_missing_keys": int(
            (member_mask & missing_mask).sum()
        ),
        "removed_rows_with_missing_keys": int(
            (removal_mask & missing_mask).sum()
        ),
    }


def validate_duplicate_evidence(
    df: pd.DataFrame,
    operation: RemoveDuplicatesOperation,
    evidence: dict[str, int],
) -> None:
    """Verify audit evidence against the original dataset."""

    subset, pandas_keep = validate_duplicate_operation(
        df,
        operation,
    )

    expected_fields = {
        "rows_before",
        "duplicate_groups",
        "duplicate_member_rows",
        "duplicate_excess_rows",
        "unique_rows",
        "rows_removed",
        "rows_after",
        "rows_with_missing_keys",
        "duplicate_members_with_missing_keys",
        "removed_rows_with_missing_keys",
    }

    if not isinstance(evidence, dict):
        raise DataCleaningError(
            "Duplicate evidence must be a dictionary."
        )

    if set(evidence) != expected_fields:
        raise DataCleaningError(
            "Duplicate evidence fields do not match "
            "the expected contract."
        )

    for field, value in evidence.items():

        if type(value) is not int or value < 0:
            raise DataCleaningError(
                f"Invalid duplicate evidence value: {field!r}."
            )

    try:
        excess = df.duplicated(
            subset=subset,
            keep="first",
        ).to_numpy(dtype=bool)

        members = df.duplicated(
            subset=subset,
            keep=False,
        ).to_numpy(dtype=bool)

        # Reuse independently calculated masks
        # when the retention policy permits it.
        if pandas_keep == "first":
            removal = excess

        elif pandas_keep is False:
            removal = members

        else:
            removal = df.duplicated(
                subset=subset,
                keep="last",
            ).to_numpy(dtype=bool)

        # Use a different aggregation path from
        # build_missing_key_mask().
        missing = np.any(
            df.loc[:, subset].isna().to_numpy(
                dtype=bool,
            ),
            axis=1,
        )

    except (
        TypeError,
        ValueError,
        OverflowError,
        IndexError,
        KeyError,
    ) as error:

        raise DataCleaningError(
            "Unable to independently verify "
            "duplicate evidence."
        ) from error

    for name, mask in (
        ("Evidence excess", excess),
        ("Evidence members", members),
        ("Evidence removal", removal),
        ("Evidence missing keys", missing),
    ):
        validate_boolean_mask(
            mask,
            len(df),
            name,
        )

    excess_count = int(np.count_nonzero(excess))
    member_count = int(np.count_nonzero(members))
    removal_count = int(np.count_nonzero(removal))

    expected = {
        "rows_before": len(df),
        "duplicate_groups": member_count - excess_count,
        "duplicate_member_rows": member_count,
        "duplicate_excess_rows": excess_count,
        "unique_rows": len(df) - member_count,
        "rows_removed": removal_count,
        "rows_after": len(df) - removal_count,
        "rows_with_missing_keys": int(
            np.count_nonzero(missing)
        ),
        "duplicate_members_with_missing_keys": int(
            np.count_nonzero(missing[members])
        ),
        "removed_rows_with_missing_keys": int(
            np.count_nonzero(missing[removal])
        ),
    }

    mismatches = [
        field
        for field in sorted(expected_fields)
        if evidence[field] != expected[field]
    ]

    if mismatches:
        raise DataCleaningError(
            "Duplicate evidence verification failed. "
            "Mismatched fields: "
            + ", ".join(mismatches)
        )

    logger.info(
        "Duplicate evidence verification completed | "
        "Verified fields: %s",
        len(expected_fields),
    )


# ============================================================
# VALIDATED DUPLICATE AUDIT BUILDERS
# ============================================================

from pydantic import ValidationError

from app.schemas.audit import (
    DuplicateDetectionAudit,
    DuplicateRemovalAudit,
    audit_percentage,
)


def prepare_duplicate_audit_context(
    df: pd.DataFrame,
    operation: RemoveDuplicatesOperation,
    evidence: dict[str, int],
    execution_duration_ms: float,
) -> dict:
    """Prepare shared context from independently verified evidence."""

    if (
        type(execution_duration_ms) is not float
        or not math.isfinite(execution_duration_ms)
        or execution_duration_ms < 0
    ):
        raise DataCleaningError(
            "Execution duration must be a finite "
            "non-negative float."
        )

    validate_duplicate_evidence(
        df,
        operation,
        evidence,
    )

    subset = (
        tuple(df.columns)
        if operation.subset is None
        else operation.subset
    )

    return {
        "operation": "remove_duplicates",
        "comparison_mode": (
            "exact"
            if set(subset) == set(df.columns)
            else "subset"
        ),
        "subset": subset,
        "keep": operation.keep,
        "rows_before": evidence["rows_before"],
        "duplicate_members_with_missing_keys": (
            evidence["duplicate_members_with_missing_keys"]
        ),
        "execution_duration_ms": execution_duration_ms,
    }


def build_duplicate_detection_audit(
    df: pd.DataFrame,
    operation: RemoveDuplicatesOperation,
    evidence: dict[str, int],
    execution_duration_ms: float,
) -> DuplicateDetectionAudit:
    """Build a validated report of projected duplicate removal."""

    context = prepare_duplicate_audit_context(
        df,
        operation,
        evidence,
        execution_duration_ms,
    )

    rows = evidence["rows_before"]
    excess = evidence["duplicate_excess_rows"]
    members = evidence["duplicate_member_rows"]
    removed = evidence["rows_removed"]
    remaining = evidence["rows_after"]

    try:
        audit = DuplicateDetectionAudit(
            **context,
            duplicate_groups=evidence["duplicate_groups"],
            duplicate_member_rows=members,
            duplicate_excess_rows=excess,
            unique_rows=evidence["unique_rows"],
            duplicate_percentage=audit_percentage(
                excess,
                rows,
            ),
            duplicate_member_percentage=audit_percentage(
                members,
                rows,
            ),
            rows_with_missing_keys=(
                evidence["rows_with_missing_keys"]
            ),
            projected_rows_removed=removed,
            projected_rows_after=remaining,
            projected_removal_percentage=audit_percentage(
                removed,
                rows,
            ),
            would_remove_all_rows=remaining == 0,
            status=(
                "duplicates_detected"
                if excess > 0
                else "no_duplicates"
            ),
        )

    except ValidationError as error:
        raise DataCleaningError(
            "Duplicate detection audit validation failed."
        ) from error

    logger.info(
        "Duplicate detection audit created | "
        "Groups: %d | Projected removal: %d",
        audit.duplicate_groups,
        audit.projected_rows_removed,
    )

    return audit


def build_duplicate_removal_audit(
    df: pd.DataFrame,
    cleaned_df: pd.DataFrame,
    operation: RemoveDuplicatesOperation,
    evidence: dict[str, int],
    execution_duration_ms: float,
) -> DuplicateRemovalAudit:
    """Build a validated report of actual duplicate removal."""

    context = prepare_duplicate_audit_context(
        df,
        operation,
        evidence,
        execution_duration_ms,
    )

    if evidence["rows_after"] == 0:
        raise DataCleaningError(
            "Cannot create a successful audit for "
            "complete dataset removal."
        )

    subset = list(context["subset"])

    pandas_keep = (
        False
        if operation.keep == "none"
        else operation.keep
    )

    try:
        removal_mask = df.duplicated(
            subset=subset,
            keep=pandas_keep,
        ).to_numpy(dtype=bool)

    except (
        TypeError,
        ValueError,
        OverflowError,
        IndexError,
        KeyError,
    ) as error:
        raise DataCleaningError(
            "Unable to verify audit removal mask."
        ) from error

    validate_boolean_mask(
        removal_mask,
        len(df),
        "Audit removal",
    )

    if int(np.count_nonzero(removal_mask)) != (
        evidence["rows_removed"]
    ):
        raise DataCleaningError(
            "Audit removal mask count differs "
            "from verified evidence."
        )

    validate_retained_dataframe(
        df,
        cleaned_df,
        removal_mask,
    )

    rows_after = len(cleaned_df)

    rows_removed = len(df) - rows_after

    if rows_after != evidence["rows_after"]:
        raise DataCleaningError(
            "Actual retained row count differs "
            "from verified evidence."
        )

    try:
        remaining_duplicates = int(
            cleaned_df.duplicated(
                subset=subset,
                keep="first",
            ).sum()
        )

    except (
        TypeError,
        ValueError,
        OverflowError,
        IndexError,
        KeyError,
    ) as error:
        raise DataCleaningError(
            "Unable to verify audit output duplicates."
        ) from error

    if remaining_duplicates != 0:
        raise DataCleaningError(
            "Cannot create a successful audit while "
            "duplicate rows remain."
        )

    missing_after = int(
        np.count_nonzero(
            build_missing_key_mask(
                cleaned_df,
                subset,
            )
        )
    )

    expected_missing_after = (
        evidence["rows_with_missing_keys"]
        - evidence["removed_rows_with_missing_keys"]
    )

    if missing_after != expected_missing_after:
        raise DataCleaningError(
            "Actual retained missing-key count differs "
            "from verified evidence."
        )

    try:
        audit = DuplicateRemovalAudit(
            **context,
            rows_after=rows_after,
            rows_removed=rows_removed,
            removal_percentage=audit_percentage(
                rows_removed,
                len(df),
            ),
            duplicate_groups_before=(
                evidence["duplicate_groups"]
            ),
            duplicate_member_rows_before=(
                evidence["duplicate_member_rows"]
            ),
            duplicate_excess_rows_before=(
                evidence["duplicate_excess_rows"]
            ),
            duplicate_excess_rows_after=remaining_duplicates,
            rows_with_missing_keys_before=(
                evidence["rows_with_missing_keys"]
            ),
            removed_rows_with_missing_keys=(
                evidence["removed_rows_with_missing_keys"]
            ),
            rows_with_missing_keys_after=missing_after,
            status=(
                "no_change"
                if rows_removed == 0
                else "completed"
            ),
        )

    except ValidationError as error:
        raise DataCleaningError(
            "Duplicate removal audit validation failed."
        ) from error

    logger.info(
        "Duplicate removal audit created | "
        "Removed: %d | Retained: %d",
        audit.rows_removed,
        audit.rows_after,
    )

    return audit

from app.utils.timing import (
    start_timer,
    elapsed_milliseconds,
)


# ==================================================
# COLUMN REMOVAL
# ==================================================

from app.schemas.cleaning import DropColumnsOperation


def drop_columns(
    df: pd.DataFrame,
    operation: DropColumnsOperation,
) -> tuple[pd.DataFrame, dict]:
    """Remove explicitly selected columns without mutating the source."""

    validate_cleaning_dataframe(df)

    if type(operation) is not DropColumnsOperation:
        raise DataCleaningError(
            "Invalid drop columns operation."
        )

    try:
        validated = DropColumnsOperation.model_validate(
            dict(vars(operation)),
            strict=True,
        )
    except ValueError as error:
        raise DataCleaningError(
            "Invalid drop columns configuration."
        ) from error

    if not df.columns.is_unique:
        raise DataCleaningError(
            "Column labels must be unique."
        )

    requested = validated.columns

    if len(requested) != len(set(requested)):
        raise DataCleaningError(
            "Requested columns must be unique."
        )

    for column in requested:
        if column not in df.columns:
            raise DataCleaningError(
                "Requested column does not exist."
            )

    columns_before = len(df.columns)
    columns_removed = len(requested)

    if columns_removed >= columns_before:
        raise DataCleaningError(
            "Cannot remove every column."
        )

    requested_set = set(requested)

    retained_positions = [
        position
        for position, column in enumerate(df.columns)
        if column not in requested_set
    ]

    expected = df.iloc[:, retained_positions]

    cleaned = expected.copy(deep=True)

    pd.testing.assert_frame_equal(
        cleaned,
        expected,
        check_exact=True,
        check_dtype=True,
    )

    rows_before, columns_before = df.shape
    rows_after, columns_after = cleaned.shape

    if rows_after != rows_before:
        raise DataCleaningError(
            "Column removal changed the row count."
        )

    if columns_before - columns_after != columns_removed:
        raise DataCleaningError(
            "Column removal count mismatch."
        )

    metadata = {
        "operation": "drop_columns",
        "columns": list(requested),
        "rows_before": rows_before,
        "rows_after": rows_after,
        "columns_before": columns_before,
        "columns_after": columns_after,
        "columns_removed": columns_removed,
        "removal_percentage": (
            columns_removed / columns_before * 100.0
        ),
        "status": "completed",
    }

    return cleaned, metadata


# ==================================================
# TEXT CLEANING
# ==================================================

from app.schemas.cleaning import CleanTextOperation


def _transform_cleaning_text(
    value: str,
    operation: CleanTextOperation,
) -> str:
    """Apply text transformations in a deterministic order."""

    import re

    if operation.strip_whitespace:
        value = value.strip()

    if operation.collapse_whitespace:
        value = re.sub(r"\s+", " ", value)

    if operation.case == "lower":
        value = value.lower()

    elif operation.case == "upper":
        value = value.upper()

    elif operation.case == "title":
        value = value.title()

    return value


def clean_text(
    df: pd.DataFrame,
    operation: CleanTextOperation,
) -> tuple[pd.DataFrame, dict]:
    """Clean text while preserving missing values and source data."""

    validate_cleaning_dataframe(df)

    if type(operation) is not CleanTextOperation:
        raise DataCleaningError(
            "Invalid text cleaning operation."
        )

    try:
        validated = CleanTextOperation.model_validate(
            dict(vars(operation)),
            strict=True,
        )

    except ValueError as error:
        raise DataCleaningError(
            "Invalid text cleaning configuration."
        ) from error

    if not df.columns.is_unique:
        raise DataCleaningError(
            "Column labels must be unique."
        )

    validate_target_column(df, validated.column)

    original = df[validated.column]

    if not isinstance(original, pd.Series):
        raise DataCleaningError(
            "Target column must resolve to one Series."
        )

    if not (
        isinstance(original.dtype, pd.StringDtype)
        or pd.api.types.is_object_dtype(original.dtype)
    ):
        raise DataCleaningError(
            "Text cleaning requires a string or object column."
        )

    missing_mask = original.isna().to_numpy(dtype=bool)

    transformed_values = []

    values_changed = 0

    for position, value in enumerate(original):

        if missing_mask[position]:
            transformed_values.append(value)
            continue

        if not isinstance(value, str):
            raise DataCleaningError(
                "Text cleaning does not support mixed non-string values."
            )

        transformed = _transform_cleaning_text(
            value,
            validated,
        )

        if transformed != value:
            values_changed += 1

        transformed_values.append(transformed)

    try:
        transformed_series = pd.Series(
            transformed_values,
            index=original.index,
            name=original.name,
            dtype=original.dtype,
        )

    except (TypeError, ValueError, OverflowError) as error:
        raise DataCleaningError(
            "Unable to preserve the target text dtype."
        ) from error

    if transformed_series.dtype != original.dtype:
        raise DataCleaningError(
            "Text cleaning changed the target dtype."
        )

    if not transformed_series.isna().equals(original.isna()):
        raise DataCleaningError(
            "Text cleaning changed the missing-value mask."
        )

    cleaned = df.copy(deep=True)

    # Assign by position to preserve duplicate row indexes.
    target_position = df.columns.get_loc(validated.column)

    cleaned.isetitem(
        target_position,
        transformed_series,
    )

    pd.testing.assert_series_equal(
        cleaned[validated.column],
        transformed_series,
        check_exact=True,
        check_dtype=True,
    )

    if cleaned.shape != df.shape:
        raise DataCleaningError(
            "Text cleaning changed dataset dimensions."
        )

    if not cleaned.index.identical(df.index):
        raise DataCleaningError(
            "Text cleaning changed the row index."
        )

    missing_before = int(original.isna().sum())

    missing_after = int(
        cleaned[validated.column].isna().sum()
    )

    metadata = {
        "operation": "clean_text",
        "column": validated.column,
        "strip_whitespace": validated.strip_whitespace,
        "collapse_whitespace": validated.collapse_whitespace,
        "case": validated.case,
        "rows_before": len(df),
        "rows_after": len(cleaned),
        "missing_before": missing_before,
        "missing_after": missing_after,
        "values_changed": values_changed,
        "dtype_before": str(original.dtype),
        "dtype_after": str(cleaned[validated.column].dtype),
        "status": (
            "completed"
            if values_changed > 0
            else "no_change"
        ),
    }

    return cleaned, metadata


# ==================================================
# EXPLICIT VALUE REPLACEMENT
# ==================================================

from app.schemas.cleaning import ReplaceValuesOperation


def _replacement_storage_kind(
    series: pd.Series,
) -> str:
    """Classify supported replacement storage types."""

    dtype = series.dtype

    if isinstance(dtype, pd.StringDtype):
        return "string"

    if pd.api.types.is_object_dtype(dtype):
        return "object"

    if is_bool_dtype(dtype):
        return "boolean"

    if is_integer_dtype(dtype):
        return "integer"

    if pd.api.types.is_float_dtype(dtype):
        return "float"

    raise DataCleaningError(
        "Unsupported column dtype for explicit replacement."
    )


def _prepare_explicit_replacement(
    series: pd.Series,
    value,
    storage_kind: str,
):
    """Prepare a replacement without implicit dtype conversion."""

    if value is None:

        if storage_kind == "object":
            return None

        if storage_kind == "string":
            return series.dtype.na_value

        if storage_kind == "float":

            if isinstance(series.dtype, np.dtype):
                return np.nan

            return pd.NA

        if storage_kind in ("integer", "boolean"):

            if isinstance(series.dtype, np.dtype):
                raise DataCleaningError(
                    "Target dtype cannot represent missing values."
                )

            return pd.NA

        raise DataCleaningError(
            "Unsupported missing replacement."
        )

    value_kind = get_duplicate_scalar_kind(value)

    if storage_kind == "object":
        return value

    if value_kind != storage_kind:
        raise DataCleaningError(
            "Replacement scalar type is incompatible "
            "with the target dtype."
        )

    if storage_kind == "string":
        return value

    prepared = prepare_storage_value(
        series,
        value,
    )

    if storage_kind == "float":

        if prepared != value:
            raise DataCleaningError(
                "Replacement would cause floating-point "
                "precision loss."
            )

    return prepared


def _replacement_scalar_equal(
    left,
    right,
) -> bool:
    """Compare supported scalars without cross-type equality."""

    left_kind = get_duplicate_scalar_kind(left)
    right_kind = get_duplicate_scalar_kind(right)

    if left_kind != right_kind:
        return False

    if left_kind == "missing":
        return True

    if left_kind not in (
        "string",
        "integer",
        "float",
        "boolean",
    ):
        raise DataCleaningError(
            "Unsupported scalar type for explicit replacement."
        )

    # Convert NumPy scalar wrappers to Python scalars.
    # This avoids NumPy integer/float comparison coercion.

    if isinstance(left, np.generic):
        left = left.item()

    if isinstance(right, np.generic):
        right = right.item()

    return bool(left == right)


def replace_values(
    df: pd.DataFrame,
    operation: ReplaceValuesOperation,
) -> tuple[pd.DataFrame, dict]:
    """Replace exact scalar values without changing target dtype."""

    validate_cleaning_dataframe(df)

    if type(operation) is not ReplaceValuesOperation:
        raise DataCleaningError(
            "Invalid value replacement operation."
        )

    if set(vars(operation)) != set(
        ReplaceValuesOperation.model_fields
    ):
        raise DataCleaningError(
            "Invalid value replacement operation fields."
        )

    try:
        validated = ReplaceValuesOperation.model_validate(
            dict(vars(operation)),
            strict=True,
        )

    except ValueError as error:
        raise DataCleaningError(
            "Invalid value replacement configuration."
        ) from error

    validate_target_column(
        df,
        validated.column,
    )

    original = df[validated.column]

    if not isinstance(original, pd.Series):
        raise DataCleaningError(
            "Target column must resolve to one Series."
        )

    storage_kind = _replacement_storage_kind(
        original
    )

    old_kind = get_duplicate_scalar_kind(
        validated.old_value
    )

    if (
        storage_kind != "object"
        and old_kind != storage_kind
    ):
        raise DataCleaningError(
            "Old value type is incompatible "
            "with the target dtype."
        )

    storage_value = _prepare_explicit_replacement(
        original,
        validated.new_value,
        storage_kind,
    )

    missing_mask = original.isna().to_numpy(
        dtype=bool
    )

    match_mask = np.zeros(
        len(original),
        dtype=bool,
    )

    replacement_values = []

    for position, value in enumerate(original):

        if missing_mask[position]:
            replacement_values.append(value)
            continue

        value_kind = get_duplicate_scalar_kind(value)

        if value_kind not in (
            "string",
            "integer",
            "float",
            "boolean",
        ):
            raise DataCleaningError(
                "Target column contains unsupported scalar values."
            )

        if _replacement_scalar_equal(
            value,
            validated.old_value,
        ):
            match_mask[position] = True
            replacement_values.append(storage_value)

        else:
            replacement_values.append(value)

    values_replaced = int(match_mask.sum())

    try:
        transformed = pd.Series(
            replacement_values,
            index=original.index,
            name=original.name,
            dtype=original.dtype,
        )

    except (
        TypeError,
        ValueError,
        OverflowError,
        FloatingPointError,
        RuntimeWarning,
    ) as error:
        raise DataCleaningError(
            "Unable to preserve replacement storage dtype."
        ) from error

    if transformed.dtype != original.dtype:
        raise DataCleaningError(
            "Replacement changed the target dtype."
        )

    expected_missing_mask = missing_mask.copy()

    if validated.new_value is None:
        expected_missing_mask |= match_mask

    actual_missing_mask = transformed.isna().to_numpy(
        dtype=bool
    )

    if not np.array_equal(
        actual_missing_mask,
        expected_missing_mask,
    ):
        raise DataCleaningError(
            "Replacement produced unexpected missing values."
        )

    cleaned = df.copy(deep=True)

    target_position = df.columns.get_loc(
        validated.column
    )

    # Preserve the explicitly constructed Series dtype.
    # Do not extract .array during assignment.

    cleaned.isetitem(
        target_position,
        transformed,
    )

    actual = cleaned[validated.column]

    if actual.dtype != original.dtype:
        raise DataCleaningError(
            "DataFrame assignment changed the target dtype."
        )

    if cleaned.shape != df.shape:
        raise DataCleaningError(
            "Replacement changed dataset dimensions."
        )

    if not cleaned.index.identical(df.index):
        raise DataCleaningError(
            "Replacement changed the row index."
        )

    if not cleaned.columns.identical(df.columns):
        raise DataCleaningError(
            "Replacement changed column labels."
        )

    if not np.array_equal(
        actual.isna().to_numpy(dtype=bool),
        expected_missing_mask,
    ):
        raise DataCleaningError(
            "Stored replacement missing mask is invalid."
        )

    for position, value in enumerate(actual):

        if missing_mask[position]:

            if storage_kind == "object":

                source_value = original.iloc[position]

                if source_value is None:

                    if value is not None:
                        raise DataCleaningError(
                            "Existing None sentinel changed."
                        )

                elif source_value is pd.NA:

                    if value is not pd.NA:
                        raise DataCleaningError(
                            "Existing pd.NA sentinel changed."
                        )

                elif source_value is pd.NaT:

                    if value is not pd.NaT:
                        raise DataCleaningError(
                            "Existing pd.NaT sentinel changed."
                        )

                elif type(value) is not type(source_value):
                    raise DataCleaningError(
                        "Existing missing scalar type changed."
                    )

            continue

        if match_mask[position]:

            if validated.new_value is None:

                if not pd.isna(value):
                    raise DataCleaningError(
                        "Missing replacement was not stored."
                    )

                if storage_kind == "object" and value is not None:
                    raise DataCleaningError(
                        "Object missing replacement was not preserved."
                    )

            elif not _replacement_scalar_equal(
                value,
                storage_value,
            ):
                raise DataCleaningError(
                    "Stored replacement differs from expected value."
                )

        elif not _replacement_scalar_equal(
            value,
            original.iloc[position],
        ):
            raise DataCleaningError(
                "Replacement modified an untargeted observation."
            )

    metadata = {
        "operation": "replace_values",
        "column": validated.column,
        "rows_before": len(df),
        "rows_after": len(cleaned),
        "missing_before": int(missing_mask.sum()),
        "missing_after": int(expected_missing_mask.sum()),
        "values_replaced": values_replaced,
        "replacement_with_missing": (
            validated.new_value is None
        ),
        "dtype_before": str(original.dtype),
        "dtype_after": str(actual.dtype),
        "status": (
            "completed"
            if values_replaced > 0
            else "no_change"
        ),
    }

    return cleaned, metadata


# ==================================================
# INFINITY HANDLING
# ==================================================

from app.schemas.cleaning import HandleInfinityOperation


def _build_infinity_masks(
    series: pd.Series,
    storage_kind: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build positional infinity and missing-value masks."""

    if storage_kind not in (
        "float",
        "integer",
        "object",
    ):
        raise DataCleaningError(
            "Infinity handling requires numeric storage."
        )

    missing = series.isna().to_numpy(dtype=bool)

    positive = np.zeros(len(series), dtype=bool)
    negative = np.zeros(len(series), dtype=bool)

    for position, value in enumerate(series):

        if missing[position]:
            continue

        scalar_kind = get_duplicate_scalar_kind(value)

        if scalar_kind not in ("integer", "float"):
            raise DataCleaningError(
                "Infinity handling requires numeric scalar values."
            )

        if scalar_kind == "integer":
            continue

        if np.isposinf(value):
            positive[position] = True

        elif np.isneginf(value):
            negative[position] = True

    if np.any(positive & negative):
        raise DataCleaningError(
            "Infinity masks overlap."
        )

    if np.any((positive | negative) & missing):
        raise DataCleaningError(
            "Infinity and missing masks overlap."
        )

    return positive, negative, missing


def _prepare_infinity_constant(
    series: pd.Series,
    value,
    storage_kind: str,
):
    """Prepare a finite and exactly representable constant."""

    if type(value) not in (int, float):
        raise DataCleaningError(
            "Infinity replacement requires a numeric constant."
        )

    if type(value) is float and not np.isfinite(value):
        raise DataCleaningError(
            "Infinity replacement constant must be finite."
        )

    if storage_kind == "float" and type(value) is int:

        try:
            converted = float(value)

        except (OverflowError, ValueError) as error:
            raise DataCleaningError(
                "Infinity replacement exceeds floating-point limits."
            ) from error

        if (
            not np.isfinite(converted)
            or int(converted) != value
        ):
            raise DataCleaningError(
                "Infinity replacement would lose integer precision."
            )

        value = converted

    return _prepare_explicit_replacement(
        series,
        value,
        storage_kind,
    )


def handle_infinity(
    df: pd.DataFrame,
    operation: HandleInfinityOperation,
) -> tuple[pd.DataFrame, dict]:
    """Handle positive and negative infinity without dtype coercion."""

    validate_cleaning_dataframe(df)

    if type(operation) is not HandleInfinityOperation:
        raise DataCleaningError(
            "Invalid infinity handling operation."
        )

    if set(vars(operation)) != set(
        HandleInfinityOperation.model_fields
    ):
        raise DataCleaningError(
            "Invalid infinity operation fields."
        )

    try:
        validated = HandleInfinityOperation.model_validate(
            dict(vars(operation)),
            strict=True,
        )

    except ValueError as error:
        raise DataCleaningError(
            "Invalid infinity handling configuration."
        ) from error

    validate_target_column(
        df,
        validated.column,
    )

    original = df[validated.column]

    if not isinstance(original, pd.Series):
        raise DataCleaningError(
            "Target column must resolve to one Series."
        )

    storage_kind = _replacement_storage_kind(original)

    positive, negative, missing = _build_infinity_masks(
        original,
        storage_kind,
    )

    infinity_mask = positive | negative

    positive_count = int(positive.sum())
    negative_count = int(negative.sum())
    infinity_before = int(infinity_mask.sum())

    strategy = validated.strategy

    values_replaced = 0
    rows_removed = 0

    expected_missing = missing.copy()

    retained_positions = np.arange(
        len(df),
        dtype=np.intp,
    )

    storage_value = None

    if strategy == "replace_with_constant":

        storage_value = _prepare_infinity_constant(
            original,
            validated.value,
            storage_kind,
        )

    elif (
        strategy == "replace_with_missing"
        and infinity_before > 0
    ):

        storage_value = _prepare_explicit_replacement(
            original,
            None,
            storage_kind,
        )

    if infinity_before == 0:

        cleaned = df.copy(deep=True)

    elif strategy == "drop_rows":

        retained_positions = np.flatnonzero(
            ~infinity_mask
        )

        if len(retained_positions) == 0:
            raise DataCleaningError(
                "Infinity handling would remove every row."
            )

        cleaned = df.iloc[
            retained_positions
        ].copy(deep=True)

        rows_removed = infinity_before

        expected_missing = missing[
            retained_positions
        ]

    else:

        transformed_values = [
            storage_value if infinity_mask[position] else value
            for position, value in enumerate(original)
        ]

        try:

            transformed = pd.Series(
                transformed_values,
                index=original.index,
                name=original.name,
                dtype=original.dtype,
            )

        except (
            TypeError,
            ValueError,
            OverflowError,
            FloatingPointError,
            RuntimeWarning,
        ) as error:

            raise DataCleaningError(
                "Unable to preserve infinity replacement dtype."
            ) from error

        if transformed.dtype != original.dtype:
            raise DataCleaningError(
                "Infinity replacement changed the target dtype."
            )

        cleaned = df.copy(deep=True)

        target_position = df.columns.get_loc(
            validated.column
        )

        # Assign the explicitly typed Series, not its array.
        cleaned.isetitem(
            target_position,
            transformed,
        )

        values_replaced = infinity_before

        if strategy == "replace_with_missing":
            expected_missing |= infinity_mask

    # --------------------------------------------------
    # Verify the complete transformation.
    # --------------------------------------------------

    actual = cleaned[validated.column]

    if not cleaned.columns.identical(df.columns):
        raise DataCleaningError(
            "Infinity handling changed column labels."
        )

    if not cleaned.dtypes.equals(df.dtypes):
        raise DataCleaningError(
            "Infinity handling changed dataset dtypes."
        )

    if cleaned.shape != (
        len(df) - rows_removed,
        df.shape[1],
    ):
        raise DataCleaningError(
            "Infinity handling produced invalid dimensions."
        )

    expected_index = df.index.take(
        retained_positions
    )

    # Preserve RangeIndex and other specialized index types
    # when no rows are removed.
    if rows_removed == 0:
        expected_index = df.index

    if not cleaned.index.identical(expected_index):
        raise DataCleaningError(
            "Infinity handling changed retained row indices."
        )

    after_positive, after_negative, actual_missing = (
        _build_infinity_masks(
            actual,
            storage_kind,
        )
    )

    infinity_after = int(
        (after_positive | after_negative).sum()
    )

    if infinity_after != 0:
        raise DataCleaningError(
            "Infinity values remain after cleaning."
        )

    if not np.array_equal(
        actual_missing,
        expected_missing,
    ):
        raise DataCleaningError(
            "Infinity handling changed the expected missing mask."
        )

    for output_position, source_position in enumerate(
        retained_positions
    ):

        value = actual.iloc[output_position]

        source_value = original.iloc[source_position]

        if missing[source_position]:

            if storage_kind == "object":

                if source_value is None:
                    preserved = value is None

                elif source_value is pd.NA:
                    preserved = value is pd.NA

                elif source_value is pd.NaT:
                    preserved = value is pd.NaT

                else:
                    preserved = (
                        type(value) is type(source_value)
                        and bool(pd.isna(value))
                    )

                if not preserved:
                    raise DataCleaningError(
                        "Existing object missing sentinel changed."
                    )

            continue

        if infinity_mask[source_position]:

            if strategy == "replace_with_missing":

                if not pd.isna(value):
                    raise DataCleaningError(
                        "Infinity missing replacement was not stored."
                    )

                if storage_kind == "object" and value is not None:
                    raise DataCleaningError(
                        "Object missing replacement was not preserved."
                    )

            elif strategy == "replace_with_constant":

                if not _replacement_scalar_equal(
                    value,
                    storage_value,
                ):
                    raise DataCleaningError(
                        "Stored infinity replacement is incorrect."
                    )

        else:

            if not _replacement_scalar_equal(
                value,
                source_value,
            ):
                raise DataCleaningError(
                    "Infinity handling modified a finite observation."
                )

            if (
                storage_kind == "object"
                and type(value) is not type(source_value)
            ):
                raise DataCleaningError(
                    "Infinity handling changed a retained scalar type."
                )

    if rows_removed:

        expected = df.iloc[retained_positions]

        pd.testing.assert_frame_equal(
            cleaned,
            expected,
            check_exact=True,
            check_dtype=True,
        )

    else:

        target_position = df.columns.get_loc(
            validated.column
        )

        other_positions = [
            position
            for position in range(df.shape[1])
            if position != target_position
        ]

        pd.testing.assert_frame_equal(
            cleaned.iloc[:, other_positions],
            df.iloc[:, other_positions],
            check_exact=True,
            check_dtype=True,
        )

    metadata = {
        "operation": "handle_infinity",
        "column": validated.column,
        "strategy": strategy,
        "rows_before": len(df),
        "rows_after": len(cleaned),
        "positive_infinity_count": positive_count,
        "negative_infinity_count": negative_count,
        "infinity_before": infinity_before,
        "infinity_after": infinity_after,
        "values_replaced": values_replaced,
        "rows_removed": rows_removed,
        "missing_before": int(missing.sum()),
        "missing_after": int(actual_missing.sum()),
        "dtype_before": str(original.dtype),
        "dtype_after": str(actual.dtype),
        "status": (
            "completed"
            if infinity_before > 0
            else "no_change"
        ),
    }

    return cleaned, metadata
