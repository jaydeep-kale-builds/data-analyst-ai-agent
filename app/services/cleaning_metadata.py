"""Adapt and verify cleaning engine metadata."""

import pandas as pd

from pydantic import TypeAdapter

from app.schemas.audit import DuplicateRemovalAudit

from app.schemas.cleaning_metadata import (
    CleaningOperationMetadata,
    NormalizeColumnsMetadata,
    FillMissingMetadata,
    DropMissingMetadata,
    NumericConversionMetadata,
    DatetimeConversionMetadata,
)


_metadata_adapter = TypeAdapter(CleaningOperationMetadata)


def _require(condition: bool, message: str) -> None:
    """Reject inconsistent metadata."""

    if not condition:
        raise ValueError(message)


def _missing_count(series: pd.Series) -> int:
    """Count missing values using native Python integers."""

    return int(series.isna().sum())


def _get_column(
    frame: pd.DataFrame,
    column: str,
) -> pd.Series:
    """Resolve an unambiguous metadata target column."""

    series = frame[column]

    if type(series) is not pd.Series:
        raise ValueError(
            "Metadata target column is ambiguous."
        )

    return series


def _adapt_payload(
    operation: object,
    raw: dict,
) -> dict:
    """Normalize engine metadata into the public contract."""

    name = operation.operation

    if name == "normalize_columns":

        return {
            "operation": name,
            "column_mapping": tuple(
                {
                    "original": original,
                    "normalized": normalized,
                }
                for original, normalized in raw.items()
            ),
            "renamed_count": sum(
                original != normalized
                for original, normalized in raw.items()
            ),
        }

    payload = dict(raw)

    if "operation" in payload:
        _require(
            type(payload["operation"]) is str
            and payload["operation"] == name,
            "Engine metadata operation mismatch.",
        )

    elif name not in (
        "convert_numeric",
        "convert_datetime",
    ):
        raise ValueError(
            "Engine metadata operation is missing."
        )

    payload["operation"] = name

    if name in (
        "remove_duplicates",
        "drop_missing",
    ):
        subset = payload.get("subset")

        _require(
            type(subset) is list
            or type(subset) is tuple,
            "Invalid metadata subset.",
        )

        payload["subset"] = tuple(subset)

    if name == "fill_missing":

        # Never publish raw replacement values.
        payload.pop("replacement_value", None)
        payload.pop(
            "requested_replacement_value",
            None,
        )

    return payload


def _validate_dimensions(
    metadata: CleaningOperationMetadata,
    before: pd.DataFrame,
    after: pd.DataFrame,
) -> None:
    """Cross-check metadata dimensions against runtime evidence."""

    if isinstance(
        metadata,
        (
            DuplicateRemovalAudit,
            FillMissingMetadata,
            DropMissingMetadata,
        ),
    ):
        _require(
            metadata.rows_before == len(before),
            "Metadata input row count mismatch.",
        )

        _require(
            metadata.rows_after == len(after),
            "Metadata output row count mismatch.",
        )

    if isinstance(
        metadata,
        (
            NumericConversionMetadata,
            DatetimeConversionMetadata,
        ),
    ):
        _require(
            metadata.total_count == len(before),
            "Conversion metadata total count mismatch.",
        )

        _require(
            len(before) == len(after),
            "Conversion must preserve row count.",
        )


def _validate_normalization(
    metadata: NormalizeColumnsMetadata,
    before: pd.DataFrame,
    after: pd.DataFrame,
) -> None:
    """Verify the actual column mapping."""

    originals = tuple(
        item.original
        for item in metadata.column_mapping
    )

    normalized = tuple(
        item.normalized
        for item in metadata.column_mapping
    )

    _require(
        originals == tuple(before.columns),
        "Original column mapping mismatch.",
    )

    _require(
        normalized == tuple(after.columns),
        "Normalized column mapping mismatch.",
    )


def _validate_duplicates(
    metadata: DuplicateRemovalAudit,
    operation: object,
    before: pd.DataFrame,
) -> None:
    """Verify duplicate-removal request parameters."""

    expected_subset = (
        tuple(before.columns)
        if operation.subset is None
        else operation.subset
    )

    expected_mode = (
        "exact"
        if operation.subset is None
        else "subset"
    )

    _require(
        metadata.subset == expected_subset,
        "Duplicate comparison subset mismatch.",
    )

    _require(
        metadata.keep == operation.keep,
        "Duplicate keep strategy mismatch.",
    )

    _require(
        metadata.comparison_mode == expected_mode,
        "Duplicate comparison mode mismatch.",
    )


def _validate_fill(
    metadata: FillMissingMetadata,
    operation: object,
    before: pd.DataFrame,
    after: pd.DataFrame,
) -> None:
    """Verify missing-value treatment evidence."""

    _require(
        metadata.column == operation.column,
        "Fill metadata column mismatch.",
    )

    _require(
        metadata.strategy == operation.strategy,
        "Fill metadata strategy mismatch.",
    )

    original = _get_column(before, operation.column)
    cleaned = _get_column(after, operation.column)

    _require(
        metadata.dtype_before == str(original.dtype),
        "Fill metadata source dtype mismatch.",
    )

    _require(
        metadata.dtype_after == str(cleaned.dtype),
        "Fill metadata target dtype mismatch.",
    )

    _require(
        metadata.missing_before == _missing_count(original),
        "Fill metadata original missing count mismatch.",
    )

    _require(
        metadata.missing_after == _missing_count(cleaned),
        "Fill metadata final missing count mismatch.",
    )


def _validate_drop(
    metadata: DropMissingMetadata,
    operation: object,
) -> None:
    """Verify missing-row removal request parameters."""

    _require(
        metadata.subset == operation.subset,
        "Drop metadata subset mismatch.",
    )

    _require(
        metadata.how == operation.how,
        "Drop metadata strategy mismatch.",
    )


def _validate_conversion(
    metadata: NumericConversionMetadata
    | DatetimeConversionMetadata,
    operation: object,
    before: pd.DataFrame,
    after: pd.DataFrame,
) -> None:
    """Verify aggregate conversion evidence."""

    _require(
        metadata.column == operation.column,
        "Conversion metadata column mismatch.",
    )

    _require(
        metadata.errors == operation.errors,
        "Conversion error policy mismatch.",
    )

    original = _get_column(before, operation.column)
    cleaned = _get_column(after, operation.column)

    _require(
        metadata.source_dtype == str(original.dtype),
        "Conversion source dtype mismatch.",
    )

    _require(
        metadata.target_dtype == str(cleaned.dtype),
        "Conversion target dtype mismatch.",
    )

    _require(
        metadata.original_missing_count
        == _missing_count(original),
        "Conversion original missing count mismatch.",
    )

    _require(
        metadata.projected_missing_count
        == _missing_count(cleaned),
        "Conversion final missing count mismatch.",
    )

    _require(
        metadata.valid_count
        == len(cleaned) - _missing_count(cleaned),
        "Conversion valid count mismatch.",
    )

    if isinstance(
        metadata,
        DatetimeConversionMetadata,
    ):
        _require(
            metadata.date_format == operation.date_format,
            "Datetime format mismatch.",
        )

        _require(
            metadata.utc == operation.utc,
            "Datetime UTC policy mismatch.",
        )


def build_operation_metadata(
    operation: object,
    raw: dict,
    before: pd.DataFrame,
    after: pd.DataFrame,
) -> CleaningOperationMetadata:
    """Build sanitized and runtime-verified operation metadata.

    The operation must already have passed dispatcher validation.
    Engine-specific semantic verification remains the
    responsibility of the underlying cleaning engine.
    """

    if type(raw) is not dict:
        raise TypeError(
            "Cleaning engine metadata must be a dictionary."
        )

    if (
        type(before) is not pd.DataFrame
        or type(after) is not pd.DataFrame
    ):
        raise TypeError(
            "Metadata verification requires DataFrames."
        )

    payload = _adapt_payload(operation, raw)

    metadata = _metadata_adapter.validate_python(
        payload,
        strict=True,
    )

    _require(
        metadata.operation == operation.operation,
        "Validated metadata operation mismatch.",
    )

    _validate_dimensions(
        metadata,
        before,
        after,
    )

    if isinstance(
        metadata,
        NormalizeColumnsMetadata,
    ):
        _validate_normalization(
            metadata,
            before,
            after,
        )

    elif isinstance(
        metadata,
        DuplicateRemovalAudit,
    ):
        _validate_duplicates(
            metadata,
            operation,
            before,
        )

    elif isinstance(
        metadata,
        FillMissingMetadata,
    ):
        _validate_fill(
            metadata,
            operation,
            before,
            after,
        )

    elif isinstance(
        metadata,
        DropMissingMetadata,
    ):
        _validate_drop(
            metadata,
            operation,
        )

    elif isinstance(
        metadata,
        (
            NumericConversionMetadata,
            DatetimeConversionMetadata,
        ),
    ):
        _validate_conversion(
            metadata,
            operation,
            before,
            after,
        )

    else:
        raise ValueError(
            "Unsupported cleaning metadata contract."
        )

    return metadata
