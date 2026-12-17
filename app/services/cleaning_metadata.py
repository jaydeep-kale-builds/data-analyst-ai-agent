"""Adapt and verify cleaning engine metadata."""

import numpy as np
import pandas as pd

from app.tools import cleaning as cleaning_engines

from pydantic import TypeAdapter

from app.schemas.audit import DuplicateRemovalAudit

from app.schemas.cleaning_metadata import (
    CleaningOperationMetadata,
    NormalizeColumnsMetadata,
    FillMissingMetadata,
    DropMissingMetadata,
    NumericConversionMetadata,
    DatetimeConversionMetadata,
    DropColumnsMetadata,
    CleanTextMetadata,
    ReplaceValuesMetadata,
    HandleInfinityMetadata,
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

    if name == "drop_columns":

        columns = payload.get("columns")

        _require(
            type(columns) in (list, tuple),
            "Invalid metadata removed columns.",
        )

        payload["columns"] = tuple(columns)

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
            DropColumnsMetadata,
            CleanTextMetadata,
            ReplaceValuesMetadata,
            HandleInfinityMetadata,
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
        if set(expected_subset) == set(before.columns)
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


def _validate_drop_columns(
    metadata: DropColumnsMetadata,
    operation: object,
    before: pd.DataFrame,
    after: pd.DataFrame,
) -> None:
    """Verify actual column removal and retained data."""

    _require(
        metadata.columns == operation.columns,
        "Removed column configuration mismatch.",
    )

    _require(
        before.columns.is_unique,
        "Source columns must be unique.",
    )

    _require(
        all(
            column in before.columns
            for column in operation.columns
        ),
        "Requested removal column does not exist.",
    )

    removed = set(operation.columns)

    retained_positions = [
        position
        for position, column in enumerate(before.columns)
        if column not in removed
    ]

    _require(
        bool(retained_positions),
        "Column removal cannot produce an empty schema.",
    )

    _require(
        metadata.columns_before == before.shape[1],
        "Source column count mismatch.",
    )

    _require(
        metadata.columns_after == after.shape[1],
        "Output column count mismatch.",
    )

    _require(
        metadata.columns_removed
        == before.shape[1] - after.shape[1],
        "Actual removed column count mismatch.",
    )

    pd.testing.assert_frame_equal(
        after,
        before.iloc[:, retained_positions],
        check_exact=True,
        check_dtype=True,
        check_index_type=True,
        check_column_type=True,
    )


def _validate_target_evidence(
    metadata,
    operation: object,
    before: pd.DataFrame,
    after: pd.DataFrame,
) -> tuple[pd.Series, pd.Series]:
    """Validate common target-column runtime evidence."""

    _require(
        metadata.column == operation.column,
        "Metadata target column mismatch.",
    )

    _require(
        before.columns.is_unique
        and after.columns.is_unique,
        "Metadata columns must be unique.",
    )

    _require(
        before.columns.identical(after.columns),
        "Target transformation changed column labels.",
    )

    _require(
        before.dtypes.equals(after.dtypes),
        "Target transformation changed dataset dtypes.",
    )

    original = _get_column(before, operation.column)
    cleaned = _get_column(after, operation.column)

    _require(
        original.dtype == cleaned.dtype,
        "Target storage dtype changed.",
    )

    _require(
        metadata.dtype_before == str(original.dtype),
        "Metadata source dtype mismatch.",
    )

    _require(
        metadata.dtype_after == str(cleaned.dtype),
        "Metadata output dtype mismatch.",
    )

    _require(
        metadata.missing_before == _missing_count(original),
        "Metadata source missing count mismatch.",
    )

    _require(
        metadata.missing_after == _missing_count(cleaned),
        "Metadata output missing count mismatch.",
    )

    return original, cleaned


def _validate_retained_columns(
    before: pd.DataFrame,
    after: pd.DataFrame,
    column: str,
) -> None:
    """Verify row identity and all non-target columns."""

    _require(
        before.index.identical(after.index),
        "Target transformation changed row indices.",
    )

    _require(
        before.shape == after.shape,
        "Target transformation changed dataset dimensions.",
    )

    target_position = before.columns.get_loc(column)

    other_positions = [
        position
        for position in range(before.shape[1])
        if position != target_position
    ]

    pd.testing.assert_frame_equal(
        after.iloc[:, other_positions],
        before.iloc[:, other_positions],
        check_exact=True,
        check_dtype=True,
        check_index_type=True,
        check_column_type=True,
    )


def _validate_preserved_scalar(
    original,
    actual,
    *,
    object_storage: bool,
) -> None:
    """Verify retained scalar values and object sentinel types."""

    if object_storage:

        _require(
            type(original) is type(actual),
            "Retained object scalar type changed.",
        )

        if original is None:
            _require(
                actual is None,
                "Retained None sentinel changed.",
            )

        elif original is pd.NA:
            _require(
                actual is pd.NA,
                "Retained pandas NA sentinel changed.",
            )

        elif original is pd.NaT:
            _require(
                actual is pd.NaT,
                "Retained pandas NaT sentinel changed.",
            )

    _require(
        cleaning_engines._replacement_scalar_equal(
            original,
            actual,
        ),
        "Retained target observation changed.",
    )


def _validate_clean_text(
    metadata: CleanTextMetadata,
    operation: object,
    before: pd.DataFrame,
    after: pd.DataFrame,
) -> None:
    """Verify deterministic text transformation evidence."""

    _require(
        metadata.strip_whitespace
        == operation.strip_whitespace,
        "Text stripping configuration mismatch.",
    )

    _require(
        metadata.collapse_whitespace
        == operation.collapse_whitespace,
        "Text whitespace configuration mismatch.",
    )

    _require(
        metadata.case == operation.case,
        "Text case configuration mismatch.",
    )

    original, cleaned = _validate_target_evidence(
        metadata,
        operation,
        before,
        after,
    )

    _validate_retained_columns(
        before,
        after,
        operation.column,
    )

    object_storage = pd.api.types.is_object_dtype(
        original.dtype
    )

    _require(
        object_storage
        or isinstance(original.dtype, pd.StringDtype),
        "Unsupported text metadata storage dtype.",
    )

    missing = original.isna().to_numpy(dtype=bool)

    _require(
        np.array_equal(
            missing,
            cleaned.isna().to_numpy(dtype=bool),
        ),
        "Text transformation changed missing positions.",
    )

    changed = 0

    for position, (source, actual) in enumerate(
        zip(original, cleaned, strict=True)
    ):

        if missing[position]:

            _validate_preserved_scalar(
                source,
                actual,
                object_storage=object_storage,
            )

            continue

        _require(
            isinstance(source, str)
            and isinstance(actual, str),
            "Text transformation contains non-text values.",
        )

        expected = cleaning_engines._transform_cleaning_text(
            source,
            operation,
        )

        _require(
            actual == expected,
            "Stored text transformation is incorrect.",
        )

        changed += int(expected != source)

    _require(
        metadata.values_changed == changed,
        "Text transformation count mismatch.",
    )


def _validate_replace_values(
    metadata: ReplaceValuesMetadata,
    operation: object,
    before: pd.DataFrame,
    after: pd.DataFrame,
) -> None:
    """Verify type-aware explicit replacement evidence."""

    original, cleaned = _validate_target_evidence(
        metadata,
        operation,
        before,
        after,
    )

    _validate_retained_columns(
        before,
        after,
        operation.column,
    )

    storage_kind = (
        cleaning_engines._replacement_storage_kind(
            original
        )
    )

    object_storage = storage_kind == "object"

    old_kind = cleaning_engines.get_duplicate_scalar_kind(
        operation.old_value
    )

    _require(
        object_storage or old_kind == storage_kind,
        "Replacement source scalar type mismatch.",
    )

    replacement = (
        cleaning_engines._prepare_explicit_replacement(
            original,
            operation.new_value,
            storage_kind,
        )
    )

    replace_with_missing = operation.new_value is None

    _require(
        metadata.replacement_with_missing
        == replace_with_missing,
        "Replacement missing policy mismatch.",
    )

    missing = original.isna().to_numpy(dtype=bool)

    expected_missing = missing.copy()

    replaced = 0

    for position, (source, actual) in enumerate(
        zip(original, cleaned, strict=True)
    ):

        if missing[position]:

            _validate_preserved_scalar(
                source,
                actual,
                object_storage=object_storage,
            )

            continue

        source_kind = (
            cleaning_engines.get_duplicate_scalar_kind(
                source
            )
        )

        _require(
            source_kind in (
                "string",
                "integer",
                "float",
                "boolean",
            ),
            "Unsupported replacement source observation.",
        )

        matches = (
            cleaning_engines._replacement_scalar_equal(
                source,
                operation.old_value,
            )
        )

        if not matches:

            _validate_preserved_scalar(
                source,
                actual,
                object_storage=object_storage,
            )

            continue

        replaced += 1

        if replace_with_missing:

            expected_missing[position] = True

            _require(
                bool(pd.isna(actual)),
                "Missing replacement was not stored.",
            )

            if object_storage:
                _require(
                    actual is None,
                    "Object missing replacement is incorrect.",
                )

        else:

            _require(
                cleaning_engines._replacement_scalar_equal(
                    actual,
                    replacement,
                ),
                "Stored replacement value is incorrect.",
            )

    _require(
        np.array_equal(
            expected_missing,
            cleaned.isna().to_numpy(dtype=bool),
        ),
        "Replacement missing positions mismatch.",
    )

    _require(
        metadata.values_replaced == replaced,
        "Explicit replacement count mismatch.",
    )


def _validate_handle_infinity(
    metadata: HandleInfinityMetadata,
    operation: object,
    before: pd.DataFrame,
    after: pd.DataFrame,
) -> None:
    """Verify infinity classification and treatment evidence."""

    _require(
        metadata.strategy == operation.strategy,
        "Infinity handling strategy mismatch.",
    )

    original, cleaned = _validate_target_evidence(
        metadata,
        operation,
        before,
        after,
    )

    storage_kind = (
        cleaning_engines._replacement_storage_kind(
            original
        )
    )

    object_storage = storage_kind == "object"

    positive, negative, missing = (
        cleaning_engines._build_infinity_masks(
            original,
            storage_kind,
        )
    )

    after_positive, after_negative, after_missing = (
        cleaning_engines._build_infinity_masks(
            cleaned,
            storage_kind,
        )
    )

    infinity_mask = positive | negative

    infinity_count = int(infinity_mask.sum())

    _require(
        metadata.positive_infinity_count
        == int(positive.sum()),
        "Positive infinity count mismatch.",
    )

    _require(
        metadata.negative_infinity_count
        == int(negative.sum()),
        "Negative infinity count mismatch.",
    )

    _require(
        metadata.infinity_before == infinity_count,
        "Source infinity count mismatch.",
    )

    _require(
        metadata.infinity_after
        == int((after_positive | after_negative).sum())
        == 0,
        "Output infinity count mismatch.",
    )

    if operation.strategy == "drop_rows":

        retained_positions = np.flatnonzero(
            ~infinity_mask
        )

        _require(
            len(retained_positions) > 0,
            "Infinity removal cannot remove every row.",
        )

        _require(
            metadata.rows_removed == infinity_count,
            "Infinity row removal count mismatch.",
        )

        _require(
            metadata.values_replaced == 0,
            "Infinity row removal reported replacements.",
        )

        expected = (
            before.iloc[retained_positions]
            if infinity_count
            else before
        )

        pd.testing.assert_frame_equal(
            after,
            expected,
            check_exact=True,
            check_dtype=True,
            check_index_type=True,
            check_column_type=True,
        )

        _require(
            np.array_equal(
                missing[retained_positions],
                after_missing,
            ),
            "Retained infinity missing positions mismatch.",
        )

        for source, actual in zip(
            expected[operation.column],
            cleaned,
            strict=True,
        ):

            _validate_preserved_scalar(
                source,
                actual,
                object_storage=object_storage,
            )

        return

    _validate_retained_columns(
        before,
        after,
        operation.column,
    )

    _require(
        metadata.rows_removed == 0,
        "Infinity replacement removed rows.",
    )

    _require(
        metadata.values_replaced == infinity_count,
        "Infinity replacement count mismatch.",
    )

    replacement = None

    expected_missing = missing.copy()

    if operation.strategy == "replace_with_constant":

        replacement = (
            cleaning_engines._prepare_infinity_constant(
                original,
                operation.value,
                storage_kind,
            )
        )

    elif operation.strategy == "replace_with_missing":

        expected_missing |= infinity_mask

        if infinity_count:
            cleaning_engines._prepare_explicit_replacement(
                original,
                None,
                storage_kind,
            )

    else:
        raise ValueError(
            "Unsupported infinity handling strategy."
        )

    _require(
        np.array_equal(
            expected_missing,
            after_missing,
        ),
        "Infinity replacement missing positions mismatch.",
    )

    for position, (source, actual) in enumerate(
        zip(original, cleaned, strict=True)
    ):

        if not infinity_mask[position]:

            _validate_preserved_scalar(
                source,
                actual,
                object_storage=object_storage,
            )

            continue

        if operation.strategy == "replace_with_missing":

            _require(
                bool(pd.isna(actual)),
                "Infinity missing replacement is incorrect.",
            )

            if object_storage:
                _require(
                    actual is None,
                    "Infinity object missing sentinel is incorrect.",
                )

        else:

            _require(
                cleaning_engines._replacement_scalar_equal(
                    actual,
                    replacement,
                ),
                "Infinity constant replacement is incorrect.",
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

    elif isinstance(metadata, DropColumnsMetadata):

        _validate_drop_columns(
            metadata,
            operation,
            before,
            after,
        )

    elif isinstance(metadata, CleanTextMetadata):

        _validate_clean_text(
            metadata,
            operation,
            before,
            after,
        )

    elif isinstance(metadata, ReplaceValuesMetadata):

        _validate_replace_values(
            metadata,
            operation,
            before,
            after,
        )

    elif isinstance(metadata, HandleInfinityMetadata):

        _validate_handle_infinity(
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
