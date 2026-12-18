"""Read-only data quality evidence collection.

This service observes source data without performing cleaning,
renaming, coercion, imputation, or record removal.

Structural evidence is collected independently of whether the
source is eligible for full assessment or cleaning execution.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from collections import Counter

from app.schemas.data_quality import (
    ColumnNormalizationEvidence,
    NormalizationQualityEvidence,
    StructuralQualityEvidence,
)
from app.tools.cleaning import (
    DataCleaningError,
    normalize_column_name,
)


class DataQualityError(Exception):
    """Raised when data quality evidence cannot be collected safely."""


def validate_quality_source(df: pd.DataFrame) -> None:
    """Require a supported DataFrame input without rejecting emptiness.

    Empty dimensions and invalid column labels are evidence to
    report, rather than input errors for structural assessment.

    DataFrame subclasses are not currently part of the supported
    source contract.
    """
    if type(df) is not pd.DataFrame:
        raise DataQualityError(
            "Data quality assessment requires a pandas DataFrame."
        )


def collect_structural_evidence(
    df: pd.DataFrame,
) -> StructuralQualityEvidence:
    """Collect positional structural evidence without modifying data.

    Duplicate column positions include every member of a duplicate
    label group.

    Duplicate index member counts include every repeated index
    occurrence, while excess counts exclude the first occurrence
    in each duplicate group.

    Row index duplication is independent of record duplication.

    Raises:
        DataQualityError: If the source type is unsupported or
            structural comparison cannot be completed safely.
    """
    validate_quality_source(df)

    rows, columns = df.shape

    non_string_positions: list[int] = []
    blank_positions: list[int] = []

    try:
        for position, label in enumerate(df.columns):
            if not isinstance(label, str):
                non_string_positions.append(position)
            elif not label.strip():
                blank_positions.append(position)

        column_members = df.columns.duplicated(
            keep=False
        )

        index_members = df.index.duplicated(
            keep=False
        )

        index_excess = df.index.duplicated(
            keep="first"
        )

    except (TypeError, ValueError, NotImplementedError) as exc:
        raise DataQualityError(
            "Structural label or index comparison is unsupported."
        ) from exc

    duplicate_column_positions = tuple(
        int(position)
        for position in np.flatnonzero(column_members)
    )

    return StructuralQualityEvidence(
        rows=int(rows),
        columns=int(columns),
        non_string_column_positions=tuple(
            non_string_positions
        ),
        blank_column_positions=tuple(
            blank_positions
        ),
        duplicate_column_positions=duplicate_column_positions,
        duplicate_index_member_rows=int(
            index_members.sum()
        ),
        duplicate_index_excess_rows=int(
            index_excess.sum()
        ),
        column_index_levels=int(
            df.columns.nlevels
        ),
        row_index_levels=int(
            df.index.nlevels
        ),
    )


def collect_normalization_evidence(
    df: pd.DataFrame,
) -> NormalizationQualityEvidence:
    """Inspect normalization candidates without renaming columns.

    Every source column position receives exactly one candidate.

    Non-string labels are not coerced into strings. Blank labels
    and labels rejected by the existing normalization engine are
    represented explicitly.

    Normalization collisions are reported without resolving them.

    Successful candidate generation does not authorize cleaning
    or establish that the source has a supported structure.
    """
    validate_quality_source(df)

    candidates: list[ColumnNormalizationEvidence] = []
    normalized_counts: Counter[str] = Counter()

    for position, label in enumerate(df.columns):
        if not isinstance(label, str):
            candidate = ColumnNormalizationEvidence(
                position=position,
                original_name=None,
                normalized_name=None,
                status="non_string",
            )

        elif not label.strip():
            candidate = ColumnNormalizationEvidence(
                position=position,
                original_name=label,
                normalized_name=None,
                status="blank",
            )

        else:
            try:
                normalized = normalize_column_name(label)

            except DataCleaningError:
                candidate = ColumnNormalizationEvidence(
                    position=position,
                    original_name=label,
                    normalized_name=None,
                    status="unusable",
                )

            else:
                candidate = ColumnNormalizationEvidence(
                    position=position,
                    original_name=label,
                    normalized_name=normalized,
                    status=(
                        "unchanged"
                        if normalized == label
                        else "changed"
                    ),
                )

                normalized_counts[normalized] += 1

        candidates.append(candidate)

    collision_names = tuple(
        sorted(
            name
            for name, count in normalized_counts.items()
            if count > 1
        )
    )

    return NormalizationQualityEvidence(
        columns=int(df.shape[1]),
        candidates=tuple(candidates),
        collision_names=collision_names,
    )


def collect_missing_mask(series: pd.Series) -> "np.ndarray":
    """Return a positional Boolean mask for stored missing values.

    Missing detection follows pandas Series.isna semantics.
    Unsupported missing-value detection fails explicitly.

    The returned mask is independent of source storage.
    """
    import numpy as np
    from decimal import InvalidOperation

    if type(series) is not pd.Series:
        raise DataQualityError(
            "Missing-value assessment requires a pandas Series."
        )

    try:
        detected = series.isna()

        if type(detected) is not pd.Series:
            raise DataQualityError(
                "Missing-value detection returned an invalid result."
            )

        if not detected.index.equals(series.index):
            raise DataQualityError(
                "Missing-value detection changed source alignment."
            )

        mask = detected.to_numpy(copy=True)

    except (
        TypeError,
        ValueError,
        NotImplementedError,
        InvalidOperation,
    ) as exc:
        raise DataQualityError(
            "Missing-value detection is unsupported for this column."
        ) from exc

    if (
        type(mask) is not np.ndarray
        or mask.dtype != np.dtype(bool)
        or mask.ndim != 1
        or mask.shape != (len(series),)
    ):
        raise DataQualityError(
            "Missing-value detection returned an invalid mask."
        )

    return mask


def classify_physical_scalar(value: object) -> str:
    """Classify a non-missing stored scalar without coercion.

    Missing-value detection is a separate responsibility.
    Arbitrary custom subclasses are classified conservatively.

    Physical classification does not establish distinct-value
    equality or eligibility for a cleaning operation.
    """
    import numpy as np
    from datetime import date, datetime

    value_type = type(value)

    if value_type is str or value_type is np.str_:
        return "string"

    if value_type is bool or value_type is np.bool_:
        return "boolean"

    if value_type in (
        datetime,
        pd.Timestamp,
        np.datetime64,
    ):
        return "datetime"

    if value_type is date:
        return "date"

    if isinstance(value, np.timedelta64):
        return "other"

    if value_type is int:
        return "integer"

    if (
        isinstance(value, np.integer)
        and value_type in np.sctypeDict.values()
    ):
        return "integer"

    if value_type is float:
        return "float"

    if (
        isinstance(value, np.floating)
        and value_type in np.sctypeDict.values()
    ):
        return "float"

    return "other"


def collect_type_evidence(
    series: pd.Series,
) -> "ColumnTypeEvidence":
    """Collect mutually exclusive physical-type observations.

    Classification follows stored values rather than inferred
    semantic types or the declared column dtype.

    Missing observations are excluded from scalar classification.
    No coercion or source modification is performed.
    """
    from app.schemas.data_quality import ColumnTypeEvidence

    if type(series) is not pd.Series:
        raise DataQualityError(
            "Physical-type assessment requires a pandas Series."
        )

    row_count = len(series)

    if row_count == 0:
        raise DataQualityError(
            "Physical-type assessment requires a non-empty column."
        )

    missing_mask = collect_missing_mask(series)

    counts = {
        "string": 0,
        "integer": 0,
        "float": 0,
        "boolean": 0,
        "datetime": 0,
        "date": 0,
        "other": 0,
    }

    missing_count = int(missing_mask.sum())

    for value, missing in zip(
        series,
        missing_mask,
        strict=True,
    ):
        if missing:
            continue

        kind = classify_physical_scalar(value)

        if type(kind) is not str or kind not in counts:
            raise DataQualityError(
                "Physical scalar classification returned an invalid category."
            )

        counts[kind] += 1

    if missing_count + sum(counts.values()) != row_count:
        raise DataQualityError(
            "Physical-type counts do not reconcile with the source."
        )

    return ColumnTypeEvidence(
        row_count=row_count,
        missing_count=missing_count,
        string_count=counts["string"],
        integer_count=counts["integer"],
        float_count=counts["float"],
        boolean_count=counts["boolean"],
        datetime_count=counts["datetime"],
        date_count=counts["date"],
        other_count=counts["other"],
    )


def collect_text_evidence(
    series: pd.Series,
) -> "TextQualityEvidence":
    """Collect aggregate text issues without modifying the source.

    Only supported physical string observations are inspected.
    Missing and non-string observations are excluded.

    Empty strings are distinct from whitespace-only strings.
    Repeated internal whitespace is evaluated after removing
    outer whitespace. Individual issue categories may overlap,
    but each affected string contributes once to the union.

    Text evidence does not establish cleaning eligibility.
    """
    import re

    from app.schemas.data_quality import TextQualityEvidence

    if type(series) is not pd.Series:
        raise DataQualityError(
            "Text assessment requires a pandas Series."
        )

    row_count = len(series)

    if row_count == 0:
        raise DataQualityError(
            "Text assessment requires a non-empty column."
        )

    missing_mask = collect_missing_mask(series)
    missing_count = int(missing_mask.sum())

    string_count = 0
    non_string_count = 0

    empty_string_count = 0
    whitespace_only_count = 0
    outer_whitespace_count = 0
    repeated_internal_whitespace_count = 0
    affected_string_count = 0

    valid_categories = {
        "string",
        "integer",
        "float",
        "boolean",
        "datetime",
        "date",
        "other",
    }

    repeated_whitespace = re.compile(r"\s{2,}")

    for value, missing in zip(
        series,
        missing_mask,
        strict=True,
    ):

        if missing:
            continue

        kind = classify_physical_scalar(value)

        if type(kind) is not str or kind not in valid_categories:
            raise DataQualityError(
                "Physical scalar classification returned an invalid category."
            )

        if kind != "string":
            non_string_count += 1
            continue

        string_count += 1

        stripped = value.strip()

        is_empty = value == ""

        is_whitespace_only = (
            not is_empty and stripped == ""
        )

        has_outer_whitespace = value != stripped

        has_repeated_internal_whitespace = (
            repeated_whitespace.search(stripped)
            is not None
        )

        empty_string_count += int(is_empty)

        whitespace_only_count += int(
            is_whitespace_only
        )

        outer_whitespace_count += int(
            has_outer_whitespace
        )

        repeated_internal_whitespace_count += int(
            has_repeated_internal_whitespace
        )

        affected_string_count += int(
            is_empty
            or is_whitespace_only
            or has_outer_whitespace
            or has_repeated_internal_whitespace
        )

    if (
        missing_count
        + string_count
        + non_string_count
        != row_count
    ):
        raise DataQualityError(
            "Text observation counts do not reconcile with the source."
        )

    return TextQualityEvidence(
        row_count=row_count,
        missing_count=missing_count,
        string_count=string_count,
        outer_whitespace_count=outer_whitespace_count,
        empty_string_count=empty_string_count,
        whitespace_only_count=whitespace_only_count,
        repeated_internal_whitespace_count=(
            repeated_internal_whitespace_count
        ),
        affected_string_count=affected_string_count,
    )


def collect_infinity_evidence(
    series: pd.Series,
) -> "InfinityQualityEvidence":
    """Collect supported floating-point infinity observations.

    Missing observations are excluded before classification.
    Only supported physical floating-point values are inspected.

    Textual, Decimal, complex and arbitrary custom scalar
    infinities are outside this evidence contract.

    Detection does not establish cleaning eligibility.
    No coercion or source modification is performed.
    """
    import numpy as np

    from app.schemas.data_quality import InfinityQualityEvidence

    if type(series) is not pd.Series:
        raise DataQualityError(
            "Infinity assessment requires a pandas Series."
        )

    row_count = len(series)

    if row_count == 0:
        raise DataQualityError(
            "Infinity assessment requires a non-empty column."
        )

    missing_mask = collect_missing_mask(series)
    missing_count = int(missing_mask.sum())

    positive_infinity_count = 0
    negative_infinity_count = 0

    float_count = 0
    non_float_count = 0

    valid_categories = {
        "string",
        "integer",
        "float",
        "boolean",
        "datetime",
        "date",
        "other",
    }

    for value, missing in zip(
        series,
        missing_mask,
        strict=True,
    ):

        if missing:
            continue

        kind = classify_physical_scalar(value)

        if type(kind) is not str or kind not in valid_categories:
            raise DataQualityError(
                "Physical scalar classification returned an invalid category."
            )

        if kind != "float":
            non_float_count += 1
            continue

        float_count += 1

        positive = np.isposinf(value)
        negative = np.isneginf(value)

        if (
            type(positive) not in (bool, np.bool_)
            or type(negative) not in (bool, np.bool_)
        ):
            raise DataQualityError(
                "Infinity detection returned an invalid scalar result."
            )

        if positive and negative:
            raise DataQualityError(
                "Positive and negative infinity observations overlap."
            )

        positive_infinity_count += int(positive)
        negative_infinity_count += int(negative)

    if (
        missing_count + float_count + non_float_count
        != row_count
    ):
        raise DataQualityError(
            "Infinity observation counts do not reconcile with the source."
        )

    if (
        positive_infinity_count + negative_infinity_count
        > float_count
    ):
        raise DataQualityError(
            "Infinity counts exceed supported floating-point observations."
        )

    return InfinityQualityEvidence(
        row_count=row_count,
        missing_count=missing_count,
        positive_infinity_count=positive_infinity_count,
        negative_infinity_count=negative_infinity_count,
    )


def _is_supported_distinct_scalar(
    value: object,
    *,
    depth: int = 0,
) -> bool:
    """Return whether a stored value has supported distinct semantics.

    Exact types are required. Arbitrary subclasses and custom
    comparison implementations are not accepted.

    Tuple members are checked recursively with a bounded depth.
    This is a conservative eligibility policy, not a universal
    guarantee of Python equality or hashing behavior.
    """
    import numpy as np

    from datetime import date, datetime, timedelta, timezone
    from decimal import Decimal
    from fractions import Fraction
    from zoneinfo import ZoneInfo

    if depth > 32:
        return False

    value_type = type(value)

    if value_type in (
        str,
        bytes,
        bool,
        int,
        float,
        complex,
        Fraction,
        date,
        timedelta,
        pd.Timedelta,
    ):
        return True

    if value_type is Decimal:
        return not value.is_nan()

    if value_type in (datetime, pd.Timestamp):

        tz = value.tzinfo

        return (
            tz is None
            or type(tz) in (timezone, ZoneInfo)
        )

    if value_type is tuple:

        for member in value:

            if member is None:
                continue

            member_type = type(member)

            if member is pd.NA or member is pd.NaT:
                return False

            if member_type in (float, complex):

                if np.isnan(member):
                    return False

            if (
                isinstance(
                    member,
                    (np.floating, np.complexfloating),
                )
                and member_type in np.sctypeDict.values()
                and np.isnan(member)
            ):
                return False

            if member_type in (
                np.datetime64,
                np.timedelta64,
            ) and np.isnat(member):
                return False

            if not _is_supported_distinct_scalar(
                member,
                depth=depth + 1,
            ):
                return False

        return True

    if value_type in (
        np.str_,
        np.bytes_,
        np.bool_,
        np.datetime64,
        np.timedelta64,
    ):
        return True

    if (
        isinstance(
            value,
            (
                np.integer,
                np.floating,
                np.complexfloating,
            ),
        )
        and value_type in np.sctypeDict.values()
    ):
        return True

    return False


def collect_distinct_count(
    series: pd.Series,
) -> int | None:
    """Collect supported non-missing distinct-value cardinality.

    Missing observations follow the verified positional mask.
    Supported values retain pandas storage-specific equality.

    Unsupported scalar or storage comparisons return None.
    Invalid inputs and corrupted dependency results fail explicitly.
    Unexpected dependency failures are not suppressed.

    No source modification or value coercion is performed.
    """
    import numpy as np

    if type(series) is not pd.Series:
        raise DataQualityError(
            "Distinct-value assessment requires a pandas Series."
        )

    row_count = len(series)

    if row_count == 0:
        raise DataQualityError(
            "Distinct-value assessment requires a non-empty column."
        )

    missing_mask = collect_missing_mask(series)

    if (
        type(missing_mask) is not np.ndarray
        or missing_mask.dtype != np.dtype(bool)
        or missing_mask.ndim != 1
        or missing_mask.shape != (row_count,)
    ):
        raise DataQualityError(
            "Distinct-value assessment received an invalid missing mask."
        )

    non_missing_count = row_count - int(missing_mask.sum())

    if non_missing_count == 0:
        return 0

    storage_type = type(series.array)

    supported_storage = (
        pd.arrays.NumpyExtensionArray,
        pd.arrays.IntegerArray,
        pd.arrays.FloatingArray,
        pd.arrays.BooleanArray,
        pd.arrays.StringArray,
        pd.arrays.ArrowStringArray,
        pd.arrays.Categorical,
        pd.arrays.DatetimeArray,
        pd.arrays.TimedeltaArray,
        pd.arrays.SparseArray,
    )

    if storage_type not in supported_storage:
        return None

    inspected = 0

    for value, missing in zip(
        series,
        missing_mask,
        strict=True,
    ):

        if missing:
            continue

        supported = _is_supported_distinct_scalar(value)

        if type(supported) is not bool:
            raise DataQualityError(
                "Distinct scalar eligibility returned an invalid result."
            )

        if not supported:
            return None

        inspected += 1

    if inspected != non_missing_count:
        raise DataQualityError(
            "Distinct-value observations do not reconcile with the source."
        )

    positions = np.flatnonzero(~missing_mask)

    filtered = series.iloc[positions]

    if (
        type(filtered) is not pd.Series
        or len(filtered) != non_missing_count
        or filtered.dtype != series.dtype
    ):
        raise DataQualityError(
            "Distinct-value filtering changed the source contract."
        )

    try:

        distinct = filtered.nunique(dropna=False)

    except (TypeError, ValueError, NotImplementedError):
        return None

    if type(distinct) is int:

        count = distinct

    elif (
        isinstance(distinct, np.integer)
        and type(distinct) in np.sctypeDict.values()
        and not isinstance(distinct, np.timedelta64)
    ):

        count = int(distinct)

    else:

        raise DataQualityError(
            "Distinct-value counting returned an invalid count type."
        )

    if not 1 <= count <= non_missing_count:
        raise DataQualityError(
            "Distinct-value count contradicts non-missing observations."
        )

    return count


def collect_column_evidence(
    series: pd.Series,
    *,
    column: str,
) -> "ColumnQualityEvidence":
    """Collect validated aggregate quality evidence for one column.

    The explicit column label is preserved without normalization.
    Missing observations are excluded from distinct-value evidence.

    Unsupported distinct-value semantics are represented by None.
    The source Series is never intentionally modified.

    Existing evidence collectors retain their independent contracts.
    Cross-collector consistency is enforced by the aggregate schema.
    """
    from app.schemas.data_quality import ColumnQualityEvidence

    if type(series) is not pd.Series:
        raise DataQualityError(
            "Column evidence requires an exact pandas Series."
        )

    if len(series) == 0:
        raise DataQualityError(
            "Column evidence requires at least one observation."
        )

    if type(column) is not str or not column:
        raise DataQualityError(
            "Column label must be a non-empty string."
        )

    row_count = len(series)
    dtype = str(series.dtype)

    physical = collect_type_evidence(series)
    text = collect_text_evidence(series)
    infinity = collect_infinity_evidence(series)
    distinct = collect_distinct_count(series)

    return ColumnQualityEvidence(
        column=column,
        dtype=dtype,
        row_count=row_count,
        missing_count=physical.missing_count,
        distinct_non_missing_count=distinct,
        type_evidence=physical,
        text_evidence=text,
        infinity_evidence=infinity,
    )


def collect_dataset_summary(
    df: pd.DataFrame,
    *,
    columns: tuple["ColumnQualityEvidence", ...],
) -> "DatasetQualitySummary":
    """Aggregate verified column evidence and positional missing masks."""
    from app.schemas.data_quality import (
        ColumnQualityEvidence,
        DatasetQualitySummary,
    )

    validate_quality_source(df)

    rows, width = df.shape

    if rows == 0 or width == 0:
        raise DataQualityError(
            "Dataset summary requires nonempty dimensions."
        )

    names = tuple(df.columns)

    if (
        df.columns.nlevels != 1
        or any(
            type(name) is not str or not name.strip()
            for name in names
        )
        or len(set(names)) != width
    ):
        raise DataQualityError(
            "Dataset summary requires supported column labels."
        )

    if type(columns) is not tuple or len(columns) != width:
        raise DataQualityError(
            "Column evidence must cover every dataset column."
        )

    affected_rows = np.zeros(rows, dtype=bool)

    for position, evidence in enumerate(columns):

        if type(evidence) is not ColumnQualityEvidence:
            raise DataQualityError(
                "Invalid column evidence type."
            )

        evidence = ColumnQualityEvidence.model_validate(evidence)

        series = df.iloc[:, position]

        if (
            evidence.column != names[position]
            or evidence.row_count != rows
            or evidence.dtype != str(series.dtype)
        ):
            raise DataQualityError(
                "Column evidence does not match dataset structure."
            )

        mask = collect_missing_mask(series)

        if (
            type(mask) is not np.ndarray
            or mask.dtype != np.dtype(bool)
            or mask.shape != (rows,)
        ):
            raise DataQualityError(
                "Invalid positional missing mask."
            )

        if int(mask.sum()) != evidence.missing_count:
            raise DataQualityError(
                "Column missing evidence does not match source."
            )

        np.logical_or(
            affected_rows,
            mask,
            out=affected_rows,
        )

    return DatasetQualitySummary(
        row_count=rows,
        column_count=width,
        missing_cell_count=sum(
            evidence.missing_count for evidence in columns
        ),
        rows_with_missing_count=int(affected_rows.sum()),
        columns_with_missing_count=sum(
            evidence.missing_count > 0
            for evidence in columns
        ),
        entirely_missing_column_count=sum(
            evidence.is_entirely_missing
            for evidence in columns
        ),
        constant_column_count=sum(
            evidence.is_constant is True
            for evidence in columns
        ),
    )


def collect_duplicate_evidence(
    df: pd.DataFrame,
) -> "DuplicateQualityEvidence":
    """Collect exact row duplicate evidence without modifying the source.

    Unsupported equality semantics are reported as unavailable.
    Row index labels do not participate in duplicate comparison.
    """
    from app.schemas.data_quality import (
        DuplicateCountEvidence,
        DuplicateQualityEvidence,
    )

    validate_quality_source(df)

    rows, width = df.shape

    def unavailable(reason, names=()):
        return DuplicateQualityEvidence(
            total_rows=rows,
            total_columns=width,
            comparison_mode="exact",
            comparison_columns=names,
            status="unavailable",
            unavailable_reason=reason,
        )

    if rows == 0 or width == 0:
        return unavailable("empty_dataset")

    names = tuple(df.columns)

    if (
        df.columns.nlevels != 1
        or any(
            type(name) is not str or not name.strip()
            for name in names
        )
        or len(set(names)) != width
    ):
        return unavailable("invalid_column_structure")

    affected_rows = np.zeros(rows, dtype=bool)

    # Reuse the verified scalar eligibility contract.
    # Missing observations are excluded from eligibility checks.
    for position in range(width):

        series = df.iloc[:, position]
        mask = collect_missing_mask(series)

        if (
            type(mask) is not np.ndarray
            or mask.dtype != np.dtype(bool)
            or mask.shape != (rows,)
        ):
            raise DataQualityError(
                "Invalid duplicate comparison missing mask."
            )

        np.logical_or(
            affected_rows,
            mask,
            out=affected_rows,
        )

        for value in series.iloc[np.flatnonzero(~mask)]:

            supported = _is_supported_distinct_scalar(value)

            if type(supported) is not bool:
                raise DataQualityError(
                    "Invalid scalar eligibility result."
                )

            if not supported:
                return unavailable(
                    "unsupported_comparison_values",
                    names,
                )

    try:
        members = df.duplicated(keep=False)
        excess = df.duplicated(keep="first")
        reverse_excess = df.duplicated(keep="last")

    except (TypeError, ValueError, NotImplementedError):
        return unavailable(
            "unsupported_comparison_values",
            names,
        )

    masks = []

    for result in (members, excess, reverse_excess):

        if (
            type(result) is not pd.Series
            or result.dtype != np.dtype(bool)
            or len(result) != rows
            or not result.index.equals(df.index)
        ):
            return unavailable("verification_failed", names)

        masks.append(result.to_numpy(dtype=bool))

    member_mask, excess_mask, last_mask = masks

    if (
        np.any(excess_mask & ~member_mask)
        or np.any(last_mask & ~member_mask)
        or not np.array_equal(
            excess_mask | last_mask,
            member_mask,
        )
    ):
        return unavailable("verification_failed", names)

    member_count = int(member_mask.sum())
    excess_count = int(excess_mask.sum())
    last_count = int(last_mask.sum())

    if excess_count != last_count:
        return unavailable("verification_failed", names)

    groups = member_count - excess_count

    if (
        groups < 0
        or member_count < 2 * groups
        or (member_count > 0 and groups == 0)
    ):
        return unavailable("verification_failed", names)

    counts = DuplicateCountEvidence(
        total_rows=rows,
        duplicate_member_rows=member_count,
        duplicate_excess_rows=excess_count,
        duplicate_groups=groups,
        unique_rows=rows - member_count,
        rows_with_missing_keys=int(affected_rows.sum()),
    )

    return DuplicateQualityEvidence(
        total_rows=rows,
        total_columns=width,
        comparison_mode="exact",
        comparison_columns=names,
        status="available",
        counts=counts,
    )


def assess_data_quality(
    df: pd.DataFrame,
) -> "DataQualityReport":
    """Return a validated, non-destructive dataset quality report."""
    from app.schemas.data_quality import (
        DataQualityReport,
        DuplicateQualityEvidence,
    )

    validate_quality_source(df)

    structure = collect_structural_evidence(df)
    normalization = collect_normalization_evidence(df)

    if not structure.has_supported_column_structure:

        reason = (
            "empty_dataset"
            if structure.has_empty_dimensions
            else "invalid_column_structure"
        )

        duplicates = DuplicateQualityEvidence(
            total_rows=structure.rows,
            total_columns=structure.columns,
            comparison_mode="exact",
            comparison_columns=(),
            status="unavailable",
            unavailable_reason=reason,
        )

        return DataQualityReport(
            assessment_scope="structural_only",
            structure=structure,
            summary=None,
            columns=(),
            normalization=normalization,
            duplicates=duplicates,
        )

    columns = tuple(
        collect_column_evidence(
            df.iloc[:, position],
            column=name,
        )
        for position, name in enumerate(df.columns)
    )

    summary = collect_dataset_summary(
        df,
        columns=columns,
    )

    duplicates = collect_duplicate_evidence(df)

    return DataQualityReport(
        assessment_scope="full",
        structure=structure,
        summary=summary,
        columns=columns,
        normalization=normalization,
        duplicates=duplicates,
    )
