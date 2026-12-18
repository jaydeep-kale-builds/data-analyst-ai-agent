"""Strict evidence contracts for deterministic data quality analysis.

These models describe observed dataset properties.
They do not recommend or authorize transformations.
"""

from __future__ import annotations

from typing import Annotated

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)


NonNegativeCount = Annotated[int, Field(ge=0)]
PositiveCount = Annotated[int, Field(gt=0)]


class DataQualitySchema(BaseModel):
    """Strict and immutable data quality evidence base."""

    model_config = ConfigDict(
        strict=True,
        frozen=True,
        extra="forbid",
        allow_inf_nan=False,
        revalidate_instances="always",
    )


class DatasetQualitySummary(DataQualitySchema):
    """Aggregate observations for a nonempty dataset.

    constant_column_count counts confirmed constant columns only.
    Uncertain constant status is not included in this count.
    """

    row_count: PositiveCount
    column_count: PositiveCount
    missing_cell_count: NonNegativeCount
    rows_with_missing_count: NonNegativeCount
    columns_with_missing_count: NonNegativeCount
    entirely_missing_column_count: NonNegativeCount
    constant_column_count: NonNegativeCount

    @model_validator(mode="after")
    def validate_summary(self) -> DatasetQualitySummary:

        rows = self.row_count
        columns = self.column_count
        missing = self.missing_cell_count

        affected_rows = self.rows_with_missing_count
        affected_columns = self.columns_with_missing_count
        entirely_missing = self.entirely_missing_column_count
        constant = self.constant_column_count

        if missing > rows * columns:
            raise ValueError(
                "Missing cell count exceeds total cells."
            )

        if affected_rows > rows:
            raise ValueError(
                "Affected row count exceeds dataset rows."
            )

        if affected_columns > columns:
            raise ValueError(
                "Affected column count exceeds dataset columns."
            )

        if entirely_missing > affected_columns:
            raise ValueError(
                "Entirely missing columns exceed affected columns."
            )

        if constant + entirely_missing > columns:
            raise ValueError(
                "Constant and entirely missing columns overlap "
                "or exceed dataset columns."
            )

        if missing == 0:
            if affected_rows or affected_columns:
                raise ValueError(
                    "Zero missing cells require zero affected dimensions."
                )
        else:
            if not affected_rows or not affected_columns:
                raise ValueError(
                    "Missing cells require affected rows and columns."
                )

            if missing < max(
                affected_rows,
                affected_columns,
            ):
                raise ValueError(
                    "Missing cell count is below affected dimensions."
                )

            if missing > affected_rows * affected_columns:
                raise ValueError(
                    "Missing cell count exceeds affected cell capacity."
                )

        if entirely_missing and affected_rows != rows:
            raise ValueError(
                "Entirely missing columns require every row "
                "to contain missing values."
            )

        partial_columns = affected_columns - entirely_missing

        minimum_missing = (
            entirely_missing * rows + partial_columns
        )

        maximum_missing = (
            entirely_missing * rows
            + partial_columns * min(affected_rows, rows - 1)
        )

        if not minimum_missing <= missing <= maximum_missing:
            raise ValueError(
                "Missing cell count contradicts entirely "
                "missing column evidence."
            )

        return self

    @property
    def total_cell_count(self) -> int:
        """Return the total number of dataset cells."""

        return self.row_count * self.column_count

    @property
    def non_missing_cell_count(self) -> int:
        """Return the number of observed non-missing cells."""

        return self.total_cell_count - self.missing_cell_count

    @property
    def completeness_percentage(self) -> float:
        """Return completeness derived from verified counts."""

        return (
            self.non_missing_cell_count
            / self.total_cell_count
            * 100.0
        )

    @property
    def missing_percentage(self) -> float:
        """Return the missing-cell percentage."""

        return (
            self.missing_cell_count
            / self.total_cell_count
            * 100.0
        )


class TextQualityEvidence(DataQualitySchema):
    """Aggregate text observations for one column.

    Empty strings are excluded from whitespace-only counts.
    Other text observations may overlap.
    """

    row_count: PositiveCount
    missing_count: NonNegativeCount
    string_count: NonNegativeCount
    outer_whitespace_count: NonNegativeCount
    empty_string_count: NonNegativeCount
    whitespace_only_count: NonNegativeCount
    repeated_internal_whitespace_count: NonNegativeCount
    affected_string_count: NonNegativeCount

    @model_validator(mode="after")
    def validate_text_evidence(self) -> TextQualityEvidence:

        if self.missing_count > self.row_count:
            raise ValueError(
                "Missing count exceeds column rows."
            )

        if self.string_count > (
            self.row_count - self.missing_count
        ):
            raise ValueError(
                "String count exceeds non-missing rows."
            )

        counts = (
            self.outer_whitespace_count,
            self.empty_string_count,
            self.whitespace_only_count,
            self.repeated_internal_whitespace_count,
        )

        if any(count > self.string_count for count in counts):
            raise ValueError(
                "Text issue count exceeds string count."
            )

        if (
            self.empty_string_count
            + self.whitespace_only_count
            > self.string_count
        ):
            raise ValueError(
                "Empty and whitespace-only counts exceed string count."
            )

        if (
            self.whitespace_only_count
            > self.outer_whitespace_count
        ):
            raise ValueError(
                "Whitespace-only strings require outer whitespace."
            )

        nonblank_strings = (
            self.string_count
            - self.empty_string_count
            - self.whitespace_only_count
        )

        if (
            self.repeated_internal_whitespace_count
            > nonblank_strings
        ):
            raise ValueError(
                "Internal whitespace requires nonblank strings."
            )

        if self.outer_whitespace_count > (
            self.string_count - self.empty_string_count
        ):
            raise ValueError(
                "Empty strings cannot contain outer whitespace."
            )

        minimum_affected = (
            self.empty_string_count
            + max(
                self.outer_whitespace_count,
                self.whitespace_only_count
                + self.repeated_internal_whitespace_count,
            )
        )

        maximum_affected = min(
            self.string_count,
            self.empty_string_count
            + self.outer_whitespace_count
            + self.repeated_internal_whitespace_count,
        )

        if not (
            minimum_affected
            <= self.affected_string_count
            <= maximum_affected
        ):
            raise ValueError(
                "Affected string count contradicts text observations."
            )

        return self

    @property
    def non_string_count(self) -> int:
        """Return the number of non-missing non-string values."""

        return (
            self.row_count
            - self.missing_count
            - self.string_count
        )

    @property
    def has_issues(self) -> bool:
        """Return whether any text quality issue was observed."""

        return self.affected_string_count > 0


class InfinityQualityEvidence(DataQualitySchema):
    """Observed real-valued numerical infinity counts.

    Textual infinity tokens are not numerical infinity.
    This evidence does not establish cleaning feasibility.
    """

    row_count: PositiveCount
    missing_count: NonNegativeCount
    positive_infinity_count: NonNegativeCount
    negative_infinity_count: NonNegativeCount

    @model_validator(mode="after")
    def validate_infinity_evidence(self) -> InfinityQualityEvidence:

        if self.missing_count > self.row_count:
            raise ValueError(
                "Missing count exceeds column rows."
            )

        if self.infinity_count > (
            self.row_count - self.missing_count
        ):
            raise ValueError(
                "Infinity count exceeds non-missing rows."
            )

        return self

    @property
    def infinity_count(self) -> int:
        """Return the total observed numerical infinity count."""

        return (
            self.positive_infinity_count
            + self.negative_infinity_count
        )

    @property
    def infinity_percentage(self) -> float:
        """Return infinity count as a percentage of column rows."""

        return self.infinity_count / self.row_count * 100.0

    @property
    def has_issues(self) -> bool:
        """Return whether numerical infinity was observed."""

        return self.infinity_count > 0


class ColumnTypeEvidence(DataQualitySchema):
    """Mutually exclusive observed scalar type counts.

    Missing values are classified before scalar types.
    Boolean values are distinct from integers.
    Datetime values are distinct from date-only values.
    """

    row_count: PositiveCount
    missing_count: NonNegativeCount
    string_count: NonNegativeCount
    integer_count: NonNegativeCount
    float_count: NonNegativeCount
    boolean_count: NonNegativeCount
    datetime_count: NonNegativeCount
    date_count: NonNegativeCount
    other_count: NonNegativeCount

    @model_validator(mode="after")
    def validate_type_evidence(self) -> ColumnTypeEvidence:

        if self.missing_count > self.row_count:
            raise ValueError(
                "Missing count exceeds column rows."
            )

        if sum(self.type_counts) != self.non_missing_count:
            raise ValueError(
                "Scalar type counts must partition non-missing rows."
            )

        return self

    @property
    def type_counts(self) -> tuple[int, ...]:
        """Return mutually exclusive non-missing type counts."""

        return (
            self.string_count,
            self.integer_count,
            self.float_count,
            self.boolean_count,
            self.datetime_count,
            self.date_count,
            self.other_count,
        )

    @property
    def non_missing_count(self) -> int:
        """Return the number of non-missing values."""

        return self.row_count - self.missing_count

    @property
    def observed_type_count(self) -> int:
        """Return the number of observed scalar categories."""

        return sum(
            count > 0
            for count in self.type_counts
        )

    @property
    def has_mixed_types(self) -> bool:
        """Return whether multiple scalar categories occur."""

        return self.observed_type_count > 1


class ColumnQualityEvidence(DataQualitySchema):
    """Consolidated aggregate observations for one column.

    Unknown distinct-value evidence is represented by None.
    Mixed scalar categories are observations, not necessarily
    quality defects or transformation recommendations.
    """

    column: Annotated[str, Field(min_length=1)]
    dtype: Annotated[str, Field(min_length=1)]
    row_count: PositiveCount
    missing_count: NonNegativeCount
    distinct_non_missing_count: NonNegativeCount | None

    type_evidence: ColumnTypeEvidence
    text_evidence: TextQualityEvidence
    infinity_evidence: InfinityQualityEvidence

    @model_validator(mode="after")
    def validate_column_evidence(self) -> ColumnQualityEvidence:

        if self.missing_count > self.row_count:
            raise ValueError(
                "Missing count exceeds column rows."
            )

        if not self.dtype.strip():
            raise ValueError(
                "Column dtype must not be blank."
            )

        distinct = self.distinct_non_missing_count

        if self.non_missing_count == 0:

            if distinct != 0:
                raise ValueError(
                    "Entirely missing columns require zero distinct values."
                )

        elif distinct is not None:

            if not 1 <= distinct <= self.non_missing_count:
                raise ValueError(
                    "Distinct count contradicts non-missing rows."
                )

        for evidence in (
            self.type_evidence,
            self.text_evidence,
            self.infinity_evidence,
        ):

            if evidence.row_count != self.row_count:
                raise ValueError(
                    "Nested evidence row count mismatch."
                )

            if evidence.missing_count != self.missing_count:
                raise ValueError(
                    "Nested evidence missing count mismatch."
                )

        if (
            self.text_evidence.string_count
            != self.type_evidence.string_count
        ):
            raise ValueError(
                "Text and scalar string counts disagree."
            )

        if (
            self.infinity_evidence.infinity_count
            > self.type_evidence.float_count
        ):
            raise ValueError(
                "Infinity count exceeds floating-point values."
            )

        if distinct is not None:
            minimum_distinct, maximum_distinct = (
                self._distinct_count_bounds()
            )

            if distinct < minimum_distinct:
                raise ValueError(
                    "Distinct count contradicts infinity observations."
                )

            if distinct > maximum_distinct:
                raise ValueError(
                    "Distinct count exceeds the maximum "
                    "supported by infinity observations."
                )

        return self

    def _distinct_count_bounds(self) -> tuple[int, int]:
        """Return conservative bounds on non-missing distinct values.

        Infinity evidence covers floating-point observations.
        Other scalar categories may compare equal to these
        infinities, including Decimal and complex values.

        Supported ordinary scalar categories cannot compare
        equal to floating-point infinity.

        These bounds assume supported equality semantics,
        not arbitrary user-defined comparison behavior.
        """
        non_missing = self.non_missing_count
        infinity = self.infinity_evidence

        signs = (
            int(infinity.positive_infinity_count > 0)
            + int(infinity.negative_infinity_count > 0)
        )

        ordinary = (
            non_missing
            - infinity.infinity_count
            - self.type_evidence.other_count
        )

        minimum = max(
            int(non_missing > 0),
            signs + int(ordinary > 0),
        )

        maximum = (
            non_missing
            - infinity.infinity_count
            + signs
        )

        return minimum, maximum


    @property
    def non_missing_count(self) -> int:
        """Return the number of non-missing values."""

        return self.row_count - self.missing_count

    @property
    def missing_percentage(self) -> float:
        """Return missing values as a percentage of rows."""

        return self.missing_count / self.row_count * 100.0

    @property
    def completeness_percentage(self) -> float:
        """Return non-missing values as a percentage of rows."""

        return self.non_missing_count / self.row_count * 100.0

    @property
    def is_entirely_missing(self) -> bool:
        """Return whether all values are missing."""

        return self.non_missing_count == 0

    @property
    def is_constant(self) -> bool | None:
        """Return constant status, or None when inconclusive.

        Known distinct evidence takes precedence. Otherwise,
        infer a status only when the conservative bounds
        establish it conclusively.
        """
        distinct = self.distinct_non_missing_count

        if distinct is not None:
            return distinct == 1

        minimum, maximum = self._distinct_count_bounds()

        if maximum == 0:
            return False

        if minimum == maximum == 1:
            return True

        if minimum > 1:
            return False

        return None

    @property
    def distinct_percentage(self) -> float | None:
        """Return distinctness among non-missing values.

        Undefined distinctness is represented by None.
        """

        if (
            self.non_missing_count == 0
            or self.distinct_non_missing_count is None
        ):
            return None

        return (
            self.distinct_non_missing_count
            / self.non_missing_count
            * 100.0
        )


# ---------------------------------------------------------------------------
# Structural and normalization quality evidence
# ---------------------------------------------------------------------------

from collections import Counter as _QualityCounter

from typing import Literal as _QualityLiteral

from pydantic import Field as _QualityField
from pydantic import model_validator as _quality_model_validator


class StructuralQualityEvidence(DataQualitySchema):
    """Describe dataset structure without authorizing transformations."""

    rows: int = _QualityField(ge=0)

    columns: int = _QualityField(ge=0)

    non_string_column_positions: tuple[int, ...] = ()

    blank_column_positions: tuple[int, ...] = ()

    duplicate_column_positions: tuple[int, ...] = ()

    duplicate_index_member_rows: int = _QualityField(ge=0)

    duplicate_index_excess_rows: int = _QualityField(ge=0)

    column_index_levels: int = _QualityField(ge=1)

    row_index_levels: int = _QualityField(ge=1)

    @_quality_model_validator(mode="after")
    def validate_structure(self):
        position_groups = (
            self.non_string_column_positions,
            self.blank_column_positions,
            self.duplicate_column_positions,
        )

        for positions in position_groups:
            if positions != tuple(sorted(set(positions))):
                raise ValueError(
                    "Column positions must be unique and ordered."
                )

            if any(
                position < 0 or position >= self.columns
                for position in positions
            ):
                raise ValueError(
                    "Column position is outside dataset dimensions."
                )

        if set(self.non_string_column_positions).intersection(
            self.blank_column_positions
        ):
            raise ValueError(
                "Non-string and blank-string positions must be disjoint."
            )

        if len(self.duplicate_column_positions) == 1:
            raise ValueError(
                "Duplicate column membership requires multiple positions."
            )

        members = self.duplicate_index_member_rows
        excess = self.duplicate_index_excess_rows

        if members > self.rows:
            raise ValueError(
                "Duplicate index membership exceeds total rows."
            )

        if members == 0:
            if excess != 0:
                raise ValueError(
                    "Duplicate index excess requires duplicate members."
                )

        else:
            groups = members - excess

            if groups <= 0 or groups > excess:
                raise ValueError(
                    "Duplicate index counts are inconsistent."
                )

        return self

    @property
    def has_empty_dimensions(self) -> bool:
        return self.rows == 0 or self.columns == 0

    @property
    def has_invalid_column_labels(self) -> bool:
        return bool(
            self.non_string_column_positions
            or self.blank_column_positions
            or self.duplicate_column_positions
            or self.column_index_levels != 1
        )

    @property
    def has_duplicate_index(self) -> bool:
        return self.duplicate_index_member_rows > 0

    @property
    def duplicate_index_groups(self) -> int:
        return (
            self.duplicate_index_member_rows
            - self.duplicate_index_excess_rows
        )

    @property
    def has_supported_column_structure(self) -> bool:
        return (
            not self.has_empty_dimensions
            and not self.has_invalid_column_labels
        )


class ColumnNormalizationEvidence(DataQualitySchema):
    """Describe a normalization candidate by original column position."""

    position: int = _QualityField(ge=0)

    original_name: str | None = None

    normalized_name: str | None = None

    status: _QualityLiteral[
        "unchanged",
        "changed",
        "non_string",
        "blank",
        "unusable",
    ]

    @_quality_model_validator(mode="after")
    def validate_normalization_candidate(self):
        original = self.original_name
        normalized = self.normalized_name

        if self.status == "non_string":
            if original is not None or normalized is not None:
                raise ValueError(
                    "Non-string labels must not expose raw label values."
                )

            return self

        if original is None:
            raise ValueError(
                "String label evidence requires an original name."
            )

        if self.status == "blank":
            if original.strip() or normalized is not None:
                raise ValueError(
                    "Blank label evidence is inconsistent."
                )

            return self

        if not original.strip():
            raise ValueError(
                "Non-blank normalization evidence requires a name."
            )

        if self.status == "unusable":
            if normalized is not None:
                raise ValueError(
                    "Unusable labels cannot have a normalized name."
                )

            return self

        if normalized is None or not normalized.strip():
            raise ValueError(
                "Successful normalization requires a normalized name."
            )

        if self.status == "unchanged" and original != normalized:
            raise ValueError(
                "Unchanged normalization must preserve the name."
            )

        if self.status == "changed" and original == normalized:
            raise ValueError(
                "Changed normalization requires a different name."
            )

        return self


class NormalizationQualityEvidence(DataQualitySchema):
    """Aggregate normalization candidates without executing a rename."""

    columns: int = _QualityField(ge=0)

    candidates: tuple[ColumnNormalizationEvidence, ...]

    collision_names: tuple[str, ...] = ()

    @_quality_model_validator(mode="after")
    def validate_normalization_evidence(self):
        if len(self.candidates) != self.columns:
            raise ValueError(
                "Normalization evidence must cover every column."
            )

        actual_positions = tuple(
            candidate.position
            for candidate in self.candidates
        )

        if actual_positions != tuple(range(self.columns)):
            raise ValueError(
                "Normalization positions must cover columns in order."
            )

        counts = _QualityCounter(
            candidate.normalized_name
            for candidate in self.candidates
            if candidate.normalized_name is not None
        )

        expected_collisions = tuple(
            sorted(
                name
                for name, count in counts.items()
                if count > 1
            )
        )

        if self.collision_names != expected_collisions:
            raise ValueError(
                "Normalization collision evidence is inconsistent."
            )

        return self

    @property
    def changed_columns(self) -> int:
        return sum(
            candidate.status == "changed"
            for candidate in self.candidates
        )

    @property
    def unchanged_columns(self) -> int:
        return sum(
            candidate.status == "unchanged"
            for candidate in self.candidates
        )

    @property
    def invalid_columns(self) -> int:
        return sum(
            candidate.status in (
                "non_string",
                "blank",
                "unusable",
            )
            for candidate in self.candidates
        )

    @property
    def has_collisions(self) -> bool:
        return bool(self.collision_names)

    @property
    def collision_member_columns(self) -> int:
        collision_set = set(self.collision_names)

        return sum(
            candidate.normalized_name in collision_set
            for candidate in self.candidates
        )

    @property
    def has_valid_candidates(self) -> bool:
        return (
            self.columns > 0
            and self.invalid_columns == 0
            and not self.has_collisions
        )

    @property
    def has_normalization_changes(self) -> bool:
        return self.changed_columns > 0


# ---------------------------------------------------------------------------
# Duplicate quality evidence
# ---------------------------------------------------------------------------


class DuplicateCountEvidence(DataQualitySchema):
    """Describe verified duplicate counts without deleting records."""

    total_rows: int = _QualityField(ge=0)

    duplicate_member_rows: int = _QualityField(ge=0)

    duplicate_excess_rows: int = _QualityField(ge=0)

    duplicate_groups: int = _QualityField(ge=0)

    unique_rows: int = _QualityField(ge=0)

    rows_with_missing_keys: int = _QualityField(ge=0)

    @_quality_model_validator(mode="after")
    def validate_duplicate_counts(self):
        total = self.total_rows
        members = self.duplicate_member_rows
        excess = self.duplicate_excess_rows
        groups = self.duplicate_groups
        unique = self.unique_rows

        if members > total:
            raise ValueError(
                "Duplicate membership exceeds total rows."
            )

        if self.rows_with_missing_keys > total:
            raise ValueError(
                "Missing comparison keys exceed total rows."
            )

        if unique != total - members:
            raise ValueError(
                "Unique row count is inconsistent."
            )

        if excess != members - groups:
            raise ValueError(
                "Duplicate excess count is inconsistent."
            )

        if members == 0:
            if groups != 0 or excess != 0:
                raise ValueError(
                    "Duplicate groups require duplicate members."
                )

        else:
            if groups == 0:
                raise ValueError(
                    "Duplicate members require duplicate groups."
                )

            if members < 2 * groups:
                raise ValueError(
                    "Every duplicate group requires at least two rows."
                )

        return self

    @property
    def has_duplicates(self) -> bool:
        return self.duplicate_member_rows > 0

    @property
    def distinct_row_groups(self) -> int:
        return self.unique_rows + self.duplicate_groups

    @property
    def projected_keep_first_removed(self) -> int:
        return self.duplicate_excess_rows

    @property
    def projected_keep_last_removed(self) -> int:
        return self.duplicate_excess_rows

    @property
    def projected_keep_none_removed(self) -> int:
        return self.duplicate_member_rows

    @property
    def projected_keep_first_retained(self) -> int:
        return self.total_rows - self.duplicate_excess_rows

    @property
    def projected_keep_last_retained(self) -> int:
        return self.total_rows - self.duplicate_excess_rows

    @property
    def projected_keep_none_retained(self) -> int:
        return self.unique_rows

    @property
    def duplicate_member_percentage(self) -> float:
        if self.total_rows == 0:
            return 0.0

        return round(
            100.0 * (
                self.duplicate_member_rows / self.total_rows
            ),
            2,
        )

    @property
    def duplicate_excess_percentage(self) -> float:
        if self.total_rows == 0:
            return 0.0

        return round(
            100.0 * (
                self.duplicate_excess_rows / self.total_rows
            ),
            2,
        )


class DuplicateQualityEvidence(DataQualitySchema):
    """Represent available or unavailable duplicate analysis."""

    total_rows: int = _QualityField(ge=0)

    total_columns: int = _QualityField(ge=0)

    comparison_mode: _QualityLiteral[
        "exact",
        "subset",
    ]

    comparison_columns: tuple[str, ...]

    status: _QualityLiteral[
        "available",
        "unavailable",
    ]

    counts: DuplicateCountEvidence | None = None

    unavailable_reason: _QualityLiteral[
        "empty_dataset",
        "invalid_column_structure",
        "invalid_comparison_columns",
        "unsupported_comparison_values",
        "verification_failed",
    ] | None = None

    @_quality_model_validator(mode="after")
    def validate_duplicate_quality(self):
        columns = self.comparison_columns

        if any(not name.strip() for name in columns):
            raise ValueError(
                "Comparison column names must be non-blank."
            )

        if len(columns) != len(set(columns)):
            raise ValueError(
                "Comparison columns must be unique."
            )

        if len(columns) > self.total_columns:
            raise ValueError(
                "Comparison scope exceeds dataset dimensions."
            )

        if self.status == "unavailable":
            if self.counts is not None:
                raise ValueError(
                    "Unavailable analysis cannot contain counts."
                )

            if self.unavailable_reason is None:
                raise ValueError(
                    "Unavailable analysis requires a reason."
                )

            empty = (
                self.total_rows == 0
                or self.total_columns == 0
            )

            if empty != (
                self.unavailable_reason == "empty_dataset"
            ):
                raise ValueError(
                    "Empty dataset evidence is inconsistent."
                )

            return self

        if self.unavailable_reason is not None:
            raise ValueError(
                "Available analysis cannot have an unavailable reason."
            )

        if self.counts is None:
            raise ValueError(
                "Available analysis requires verified counts."
            )

        if self.total_rows == 0 or self.total_columns == 0:
            raise ValueError(
                "Available analysis requires a non-empty dataset."
            )

        if not columns:
            raise ValueError(
                "Available analysis requires comparison columns."
            )

        if self.counts.total_rows != self.total_rows:
            raise ValueError(
                "Duplicate counts do not match dataset dimensions."
            )

        if self.comparison_mode == "exact":
            if len(columns) != self.total_columns:
                raise ValueError(
                    "Exact comparison requires every column."
                )

        elif len(columns) >= self.total_columns:
            raise ValueError(
                "Subset comparison requires fewer than all columns."
            )

        return self

    @property
    def is_available(self) -> bool:
        return self.status == "available"

    @property
    def has_duplicates(self) -> bool | None:
        if self.counts is None:
            return None

        return self.counts.has_duplicates

    @property
    def has_exact_comparison(self) -> bool:
        return (
            self.is_available
            and self.comparison_mode == "exact"
        )


# ---------------------------------------------------------------------------
# Consolidated dataset quality report
# ---------------------------------------------------------------------------


class DataQualityReport(DataQualitySchema):
    """Consolidate quality evidence for one source dataset.

    Full assessment describes supported, nonempty dataset structure.
    Individual observations can still be unavailable.

    Structural-only assessment does not fabricate column or summary
    observations for unsupported datasets.

    A quality report neither recommends nor authorizes cleaning.
    """

    schema_version: _QualityLiteral["1.0"] = "1.0"

    assessment_scope: _QualityLiteral[
        "full",
        "structural_only",
    ]

    structure: StructuralQualityEvidence

    summary: DatasetQualitySummary | None

    columns: tuple[ColumnQualityEvidence, ...]

    normalization: NormalizationQualityEvidence

    duplicates: DuplicateQualityEvidence

    @_quality_model_validator(mode="after")
    def validate_report(self):
        structure = self.structure

        if self.normalization.columns != structure.columns:
            raise ValueError(
                "Normalization dimensions mismatch."
            )

        if (
            self.duplicates.total_rows != structure.rows
            or self.duplicates.total_columns != structure.columns
        ):
            raise ValueError(
                "Duplicate evidence dimensions mismatch."
            )

        candidates = self.normalization.candidates

        non_string_positions = tuple(
            candidate.position
            for candidate in candidates
            if candidate.status == "non_string"
        )

        blank_positions = tuple(
            candidate.position
            for candidate in candidates
            if candidate.status == "blank"
        )

        if (
            non_string_positions
            != structure.non_string_column_positions
        ):
            raise ValueError(
                "Non-string column positions mismatch."
            )

        if blank_positions != structure.blank_column_positions:
            raise ValueError(
                "Blank column positions mismatch."
            )

        supported = (
            not structure.has_empty_dimensions
            and structure.has_supported_column_structure
        )


        # Reconcile duplicate original string labels with
        # structural evidence. Normalized names are not
        # used because normalization collisions are separate.
        original_name_counts: dict[str, int] = {}

        for candidate in self.normalization.candidates:
            name = candidate.original_name

            if name is not None:
                original_name_counts[name] = (
                    original_name_counts.get(name, 0) + 1
                )

        known_duplicate_string_positions = {
            candidate.position
            for candidate in self.normalization.candidates
            if candidate.original_name is not None
            and original_name_counts[candidate.original_name] > 1
        }

        reported_duplicate_positions = set(
            self.structure.duplicate_column_positions
        )

        if not known_duplicate_string_positions.issubset(
            reported_duplicate_positions
        ):
            raise ValueError(
                "Structural evidence omits duplicate "
                "original string column positions."
            )

        # Exact reconciliation is possible only when all
        # original column labels are available as strings.
        if not self.structure.non_string_column_positions:
            if (
                reported_duplicate_positions
                != known_duplicate_string_positions
            ):
                raise ValueError(
                    "Structural duplicate column positions "
                    "contradict original string labels."
                )

        if self.assessment_scope == "structural_only":
            if supported:
                raise ValueError(
                    "Supported nonempty structure requires full assessment."
                )

            if self.summary is not None or self.columns:
                raise ValueError(
                    "Structural-only assessment cannot contain "
                    "summary or column evidence."
                )

            if self.duplicates.is_available:
                raise ValueError(
                    "Structural-only assessment cannot contain "
                    "available duplicate analysis."
                )

            expected_reason = (
                "empty_dataset"
                if structure.has_empty_dimensions
                else "invalid_column_structure"
            )

            if self.duplicates.unavailable_reason != expected_reason:
                raise ValueError(
                    "Duplicate unavailability contradicts structure."
                )

            return self

        if not supported:
            raise ValueError(
                "Full assessment requires supported nonempty structure."
            )

        summary = self.summary

        if summary is None:
            raise ValueError(
                "Full assessment requires a dataset summary."
            )

        if (
            summary.row_count != structure.rows
            or summary.column_count != structure.columns
        ):
            raise ValueError(
                "Summary dimensions mismatch."
            )

        if len(self.columns) != structure.columns:
            raise ValueError(
                "Column evidence count mismatch."
            )

        names = tuple(
            column.column
            for column in self.columns
        )

        if len(names) != len(set(names)):
            raise ValueError(
                "Column evidence names must be unique."
            )

        if any(not name.strip() for name in names):
            raise ValueError(
                "Column evidence names must be non-blank."
            )

        original_names = tuple(
            candidate.original_name
            for candidate in candidates
        )

        if names != original_names:
            raise ValueError(
                "Column evidence order or identity mismatch."
            )

        if any(
            column.row_count != structure.rows
            for column in self.columns
        ):
            raise ValueError(
                "Column evidence row count mismatch."
            )

        missing_counts = tuple(
            column.missing_count
            for column in self.columns
        )

        if sum(missing_counts) != summary.missing_cell_count:
            raise ValueError(
                "Aggregate missing cell count mismatch."
            )

        if (
            sum(count > 0 for count in missing_counts)
            != summary.columns_with_missing_count
        ):
            raise ValueError(
                "Affected column count mismatch."
            )

        if (
            sum(
                column.is_entirely_missing
                for column in self.columns
            )
            != summary.entirely_missing_column_count
        ):
            raise ValueError(
                "Entirely missing column count mismatch."
            )

        minimum_affected_rows = max(
            missing_counts,
            default=0,
        )

        maximum_affected_rows = min(
            structure.rows,
            sum(missing_counts),
        )

        if not (
            minimum_affected_rows
            <= summary.rows_with_missing_count
            <= maximum_affected_rows
        ):
            raise ValueError(
                "Affected row count contradicts column evidence."
            )

        known_constant = sum(
            column.is_constant is True
            for column in self.columns
        )

        if summary.constant_column_count != known_constant:
            raise ValueError(
                "Constant column count contradicts column evidence."
            )

        duplicate = self.duplicates

        if duplicate.unavailable_reason == "invalid_column_structure":
            raise ValueError(
                "Duplicate unavailability contradicts supported structure."
            )

        if duplicate.is_available:
            comparison_names = duplicate.comparison_columns

            if not set(comparison_names).issubset(names):
                raise ValueError(
                    "Duplicate comparison references unknown columns."
                )

            counts = duplicate.counts

            if counts is None:
                raise ValueError(
                    "Available duplicate analysis requires counts."
                )

            if duplicate.comparison_mode == "exact":
                if set(comparison_names) != set(names):
                    raise ValueError(
                        "Exact duplicate comparison scope mismatch."
                    )

                if (
                    counts.rows_with_missing_keys
                    != summary.rows_with_missing_count
                ):
                    raise ValueError(
                        "Exact duplicate missing-key count mismatch."
                    )

            else:
                missing_by_name = {
                    column.column: column.missing_count
                    for column in self.columns
                }

                selected_missing = tuple(
                    missing_by_name[name]
                    for name in comparison_names
                )

                # The unselected columns can contribute
                # at most their total missing-cell count
                # to the dataset-wide affected-row union.
                unselected_missing_total = (
                    summary.missing_cell_count
                    - sum(selected_missing)
                )

                lower_bound = max(
                    max(selected_missing, default=0),
                    summary.rows_with_missing_count
                    - unselected_missing_total,
                )

                upper_bound = min(
                    summary.rows_with_missing_count,
                    sum(selected_missing),
                )

                if not (
                    lower_bound
                    <= counts.rows_with_missing_keys
                    <= upper_bound
                ):
                    raise ValueError(
                        "Subset duplicate missing-key count mismatch."
                    )

        return self

    @property
    def has_full_assessment(self) -> bool:
        """Return whether column-level assessment is available."""

        return self.assessment_scope == "full"

    @property
    def unknown_distinct_columns(self) -> tuple[str, ...]:
        """Return columns with unavailable distinct-value evidence."""

        return tuple(
            column.column
            for column in self.columns
            if column.distinct_non_missing_count is None
        )

    @property
    def has_complete_distinct_evidence(self) -> bool:
        """Return whether every assessed column has distinct evidence."""

        return (
            self.has_full_assessment
            and not self.unknown_distinct_columns
        )

    @property
    def confirmed_constant_column_count(self) -> int | None:
        """Return the confirmed count, or None without assessment."""

        if not self.has_full_assessment:
            return None

        return sum(
            column.is_constant is True
            for column in self.columns
        )

    @property
    def unknown_constant_column_count(self) -> int | None:
        """Return the number of inconclusive constant statuses."""

        if not self.has_full_assessment:
            return None

        return sum(
            column.is_constant is None
            for column in self.columns
        )

    @property
    def minimum_constant_column_count(self) -> int | None:
        """Return the lower bound on the actual constant count."""

        return self.confirmed_constant_column_count

    @property
    def maximum_constant_column_count(self) -> int | None:
        """Return the upper bound on the actual constant count."""

        confirmed = self.confirmed_constant_column_count
        unknown = self.unknown_constant_column_count

        if confirmed is None or unknown is None:
            return None

        return confirmed + unknown

    @property
    def has_complete_constant_evidence(self) -> bool:
        """Return whether all constant statuses are established."""

        return (
            self.has_full_assessment
            and self.unknown_constant_column_count == 0
        )
