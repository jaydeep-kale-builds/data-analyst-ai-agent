"""Typed public metadata for successful cleaning operations."""

from math import isclose
from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)

from app.schemas.audit import DuplicateRemovalAudit
from app.schemas.cleaning import MissingStrategy


Count = Annotated[int, Field(ge=0)]
PositiveCount = Annotated[int, Field(gt=0)]
Percentage = Annotated[float, Field(ge=0, le=100)]
NonEmptyText = Annotated[str, Field(min_length=1)]

OperationStatus = Literal["completed", "no_change"]
ConversionErrors = Literal["raise", "coerce"]


class CleaningMetadataSchema(BaseModel):
    """Strict and immutable cleaning metadata base."""

    model_config = ConfigDict(
        strict=True,
        frozen=True,
        extra="forbid",
        allow_inf_nan=False,
        revalidate_instances="always",
    )


class ColumnRename(CleaningMetadataSchema):
    """One original-to-normalized column mapping."""

    original: str
    normalized: NonEmptyText


class NormalizeColumnsMetadata(CleaningMetadataSchema):
    """Column normalization summary."""

    operation: Literal["normalize_columns"] = "normalize_columns"

    column_mapping: Annotated[
        tuple[ColumnRename, ...],
        Field(min_length=1),
    ]

    renamed_count: Count

    @model_validator(mode="after")
    def validate_mapping(self) -> Self:

        original_names = tuple(
            item.original
            for item in self.column_mapping
        )

        normalized_names = tuple(
            item.normalized
            for item in self.column_mapping
        )

        if len(set(original_names)) != len(original_names):
            raise ValueError(
                "Original column names must be unique."
            )

        if len(set(normalized_names)) != len(normalized_names):
            raise ValueError(
                "Normalized column names must be unique."
            )

        expected_count = sum(
            item.original != item.normalized
            for item in self.column_mapping
        )

        if self.renamed_count != expected_count:
            raise ValueError(
                "Renamed column count mismatch."
            )

        return self


class FillMissingMetadata(CleaningMetadataSchema):
    """Aggregate missing-value replacement summary."""

    operation: Literal["fill_missing"] = "fill_missing"

    column: NonEmptyText
    strategy: MissingStrategy

    rows_before: PositiveCount
    rows_after: PositiveCount

    missing_before: Count
    missing_after: Count
    values_filled: Count

    dtype_before: NonEmptyText
    dtype_after: NonEmptyText

    status: OperationStatus

    @model_validator(mode="after")
    def validate_counts(self) -> Self:

        if self.rows_before != self.rows_after:
            raise ValueError(
                "Missing-value filling must preserve rows."
            )

        if self.missing_before > self.rows_before:
            raise ValueError(
                "Original missing count exceeds row count."
            )

        if self.missing_after > self.missing_before:
            raise ValueError(
                "Missing-value filling cannot increase missing count."
            )

        if self.values_filled != (
            self.missing_before - self.missing_after
        ):
            raise ValueError(
                "Filled value count mismatch."
            )

        expected_status = (
            "completed"
            if self.values_filled > 0
            else "no_change"
        )

        if self.status != expected_status:
            raise ValueError(
                "Missing-value filling status mismatch."
            )

        return self


class DropMissingMetadata(CleaningMetadataSchema):
    """Aggregate missing-row removal summary."""

    operation: Literal["drop_missing"] = "drop_missing"

    subset: Annotated[
        tuple[NonEmptyText, ...],
        Field(min_length=1),
    ]

    how: Literal["any", "all"]

    rows_before: PositiveCount
    rows_after: PositiveCount
    rows_removed: Count

    removal_percentage: Percentage

    missing_before: Count
    missing_after: Count

    status: OperationStatus

    @model_validator(mode="after")
    def validate_counts(self) -> Self:

        if len(set(self.subset)) != len(self.subset):
            raise ValueError(
                "Missing-row subset must be unique."
            )

        if self.rows_after > self.rows_before:
            raise ValueError(
                "Missing-row removal cannot increase rows."
            )

        if self.rows_removed != (
            self.rows_before - self.rows_after
        ):
            raise ValueError(
                "Removed row count mismatch."
            )

        expected_percentage = (
            self.rows_removed / self.rows_before
        ) * 100

        if not isclose(
            self.removal_percentage,
            expected_percentage,
            rel_tol=0,
            abs_tol=0.005000001,
        ):
            raise ValueError(
                "Row removal percentage mismatch."
            )

        if self.missing_after > self.missing_before:
            raise ValueError(
                "Missing count cannot increase after row removal."
            )

        expected_status = (
            "completed"
            if self.rows_removed > 0
            else "no_change"
        )

        if self.status != expected_status:
            raise ValueError(
                "Missing-row removal status mismatch."
            )

        return self


class ConversionMetadataBase(CleaningMetadataSchema):
    """Shared aggregate conversion evidence."""

    column: NonEmptyText

    source_dtype: NonEmptyText
    target_dtype: NonEmptyText

    errors: ConversionErrors

    total_count: PositiveCount
    valid_count: Count
    original_missing_count: Count
    invalid_count: Count
    projected_missing_count: Count

    conversion_percentage: Percentage

    @model_validator(mode="after")
    def validate_conversion_counts(self) -> Self:

        if self.total_count != (
            self.valid_count
            + self.original_missing_count
            + self.invalid_count
        ):
            raise ValueError(
                "Conversion count partition mismatch."
            )

        if self.projected_missing_count != (
            self.original_missing_count
            + self.invalid_count
        ):
            raise ValueError(
                "Projected missing count mismatch."
            )

        if self.errors == "raise" and self.invalid_count:
            raise ValueError(
                "Successful strict conversion cannot contain invalid values."
            )

        return self

    def expected_conversion_percentage(self) -> float:
        """Calculate conversion rate over non-missing inputs."""

        denominator = (
            self.total_count - self.original_missing_count
        )

        if denominator == 0:
            return 0.0

        return (self.valid_count / denominator) * 100


class NumericConversionMetadata(ConversionMetadataBase):
    """Verified numeric conversion summary."""

    operation: Literal["convert_numeric"] = "convert_numeric"

    target_dtype: Literal["Int64", "UInt64", "Float64"]

    rounded_count: Count

    @model_validator(mode="after")
    def validate_numeric_summary(self) -> Self:

        if self.rounded_count > self.valid_count:
            raise ValueError(
                "Rounded count exceeds valid conversion count."
            )

        if (
            self.target_dtype != "Float64"
            and self.rounded_count != 0
        ):
            raise ValueError(
                "Integer conversion cannot contain rounded values."
            )

        if not isclose(
            self.conversion_percentage,
            self.expected_conversion_percentage(),
            rel_tol=0,
            abs_tol=0.005000001,
        ):
            raise ValueError(
                "Numeric conversion percentage mismatch."
            )

        return self


class DatetimeConversionMetadata(ConversionMetadataBase):
    """Verified datetime conversion summary."""

    operation: Literal["convert_datetime"] = "convert_datetime"

    date_format: NonEmptyText | None
    utc: bool

    target_unit: Literal["s", "ms", "us", "ns"]

    timezone_offset_minutes: Annotated[
        int,
        Field(gt=-1440, lt=1440),
    ] | None

    date_count: Count
    datetime_count: Count
    naive_count: Count
    aware_count: Count

    @model_validator(mode="after")
    def validate_datetime_summary(self) -> Self:

        if self.valid_count == 0:
            raise ValueError(
                "Datetime conversion requires valid values."
            )

        if self.date_count + self.datetime_count != self.valid_count:
            raise ValueError(
                "Datetime category count mismatch."
            )

        if self.naive_count + self.aware_count != self.valid_count:
            raise ValueError(
                "Datetime awareness count mismatch."
            )

        if self.naive_count and self.aware_count:
            raise ValueError(
                "Mixed naive and aware datetime values are unsupported."
            )

        if self.aware_count > self.datetime_count:
            raise ValueError(
                "Aware count exceeds datetime count."
            )

        offset = self.timezone_offset_minutes

        if self.aware_count == 0 and offset is not None:
            raise ValueError(
                "Naive datetime storage cannot have a timezone offset."
            )

        if self.aware_count > 0 and offset is None:
            raise ValueError(
                "Aware datetime storage requires a timezone offset."
            )

        if self.utc and (
            self.naive_count != 0 or offset != 0
        ):
            raise ValueError(
                "UTC conversion requires aware values and zero offset."
            )

        if offset is None:
            expected_dtype = f"datetime64[{self.target_unit}]"

        elif offset == 0:
            expected_dtype = (
                f"datetime64[{self.target_unit}, UTC]"
            )

        else:
            sign = "+" if offset > 0 else "-"
            hours, minutes = divmod(abs(offset), 60)

            expected_dtype = (
                f"datetime64[{self.target_unit}, "
                f"UTC{sign}{hours:02d}:{minutes:02d}]"
            )

        if self.target_dtype != expected_dtype:
            raise ValueError(
                "Datetime target dtype mismatch."
            )

        if not isclose(
            self.conversion_percentage,
            self.expected_conversion_percentage(),
            rel_tol=1e-12,
            abs_tol=1e-12,
        ):
            raise ValueError(
                "Datetime conversion percentage mismatch."
            )

        return self


class DropColumnsMetadata(CleaningMetadataSchema):
    """Verified explicit column-removal summary."""

    operation: Literal["drop_columns"] = "drop_columns"

    columns: Annotated[
        tuple[NonEmptyText, ...],
        Field(min_length=1),
    ]

    rows_before: PositiveCount
    rows_after: PositiveCount

    columns_before: PositiveCount
    columns_after: PositiveCount
    columns_removed: PositiveCount

    removal_percentage: Percentage

    status: Literal["completed"]

    @model_validator(mode="after")
    def validate_counts(self) -> Self:

        if len(set(self.columns)) != len(self.columns):
            raise ValueError(
                "Removed column names must be unique."
            )

        if self.rows_before != self.rows_after:
            raise ValueError(
                "Column removal must preserve rows."
            )

        if self.columns_after >= self.columns_before:
            raise ValueError(
                "Column removal must reduce column count."
            )

        if self.columns_removed != (
            self.columns_before - self.columns_after
        ):
            raise ValueError(
                "Removed column count mismatch."
            )

        if self.columns_removed != len(self.columns):
            raise ValueError(
                "Removed column names count mismatch."
            )

        expected_percentage = (
            self.columns_removed
            / self.columns_before
            * 100.0
        )

        if not isclose(
            self.removal_percentage,
            expected_percentage,
            rel_tol=1e-12,
            abs_tol=1e-12,
        ):
            raise ValueError(
                "Column removal percentage mismatch."
            )

        return self


class CleanTextMetadata(CleaningMetadataSchema):
    """Verified text transformation summary."""

    operation: Literal["clean_text"] = "clean_text"

    column: NonEmptyText

    strip_whitespace: bool
    collapse_whitespace: bool

    case: Literal[
        "preserve",
        "lower",
        "upper",
        "title",
    ]

    rows_before: PositiveCount
    rows_after: PositiveCount

    missing_before: Count
    missing_after: Count

    values_changed: Count

    dtype_before: NonEmptyText
    dtype_after: NonEmptyText

    status: OperationStatus

    @model_validator(mode="after")
    def validate_counts(self) -> Self:

        if (
            not self.strip_whitespace
            and not self.collapse_whitespace
            and self.case == "preserve"
        ):
            raise ValueError(
                "At least one text transformation is required."
            )

        if self.rows_before != self.rows_after:
            raise ValueError(
                "Text cleaning must preserve rows."
            )

        if self.missing_before > self.rows_before:
            raise ValueError(
                "Original missing count exceeds row count."
            )

        if self.missing_after != self.missing_before:
            raise ValueError(
                "Text cleaning must preserve missing count."
            )

        if self.values_changed > (
            self.rows_before - self.missing_before
        ):
            raise ValueError(
                "Changed count exceeds non-missing values."
            )

        if self.dtype_before != self.dtype_after:
            raise ValueError(
                "Text cleaning must preserve dtype."
            )

        expected_status = (
            "completed"
            if self.values_changed > 0
            else "no_change"
        )

        if self.status != expected_status:
            raise ValueError(
                "Text cleaning status mismatch."
            )

        return self


class ReplaceValuesMetadata(CleaningMetadataSchema):
    """Verified replacement summary without raw values."""

    operation: Literal["replace_values"] = "replace_values"

    column: NonEmptyText

    rows_before: PositiveCount
    rows_after: PositiveCount

    missing_before: Count
    missing_after: Count

    values_replaced: Count
    replacement_with_missing: bool

    dtype_before: NonEmptyText
    dtype_after: NonEmptyText

    status: OperationStatus

    @model_validator(mode="after")
    def validate_counts(self) -> Self:

        if self.rows_before != self.rows_after:
            raise ValueError(
                "Value replacement must preserve rows."
            )

        if self.missing_before > self.rows_before:
            raise ValueError(
                "Original missing count exceeds row count."
            )

        if self.values_replaced > (
            self.rows_before - self.missing_before
        ):
            raise ValueError(
                "Replacement count exceeds non-missing values."
            )

        expected_missing = self.missing_before

        if self.replacement_with_missing:

            expected_missing += self.values_replaced

        if self.missing_after != expected_missing:
            raise ValueError(
                "Replacement missing count mismatch."
            )

        if self.dtype_before != self.dtype_after:
            raise ValueError(
                "Value replacement must preserve dtype."
            )

        expected_status = (
            "completed"
            if self.values_replaced > 0
            else "no_change"
        )

        if self.status != expected_status:
            raise ValueError(
                "Value replacement status mismatch."
            )

        return self


class HandleInfinityMetadata(CleaningMetadataSchema):
    """Verified infinity treatment summary."""

    operation: Literal["handle_infinity"] = "handle_infinity"

    column: NonEmptyText

    strategy: Literal[
        "replace_with_missing",
        "replace_with_constant",
        "drop_rows",
    ]

    rows_before: PositiveCount
    rows_after: PositiveCount

    positive_infinity_count: Count
    negative_infinity_count: Count

    infinity_before: Count
    infinity_after: Count

    values_replaced: Count
    rows_removed: Count

    missing_before: Count
    missing_after: Count

    dtype_before: NonEmptyText
    dtype_after: NonEmptyText

    status: OperationStatus

    @model_validator(mode="after")
    def validate_counts(self) -> Self:

        if self.missing_before > self.rows_before:
            raise ValueError(
                "Original missing count exceeds row count."
            )

        if self.infinity_before != (
            self.positive_infinity_count
            + self.negative_infinity_count
        ):
            raise ValueError(
                "Infinity category count mismatch."
            )

        if self.infinity_before > (
            self.rows_before - self.missing_before
        ):
            raise ValueError(
                "Infinity count exceeds non-missing values."
            )

        if self.infinity_after != 0:
            raise ValueError(
                "Successful infinity treatment must remove all infinity."
            )

        if self.infinity_before != (
            self.values_replaced + self.rows_removed
        ):
            raise ValueError(
                "Infinity treatment count mismatch."
            )

        if self.rows_after != (
            self.rows_before - self.rows_removed
        ):
            raise ValueError(
                "Infinity treatment row count mismatch."
            )

        expected_missing = self.missing_before

        if self.strategy == "drop_rows":

            if self.values_replaced != 0:
                raise ValueError(
                    "Infinity row removal cannot replace values."
                )

        else:

            if self.rows_removed != 0:
                raise ValueError(
                    "Infinity replacement must preserve rows."
                )

            if self.strategy == "replace_with_missing":

                expected_missing += self.values_replaced

        if self.missing_after != expected_missing:
            raise ValueError(
                "Infinity treatment missing count mismatch."
            )

        if self.missing_after > self.rows_after:
            raise ValueError(
                "Final missing count exceeds remaining rows."
            )

        if self.dtype_before != self.dtype_after:
            raise ValueError(
                "Infinity treatment must preserve dtype."
            )

        expected_status = (
            "completed"
            if self.infinity_before > 0
            else "no_change"
        )

        if self.status != expected_status:
            raise ValueError(
                "Infinity treatment status mismatch."
            )

        return self


CleaningOperationMetadata = Annotated[
    NormalizeColumnsMetadata
    | DuplicateRemovalAudit
    | FillMissingMetadata
    | DropMissingMetadata
    | NumericConversionMetadata
    | DatetimeConversionMetadata
    | DropColumnsMetadata
    | CleanTextMetadata
    | ReplaceValuesMetadata
    | HandleInfinityMetadata,
    Field(discriminator="operation"),
]
