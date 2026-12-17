"""Validated audit contracts for cleaning plan execution."""

from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)


CleaningOperationName = Literal[
    "normalize_columns",
    "remove_duplicates",
    "fill_missing",
    "drop_missing",
    "convert_numeric",
    "convert_datetime",
    "drop_columns",
    "clean_text",
    "replace_values",
    "handle_infinity",
]

PositiveCount = Annotated[int, Field(gt=0)]
NonNegativeCount = Annotated[int, Field(ge=0)]
ExecutionDuration = Annotated[float, Field(ge=0)]


class CleaningExecutionSchema(BaseModel):
    """Shared configuration for execution audit models."""

    model_config = ConfigDict(
        strict=True,
        frozen=True,
        extra="forbid",
        allow_inf_nan=False,
        revalidate_instances="always",
    )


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
from app.schemas.audit import DuplicateRemovalAudit


class CleaningOperationAudit(CleaningExecutionSchema):
    """Validated summary of one successful cleaning operation."""

    operation_index: Annotated[int, Field(ge=0, lt=100)]
    operation: CleaningOperationName

    rows_before: PositiveCount
    rows_after: PositiveCount

    columns_before: PositiveCount
    columns_after: PositiveCount

    execution_duration_ms: ExecutionDuration

    metadata: CleaningOperationMetadata | None = None

    @model_validator(mode="after")
    def validate_dimensions(self) -> Self:
        """Enforce operation-specific dimension constraints."""

        if self.rows_after > self.rows_before:
            raise ValueError(
                "Cleaning operation cannot increase row count."
            )

        if self.columns_after > self.columns_before:
            raise ValueError(
                "Cleaning operation cannot increase column count."
            )

        row_removal_operations = (
            "remove_duplicates",
            "drop_missing",
            "handle_infinity",
        )

        if (
            self.operation not in row_removal_operations
            and self.rows_after != self.rows_before
        ):
            raise ValueError(
                "Operation must preserve row count."
            )

        if (
            self.operation != "drop_columns"
            and self.columns_after != self.columns_before
        ):
            raise ValueError(
                "Operation must preserve column count."
            )

        return self

    @model_validator(mode="after")
    def validate_metadata(self) -> Self:
        """Verify metadata against the operation audit."""

        metadata = self.metadata

        if metadata is None:
            return self

        if metadata.operation != self.operation:
            raise ValueError(
                "Operation metadata identity mismatch."
            )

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
            if metadata.rows_before != self.rows_before:
                raise ValueError(
                    "Metadata input row count mismatch."
                )

            if metadata.rows_after != self.rows_after:
                raise ValueError(
                    "Metadata output row count mismatch."
                )

        if isinstance(metadata, DropColumnsMetadata):

            if metadata.columns_before != self.columns_before:
                raise ValueError(
                    "Metadata input column count mismatch."
                )

            if metadata.columns_after != self.columns_after:
                raise ValueError(
                    "Metadata output column count mismatch."
                )

            if metadata.columns_removed != self.columns_removed:
                raise ValueError(
                    "Metadata removed column count mismatch."
                )

        if isinstance(metadata, HandleInfinityMetadata):

            if metadata.rows_removed != self.rows_removed:
                raise ValueError(
                    "Metadata removed row count mismatch."
                )

        if isinstance(
            metadata,
            (
                NumericConversionMetadata,
                DatetimeConversionMetadata,
            ),
        ):
            if metadata.total_count != self.rows_before:
                raise ValueError(
                    "Metadata conversion count mismatch."
                )

        if isinstance(
            metadata,
            NormalizeColumnsMetadata,
        ):
            if len(metadata.column_mapping) != self.columns_before:
                raise ValueError(
                    "Metadata column mapping count mismatch."
                )

        return self

    @property
    def rows_removed(self) -> int:
        """Return the number of removed rows."""

        return self.rows_before - self.rows_after

    @property
    def columns_removed(self) -> int:
        """Return the number of removed columns."""

        return self.columns_before - self.columns_after


class CleaningExecutionAudit(CleaningExecutionSchema):
    """Validated audit of a successfully completed cleaning plan."""

    schema_version: Literal["1.0"] = "1.0"
    status: Literal["completed"] = "completed"

    rows_before: PositiveCount
    rows_after: PositiveCount

    columns_before: PositiveCount
    columns_after: PositiveCount

    operations: Annotated[
        tuple[CleaningOperationAudit, ...],
        Field(min_length=1, max_length=100),
    ]

    execution_duration_ms: ExecutionDuration

    @model_validator(mode="after")
    def validate_execution_chain(self) -> Self:
        """Verify ordered execution and dimension continuity."""

        expected_rows = self.rows_before
        expected_columns = self.columns_before

        for index, operation in enumerate(self.operations):

            if operation.operation_index != index:
                raise ValueError(
                    "Invalid operation execution order."
                )

            if operation.rows_before != expected_rows:
                raise ValueError(
                    "Operation row continuity failed."
                )

            if operation.columns_before != expected_columns:
                raise ValueError(
                    "Operation column continuity failed."
                )

            expected_rows = operation.rows_after
            expected_columns = operation.columns_after

        if expected_rows != self.rows_after:
            raise ValueError(
                "Final execution row count mismatch."
            )

        if expected_columns != self.columns_after:
            raise ValueError(
                "Final execution column count mismatch."
            )

        return self

    @property
    def operation_count(self) -> int:
        """Return the number of completed operations."""

        return len(self.operations)

    @property
    def rows_removed(self) -> int:
        """Return total rows removed by the plan."""

        return self.rows_before - self.rows_after

    @property
    def columns_removed(self) -> int:
        """Return total columns removed by the plan."""

        return self.columns_before - self.columns_after
