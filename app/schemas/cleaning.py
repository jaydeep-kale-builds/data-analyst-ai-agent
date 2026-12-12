
"""
Structured schemas for the Data Cleaning Engine.

These schemas define and validate supported cleaning
operations before they reach the execution engine.

Version: 0.1.3
"""

from typing import Annotated, Literal, TypeAlias

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator
)


# ============================================================
# CONFIGURATION
# ============================================================

MAX_OPERATIONS_PER_PLAN = 100
MAX_COLUMNS_PER_OPERATION = 1000


# ============================================================
# REUSABLE TYPES
# ============================================================

ColumnName: TypeAlias = Annotated[
    str,
    StringConstraints(
        min_length=1,
        max_length=1024
    )
]

ColumnList: TypeAlias = Annotated[
    tuple[ColumnName, ...],
    Field(
        min_length=1,
        max_length=MAX_COLUMNS_PER_OPERATION
    )
]

ScalarValue: TypeAlias = (
    str | int | float | bool
)

MissingStrategy: TypeAlias = Literal[
    "mean",
    "median",
    "mode",
    "constant"
]

ConversionErrorStrategy: TypeAlias = Literal[
    "raise",
    "coerce"
]


# ============================================================
# BASE SCHEMA
# ============================================================

class CleaningSchema(BaseModel):
    """
    Shared configuration for cleaning schemas.

    Unknown fields are rejected.
    Non-finite floating-point values are rejected.
    Models cannot be reassigned after validation.
    """

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        allow_inf_nan=False,
        strict=True
    )

    @field_validator(
        "column",
        check_fields=False
    )
    @classmethod
    def validate_column_name(
        cls,
        value: str
    ) -> str:

        if not value.strip():
            raise ValueError(
                "Column name cannot be blank."
            )

        return value

    @field_validator(
        "columns",
        "subset",
        check_fields=False
    )
    @classmethod
    def validate_column_collection(
        cls,
        value: tuple[str, ...] | None
    ) -> tuple[str, ...] | None:

        if value is None:
            return value

        if any(
            not column.strip()
            for column in value
        ):
            raise ValueError(
                "Column names cannot be blank."
            )

        if len(value) != len(set(value)):
            raise ValueError(
                "Duplicate column names are not allowed."
            )

        return value


# ============================================================
# COLUMN NORMALIZATION
# ============================================================

class NormalizeColumnsOperation(CleaningSchema):
    """Standardize dataset column names."""

    operation: Literal[
        "normalize_columns"
    ] = "normalize_columns"


# ============================================================
# DUPLICATE RECORD HANDLING
# ============================================================

class RemoveDuplicatesOperation(CleaningSchema):
    """Remove duplicate rows using selected columns."""

    operation: Literal[
        "remove_duplicates"
    ] = "remove_duplicates"

    subset: ColumnList | None = None

    keep: Literal[
        "first",
        "last",
        "none"
    ] = "first"


# ============================================================
# MISSING VALUE IMPUTATION
# ============================================================

class FillMissingOperation(CleaningSchema):
    """Fill missing values using an approved strategy."""

    operation: Literal[
        "fill_missing"
    ] = "fill_missing"

    column: ColumnName

    strategy: MissingStrategy

    value: ScalarValue | None = None

    @model_validator(mode="after")
    def validate_strategy(self):

        if self.strategy == "constant":

            if self.value is None:
                raise ValueError(
                    "Constant strategy requires a value."
                )

        elif self.value is not None:

            raise ValueError(
                "A custom value is only allowed "
                "with the constant strategy."
            )

        return self


# ============================================================
# MISSING ROW HANDLING
# ============================================================

class DropMissingOperation(CleaningSchema):
    """Remove rows containing missing values."""

    operation: Literal[
        "drop_missing"
    ] = "drop_missing"

    subset: ColumnList

    how: Literal[
        "any",
        "all"
    ] = "any"


# ============================================================
# COLUMN REMOVAL
# ============================================================

class DropColumnsOperation(CleaningSchema):
    """Remove explicitly selected columns."""

    operation: Literal[
        "drop_columns"
    ] = "drop_columns"

    columns: ColumnList


# ============================================================
# NUMERICAL TYPE CONVERSION
# ============================================================

class ConvertNumericOperation(CleaningSchema):
    """Convert a column into numerical values."""

    operation: Literal[
        "convert_numeric"
    ] = "convert_numeric"

    column: ColumnName

    errors: ConversionErrorStrategy = "raise"


# ============================================================
# DATETIME TYPE CONVERSION
# ============================================================

class ConvertDatetimeOperation(CleaningSchema):
    """Convert a column into datetime values."""

    operation: Literal[
        "convert_datetime"
    ] = "convert_datetime"

    column: ColumnName

    date_format: str | None = None

    errors: ConversionErrorStrategy = "raise"

    utc: bool = False

    @field_validator("date_format")
    @classmethod
    def validate_date_format(
        cls,
        value: str | None
    ) -> str | None:

        if value is not None and not value.strip():
            raise ValueError(
                "Date format cannot be blank."
            )

        return value


# ============================================================
# TEXT STANDARDIZATION
# ============================================================

class CleanTextOperation(CleaningSchema):
    """Clean text without converting missing values to strings."""

    operation: Literal[
        "clean_text"
    ] = "clean_text"

    column: ColumnName

    strip_whitespace: bool = True

    collapse_whitespace: bool = False

    case: Literal[
        "preserve",
        "lower",
        "upper",
        "title"
    ] = "preserve"

    @model_validator(mode="after")
    def validate_text_operation(self):

        if (
            not self.strip_whitespace
            and not self.collapse_whitespace
            and self.case == "preserve"
        ):
            raise ValueError(
                "At least one text transformation "
                "must be enabled."
            )

        return self


# ============================================================
# VALUE STANDARDIZATION
# ============================================================

class ReplaceValuesOperation(CleaningSchema):
    """Replace explicitly specified values."""

    operation: Literal[
        "replace_values"
    ] = "replace_values"

    column: ColumnName

    old_value: ScalarValue

    new_value: ScalarValue | None

    @model_validator(mode="after")
    def validate_replacement(self):

        if (
            type(self.old_value) is type(self.new_value)
            and self.old_value == self.new_value
        ):
            raise ValueError(
                "Replacement must change the value."
            )

        return self


# ============================================================
# NON-FINITE VALUE HANDLING
# ============================================================

class HandleInfinityOperation(CleaningSchema):
    """Handle positive and negative infinity."""

    operation: Literal[
        "handle_infinity"
    ] = "handle_infinity"

    column: ColumnName

    strategy: Literal[
        "replace_with_missing",
        "replace_with_constant",
        "drop_rows"
    ] = "replace_with_missing"

    value: int | float | None = None

    @model_validator(mode="after")
    def validate_infinity_strategy(self):

        if self.strategy == "replace_with_constant":

            if self.value is None:
                raise ValueError(
                    "Constant replacement requires a value."
                )

        elif self.value is not None:

            raise ValueError(
                "A replacement value is only allowed "
                "with replace_with_constant."
            )

        return self


# ============================================================
# DISCRIMINATED UNION
# ============================================================

CleaningOperation: TypeAlias = Annotated[
    NormalizeColumnsOperation
    | RemoveDuplicatesOperation
    | FillMissingOperation
    | DropMissingOperation
    | DropColumnsOperation
    | ConvertNumericOperation
    | ConvertDatetimeOperation
    | CleanTextOperation
    | ReplaceValuesOperation
    | HandleInfinityOperation,
    Field(discriminator="operation")
]


# ============================================================
# CLEANING PLAN
# ============================================================

class CleaningPlan(CleaningSchema):
    """
    Ordered collection of validated cleaning operations.

    A plan describes requested transformations.
    It does not authorize their execution.
    """

    schema_version: Literal[
        "1.0"
    ] = "1.0"

    operations: Annotated[
        tuple[CleaningOperation, ...],
        Field(
            min_length=1,
            max_length=MAX_OPERATIONS_PER_PLAN
        )
    ]

    description: Annotated[
        str,
        StringConstraints(
            max_length=2000
        )
    ] = ""
