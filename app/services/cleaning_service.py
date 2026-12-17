"""Application-level cleaning execution contracts."""

from dataclasses import dataclass

import pandas as pd

from time import perf_counter_ns

from pydantic import ValidationError

from app.schemas.cleaning import (
    NormalizeColumnsOperation,
    RemoveDuplicatesOperation,
    FillMissingOperation,
    DropMissingOperation,
    ConvertNumericOperation,
    ConvertDatetimeOperation,
    DropColumnsOperation,
    CleanTextOperation,
    ReplaceValuesOperation,
    HandleInfinityOperation,
    CleaningPlan,
)

from app.schemas.cleaning_execution import (
    CleaningOperationAudit,
)

from app.tools import cleaning as cleaning_engines

from app.schemas.cleaning_execution import (
    CleaningExecutionAudit,
    CleaningOperationName,
)


from app.schemas.cleaning_error import (
    CleaningErrorCode,
    CleaningErrorStage,
    CleaningErrorDetail,
    build_cleaning_error_detail,
)


class CleaningExecutionError(RuntimeError):
    """A cleaning plan could not be executed successfully."""

    def __init__(
        self,
        message: str,
        *,
        operation_index: int | None = None,
        operation: CleaningOperationName | None = None,
        error_code: CleaningErrorCode = "CLEANING_EXECUTION_FAILED",
    ) -> None:

        detail = build_cleaning_error_detail(
            error_code,
            operation_index=operation_index,
            operation=operation,
        )

        super().__init__(message)

        self.operation_index = operation_index
        self.operation = operation
        self.error_code = error_code

        self._detail = detail

    @property
    def stage(self) -> CleaningErrorStage:
        """Return the classified failure stage."""

        return self._detail.stage

    def to_detail(self) -> CleaningErrorDetail:
        """Return sanitized public error information."""

        return CleaningErrorDetail.model_validate(
            self._detail,
            strict=True,
        )


@dataclass(frozen=True, slots=True, eq=False)
class CleaningExecutionResult:
    """Runtime DataFrame paired with a validated execution audit.

    The frozen wrapper prevents field reassignment.
    It does not make the contained DataFrame immutable.
    """

    dataframe: pd.DataFrame
    audit: CleaningExecutionAudit

    def __post_init__(self) -> None:
        """Verify the runtime result against its audit."""

        if type(self.dataframe) is not pd.DataFrame:
            raise TypeError(
                "Execution result requires a pandas DataFrame."
            )

        if type(self.audit) is not CleaningExecutionAudit:
            raise TypeError(
                "Execution result requires a cleaning audit."
            )

        validated_audit = CleaningExecutionAudit.model_validate(
            self.audit
        )

        expected_shape = (
            validated_audit.rows_after,
            validated_audit.columns_after,
        )

        if self.dataframe.shape != expected_shape:
            raise ValueError(
                "Result DataFrame shape does not match audit."
            )


def validate_dispatch_operation(operation: object):
    """Revalidate an explicitly supported cleaning operation."""

    supported = {
        NormalizeColumnsOperation: "normalize_columns",
        RemoveDuplicatesOperation: "remove_duplicates",
        FillMissingOperation: "fill_missing",
        DropMissingOperation: "drop_missing",
        ConvertNumericOperation: "convert_numeric",
        ConvertDatetimeOperation: "convert_datetime",
        DropColumnsOperation: "drop_columns",
        CleanTextOperation: "clean_text",
        ReplaceValuesOperation: "replace_values",
        HandleInfinityOperation: "handle_infinity",
    }

    operation_type = type(operation)

    expected_name = supported.get(operation_type)

    if expected_name is None:
        raise CleaningExecutionError(
            "Unsupported cleaning operation.",
            error_code="UNSUPPORTED_OPERATION"
        )

    fields = vars(operation)

    if set(fields) != set(operation_type.model_fields):
        raise CleaningExecutionError(
            "Invalid cleaning operation fields.",
            error_code="INVALID_OPERATION"
        )

    discriminator = fields.get("operation")

    if (
        type(discriminator) is not str
        or discriminator != expected_name
    ):
        raise CleaningExecutionError(
            "Invalid cleaning operation discriminator.",
            error_code="INVALID_OPERATION"
        )

    try:
        validated = operation_type.model_validate(
            dict(fields),
            strict=True,
        )

    except ValidationError as error:
        raise CleaningExecutionError(
            "Cleaning operation validation failed.",
            operation=expected_name,
            error_code="INVALID_OPERATION",
        ) from error

    return validated


def _dispatch_cleaning_engine(
    df: pd.DataFrame,
    operation: object,
) -> tuple[pd.DataFrame, dict]:
    """Route a validated operation to its allowlisted engine."""

    operation_type = type(operation)

    if operation_type is NormalizeColumnsOperation:
        return cleaning_engines.normalize_columns(df)

    if operation_type is RemoveDuplicatesOperation:
        return cleaning_engines.remove_duplicate_rows(
            df,
            operation,
        )

    if operation_type is FillMissingOperation:
        return cleaning_engines.fill_missing_values(
            df,
            operation,
        )

    if operation_type is DropMissingOperation:
        return cleaning_engines.drop_missing_rows(
            df,
            operation,
        )

    if operation_type is ConvertNumericOperation:
        return _adapt_numeric_conversion(
            df,
            operation,
        )

    if operation_type is ConvertDatetimeOperation:
        return _adapt_datetime_conversion(
            df,
            operation,
        )

    if operation_type is DropColumnsOperation:
        return cleaning_engines.drop_columns(
            df,
            operation,
        )

    if operation_type is CleanTextOperation:
        return cleaning_engines.clean_text(
            df,
            operation,
        )

    if operation_type is ReplaceValuesOperation:
        return cleaning_engines.replace_values(
            df,
            operation,
        )

    if operation_type is HandleInfinityOperation:
        return cleaning_engines.handle_infinity(
            df,
            operation,
        )

    raise CleaningExecutionError(
        "Unsupported cleaning engine.",
        error_code="OPERATION_EXECUTION_FAILED"
    )


from app.services.cleaning_metadata import (
    build_operation_metadata,
)


def execute_cleaning_operation(
    df: pd.DataFrame,
    operation: object,
) -> CleaningExecutionResult:
    """Execute one supported cleaning operation.

    The caller's DataFrame is not passed directly to the engine.
    Engine-specific metadata is sanitized and validated before publication.
    """

    start_ns = perf_counter_ns()

    if type(df) is not pd.DataFrame:
        raise CleaningExecutionError(
            "Cleaning source must be a pandas DataFrame.",
            error_code="INVALID_SOURCE"
        )

    if df.empty:
        raise CleaningExecutionError(
            "Cleaning source cannot be empty.",
            error_code="INVALID_SOURCE"
        )

    validated = validate_dispatch_operation(operation)

    operation_name = validated.operation

    failure_code: CleaningErrorCode = (
        "OPERATION_EXECUTION_FAILED"
    )

    try:
        snapshot = df.copy(deep=True)
        working = snapshot.copy(deep=True)

        result = _dispatch_cleaning_engine(
            working,
            validated,
        )

        if type(result) is not tuple or len(result) != 2:
            raise ValueError(
                "Invalid cleaning engine return structure."
            )

        cleaned, metadata = result

        if type(cleaned) is not pd.DataFrame:
            raise TypeError(
                "Cleaning engine must return a DataFrame."
            )

        failure_code = "METADATA_VALIDATION_FAILED"

        if type(metadata) is not dict:
            raise TypeError(
                "Cleaning engine must return metadata."
            )

        failure_code = "OPERATION_EXECUTION_FAILED"

        if cleaned is working or cleaned is df:
            raise ValueError(
                "Cleaning engine returned an input DataFrame."
            )

        pd.testing.assert_frame_equal(
            working,
            snapshot,
            check_dtype=True,
            check_exact=True,
            check_index_type=True,
            check_column_type=True,
            check_names=True,
            check_like=False,
        )

        pd.testing.assert_frame_equal(
            df,
            snapshot,
            check_dtype=True,
            check_exact=True,
            check_index_type=True,
            check_column_type=True,
            check_names=True,
            check_like=False,
        )

        failure_code = "METADATA_VALIDATION_FAILED"

        validated_metadata = build_operation_metadata(
            validated,
            metadata,
            snapshot,
            cleaned,
        )

        duration_ms = (
            perf_counter_ns() - start_ns
        ) / 1_000_000

        failure_code = "AUDIT_VALIDATION_FAILED"

        operation_audit = CleaningOperationAudit(
            operation_index=0,
            operation=operation_name,
            rows_before=snapshot.shape[0],
            rows_after=cleaned.shape[0],
            columns_before=snapshot.shape[1],
            columns_after=cleaned.shape[1],
            execution_duration_ms=duration_ms,
            metadata=validated_metadata,
        )

        audit = CleaningExecutionAudit(
            rows_before=snapshot.shape[0],
            rows_after=cleaned.shape[0],
            columns_before=snapshot.shape[1],
            columns_after=cleaned.shape[1],
            operations=(operation_audit,),
            execution_duration_ms=(
                perf_counter_ns() - start_ns
            ) / 1_000_000,
        )

        return CleaningExecutionResult(
            dataframe=cleaned,
            audit=audit,
        )

    except Exception as error:
        raise CleaningExecutionError(
            "Cleaning operation execution failed.",
            operation_index=0,
            operation=operation_name,
            error_code=failure_code,
        ) from error


def _adapt_numeric_conversion(
    df: pd.DataFrame,
    operation: object,
) -> tuple[pd.DataFrame, dict]:
    """Adapt verified numeric conversion to the dispatcher contract.

    Retain bounded-size summary metadata without copying
    row-level parsing evidence or storage values.
    """

    from app.tools import numeric_conversion as numeric

    result = numeric.convert_numeric_column(
        df,
        operation,
    )

    if type(result) is not tuple or len(result) != 3:
        raise ValueError(
            "Invalid numeric conversion return structure."
        )

    converted, analysis, plan = result

    if type(converted) is not pd.DataFrame:
        raise TypeError(
            "Numeric conversion must return a DataFrame."
        )

    if type(analysis) is not numeric.NumericColumnAnalysis:
        raise TypeError(
            "Invalid numeric conversion analysis."
        )

    if type(plan) is not numeric.NumericStoragePlan:
        raise TypeError(
            "Invalid numeric conversion storage plan."
        )

    metadata = {
        "column": analysis.column,
        "source_dtype": analysis.source_dtype,
        "target_dtype": plan.target_dtype,
        "errors": analysis.errors,
        "total_count": analysis.total_count,
        "valid_count": analysis.valid_count,
        "original_missing_count": (
            analysis.original_missing_count
        ),
        "invalid_count": analysis.invalid_count,
        "projected_missing_count": (
            analysis.projected_missing_count
        ),
        "conversion_percentage": (
            analysis.conversion_percentage
        ),
        "rounded_count": plan.rounded_count,
    }

    return converted, metadata


def _adapt_datetime_conversion(
    df: pd.DataFrame,
    operation: object,
) -> tuple[pd.DataFrame, dict]:
    """Adapt verified datetime conversion to the dispatcher contract.

    Preserve aggregate conversion statistics and temporal
    storage information without retaining row-level evidence.
    """

    from app.tools import datetime_conversion as dt

    result = dt.convert_datetime_column(
        df,
        operation,
    )

    if type(result) is not tuple or len(result) != 3:
        raise ValueError(
            "Invalid datetime conversion return structure."
        )

    converted, analysis, plan = result

    if type(converted) is not pd.DataFrame:
        raise TypeError(
            "Datetime conversion must return a DataFrame."
        )

    if type(analysis) is not dt.DatetimeColumnAnalysis:
        raise TypeError(
            "Invalid datetime conversion analysis."
        )

    if type(plan) is not dt.DatetimeStoragePlan:
        raise TypeError(
            "Invalid datetime conversion storage plan."
        )

    metadata = {
        "column": analysis.column,
        "source_dtype": analysis.source_dtype,
        "target_dtype": plan.target_dtype,
        "errors": analysis.errors,
        "date_format": analysis.date_format,
        "utc": analysis.utc,
        "total_count": analysis.total_count,
        "valid_count": analysis.valid_count,
        "original_missing_count": (
            analysis.original_missing_count
        ),
        "invalid_count": analysis.invalid_count,
        "projected_missing_count": (
            analysis.projected_missing_count
        ),
        "conversion_percentage": (
            analysis.conversion_percentage
        ),
        "target_unit": plan.target_unit,
        "timezone_offset_minutes": (
            plan.timezone_offset_minutes
        ),
        "date_count": analysis.date_count,
        "datetime_count": analysis.datetime_count,
        "naive_count": analysis.naive_count,
        "aware_count": analysis.aware_count,
    }

    return converted, metadata


def validate_cleaning_plan(
    plan: object,
) -> CleaningPlan:
    """Revalidate a complete supported cleaning plan.

    All operations are validated before execution.
    Dataset-dependent validation remains the
    responsibility of the individual engines.
    """
    if type(plan) is not CleaningPlan:
        raise CleaningExecutionError(
            "Invalid cleaning plan type.",
            error_code="INVALID_PLAN"
        )

    fields = dict(vars(plan))

    if set(fields) != set(CleaningPlan.model_fields):
        raise CleaningExecutionError(
            "Invalid cleaning plan fields.",
            error_code="INVALID_PLAN"
        )

    version = fields["schema_version"]
    description = fields["description"]
    operations = fields["operations"]

    if type(version) is not str or version != "1.0":
        raise CleaningExecutionError(
            "Unsupported cleaning plan schema version.",
            error_code="INVALID_PLAN"
        )

    if type(description) is not str:
        raise CleaningExecutionError(
            "Invalid cleaning plan description.",
            error_code="INVALID_PLAN"
        )

    if type(operations) is not tuple:
        raise CleaningExecutionError(
            "Cleaning plan operations must be a tuple.",
            error_code="INVALID_PLAN"
        )

    if not 1 <= len(operations) <= 100:
        raise CleaningExecutionError(
            "Invalid cleaning plan operation count.",
            error_code="INVALID_PLAN"
        )

    if len(description) > 2000:
        raise CleaningExecutionError(
            "Cleaning plan description is too long.",
            error_code="INVALID_PLAN"
        )

    validated_operations = []

    for index, operation in enumerate(operations):
        try:
            validated = validate_dispatch_operation(
                operation,
            )

        except CleaningExecutionError as error:
            raise CleaningExecutionError(
                "Cleaning plan operation validation failed.",
                operation_index=index,
                operation=error.operation,
                error_code=error.error_code,
            ) from error

        validated_operations.append(validated)

    return CleaningPlan(
        schema_version=version,
        description=description,
        operations=tuple(validated_operations),
    )


def execute_cleaning_plan(
    df: pd.DataFrame,
    plan: object,
) -> CleaningExecutionResult:
    """Execute a fully validated cleaning plan in order.

    Each operation receives the previous operation's
    output. No partial successful result is returned
    if an operation fails.

    The caller remains responsible for authorizing
    the requested cleaning transformations.
    """
    start_ns = perf_counter_ns()

    if type(df) is not pd.DataFrame:
        raise CleaningExecutionError(
            "Cleaning source must be a pandas DataFrame.",
            error_code="INVALID_SOURCE"
        )

    if df.empty:
        raise CleaningExecutionError(
            "Cleaning source cannot be empty.",
            error_code="INVALID_SOURCE"
        )

    validated_plan = validate_cleaning_plan(plan)

    try:
        snapshot = df.copy(deep=True)
        working = snapshot.copy(deep=True)

    except Exception as error:
        raise CleaningExecutionError(
            "Unable to initialize cleaning plan execution.",
            error_code="PLAN_EXECUTION_FAILED"
        ) from error

    operation_audits = []

    for index, operation in enumerate(
        validated_plan.operations
    ):
        operation_name = operation.operation

        failure_code: CleaningErrorCode = (
            "OPERATION_EXECUTION_FAILED"
        )

        try:
            previous_shape = working.shape

            result = execute_cleaning_operation(
                working,
                operation,
            )

            if type(result) is not CleaningExecutionResult:
                raise TypeError(
                    "Invalid cleaning operation result."
                )

            if result.dataframe is working:
                raise ValueError(
                    "Operation returned its input DataFrame."
                )

            if result.dataframe is df:
                raise ValueError(
                    "Operation returned the original DataFrame."
                )

            failure_code = "AUDIT_VALIDATION_FAILED"

            operation_execution_audit = (
                CleaningExecutionAudit.model_validate(
                    result.audit,
                    strict=True,
                )
            )

            if operation_execution_audit.operation_count != 1:
                raise ValueError(
                    "Expected exactly one operation audit."
                )

            operation_audit = (
                operation_execution_audit.operations[0]
            )

            if operation_audit.operation != operation_name:
                raise ValueError(
                    "Operation audit name mismatch."
                )

            if (
                operation_audit.rows_before,
                operation_audit.columns_before,
            ) != previous_shape:
                raise ValueError(
                    "Operation input dimensions mismatch."
                )

            if (
                operation_audit.rows_after,
                operation_audit.columns_after,
            ) != result.dataframe.shape:
                raise ValueError(
                    "Operation output dimensions mismatch."
                )

            fields = operation_audit.model_dump()

            fields["operation_index"] = index

            indexed_audit = (
                CleaningOperationAudit.model_validate(
                    fields,
                    strict=True,
                )
            )

            operation_audits.append(indexed_audit)

            working = result.dataframe

        except Exception as error:
            if isinstance(error, CleaningExecutionError):
                detail = error.to_detail()
                if detail.error_code in (
                    "INVALID_OPERATION",
                    "UNSUPPORTED_OPERATION",
                    "OPERATION_EXECUTION_FAILED",
                    "METADATA_VALIDATION_FAILED",
                    "AUDIT_VALIDATION_FAILED",
                ):
                    failure_code = detail.error_code

            raise CleaningExecutionError(
                "Cleaning plan operation execution failed.",
                operation_index=index,
                operation=operation_name,
                error_code=failure_code,
            ) from error

    failure_code = "PLAN_EXECUTION_FAILED"

    try:
        pd.testing.assert_frame_equal(
            df,
            snapshot,
            check_dtype=True,
            check_exact=True,
            check_index_type=True,
            check_column_type=True,
            check_names=True,
            check_like=False,
        )

        failure_code = "AUDIT_VALIDATION_FAILED"

        audit = CleaningExecutionAudit(
            rows_before=snapshot.shape[0],
            rows_after=working.shape[0],
            columns_before=snapshot.shape[1],
            columns_after=working.shape[1],
            operations=tuple(operation_audits),
            execution_duration_ms=(
                perf_counter_ns() - start_ns
            ) / 1_000_000,
        )

        return CleaningExecutionResult(
            dataframe=working,
            audit=audit,
        )

    except Exception as error:
        raise CleaningExecutionError(
            "Cleaning plan finalization failed.",
            error_code=failure_code
        ) from error
