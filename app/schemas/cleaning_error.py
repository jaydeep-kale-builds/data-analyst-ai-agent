"""Public error contracts for cleaning execution."""

from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)

from app.schemas.cleaning_execution import (
    CleaningOperationName,
)


CleaningErrorCode = Literal[
    "INVALID_SOURCE",
    "INVALID_PLAN",
    "INVALID_OPERATION",
    "UNSUPPORTED_OPERATION",
    "OPERATION_EXECUTION_FAILED",
    "METADATA_VALIDATION_FAILED",
    "PLAN_EXECUTION_FAILED",
    "AUDIT_VALIDATION_FAILED",
    "CLEANING_EXECUTION_FAILED",
]


CleaningErrorStage = Literal[
    "validation",
    "execution",
    "audit",
]


_ERROR_STAGES: dict[
    CleaningErrorCode,
    CleaningErrorStage,
] = {
    "INVALID_SOURCE": "validation",
    "INVALID_PLAN": "validation",
    "INVALID_OPERATION": "validation",
    "UNSUPPORTED_OPERATION": "validation",
    "OPERATION_EXECUTION_FAILED": "execution",
    "METADATA_VALIDATION_FAILED": "audit",
    "PLAN_EXECUTION_FAILED": "execution",
    "AUDIT_VALIDATION_FAILED": "audit",
    "CLEANING_EXECUTION_FAILED": "execution",
}


_ERROR_MESSAGES: dict[CleaningErrorCode, str] = {
    "INVALID_SOURCE":
        "The cleaning source is invalid.",

    "INVALID_PLAN":
        "The cleaning plan is invalid.",

    "INVALID_OPERATION":
        "The cleaning operation is invalid.",

    "UNSUPPORTED_OPERATION":
        "The requested cleaning operation is not supported.",

    "OPERATION_EXECUTION_FAILED":
        "Cleaning operation execution failed.",

    "METADATA_VALIDATION_FAILED":
        "Cleaning operation metadata validation failed.",

    "PLAN_EXECUTION_FAILED":
        "Cleaning plan execution failed.",

    "AUDIT_VALIDATION_FAILED":
        "Cleaning execution audit validation failed.",

    "CLEANING_EXECUTION_FAILED":
        "Cleaning execution failed.",
}


class CleaningErrorDetail(BaseModel):
    """Safe, machine-readable cleaning failure details."""

    model_config = ConfigDict(
        strict=True,
        frozen=True,
        extra="forbid",
        allow_inf_nan=False,
        revalidate_instances="always",
    )

    schema_version: Literal["1.0"] = "1.0"

    status: Literal["failed"] = "failed"

    error_code: CleaningErrorCode

    stage: CleaningErrorStage

    operation_index: Annotated[
        int,
        Field(ge=0, lt=100),
    ] | None = None

    operation: CleaningOperationName | None = None

    message: str

    @model_validator(mode="after")
    def validate_error_contract(self) -> Self:
        """Enforce stable error classification and messages."""

        if self.stage != _ERROR_STAGES[self.error_code]:
            raise ValueError(
                "Error code and failure stage mismatch."
            )

        if self.message != _ERROR_MESSAGES[self.error_code]:
            raise ValueError(
                "Public error message mismatch."
            )

        if self.error_code in (
            "INVALID_SOURCE",
            "INVALID_PLAN",
            "PLAN_EXECUTION_FAILED",
        ):
            if (
                self.operation_index is not None
                or self.operation is not None
            ):
                raise ValueError(
                    "Plan-level errors cannot identify an operation."
                )

        return self


def build_cleaning_error_detail(
    error_code: CleaningErrorCode,
    *,
    operation_index: int | None = None,
    operation: CleaningOperationName | None = None,
) -> CleaningErrorDetail:
    """Construct a sanitized public cleaning error."""

    if (
        type(error_code) is not str
        or error_code not in _ERROR_STAGES
    ):
        raise ValueError(
            "Unsupported cleaning error code."
        )

    return CleaningErrorDetail(
        error_code=error_code,
        stage=_ERROR_STAGES[error_code],
        operation_index=operation_index,
        operation=operation,
        message=_ERROR_MESSAGES[error_code],
    )
