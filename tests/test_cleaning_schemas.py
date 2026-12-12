
"""
Automated tests for structured data cleaning schemas.

Tests cover validation, supported operations, immutability,
numerical safety, boundaries and JSON serialization.
"""

import json

import pytest

from pydantic import ValidationError

from app.schemas.cleaning import (
    MAX_OPERATIONS_PER_PLAN,
    MAX_COLUMNS_PER_OPERATION,
    CleaningPlan,
    NormalizeColumnsOperation,
    RemoveDuplicatesOperation,
    FillMissingOperation,
    DropMissingOperation,
    DropColumnsOperation,
    ConvertNumericOperation,
    ConvertDatetimeOperation,
    CleanTextOperation,
    ReplaceValuesOperation,
    HandleInfinityOperation,
)


# ============================================================
# FIXTURES
# ============================================================

@pytest.fixture
def sample_plan():

    return CleaningPlan(
        operations=(
            NormalizeColumnsOperation(),
            RemoveDuplicatesOperation(),
            FillMissingOperation(
                column="sales",
                strategy="median"
            ),
        ),
        description="Sample sales cleaning plan"
    )


# ============================================================
# VALID OPERATIONS
# ============================================================

@pytest.mark.parametrize(
    "operation, expected_name",
    [
        (
            NormalizeColumnsOperation(),
            "normalize_columns"
        ),
        (
            RemoveDuplicatesOperation(),
            "remove_duplicates"
        ),
        (
            FillMissingOperation(
                column="Sales",
                strategy="median"
            ),
            "fill_missing"
        ),
        (
            DropMissingOperation(
                subset=("Sales",)
            ),
            "drop_missing"
        ),
        (
            DropColumnsOperation(
                columns=("Discount",)
            ),
            "drop_columns"
        ),
        (
            ConvertNumericOperation(
                column="Sales"
            ),
            "convert_numeric"
        ),
        (
            ConvertDatetimeOperation(
                column="Order_Date"
            ),
            "convert_datetime"
        ),
        (
            CleanTextOperation(
                column="Product"
            ),
            "clean_text"
        ),
        (
            ReplaceValuesOperation(
                column="Region",
                old_value="west",
                new_value="West"
            ),
            "replace_values"
        ),
        (
            HandleInfinityOperation(
                column="Sales"
            ),
            "handle_infinity"
        ),
    ]
)
def test_valid_operation(
    operation,
    expected_name
):

    assert operation.operation == expected_name


# ============================================================
# COLUMN NAME VALIDATION
# ============================================================

@pytest.mark.parametrize(
    "column",
    ["", " ", "   ", "\t", "\n"]
)
def test_blank_column_rejected(column):

    with pytest.raises(ValidationError):

        FillMissingOperation(
            column=column,
            strategy="median"
        )


def test_original_column_name_preserved():

    operation = FillMissingOperation(
        column=" Sales ",
        strategy="median"
    )

    assert operation.column == " Sales "


def test_maximum_column_name_length():

    name = "A" * 1024

    operation = ConvertNumericOperation(
        column=name
    )

    assert operation.column == name


def test_column_name_length_exceeded():

    with pytest.raises(ValidationError):

        ConvertNumericOperation(
            column="A" * 1025
        )


def test_duplicate_column_names_rejected():

    with pytest.raises(
        ValidationError,
        match="Duplicate column names"
    ):

        DropColumnsOperation(
            columns=("Sales", "Sales")
        )


def test_blank_column_in_collection():

    with pytest.raises(
        ValidationError,
        match="Column names cannot be blank"
    ):

        DropColumnsOperation(
            columns=("Sales", " ")
        )


def test_empty_column_collection_rejected():

    with pytest.raises(ValidationError):

        DropColumnsOperation(columns=())


def test_maximum_column_collection_size():

    columns = tuple(
        f"column_{index}"
        for index in range(
            MAX_COLUMNS_PER_OPERATION
        )
    )

    operation = DropColumnsOperation(
        columns=columns
    )

    assert len(operation.columns) == (
        MAX_COLUMNS_PER_OPERATION
    )


def test_column_collection_limit_exceeded():

    columns = tuple(
        f"column_{index}"
        for index in range(
            MAX_COLUMNS_PER_OPERATION + 1
        )
    )

    with pytest.raises(ValidationError):

        DropColumnsOperation(
            columns=columns
        )


# ============================================================
# DUPLICATE HANDLING
# ============================================================

@pytest.mark.parametrize(
    "keep",
    ["first", "last", "none"]
)
def test_valid_duplicate_keep_strategy(keep):

    operation = RemoveDuplicatesOperation(
        keep=keep
    )

    assert operation.keep == keep


def test_duplicate_subset_defaults_to_none():

    operation = RemoveDuplicatesOperation()

    assert operation.subset is None


def test_duplicate_subset_preserved():

    operation = RemoveDuplicatesOperation(
        subset=("Order_ID", "Product")
    )

    assert operation.subset == (
        "Order_ID",
        "Product"
    )


def test_invalid_duplicate_keep_strategy():

    with pytest.raises(ValidationError):

        RemoveDuplicatesOperation(
            keep="random"
        )


def test_duplicate_subset_repeated_columns():

    with pytest.raises(ValidationError):

        RemoveDuplicatesOperation(
            subset=("Order_ID", "Order_ID")
        )


# ============================================================
# MISSING VALUE IMPUTATION
# ============================================================

@pytest.mark.parametrize(
    "strategy",
    ["mean", "median", "mode"]
)
def test_statistical_imputation(strategy):

    operation = FillMissingOperation(
        column="Sales",
        strategy=strategy
    )

    assert operation.strategy == strategy
    assert operation.value is None


@pytest.mark.parametrize(
    "value",
    [0, 500, -10, 12.5, False, True, "", "Unknown"]
)
def test_constant_imputation(value):

    operation = FillMissingOperation(
        column="Sales",
        strategy="constant",
        value=value
    )

    assert operation.value == value

    assert type(operation.value) is type(value)


def test_constant_imputation_requires_value():

    with pytest.raises(
        ValidationError,
        match="Constant strategy requires a value"
    ):

        FillMissingOperation(
            column="Sales",
            strategy="constant"
        )


@pytest.mark.parametrize(
    "strategy",
    ["mean", "median", "mode"]
)
def test_statistical_strategy_rejects_constant(
    strategy
):

    with pytest.raises(ValidationError):

        FillMissingOperation(
            column="Sales",
            strategy=strategy,
            value=100
        )


def test_invalid_missing_strategy():

    with pytest.raises(ValidationError):

        FillMissingOperation(
            column="Sales",
            strategy="random"
        )


@pytest.mark.parametrize(
    "value",
    [
        float("nan"),
        float("inf"),
        float("-inf")
    ]
)
def test_non_finite_imputation_rejected(value):

    with pytest.raises(ValidationError):

        FillMissingOperation(
            column="Sales",
            strategy="constant",
            value=value
        )


# ============================================================
# MISSING ROW HANDLING
# ============================================================

@pytest.mark.parametrize(
    "how",
    ["any", "all"]
)
def test_valid_drop_missing_strategy(how):

    operation = DropMissingOperation(
        subset=("Sales", "Profit"),
        how=how
    )

    assert operation.how == how


def test_invalid_drop_missing_strategy():

    with pytest.raises(ValidationError):

        DropMissingOperation(
            subset=("Sales",),
            how="random"
        )


def test_drop_missing_requires_subset():

    with pytest.raises(ValidationError):

        DropMissingOperation()


# ============================================================
# TYPE CONVERSION
# ============================================================

@pytest.mark.parametrize(
    "errors",
    ["raise", "coerce"]
)
def test_numeric_conversion_errors(errors):

    operation = ConvertNumericOperation(
        column="Sales",
        errors=errors
    )

    assert operation.errors == errors


def test_invalid_numeric_conversion_errors():

    with pytest.raises(ValidationError):

        ConvertNumericOperation(
            column="Sales",
            errors="ignore"
        )


def test_datetime_conversion_configuration():

    operation = ConvertDatetimeOperation(
        column="Order_Date",
        date_format="%Y-%m-%d",
        errors="raise",
        utc=True
    )

    assert operation.date_format == "%Y-%m-%d"
    assert operation.utc is True


def test_datetime_format_defaults_to_none():

    operation = ConvertDatetimeOperation(
        column="Order_Date"
    )

    assert operation.date_format is None


@pytest.mark.parametrize(
    "date_format",
    ["", " ", "\t"]
)
def test_blank_datetime_format_rejected(
    date_format
):

    with pytest.raises(ValidationError):

        ConvertDatetimeOperation(
            column="Order_Date",
            date_format=date_format
        )


def test_invalid_datetime_error_strategy():

    with pytest.raises(ValidationError):

        ConvertDatetimeOperation(
            column="Order_Date",
            errors="ignore"
        )


# ============================================================
# TEXT STANDARDIZATION
# ============================================================

@pytest.mark.parametrize(
    "case",
    ["preserve", "lower", "upper", "title"]
)
def test_valid_text_case(case):

    operation = CleanTextOperation(
        column="Product",
        case=case
    )

    assert operation.case == case


def test_invalid_text_case():

    with pytest.raises(ValidationError):

        CleanTextOperation(
            column="Product",
            case="random"
        )


def test_text_operation_requires_transformation():

    with pytest.raises(
        ValidationError,
        match="At least one text transformation"
    ):

        CleanTextOperation(
            column="Product",
            strip_whitespace=False,
            collapse_whitespace=False,
            case="preserve"
        )


def test_text_case_only_operation():

    operation = CleanTextOperation(
        column="Product",
        strip_whitespace=False,
        collapse_whitespace=False,
        case="lower"
    )

    assert operation.case == "lower"


def test_collapse_whitespace_only():

    operation = CleanTextOperation(
        column="Product",
        strip_whitespace=False,
        collapse_whitespace=True
    )

    assert operation.collapse_whitespace is True


# ============================================================
# VALUE REPLACEMENT
# ============================================================

def test_replace_values():

    operation = ReplaceValuesOperation(
        column="Region",
        old_value="west",
        new_value="West"
    )

    assert operation.old_value == "west"
    assert operation.new_value == "West"


def test_replace_value_with_missing():

    operation = ReplaceValuesOperation(
        column="Region",
        old_value="Unknown",
        new_value=None
    )

    assert operation.new_value is None


@pytest.mark.parametrize(
    "value",
    ["West", 100, 12.5, True]
)
def test_identical_replacement_rejected(value):

    with pytest.raises(
        ValidationError,
        match="Replacement must change the value"
    ):

        ReplaceValuesOperation(
            column="Region",
            old_value=value,
            new_value=value
        )


@pytest.mark.parametrize(
    "value",
    [
        float("nan"),
        float("inf"),
        float("-inf")
    ]
)
def test_non_finite_replacement_rejected(value):

    with pytest.raises(ValidationError):

        ReplaceValuesOperation(
            column="Sales",
            old_value=100,
            new_value=value
        )


# ============================================================
# INFINITY HANDLING
# ============================================================

@pytest.mark.parametrize(
    "strategy",
    ["replace_with_missing", "drop_rows"]
)
def test_infinity_strategies(strategy):

    operation = HandleInfinityOperation(
        column="Sales",
        strategy=strategy
    )

    assert operation.strategy == strategy
    assert operation.value is None


@pytest.mark.parametrize(
    "value",
    [0, 100, -100, 10.5]
)
def test_infinity_constant_replacement(value):

    operation = HandleInfinityOperation(
        column="Sales",
        strategy="replace_with_constant",
        value=value
    )

    assert operation.value == value


def test_infinity_constant_requires_value():

    with pytest.raises(
        ValidationError,
        match="Constant replacement requires a value"
    ):

        HandleInfinityOperation(
            column="Sales",
            strategy="replace_with_constant"
        )


@pytest.mark.parametrize(
    "strategy",
    ["replace_with_missing", "drop_rows"]
)
def test_infinity_unexpected_constant(strategy):

    with pytest.raises(ValidationError):

        HandleInfinityOperation(
            column="Sales",
            strategy=strategy,
            value=100
        )


@pytest.mark.parametrize(
    "value",
    [
        float("nan"),
        float("inf"),
        float("-inf")
    ]
)
def test_infinity_rejects_non_finite_constant(
    value
):

    with pytest.raises(ValidationError):

        HandleInfinityOperation(
            column="Sales",
            strategy="replace_with_constant",
            value=value
        )


def test_infinity_rejects_boolean_constant():

    with pytest.raises(ValidationError):

        HandleInfinityOperation(
            column="Sales",
            strategy="replace_with_constant",
            value=True
        )


# ============================================================
# STRICT VALIDATION AND SECURITY
# ============================================================

def test_unknown_parameter_rejected():

    with pytest.raises(
        ValidationError,
        match="Extra inputs are not permitted"
    ):

        FillMissingOperation(
            column="Sales",
            strategy="median",
            unknown_parameter=True
        )


def test_string_boolean_rejected():

    with pytest.raises(ValidationError):

        CleanTextOperation(
            column="Product",
            strip_whitespace="false"
        )


def test_numeric_column_name_rejected():

    with pytest.raises(ValidationError):

        ConvertNumericOperation(
            column=100
        )


def test_python_list_rejected_for_tuple():

    with pytest.raises(ValidationError):

        DropColumnsOperation(
            columns=["Sales", "Profit"]
        )


def test_string_numeric_constant_preserved():

    operation = FillMissingOperation(
        column="Product",
        strategy="constant",
        value="500"
    )

    assert operation.value == "500"
    assert isinstance(operation.value, str)


# ============================================================
# CLEANING PLAN VALIDATION
# ============================================================

def test_valid_cleaning_plan(sample_plan):

    assert len(sample_plan.operations) == 3

    assert sample_plan.schema_version == "1.0"


def test_cleaning_plan_operation_order(sample_plan):

    operations = [
        operation.operation
        for operation in sample_plan.operations
    ]

    assert operations == [
        "normalize_columns",
        "remove_duplicates",
        "fill_missing"
    ]


def test_empty_cleaning_plan_rejected():

    with pytest.raises(ValidationError):

        CleaningPlan(operations=())


def test_maximum_operations_per_plan():

    operations = tuple(
        NormalizeColumnsOperation()
        for _ in range(
            MAX_OPERATIONS_PER_PLAN
        )
    )

    plan = CleaningPlan(
        operations=operations
    )

    assert len(plan.operations) == (
        MAX_OPERATIONS_PER_PLAN
    )


def test_operation_limit_exceeded():

    operations = tuple(
        NormalizeColumnsOperation()
        for _ in range(
            MAX_OPERATIONS_PER_PLAN + 1
        )
    )

    with pytest.raises(ValidationError):

        CleaningPlan(
            operations=operations
        )


def test_invalid_schema_version():

    with pytest.raises(ValidationError):

        CleaningPlan(
            schema_version="2.0",
            operations=(
                NormalizeColumnsOperation(),
            )
        )


def test_maximum_description_length():

    description = "A" * 2000

    plan = CleaningPlan(
        operations=(
            NormalizeColumnsOperation(),
        ),
        description=description
    )

    assert plan.description == description


def test_description_length_exceeded():

    with pytest.raises(ValidationError):

        CleaningPlan(
            operations=(
                NormalizeColumnsOperation(),
            ),
            description="A" * 2001
        )


def test_unknown_plan_field_rejected():

    with pytest.raises(ValidationError):

        CleaningPlan(
            operations=(
                NormalizeColumnsOperation(),
            ),
            approved=True
        )


# ============================================================
# IMMUTABILITY
# ============================================================

def test_operation_is_immutable():

    operation = FillMissingOperation(
        column="Sales",
        strategy="median"
    )

    with pytest.raises(ValidationError):

        operation.strategy = "mean"


def test_plan_is_immutable(sample_plan):

    with pytest.raises(ValidationError):

        sample_plan.description = "Modified"


def test_plan_operations_are_tuple(sample_plan):

    assert isinstance(
        sample_plan.operations,
        tuple
    )


def test_plan_operations_cannot_be_appended(
    sample_plan
):

    with pytest.raises(AttributeError):

        sample_plan.operations.append(
            NormalizeColumnsOperation()
        )


def test_nested_operation_is_immutable(
    sample_plan
):

    with pytest.raises(ValidationError):

        sample_plan.operations[2].column = (
            "Profit"
        )


# ============================================================
# DISCRIMINATED UNION
# ============================================================

def test_discriminator_selects_correct_model():

    payload = {
        "operations": [
            {
                "operation": "fill_missing",
                "column": "Sales",
                "strategy": "median"
            },
            {
                "operation": "clean_text",
                "column": "Product"
            }
        ]
    }

    plan = CleaningPlan.model_validate_json(
        json.dumps(payload)
    )

    assert isinstance(
        plan.operations[0],
        FillMissingOperation
    )

    assert isinstance(
        plan.operations[1],
        CleanTextOperation
    )


def test_unknown_operation_rejected():

    payload = {
        "operations": [
            {
                "operation": "execute_python",
                "code": "print('unsafe')"
            }
        ]
    }

    with pytest.raises(ValidationError):

        CleaningPlan.model_validate_json(
            json.dumps(payload)
        )


def test_missing_discriminator_rejected():

    payload = {
        "operations": [
            {
                "column": "Sales",
                "strategy": "median"
            }
        ]
    }

    with pytest.raises(ValidationError):

        CleaningPlan.model_validate_json(
            json.dumps(payload)
        )


def test_invalid_nested_operation_rejected():

    payload = {
        "operations": [
            {
                "operation": "fill_missing",
                "column": "Sales",
                "strategy": "invalid"
            }
        ]
    }

    with pytest.raises(ValidationError):

        CleaningPlan.model_validate_json(
            json.dumps(payload)
        )


# ============================================================
# SERIALIZATION
# ============================================================

def test_operation_dictionary_serialization():

    operation = FillMissingOperation(
        column="Sales",
        strategy="median"
    )

    assert operation.model_dump() == {
        "operation": "fill_missing",
        "column": "Sales",
        "strategy": "median",
        "value": None
    }


def test_plan_json_serialization(sample_plan):

    serialized = sample_plan.model_dump_json()

    payload = json.loads(serialized)

    assert payload["schema_version"] == "1.0"

    assert len(payload["operations"]) == 3


def test_json_round_trip(sample_plan):

    serialized = sample_plan.model_dump_json()

    restored = CleaningPlan.model_validate_json(
        serialized
    )

    assert restored == sample_plan


def test_python_dictionary_round_trip(
    sample_plan
):

    restored = CleaningPlan.model_validate(
        sample_plan.model_dump()
    )

    assert restored == sample_plan


def test_json_column_arrays_become_tuples():

    payload = {
        "operations": [
            {
                "operation": "drop_columns",
                "columns": ["Discount", "Status"]
            }
        ]
    }

    plan = CleaningPlan.model_validate_json(
        json.dumps(payload)
    )

    assert plan.operations[0].columns == (
        "Discount",
        "Status"
    )


def test_invalid_json_rejected():

    with pytest.raises(ValidationError):

        CleaningPlan.model_validate_json(
            "not valid JSON"
        )


def test_unicode_serialization():

    operation = ReplaceValuesOperation(
        column="शहर",
        old_value="Bombay",
        new_value="मुंबई"
    )

    plan = CleaningPlan(
        operations=(operation,)
    )

    restored = CleaningPlan.model_validate_json(
        plan.model_dump_json()
    )

    assert restored == plan

    assert restored.operations[0].new_value == (
        "मुंबई"
    )


# ============================================================
# JSON SCHEMA GENERATION
# ============================================================

def test_json_schema_generation():

    schema = CleaningPlan.model_json_schema()

    assert "properties" in schema

    assert "operations" in schema["properties"]

    assert "$defs" in schema


def test_json_schema_discriminator():

    schema = CleaningPlan.model_json_schema()

    items = schema["properties"]["operations"]["items"]

    discriminator = items["discriminator"]

    assert discriminator["propertyName"] == (
        "operation"
    )

    assert len(discriminator["mapping"]) == 10


def test_json_schema_operation_limits():

    schema = CleaningPlan.model_json_schema()

    operations = schema["properties"]["operations"]

    assert operations["minItems"] == 1

    assert operations["maxItems"] == (
        MAX_OPERATIONS_PER_PLAN
    )
