"""Exact scalar parsing for safe numeric conversion."""

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Literal
import math
import re

import numpy as np
import pandas as pd


MAX_NUMERIC_TEXT_LENGTH = 1024

NumericKind = Literal[
    "missing",
    "integer",
    "decimal",
    "scientific",
    "float",
]

INTEGER_PATTERN = re.compile(
    r"[+-]?[0-9]+"
)

NUMERIC_PATTERN = re.compile(
    r"[+-]?"
    r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)"
    r"(?:[eE][+-]?[0-9]+)?"
)

LEADING_ZERO_PATTERN = re.compile(
    r"[+-]?0[0-9]"
)

NON_FINITE_TEXT = frozenset({
    "nan",
    "snan",
    "inf",
    "infinity",
})


class NumericConversionError(ValueError):
    """Base exception for numeric conversion failures."""


class NumericParsingError(NumericConversionError):
    """A value cannot be parsed using the numeric grammar."""


class NumericSafetyError(NumericConversionError):
    """Conversion would violate a data integrity rule."""


@dataclass(frozen=True, slots=True)
class ParsedNumericValue:
    """Immutable result of exact scalar parsing."""

    kind: NumericKind
    value: int | float | Decimal | None


def parse_numeric_text(text: str) -> ParsedNumericValue:
    """Parse numeric text without intermediate float conversion."""

    if not isinstance(text, str):
        raise NumericSafetyError(
            "Numeric text must be a string."
        )

    if len(text) > MAX_NUMERIC_TEXT_LENGTH:
        raise NumericSafetyError(
            "Numeric text exceeds the supported length."
        )

    normalized = text.strip()

    if not normalized:
        raise NumericParsingError(
            "Empty numeric text."
        )

    unsigned_text = normalized.lstrip("+-").casefold()

    if unsigned_text in NON_FINITE_TEXT:
        raise NumericSafetyError(
            "Non-finite numeric text is not supported."
        )

    if NUMERIC_PATTERN.fullmatch(normalized) is None:
        raise NumericParsingError(
            "Invalid numeric text format."
        )

    if LEADING_ZERO_PATTERN.match(normalized):
        raise NumericSafetyError(
            "Leading-zero information would be lost."
        )

    if INTEGER_PATTERN.fullmatch(normalized):
        return ParsedNumericValue(
            kind="integer",
            value=int(normalized),
        )

    try:
        exact = Decimal(normalized)

    except (InvalidOperation, ValueError) as error:
        raise NumericSafetyError(
            "Numeric text exceeds the supported Decimal range."
        ) from error

    if not exact.is_finite():
        raise NumericSafetyError(
            "Non-finite Decimal values are not supported."
        )

    kind = (
        "scientific"
        if "e" in normalized.lower()
        else "decimal"
    )

    return ParsedNumericValue(
        kind=kind,
        value=exact,
    )


def parse_numeric_scalar(value) -> ParsedNumericValue:
    """Classify and parse a supported scalar without data loss."""

    if not pd.api.types.is_scalar(value):
        raise NumericSafetyError(
            "Nested or non-scalar values are not supported."
        )

    if isinstance(value, (bool, np.bool_)):
        raise NumericSafetyError(
            "Boolean values are not supported."
        )

    if isinstance(value, (complex, np.complexfloating)):
        raise NumericSafetyError(
            "Complex values are not supported."
        )

    if isinstance(value, Decimal):

        if not value.is_finite():
            raise NumericSafetyError(
                "Non-finite Decimal values are not supported."
            )

        return ParsedNumericValue(
            kind="decimal",
            value=value,
        )

    if (
        value is None
        or value is pd.NA
        or value is pd.NaT
    ):
        return ParsedNumericValue(
            kind="missing",
            value=None,
        )

    if isinstance(value, (np.datetime64, np.timedelta64)):

        if np.isnat(value):
            return ParsedNumericValue(
                kind="missing",
                value=None,
            )

        raise NumericSafetyError(
            "Datetime and timedelta values are not supported."
        )

    if isinstance(value, (int, np.integer)):
        return ParsedNumericValue(
            kind="integer",
            value=int(value),
        )

    if isinstance(value, (float, np.floating)):

        if np.isnan(value):
            return ParsedNumericValue(
                kind="missing",
                value=None,
            )

        if not np.isfinite(value):
            raise NumericSafetyError(
                "Non-finite floating-point values are not supported."
            )

        if (
            isinstance(value, np.floating)
            and value.dtype.itemsize > 8
        ):
            raise NumericSafetyError(
                "Extended-precision floating-point values "
                "are not supported."
            )

        converted = float(value)

        if not math.isfinite(converted):
            raise NumericSafetyError(
                "Floating-point conversion is not finite."
            )

        return ParsedNumericValue(
            kind="float",
            value=converted,
        )

    if isinstance(value, str):
        return parse_numeric_text(value)

    raise NumericSafetyError(
        "Unsupported numeric scalar type: "
        f"{type(value).__name__}"
    )


# Column-level numeric conversion feasibility.

PROTECTED_IDENTIFIER_TOKENS = frozenset({
    "id",
    "identifier",
    "uuid",
    "guid",
    "sku",
    "isbn",
    "barcode",
    "upc",
    "ean",
    "imei",
    "aadhaar",
    "ssn",
    "ifsc",
    "iban",
    "pan",
    "phone",
    "mobile",
    "zip",
    "zipcode",
    "pincode",
    "postcode",
})

PROTECTED_IDENTIFIER_PHRASES = (
    ("postal", "code"),
    ("pin", "code"),
    ("zip", "code"),
    ("account", "number"),
    ("invoice", "number"),
    ("order", "number"),
    ("customer", "number"),
    ("employee", "number"),
    ("product", "code"),
    ("tracking", "number"),
    ("serial", "number"),
    ("passport", "number"),
    ("credit", "card"),
    ("debit", "card"),
    ("tax", "number"),
)

NumericErrorPolicy = Literal["raise", "coerce"]


@dataclass(frozen=True, slots=True)
class NumericColumnAnalysis:
    """Immutable positional evidence for numeric conversion."""

    column: str
    source_dtype: str
    errors: NumericErrorPolicy

    parsed_values: tuple[ParsedNumericValue, ...]
    coerced_positions: tuple[int, ...]

    total_count: int
    original_missing_count: int
    valid_count: int
    invalid_count: int

    @property
    def projected_missing_count(self) -> int:
        return (
            self.original_missing_count
            + self.invalid_count
        )

    @property
    def conversion_percentage(self) -> float:
        observed = (
            self.total_count
            - self.original_missing_count
        )

        if observed == 0:
            return 0.0

        return round(
            self.valid_count / observed * 100,
            2,
        )


def normalize_numeric_column_name(name: str) -> str:
    """Normalize column names for identifier protection."""

    import unicodedata

    if not isinstance(name, str) or not name.strip():
        raise NumericSafetyError(
            "Column name must be a non-blank string."
        )

    normalized = unicodedata.normalize(
        "NFKC",
        name,
    ).strip()

    normalized = re.sub(
        r"([A-Z]+)([A-Z][a-z])",
        r"\1_\2",
        normalized,
    )

    normalized = re.sub(
        r"([a-z0-9])([A-Z])",
        r"\1_\2",
        normalized,
    )

    normalized = re.sub(
        r"[^a-zA-Z0-9]+",
        "_",
        normalized,
    )

    return normalized.casefold().strip("_")


def is_protected_identifier(name: str) -> bool:
    """Identify columns requiring identifier protection."""

    normalized = normalize_numeric_column_name(name)

    tokens = tuple(
        token
        for token in normalized.split("_")
        if token
    )

    if PROTECTED_IDENTIFIER_TOKENS.intersection(tokens):
        return True

    for phrase in PROTECTED_IDENTIFIER_PHRASES:
        size = len(phrase)

        for position in range(len(tokens) - size + 1):
            if tokens[position:position + size] == phrase:
                return True

    return False


def validate_numeric_column(
    series: pd.Series,
    errors: NumericErrorPolicy,
) -> None:
    """Validate column-level conversion prerequisites."""

    if not isinstance(series, pd.Series):
        raise NumericSafetyError(
            "Numeric conversion requires a Pandas Series."
        )

    if series.empty:
        raise NumericSafetyError(
            "Cannot convert an empty column."
        )

    if type(errors) is not str or errors not in (
        "raise",
        "coerce",
    ):
        raise NumericSafetyError(
            "Unsupported numeric conversion error policy."
        )

    if is_protected_identifier(series.name):
        raise NumericSafetyError(
            "Numeric conversion is prohibited for "
            "protected identifier columns."
        )

    dtype = series.dtype

    if (
        pd.api.types.is_bool_dtype(dtype)
        or pd.api.types.is_complex_dtype(dtype)
        or pd.api.types.is_datetime64_any_dtype(dtype)
        or pd.api.types.is_timedelta64_dtype(dtype)
        or isinstance(dtype, pd.CategoricalDtype)
    ):
        raise NumericSafetyError(
            "Source column dtype is not supported "
            "for numeric conversion."
        )


def analyze_numeric_column(
    series: pd.Series,
    errors: NumericErrorPolicy = "raise",
) -> NumericColumnAnalysis:
    """Analyze numeric conversion without modifying the input."""

    validate_numeric_column(series, errors)

    parsed_values = []
    coerced_positions = []

    original_missing_count = 0
    valid_count = 0

    for position, raw_value in enumerate(series):

        try:
            parsed = parse_numeric_scalar(raw_value)

        except NumericParsingError as error:

            if errors == "raise":
                raise NumericParsingError(
                    "Numeric parsing failed at "
                    f"row position {position}."
                ) from error

            coerced_positions.append(position)

            parsed_values.append(
                ParsedNumericValue(
                    kind="missing",
                    value=None,
                )
            )

            continue

        except NumericSafetyError as error:
            raise NumericSafetyError(
                "Numeric safety violation at "
                f"row position {position}: {error}"
            ) from error

        parsed_values.append(parsed)

        if parsed.kind == "missing":
            original_missing_count += 1
        else:
            valid_count += 1

    invalid_count = len(coerced_positions)

    if valid_count == 0:
        raise NumericSafetyError(
            "Column contains no valid numeric values."
        )

    total_count = len(series)

    if (
        len(parsed_values) != total_count
        or (
            original_missing_count
            + valid_count
            + invalid_count
        ) != total_count
    ):
        raise NumericSafetyError(
            "Numeric feasibility evidence is inconsistent."
        )

    return NumericColumnAnalysis(
        column=series.name,
        source_dtype=str(series.dtype),
        errors=errors,
        parsed_values=tuple(parsed_values),
        coerced_positions=tuple(coerced_positions),
        total_count=total_count,
        original_missing_count=original_missing_count,
        valid_count=valid_count,
        invalid_count=invalid_count,
    )


# Safe numeric storage selection.

INT64_MIN = -(2**63)
INT64_MAX = 2**63 - 1
UINT64_MAX = 2**64 - 1

NumericStorageDtype = Literal[
    "Int64",
    "UInt64",
    "Float64",
]


@dataclass(frozen=True, slots=True)
class NumericStoragePlan:
    """Immutable numeric storage selection result."""

    target_dtype: NumericStorageDtype
    storage_values: tuple[int | float | None, ...]
    rounded_positions: tuple[int, ...]

    @property
    def rounded_count(self) -> int:
        return len(self.rounded_positions)


def is_integral_numeric(
    parsed: ParsedNumericValue,
) -> bool:
    """Determine whether a parsed value is mathematically integral."""

    if parsed.kind == "missing":
        return False

    value = parsed.value

    if type(value) is int:
        return True

    if isinstance(value, Decimal):
        return value == value.to_integral_value()

    if type(value) is float:
        return value.is_integer()

    raise NumericSafetyError(
        "Unsupported parsed numeric value."
    )


def is_large_scientific_value(
    parsed: ParsedNumericValue,
) -> bool:
    """Identify scientific text requiring approximate Float64 storage."""

    value = parsed.value

    return (
        parsed.kind == "scientific"
        and type(value) is Decimal
        and value.is_finite()
        and value == value.to_integral_value()
        and (
            value < INT64_MIN
            or value > UINT64_MAX
        )
    )


def validate_exact_integer_range(
    parsed: ParsedNumericValue,
    position: int,
) -> None:
    """Prevent exact integer range bypass through Float64 storage."""

    if parsed.kind == "missing":
        return

    if type(parsed.value) is float:
        return

    if not is_integral_numeric(parsed):
        return

    if is_large_scientific_value(parsed):
        return

    if (
        parsed.value < INT64_MIN
        or parsed.value > UINT64_MAX
    ):
        raise NumericSafetyError(
            "Integer storage range exceeded at "
            f"row position {position}."
        )


def requires_float_storage(
    parsed: ParsedNumericValue,
) -> bool:
    """Preserve fractional and scientific floating-point semantics."""

    if parsed.kind == "missing":
        return False

    value = parsed.value

    if type(value) is float:
        return True

    if isinstance(value, Decimal):

        if value.is_zero() and value.is_signed():
            return True

        if is_large_scientific_value(parsed):
            return True

    return not is_integral_numeric(parsed)


def prepare_integer_storage(
    parsed_values: tuple[ParsedNumericValue, ...],
) -> NumericStoragePlan:
    """Select signed or unsigned nullable integer storage."""

    values = []

    for position, parsed in enumerate(parsed_values):

        if parsed.kind == "missing":
            values.append(None)
            continue

        if requires_float_storage(parsed):
            raise NumericSafetyError(
                "Value requires floating-point storage."
            )

        value = parsed.value

        # Check range before converting Decimal to int.
        # This avoids constructing enormous Python integers.
        if value < INT64_MIN or value > UINT64_MAX:
            raise NumericSafetyError(
                "Integer storage range exceeded at "
                f"row position {position}."
            )

        values.append(int(value))

    observed = [
        value
        for value in values
        if value is not None
    ]

    if not observed:
        raise NumericSafetyError(
            "No numeric values available for storage."
        )

    minimum = min(observed)
    maximum = max(observed)

    if INT64_MIN <= minimum and maximum <= INT64_MAX:

        target_dtype = "Int64"

    elif minimum >= 0 and maximum <= UINT64_MAX:

        target_dtype = "UInt64"

    else:
        raise NumericSafetyError(
            "No common supported integer storage dtype."
        )

    return NumericStoragePlan(
        target_dtype=target_dtype,
        storage_values=tuple(values),
        rounded_positions=(),
    )


def prepare_float_storage(
    parsed_values: tuple[ParsedNumericValue, ...],
) -> NumericStoragePlan:
    """Prepare Float64 values with explicit precision protection."""

    values = []
    rounded_positions = []

    for position, parsed in enumerate(parsed_values):

        if parsed.kind == "missing":
            values.append(None)
            continue

        validate_exact_integer_range(parsed, position)

        original = parsed.value

        try:
            converted = float(original)

        except (TypeError, ValueError, OverflowError) as error:
            raise NumericSafetyError(
                "Floating-point conversion failed at "
                f"row position {position}."
            ) from error

        if not math.isfinite(converted):
            raise NumericSafetyError(
                "Floating-point overflow at "
                f"row position {position}."
            )

        if original != 0 and converted == 0.0:
            raise NumericSafetyError(
                "Floating-point underflow at "
                f"row position {position}."
            )

        if type(original) is int:

            if int(converted) != original:
                raise NumericSafetyError(
                    "Integer precision loss at "
                    f"row position {position}."
                )

        elif isinstance(original, Decimal):

            exact_binary = Decimal.from_float(converted)

            if (
                original == original.to_integral_value()
                and not is_large_scientific_value(parsed)
            ):

                if exact_binary != original:
                    raise NumericSafetyError(
                        "Integral Decimal precision loss at "
                        f"row position {position}."
                    )

            else:

                decimal_roundtrip = Decimal(str(converted))

                if decimal_roundtrip != original:
                    raise NumericSafetyError(
                        "Decimal precision loss at "
                        f"row position {position}."
                    )

            if exact_binary != original:
                rounded_positions.append(position)

            if original.is_zero() and original.is_signed():

                if math.copysign(1.0, converted) != -1.0:
                    raise NumericSafetyError(
                        "Negative zero was not preserved."
                    )

        elif type(original) is float:

            if original.hex() != converted.hex():
                raise NumericSafetyError(
                    "Native float representation changed."
                )

        else:
            raise NumericSafetyError(
                "Unsupported numeric storage value."
            )

        values.append(converted)

    if not any(value is not None for value in values):
        raise NumericSafetyError(
            "No numeric values available for storage."
        )

    return NumericStoragePlan(
        target_dtype="Float64",
        storage_values=tuple(values),
        rounded_positions=tuple(rounded_positions),
    )


def select_numeric_storage(
    analysis: NumericColumnAnalysis,
) -> NumericStoragePlan:
    """Select a safe nullable dtype from numeric feasibility evidence."""

    if not isinstance(analysis, NumericColumnAnalysis):
        raise NumericSafetyError(
            "Numeric column analysis is required."
        )

    if analysis.valid_count <= 0:
        raise NumericSafetyError(
            "No valid numeric values available for storage."
        )

    if len(analysis.parsed_values) != analysis.total_count:
        raise NumericSafetyError(
            "Parsed value count does not match the dataset."
        )

    for position, parsed in enumerate(
        analysis.parsed_values
    ):
        validate_exact_integer_range(parsed, position)

    use_float = any(
        requires_float_storage(parsed)
        for parsed in analysis.parsed_values
    )

    if use_float:

        plan = prepare_float_storage(
            analysis.parsed_values
        )

    else:

        plan = prepare_integer_storage(
            analysis.parsed_values
        )

    if len(plan.storage_values) != analysis.total_count:
        raise NumericSafetyError(
            "Storage plan row count is inconsistent."
        )

    missing_count = sum(
        value is None
        for value in plan.storage_values
    )

    if missing_count != analysis.projected_missing_count:
        raise NumericSafetyError(
            "Storage plan missing count is inconsistent."
        )

    return plan


# Independent numeric evidence validation.


def numeric_values_identical(left, right) -> bool:
    """Compare numeric evidence without implicit type coercion."""

    if type(left) is not type(right):
        return False

    if isinstance(left, Decimal):
        return left.as_tuple() == right.as_tuple()

    if type(left) is float:
        return left.hex() == right.hex()

    if left is None or type(left) is int:
        return left == right

    return False


def validate_numeric_analysis(
    series: pd.Series,
    errors: NumericErrorPolicy,
    analysis: NumericColumnAnalysis,
) -> None:
    """Verify feasibility evidence against the original source."""

    validate_numeric_column(series, errors)

    if type(analysis) is not NumericColumnAnalysis:
        raise NumericSafetyError(
            "Invalid numeric analysis object."
        )

    if (
        type(analysis.column) is not str
        or analysis.column != series.name
        or type(analysis.source_dtype) is not str
        or analysis.source_dtype != str(series.dtype)
        or type(analysis.errors) is not str
        or analysis.errors != errors
    ):
        raise NumericSafetyError(
            "Numeric analysis source metadata mismatch."
        )

    counts = (
        analysis.total_count,
        analysis.original_missing_count,
        analysis.valid_count,
        analysis.invalid_count,
    )

    if any(
        type(count) is not int or count < 0
        for count in counts
    ):
        raise NumericSafetyError(
            "Invalid numeric analysis counts."
        )

    if (
        analysis.total_count != len(series)
        or analysis.valid_count == 0
        or sum(counts[1:]) != counts[0]
    ):
        raise NumericSafetyError(
            "Numeric analysis count mismatch."
        )

    if (
        type(analysis.parsed_values) is not tuple
        or len(analysis.parsed_values) != len(series)
    ):
        raise NumericSafetyError(
            "Invalid parsed numeric evidence."
        )

    if (
        type(analysis.coerced_positions) is not tuple
        or any(
            type(position) is not int
            for position in analysis.coerced_positions
        )
    ):
        raise NumericSafetyError(
            "Invalid coercion positions."
        )

    expected_missing = 0
    expected_valid = 0
    expected_coerced = []

    for position, raw in enumerate(series):

        actual = analysis.parsed_values[position]

        if type(actual) is not ParsedNumericValue:
            raise NumericSafetyError(
                "Invalid parsed value object."
            )

        try:
            expected = parse_numeric_scalar(raw)

        except NumericParsingError as error:

            if errors == "raise":
                raise NumericSafetyError(
                    "Invalid parsing evidence under raise policy."
                ) from error

            expected_coerced.append(position)

            expected = ParsedNumericValue(
                kind="missing",
                value=None,
            )

        else:

            if expected.kind == "missing":
                expected_missing += 1
            else:
                expected_valid += 1

        if (
            type(actual.kind) is not str
            or actual.kind != expected.kind
            or not numeric_values_identical(
                actual.value,
                expected.value,
            )
        ):
            raise NumericSafetyError(
                "Parsed numeric evidence mismatch at "
                f"row position {position}."
            )

    if (
        analysis.original_missing_count != expected_missing
        or analysis.valid_count != expected_valid
        or analysis.invalid_count != len(expected_coerced)
        or analysis.coerced_positions != tuple(expected_coerced)
    ):
        raise NumericSafetyError(
            "Numeric analysis evidence verification failed."
        )


def validate_numeric_storage_plan(
    analysis: NumericColumnAnalysis,
    plan: NumericStoragePlan,
) -> None:
    """Verify storage values without calling the storage selector."""

    if type(analysis) is not NumericColumnAnalysis:
        raise NumericSafetyError(
            "Invalid numeric analysis object."
        )

    if type(plan) is not NumericStoragePlan:
        raise NumericSafetyError(
            "Invalid numeric storage plan."
        )

    if (
        type(plan.target_dtype) is not str
        or plan.target_dtype not in (
            "Int64",
            "UInt64",
            "Float64",
        )
    ):
        raise NumericSafetyError(
            "Unsupported numeric storage dtype."
        )

    if (
        type(analysis.parsed_values) is not tuple
        or type(plan.storage_values) is not tuple
        or len(analysis.parsed_values) != analysis.total_count
        or len(plan.storage_values) != analysis.total_count
    ):
        raise NumericSafetyError(
            "Storage evidence length mismatch."
        )

    if (
        type(plan.rounded_positions) is not tuple
        or any(
            type(position) is not int
            for position in plan.rounded_positions
        )
    ):
        raise NumericSafetyError(
            "Invalid rounding evidence."
        )

    observed = []
    float_required = False

    for parsed in analysis.parsed_values:

        if type(parsed) is not ParsedNumericValue:
            raise NumericSafetyError(
                "Invalid parsed numeric value."
            )

        if parsed.kind == "missing":

            if parsed.value is not None:
                raise NumericSafetyError(
                    "Invalid missing value evidence."
                )

            continue

        value = parsed.value

        if type(value) is float:

            if not math.isfinite(value):
                raise NumericSafetyError(
                    "Non-finite parsed float."
                )

            float_required = True

        elif type(value) is Decimal:

            if not value.is_finite():
                raise NumericSafetyError(
                    "Non-finite parsed Decimal."
                )

            integral = (
                value == value.to_integral_value()
            )

            outside_integer_range = (
                value < -(2**63)
                or value > 2**64 - 1
            )

            large_scientific = (
                parsed.kind == "scientific"
                and integral
                and outside_integer_range
            )

            if (
                integral
                and outside_integer_range
                and not large_scientific
            ):
                raise NumericSafetyError(
                    "Unsupported integer storage range."
                )

            if (
                not integral
                or (value.is_zero() and value.is_signed())
                or large_scientific
            ):
                float_required = True

        elif type(value) is int:

            if value < -(2**63) or value > 2**64 - 1:
                raise NumericSafetyError(
                    "Unsupported integer storage range."
                )

        else:
            raise NumericSafetyError(
                "Unsupported parsed storage value."
            )

        observed.append(value)

    if not observed:
        raise NumericSafetyError(
            "No observed numeric storage values."
        )

    if float_required:

        expected_dtype = "Float64"

    else:

        minimum = min(observed)
        maximum = max(observed)

        if -(2**63) <= minimum and maximum <= 2**63 - 1:
            expected_dtype = "Int64"

        elif 0 <= minimum and maximum <= 2**64 - 1:
            expected_dtype = "UInt64"

        else:
            raise NumericSafetyError(
                "Unsupported integer storage range."
            )

    if plan.target_dtype != expected_dtype:
        raise NumericSafetyError(
            "Numeric storage dtype verification failed."
        )

    expected_rounded = []
    missing_count = 0

    for position, (parsed, stored) in enumerate(
        zip(
            analysis.parsed_values,
            plan.storage_values,
        )
    ):

        if parsed.kind == "missing":

            if stored is not None:
                raise NumericSafetyError(
                    "Missing storage value mismatch."
                )

            missing_count += 1
            continue

        original = parsed.value

        if expected_dtype in ("Int64", "UInt64"):

            if (
                type(stored) is not int
                or stored != original
            ):
                raise NumericSafetyError(
                    "Integer storage value mismatch at "
                    f"row position {position}."
                )

            continue

        if (
            type(stored) is not float
            or not math.isfinite(stored)
        ):
            raise NumericSafetyError(
                "Invalid Float64 storage value."
            )

        if original != 0 and stored == 0.0:
            raise NumericSafetyError(
                "Storage underflow detected."
            )

        if type(original) is int:

            if not stored.is_integer() or int(stored) != original:
                raise NumericSafetyError(
                    "Integer storage precision mismatch."
                )

        elif type(original) is Decimal:

            exact_binary = Decimal.from_float(stored)

            integral = (
                original == original.to_integral_value()
            )

            large_scientific = (
                parsed.kind == "scientific"
                and integral
                and (
                    original < -(2**63)
                    or original > 2**64 - 1
                )
            )

            if integral and not large_scientific:

                if exact_binary != original:
                    raise NumericSafetyError(
                        "Integral Decimal storage mismatch."
                    )

            elif Decimal(str(stored)) != original:
                raise NumericSafetyError(
                    "Decimal storage precision mismatch."
                )

            if original.is_zero():

                stored_negative = (
                    math.copysign(1.0, stored) < 0
                )

                if stored_negative != original.is_signed():
                    raise NumericSafetyError(
                        "Decimal zero sign mismatch."
                    )

            if exact_binary != original:
                expected_rounded.append(position)

        elif type(original) is float:

            if original.hex() != stored.hex():
                raise NumericSafetyError(
                    "Native float storage mismatch."
                )

        # Verify that the selected float is the canonical
        # Python conversion, including the sign of zero.
        try:
            expected_float = float(original)

        except (TypeError, ValueError, OverflowError) as error:
            raise NumericSafetyError(
                "Unable to verify Float64 representation."
            ) from error

        if stored.hex() != expected_float.hex():
            raise NumericSafetyError(
                "Float64 representation verification failed."
            )

    if missing_count != analysis.projected_missing_count:
        raise NumericSafetyError(
            "Storage missing count verification failed."
        )

    if plan.rounded_positions != tuple(expected_rounded):
        raise NumericSafetyError(
            "Storage rounding evidence mismatch."
        )


def build_verified_numeric_plan(
    series: pd.Series,
    errors: NumericErrorPolicy = "raise",
) -> tuple[NumericColumnAnalysis, NumericStoragePlan]:
    """Build and verify a non-destructive numeric conversion plan."""

    analysis = analyze_numeric_column(series, errors)

    validate_numeric_analysis(
        series,
        errors,
        analysis,
    )

    plan = select_numeric_storage(analysis)

    validate_numeric_storage_plan(
        analysis,
        plan,
    )

    return analysis, plan

# ---------------------------------------------------------
# SAFE NUMERIC STORAGE EXECUTION
# ---------------------------------------------------------


def validate_storage_payload(
    target_dtype: str,
    storage_values: tuple,
) -> None:
    """Validate the payload before constructing a numeric array."""

    import math

    if type(target_dtype) is not str or target_dtype not in (
        "Int64",
        "UInt64",
        "Float64",
    ):
        raise NumericSafetyError(
            "Unsupported numeric storage dtype."
        )

    if type(storage_values) is not tuple or not storage_values:
        raise NumericSafetyError(
            "Storage values must be a non-empty tuple."
        )

    for position, value in enumerate(storage_values):

        if value is None:
            continue

        if target_dtype == "Float64":

            if type(value) is not float:
                raise NumericSafetyError(
                    f"Invalid float storage value at position "
                    f"{position}."
                )

            if not math.isfinite(value):
                raise NumericSafetyError(
                    f"Non-finite storage value at position "
                    f"{position}."
                )

        else:

            if type(value) is not int:
                raise NumericSafetyError(
                    f"Invalid integer storage value at position "
                    f"{position}."
                )

            if target_dtype == "Int64":
                minimum = -(2**63)
                maximum = 2**63 - 1
            else:
                minimum = 0
                maximum = 2**64 - 1

            if not minimum <= value <= maximum:
                raise NumericSafetyError(
                    f"Integer storage overflow at position "
                    f"{position}."
                )


def validate_constructed_numeric_array(
    array,
    target_dtype: str,
    storage_values: tuple,
) -> None:
    """Verify actual array storage against the expected payload."""

    import math

    import numpy as np
    import pandas as pd

    validate_storage_payload(
        target_dtype,
        storage_values,
    )

    expected_array_type = (
        pd.arrays.FloatingArray
        if target_dtype == "Float64"
        else pd.arrays.IntegerArray
    )

    if not isinstance(array, expected_array_type):
        raise NumericSafetyError(
            "Unexpected numeric array type."
        )

    if str(array.dtype) != target_dtype:
        raise NumericSafetyError(
            "Constructed numeric array has an incorrect dtype."
        )

    if len(array) != len(storage_values):
        raise NumericSafetyError(
            "Constructed numeric array has an incorrect length."
        )

    expected_mask = np.fromiter(
        (value is None for value in storage_values),
        dtype=np.bool_,
        count=len(storage_values),
    )

    actual_mask = array.isna()

    if (
        not isinstance(actual_mask, np.ndarray)
        or actual_mask.dtype != np.dtype(np.bool_)
        or actual_mask.shape != expected_mask.shape
        or not np.array_equal(actual_mask, expected_mask)
    ):
        raise NumericSafetyError(
            "Constructed numeric array has an incorrect missing mask."
        )

    for position, expected in enumerate(storage_values):

        actual = array[position]

        if expected is None:

            if actual is not pd.NA:
                raise NumericSafetyError(
                    f"Missing value was not preserved at "
                    f"position {position}."
                )

            continue

        if target_dtype == "Float64":

            if not isinstance(actual, (float, np.floating)):
                raise NumericSafetyError(
                    f"Unexpected stored float type at "
                    f"position {position}."
                )

            actual_float = float(actual)

            if (
                not math.isfinite(actual_float)
                or actual_float.hex() != expected.hex()
            ):
                raise NumericSafetyError(
                    f"Stored floating-point value differs at "
                    f"position {position}."
                )

        else:

            if (
                isinstance(actual, (bool, np.bool_))
                or not isinstance(actual, (int, np.integer))
            ):
                raise NumericSafetyError(
                    f"Unexpected stored integer type at "
                    f"position {position}."
                )

            if int(actual) != expected:
                raise NumericSafetyError(
                    f"Stored integer value differs at "
                    f"position {position}."
                )


def construct_numeric_array(
    target_dtype: str,
    storage_values: tuple,
):
    """Construct and verify a nullable Pandas numeric array."""

    import numpy as np
    import pandas as pd

    validate_storage_payload(
        target_dtype,
        storage_values,
    )

    dtype_mapping = {
        "Int64": np.int64,
        "UInt64": np.uint64,
        "Float64": np.float64,
    }

    size = len(storage_values)

    data = np.zeros(
        size,
        dtype=dtype_mapping[target_dtype],
    )

    mask = np.zeros(
        size,
        dtype=np.bool_,
    )

    try:

        with np.errstate(
            over="raise",
            invalid="raise",
            under="ignore",
        ):

            for position, value in enumerate(storage_values):

                if value is None:
                    mask[position] = True
                else:
                    data[position] = value

        if target_dtype == "Float64":

            array = pd.arrays.FloatingArray(
                data,
                mask,
                copy=True,
            )

        else:

            array = pd.arrays.IntegerArray(
                data,
                mask,
                copy=True,
            )

    except (
        TypeError,
        ValueError,
        OverflowError,
        FloatingPointError,
        RuntimeWarning,
    ) as exc:

        raise NumericSafetyError(
            "Unable to construct safe numeric storage."
        ) from exc

    validate_constructed_numeric_array(
        array,
        target_dtype,
        storage_values,
    )

    return array


def materialize_numeric_series(
    series,
    analysis,
    plan,
):
    """Materialize a verified plan without changing the source."""

    import pandas as pd

    if not isinstance(series, pd.Series):
        raise NumericSafetyError(
            "Numeric materialization requires a Pandas Series."
        )

    # Revalidate evidence against the actual source before execution.
    validate_numeric_analysis(
        series,
        getattr(analysis, "errors", None),
        analysis,
    )

    validate_numeric_storage_plan(
        analysis,
        plan,
    )

    array = construct_numeric_array(
        plan.target_dtype,
        plan.storage_values,
    )

    try:

        converted = pd.Series(
            array,
            index=series.index.copy(deep=True),
            name=series.name,
            copy=True,
        )

    except (
        TypeError,
        ValueError,
        OverflowError,
        RuntimeWarning,
    ) as exc:

        raise NumericSafetyError(
            "Unable to materialize numeric Series."
        ) from exc

    if converted is series:
        raise NumericSafetyError(
            "Numeric conversion returned the original Series."
        )

    if len(converted) != len(series):
        raise NumericSafetyError(
            "Numeric conversion changed the Series length."
        )

    try:

        pd.testing.assert_index_equal(
            converted.index,
            series.index,
            exact=True,
            check_names=True,
            check_exact=True,
        )

    except AssertionError as exc:

        raise NumericSafetyError(
            "Numeric conversion changed the Series index."
        ) from exc

    if converted.name != series.name:
        raise NumericSafetyError(
            "Numeric conversion changed the Series name."
        )

    validate_constructed_numeric_array(
        converted.array,
        plan.target_dtype,
        plan.storage_values,
    )

    return converted

# ---------------------------------------------------------
# NUMERIC DATAFRAME INTEGRATION
# ---------------------------------------------------------


def validate_numeric_operation(df, operation):
    """Validate the source DataFrame and numeric operation."""

    from pydantic import ValidationError

    from app.schemas.cleaning import ConvertNumericOperation

    from app.tools.cleaning import (
        DataCleaningError,
        validate_cleaning_dataframe,
        validate_target_column,
    )

    try:
        validate_cleaning_dataframe(df)

    except DataCleaningError as exc:
        raise NumericSafetyError(
            "Invalid source DataFrame for numeric conversion."
        ) from exc

    if type(operation) is not ConvertNumericOperation:
        raise NumericSafetyError(
            "Expected a ConvertNumericOperation."
        )

    try:
        validated = ConvertNumericOperation.model_validate(
            operation.model_dump(warnings=False)
        )

    except (
        ValidationError,
        TypeError,
        ValueError,
        AttributeError,
    ) as exc:
        raise NumericSafetyError(
            "Invalid numeric conversion operation."
        ) from exc

    try:
        validate_target_column(
            df,
            validated.column,
        )

    except DataCleaningError as exc:
        raise NumericSafetyError(
            "Numeric conversion target column does not exist."
        ) from exc

    return validated


def validate_numeric_dataframe_integrity(
    original,
    converted,
    column,
    analysis,
    plan,
) -> None:
    """Validate DataFrame structure and converted column storage."""

    import pandas as pd

    if (
        not isinstance(original, pd.DataFrame)
        or not isinstance(converted, pd.DataFrame)
    ):
        raise NumericSafetyError(
            "DataFrame integrity validation requires DataFrames."
        )

    if original is converted:
        raise NumericSafetyError(
            "Numeric conversion returned the original DataFrame."
        )

    if original.shape != converted.shape:
        raise NumericSafetyError(
            "Numeric conversion changed the DataFrame shape."
        )

    try:
        pd.testing.assert_index_equal(
            original.index,
            converted.index,
            exact=True,
            check_names=True,
            check_exact=True,
        )

        pd.testing.assert_index_equal(
            original.columns,
            converted.columns,
            exact=True,
            check_names=True,
            check_exact=True,
        )

    except AssertionError as exc:
        raise NumericSafetyError(
            "Numeric conversion changed DataFrame labels."
        ) from exc

    if column not in original.columns:
        raise NumericSafetyError(
            "Target column is missing from the source."
        )

    validate_numeric_analysis(
        original[column],
        analysis.errors,
        analysis,
    )

    validate_numeric_storage_plan(
        analysis,
        plan,
    )

    unaffected_columns = [
        name
        for name in original.columns
        if name != column
    ]

    try:
        pd.testing.assert_frame_equal(
            original[unaffected_columns],
            converted[unaffected_columns],
            check_dtype=True,
            check_exact=True,
            check_index_type=True,
            check_column_type=True,
            check_names=True,
            check_like=False,
        )

    except AssertionError as exc:
        raise NumericSafetyError(
            "Numeric conversion modified unrelated columns."
        ) from exc

    # Pandas object equality may consider True, 1 and 1.0 equal.
    # Verify object scalar types separately.
    for name in unaffected_columns:

        if original[name].dtype == object:

            for position, (before, after) in enumerate(
                zip(original[name], converted[name])
            ):

                if type(before) is not type(after):
                    raise NumericSafetyError(
                        f"Unrelated object value type changed "
                        f"at row position {position}."
                    )

    target = converted[column]

    validate_constructed_numeric_array(
        target.array,
        plan.target_dtype,
        plan.storage_values,
    )

    missing_after = int(target.isna().sum())

    if missing_after != analysis.projected_missing_count:
        raise NumericSafetyError(
            "Converted column missing count differs "
            "from the verified analysis."
        )


def convert_numeric_column(df, operation):
    """Safely convert one DataFrame column without mutating the source."""

    import pandas as pd

    validated = validate_numeric_operation(
        df,
        operation,
    )

    column = validated.column

    # Keep an independent snapshot of the source's tabular data.
    snapshot = df.copy(deep=True)

    source = snapshot[column]

    analysis, plan = build_verified_numeric_plan(
        source,
        errors=validated.errors,
    )

    converted_series = materialize_numeric_series(
        source,
        analysis,
        plan,
    )

    try:
        converted = snapshot.copy(deep=True)

        # Assign the ExtensionArray positionally.
        # This avoids label alignment with duplicate row indices.
        converted[column] = converted_series.array.copy()

    except (
        TypeError,
        ValueError,
        OverflowError,
        RuntimeWarning,
    ) as exc:
        raise NumericSafetyError(
            "Unable to integrate the converted numeric column."
        ) from exc

    validate_numeric_dataframe_integrity(
        snapshot,
        converted,
        column,
        analysis,
        plan,
    )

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

    except AssertionError as exc:
        raise NumericSafetyError(
            "Original source DataFrame was modified."
        ) from exc

    return converted, analysis, plan
