"""Strict, lossless datetime conversion utilities."""

from __future__ import annotations

import re

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Literal

import pandas as pd


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

MAX_DATETIME_TEXT_LENGTH = 1024
MAX_DATETIME_FORMAT_LENGTH = 256

SUPPORTED_STORAGE_UNITS = (
    "s",
    "ms",
    "us",
    "ns",
)

SUPPORTED_NUMPY_UNITS = frozenset({
    "D",
    "h",
    "m",
    "s",
    "ms",
    "us",
    "ns",
})

DatetimeKind = Literal[
    "missing",
    "date",
    "datetime",
]

DatetimeErrorPolicy = Literal[
    "raise",
    "coerce",
]

DatetimeStorageUnit = Literal[
    "s",
    "ms",
    "us",
    "ns",
]


# ---------------------------------------------------------
# Exception hierarchy
# ---------------------------------------------------------

class DatetimeConversionError(ValueError):
    """Base exception for datetime conversion failures."""


class DatetimeParsingError(DatetimeConversionError):
    """An ordinary datetime parsing failure."""


class DatetimeSafetyError(DatetimeConversionError):
    """A datetime conversion that cannot be performed safely."""


# ---------------------------------------------------------
# Immutable parsing evidence
# ---------------------------------------------------------

@dataclass(frozen=True, slots=True)
class ParsedDatetimeValue:
    """Represent a parsed temporal value and its classification."""

    kind: DatetimeKind
    value: pd.Timestamp | None


@dataclass(frozen=True, slots=True)
class CompiledDatetimeFormat:
    """Represent a validated explicit datetime format."""

    source_format: str
    pattern: re.Pattern[str]
    directives: tuple[str, ...]
    has_time: bool
    has_fraction: bool
    has_timezone: bool


# ---------------------------------------------------------
# Supported datetime components
# ---------------------------------------------------------

DIRECTIVE_PATTERNS = {
    "Y": r"(?P<year>[0-9]{4})",
    "m": r"(?P<month>[0-9]{1,2})",
    "d": r"(?P<day>[0-9]{1,2})",
    "H": r"(?P<hour>[0-9]{1,2})",
    "M": r"(?P<minute>[0-9]{1,2})",
    "S": r"(?P<second>[0-9]{1,2})",
    "f": r"(?P<fraction>[0-9]+)",
    "z": r"(?P<timezone>Z|[+-][0-9]{2}:?[0-9]{2})",
}

REQUIRED_DATE_DIRECTIVES = frozenset({
    "Y",
    "m",
    "d",
})


# ---------------------------------------------------------
# Restricted ISO-style grammar
# ---------------------------------------------------------

ISO_DATETIME_PATTERN = re.compile(
    r"(?P<year>[0-9]{4})"
    r"-(?P<month>[0-9]{2})"
    r"-(?P<day>[0-9]{2})"
    r"(?:"
    r"[T ]"
    r"(?P<hour>[0-9]{2})"
    r":(?P<minute>[0-9]{2})"
    r"(?::(?P<second>[0-9]{2})"
    r"(?:\.(?P<fraction>[0-9]+))?"
    r")?"
    r"(?P<timezone>Z|[+-][0-9]{2}:[0-9]{2})?"
    r")?"
)

def validate_literal_timezone_format(
    date_format: str,
) -> None:
    """Reject timezone-bearing literals that may lose semantics.

    Timezone information must be represented by the supported
    %z directive rather than an unparsed timezone literal.
    """

    tokens = re.findall(r"%.|[^%]", date_format)

    literal_format = "".join(
        "\x00"
        if token.startswith("%") and token != "%%"
        else "%" if token == "%%"
        else token
        for token in tokens
    )

    named_timezone_pattern = (
        r"(?<![A-Za-z])(?:UTC|GMT)(?![A-Za-z])"
    )

    if re.search(
        named_timezone_pattern,
        literal_format,
        flags=re.IGNORECASE,
    ):
        raise DatetimeSafetyError(
            "Literal timezone names are unsupported. "
            "Use the %z directive."
        )

    has_time = any(
        directive in tokens
        for directive in ("%H", "%M", "%S")
    )

    if not has_time:
        return

    timezone_suffix_pattern = (
        r"(?:[Zz]|[+-][0-9]{2}:?[0-9]{2})$"
    )

    if re.search(
        timezone_suffix_pattern,
        literal_format,
    ):
        raise DatetimeSafetyError(
            "Literal timezone offsets are unsupported. "
            "Use the %z directive."
        )
# ---------------------------------------------------------
# Explicit datetime format validation
# ---------------------------------------------------------

def validate_datetime_format(
    date_format: str | None,
) -> CompiledDatetimeFormat | None:
    """Validate and compile a restricted explicit datetime format."""

    if date_format is None:
        return None

    if type(date_format) is not str:
        raise DatetimeSafetyError(
            "Datetime format must be a string or None."
        )

    if not date_format.strip():
        raise DatetimeSafetyError(
            "Datetime format cannot be blank."
        )

    if len(date_format) > MAX_DATETIME_FORMAT_LENGTH:
        raise DatetimeSafetyError(
            "Datetime format exceeds the supported length."
        )

    if date_format != date_format.strip():
        raise DatetimeSafetyError(
            "Datetime format cannot contain surrounding whitespace."
        )

    if any(
        ord(character) < 32 or ord(character) == 127
        for character in date_format
    ):
        raise DatetimeSafetyError(
            "Datetime format contains control characters."
        )

    parts: list[str] = []
    directives: list[str] = []

    position = 0

    while position < len(date_format):

        character = date_format[position]

        if character != "%":
            parts.append(re.escape(character))
            position += 1
            continue

        if position + 1 >= len(date_format):
            raise DatetimeSafetyError(
                "Incomplete datetime format directive."
            )

        directive = date_format[position + 1]

        if directive == "%":
            parts.append(re.escape("%"))
            position += 2
            continue

        if directive not in DIRECTIVE_PATTERNS:
            raise DatetimeSafetyError(
                f"Unsupported datetime directive: %{directive}"
            )

        if directive in directives:
            raise DatetimeSafetyError(
                f"Repeated datetime directive: %{directive}"
            )

        directives.append(directive)
        parts.append(DIRECTIVE_PATTERNS[directive])

        position += 2

    directive_set = set(directives)

    if not REQUIRED_DATE_DIRECTIVES.issubset(
        directive_set
    ):
        raise DatetimeSafetyError(
            "Datetime format requires year, month and day."
        )

    if "M" in directive_set and "H" not in directive_set:
        raise DatetimeSafetyError(
            "Minute requires an hour component."
        )

    if "S" in directive_set and "M" not in directive_set:
        raise DatetimeSafetyError(
            "Second requires a minute component."
        )

    if "f" in directive_set and "S" not in directive_set:
        raise DatetimeSafetyError(
            "Fractional seconds require a second component."
        )

    if "z" in directive_set and not {
        "H",
        "M",
    }.issubset(directive_set):
        raise DatetimeSafetyError(
            "Timezone requires hour and minute components."
        )

    # Prevent ambiguous adjacent variable-width components.
    # Compact calendar and clock formats use fixed widths.

    fixed_width_patterns = {
        "m": r"(?P<month>[0-9]{2})",
        "d": r"(?P<day>[0-9]{2})",
        "H": r"(?P<hour>[0-9]{2})",
        "M": r"(?P<minute>[0-9]{2})",
        "S": r"(?P<second>[0-9]{2})",
    }

    for index, part in enumerate(parts):

        for directive, fixed_pattern in (
            fixed_width_patterns.items()
        ):

            if part == DIRECTIVE_PATTERNS[directive]:
                parts[index] = fixed_pattern
                break

    pattern = re.compile("".join(parts))

    compiled = CompiledDatetimeFormat(
        source_format=date_format,
        pattern=pattern,
        directives=tuple(directives),
        has_time="H" in directive_set,
        has_fraction="f" in directive_set,
        has_timezone="z" in directive_set,
    )
    validate_fraction_layout(compiled)

    validate_literal_timezone_format(
        compiled.source_format
    )

    return compiled

# ---------------------------------------------------------
# Strict datetime text parsing
# ---------------------------------------------------------


def validate_fraction_layout(
    compiled: CompiledDatetimeFormat,
) -> None:
    """Require fractional seconds to follow a literal decimal point."""

    if not compiled.has_fraction:
        return

    # Tokenize directives so escaped percentage signs
    # cannot be mistaken for actual format directives.
    tokens = re.findall(
        r"%.|[^%]",
        compiled.source_format,
    )

    position = tokens.index("%f")

    if (
        position < 2
        or tokens[position - 2:position] != ["%S", "."]
    ):
        raise DatetimeSafetyError(
            "Fractional seconds must immediately follow %S."
        )

    if position + 1 < len(tokens):

        following = tokens[position + 1]

        if following != "%z" and (
            following.startswith("%")
            or following.isdigit()
        ):
            raise DatetimeSafetyError(
                "Unsafe component after fractional seconds."
            )


def classify_datetime_mismatch(
    text: str,
    *,
    explicit_format: bool,
) -> None:
    """Reject recognizable unsafe or unsupported date structures."""

    if re.search(
        r"[0-9]{1,2}:[0-9]{2}:[0-9]{2}\.[0-9]{10,}",
        text,
    ):
        raise DatetimeSafetyError(
            "Fractional precision exceeds nine digits."
        )

    if not explicit_format:

        unsafe_patterns = (
            # Year-only and year-month values.
            r"[0-9]{4}",
            r"[0-9]{4}[-/][0-9]{1,2}",

            # Month-day without year.
            r"[0-9]{1,2}[-/][0-9]{1,2}",

            # Compact dates and numeric timestamps.
            r"[+-]?[0-9]+(?:\.[0-9]+)?",

            # Nonstandard or ambiguous calendar formats.
            r"[0-9]{1,4}[-/.][0-9]{1,2}[-/.][0-9]{1,4}(?:[ T].*)?",

            # Time-only values.
            r"[0-9]{1,2}:[0-9]{2}(?::[0-9]{2}(?:\.[0-9]+)?)?(?:Z|[+-][0-9]{2}:?[0-9]{2})?",
        )

        if any(
            re.fullmatch(pattern, text)
            for pattern in unsafe_patterns
        ):
            raise DatetimeSafetyError(
                "Incomplete or nonstandard datetime requires "
                "an explicitly supported format."
            )

    raise DatetimeParsingError(
        "Text does not match the required datetime format."
    )


def parse_timezone_offset(
    offset: str | None,
) -> timezone | None:
    """Parse an explicit numeric UTC offset without inference."""

    if offset is None:
        return None

    if type(offset) is not str:
        raise DatetimeSafetyError(
            "Timezone offset must be a string."
        )

    if offset == "Z":
        return timezone.utc

    match = re.fullmatch(
        r"(?P<sign>[+-])"
        r"(?P<hours>[0-9]{2})"
        r":?(?P<minutes>[0-9]{2})",
        offset,
    )

    if match is None:
        raise DatetimeSafetyError(
            "Unsupported timezone offset."
        )

    hours = int(match.group("hours"))
    minutes = int(match.group("minutes"))

    if hours > 23 or minutes > 59:
        raise DatetimeSafetyError(
            "Timezone offset is outside the supported range."
        )

    if (
        match.group("sign") == "-"
        and hours == 0
        and minutes == 0
    ):
        raise DatetimeSafetyError(
            "Negative zero offset may represent an unknown timezone."
        )

    direction = (
        -1 if match.group("sign") == "-" else 1
    )

    return timezone(
        direction * timedelta(
            hours=hours,
            minutes=minutes,
        )
    )


def build_datetime_from_components(
    components: dict[str, str | None],
) -> ParsedDatetimeValue:
    """Construct a timestamp from validated calendar components."""

    fraction = components.get("fraction") or ""

    if len(fraction) > 9:
        raise DatetimeSafetyError(
            "Fractional precision exceeds nine digits."
        )

    padded_fraction = fraction.ljust(9, "0")

    microsecond = int(padded_fraction[:6])
    nanosecond = int(padded_fraction[6:])

    tz = parse_timezone_offset(
        components.get("timezone")
    )

    year = int(components["year"])
    month = int(components["month"])
    day = int(components["day"])

    hour = int(components.get("hour") or "0")
    minute = int(components.get("minute") or "0")
    second = int(components.get("second") or "0")

    try:

        calendar_value = datetime(
            year=year,
            month=month,
            day=day,
            hour=hour,
            minute=minute,
            second=second,
            microsecond=microsecond,
            tzinfo=tz,
        )

    except ValueError as exc:

        raise DatetimeParsingError(
            "Invalid calendar date or clock component."
        ) from exc

    try:

        if nanosecond:

            # Calculate the complete epoch value using
            # arbitrary-precision Python integers before
            # constructing a signed 64-bit timestamp.

            epoch = datetime(1970, 1, 1)

            wall_time = calendar_value.replace(
                tzinfo=None
            )

            delta = wall_time - epoch

            offset = calendar_value.utcoffset()

            if offset is not None:
                delta -= offset

            epoch_nanoseconds = (
                delta.days * 86_400_000_000_000
                + delta.seconds * 1_000_000_000
                + delta.microseconds * 1_000
                + nanosecond
            )

            minimum_ns = -(2 ** 63) + 1
            maximum_ns = (2 ** 63) - 1

            if not (
                minimum_ns
                <= epoch_nanoseconds
                <= maximum_ns
            ):
                raise DatetimeSafetyError(
                    "Timestamp exceeds the supported "
                    "nanosecond storage range."
                )

            timestamp = pd.Timestamp(
                epoch_nanoseconds,
                unit="ns",
                tz=tz,
            )

            if timestamp.value != epoch_nanoseconds:
                raise DatetimeSafetyError(
                    "Timestamp construction changed "
                    "the epoch nanosecond value."
                )

        else:

            timestamp = pd.Timestamp(calendar_value)

        if pd.isna(timestamp):
            raise DatetimeSafetyError(
                "Timestamp construction produced a missing value."
            )

        expected_components = (
            year,
            month,
            day,
            hour,
            minute,
            second,
            microsecond,
            nanosecond,
        )

        actual_components = (
            timestamp.year,
            timestamp.month,
            timestamp.day,
            timestamp.hour,
            timestamp.minute,
            timestamp.second,
            timestamp.microsecond,
            timestamp.nanosecond,
        )

        if actual_components != expected_components:
            raise DatetimeSafetyError(
                "Timestamp construction changed temporal components."
            )

        if timestamp.utcoffset() != calendar_value.utcoffset():
            raise DatetimeSafetyError(
                "Timestamp construction changed the UTC offset."
            )

        # Verify local and UTC calendar boundaries and
        # ensure the stored epoch matches temporal components.
        native_datetime_epoch_nanoseconds(timestamp)

    except DatetimeSafetyError:
        raise

    except (
        ValueError,
        TypeError,
        OverflowError,
        RuntimeWarning,
    ) as exc:

        raise DatetimeSafetyError(
            "Timestamp cannot be represented without data loss."
        ) from exc

    kind: DatetimeKind = (
        "date"
        if components.get("hour") is None
        else "datetime"
    )

    return ParsedDatetimeValue(
        kind=kind,
        value=timestamp,
    )


def parse_datetime_text(
    value: str,
    date_format: str | None = None,
) -> ParsedDatetimeValue:
    """Parse datetime text without automatic format inference."""

    compiled = validate_datetime_format(date_format)

    if type(value) is not str:
        raise DatetimeSafetyError(
            "Datetime text must be a string."
        )

    if len(value) > MAX_DATETIME_TEXT_LENGTH:
        raise DatetimeSafetyError(
            "Datetime text exceeds the supported length."
        )

    text = value.strip()

    if not text:
        raise DatetimeParsingError(
            "Datetime text cannot be empty."
        )

    if any(
        ord(character) < 32 or ord(character) == 127
        for character in text
    ):
        raise DatetimeSafetyError(
            "Datetime text contains control characters."
        )

    pattern = (
        ISO_DATETIME_PATTERN
        if compiled is None
        else compiled.pattern
    )

    match = pattern.fullmatch(text)

    if match is None:
        classify_datetime_mismatch(
            text,
            explicit_format=compiled is not None,
        )

    return build_datetime_from_components(
        match.groupdict()
    )

def validate_native_timezone(value: object) -> int | None:
    """Validate native timezone semantics without implicit localization.

    Return None for a timezone-naive datetime, or a signed integer
    UTC offset in minutes for a supported fixed-offset datetime.

    Named timezones, custom timezone implementations, nonzero fold
    values and subminute offsets are deliberately unsupported.
    """
    from datetime import datetime, timedelta, timezone

    import pandas as pd

    if value is pd.NaT:
        raise DatetimeSafetyError(
            "Missing datetime must be classified before timezone validation."
        )

    if type(value) not in (datetime, pd.Timestamp):
        raise DatetimeSafetyError(
            "Timezone validation requires a supported native datetime."
        )

    if value.fold != 0:
        raise DatetimeSafetyError(
            "Nonzero datetime fold is not supported."
        )

    native_timezone = value.tzinfo

    if native_timezone is None:
        return None

    if type(native_timezone) is not timezone:
        raise DatetimeSafetyError(
            "Only standard fixed-offset timezones are supported."
        )

    try:
        offset = value.utcoffset()

    except (TypeError, ValueError, OverflowError) as exc:
        raise DatetimeSafetyError(
            "Unable to determine a valid UTC offset."
        ) from exc

    if type(offset) is not timedelta:
        raise DatetimeSafetyError(
            "Timezone must provide a defined timedelta UTC offset."
        )

    offset_microseconds = (
        (offset.days * 86_400 + offset.seconds) * 1_000_000
        + offset.microseconds
    )

    microseconds_per_minute = 60_000_000
    microseconds_per_day = 86_400_000_000

    if not (
        -microseconds_per_day
        < offset_microseconds
        < microseconds_per_day
    ):
        raise DatetimeSafetyError(
            "UTC offset must be strictly between -24 and +24 hours."
        )

    offset_minutes, remainder = divmod(
        offset_microseconds,
        microseconds_per_minute,
    )

    if remainder != 0:
        raise DatetimeSafetyError(
            "UTC offsets must use whole-minute precision."
        )

    return offset_minutes

def numpy_datetime_epoch_nanoseconds(
    value: object,
) -> int | None:
    """Extract exact epoch nanoseconds without NumPy datetime casting."""
    import numpy as np

    if type(value) is not np.datetime64:
        raise DatetimeSafetyError(
            "Expected a NumPy datetime64 scalar."
        )

    if np.isnat(value):
        return None

    unit, multiplier = np.datetime_data(value.dtype)

    if unit not in SUPPORTED_NUMPY_UNITS:
        raise DatetimeSafetyError(
            f"Unsupported NumPy datetime resolution: {unit}."
        )

    if multiplier != 1:
        raise DatetimeSafetyError(
            "NumPy datetime multiplier must equal one."
        )

    factors = {
        "D": 86_400_000_000_000,
        "h": 3_600_000_000_000,
        "m": 60_000_000_000,
        "s": 1_000_000_000,
        "ms": 1_000_000,
        "us": 1_000,
        "ns": 1,
    }

    ticks = int(value.astype("int64"))

    if ticks == -(2 ** 63):
        raise DatetimeSafetyError(
            "Nonmissing datetime contains the reserved NaT integer."
        )

    return ticks * factors[unit]


def select_exact_datetime_unit(
    epoch_nanoseconds: int,
) -> tuple[DatetimeStorageUnit, int]:
    """Select the coarsest supported exact datetime storage unit."""
    from datetime import date

    if type(epoch_nanoseconds) is not int:
        raise DatetimeSafetyError(
            "Epoch nanoseconds must be a native Python integer."
        )

    epoch_ordinal = date(1970, 1, 1).toordinal()

    minimum_ns = (
        date.min.toordinal() - epoch_ordinal
    ) * 86_400_000_000_000

    maximum_ns = (
        date.max.toordinal() - epoch_ordinal + 1
    ) * 86_400_000_000_000 - 1

    if not minimum_ns <= epoch_nanoseconds <= maximum_ns:
        raise DatetimeSafetyError(
            "Datetime is outside calendar years 1 through 9999."
        )

    minimum_tick = -(2 ** 63) + 1
    maximum_tick = (2 ** 63) - 1

    candidates = (
        ("s", 1_000_000_000),
        ("ms", 1_000_000),
        ("us", 1_000),
        ("ns", 1),
    )

    for unit, factor in candidates:

        ticks, remainder = divmod(
            epoch_nanoseconds,
            factor,
        )

        if remainder != 0:
            continue

        if minimum_tick <= ticks <= maximum_tick:
            return unit, ticks

    raise DatetimeSafetyError(
        "No supported datetime resolution can preserve "
        "the complete epoch value."
    )


def parse_numpy_datetime(
    value: object,
) -> ParsedDatetimeValue:
    """Convert a supported NumPy datetime scalar without data loss."""
    import numpy as np
    import pandas as pd

    epoch_nanoseconds = numpy_datetime_epoch_nanoseconds(
        value
    )

    if epoch_nanoseconds is None:
        return ParsedDatetimeValue(
            kind="missing",
            value=None,
        )

    source_unit, _ = np.datetime_data(value.dtype)

    target_unit, target_ticks = select_exact_datetime_unit(
        epoch_nanoseconds
    )

    try:
        timestamp = pd.Timestamp(
            target_ticks,
            unit=target_unit,
        )

        if type(timestamp) is not pd.Timestamp:
            raise DatetimeSafetyError(
                "Datetime construction returned an invalid scalar."
            )

        if timestamp.tzinfo is not None:
            raise DatetimeSafetyError(
                "NumPy datetime conversion introduced a timezone."
            )

        if timestamp.unit not in SUPPORTED_STORAGE_UNITS:
            raise DatetimeSafetyError(
                "Constructed datetime has an unsupported resolution."
            )

        if not 1 <= timestamp.year <= 9999:
            raise DatetimeSafetyError(
                "Constructed datetime exceeds calendar boundaries."
            )

        if timestamp.fold != 0:
            raise DatetimeSafetyError(
                "NumPy datetime conversion introduced a fold value."
            )

        factors = {
            "s": 1_000_000_000,
            "ms": 1_000_000,
            "us": 1_000,
            "ns": 1,
        }

        stored = timestamp.asm8

        actual_unit, actual_multiplier = np.datetime_data(
            stored.dtype
        )

        if (
            actual_unit != timestamp.unit
            or actual_multiplier != 1
        ):
            raise DatetimeSafetyError(
                "Constructed datetime storage metadata is inconsistent."
            )

        actual_ticks = int(stored.astype("int64"))

        actual_epoch = actual_ticks * factors[actual_unit]

        if actual_epoch != epoch_nanoseconds:
            raise DatetimeSafetyError(
                "Datetime construction changed the exact epoch value."
            )

        # Independently verify the visible calendar components.
        from datetime import date

        day_ticks, remainder = divmod(
            epoch_nanoseconds,
            86_400_000_000_000,
        )

        expected_date = date.fromordinal(
            date(1970, 1, 1).toordinal() + day_ticks
        )

        hour, remainder = divmod(
            remainder,
            3_600_000_000_000,
        )

        minute, remainder = divmod(
            remainder,
            60_000_000_000,
        )

        second, remainder = divmod(
            remainder,
            1_000_000_000,
        )

        microsecond, nanosecond = divmod(
            remainder,
            1_000,
        )

        expected_components = (
            expected_date.year,
            expected_date.month,
            expected_date.day,
            hour,
            minute,
            second,
            microsecond,
            nanosecond,
        )

        actual_components = (
            timestamp.year,
            timestamp.month,
            timestamp.day,
            timestamp.hour,
            timestamp.minute,
            timestamp.second,
            timestamp.microsecond,
            timestamp.nanosecond,
        )

        if actual_components != expected_components:
            raise DatetimeSafetyError(
                "Datetime construction changed calendar components."
            )

    except DatetimeSafetyError:
        raise

    except (
        TypeError,
        ValueError,
        OverflowError,
        RuntimeWarning,
    ) as exc:
        raise DatetimeSafetyError(
            "NumPy datetime cannot be represented safely."
        ) from exc

    return ParsedDatetimeValue(
        kind="date" if source_unit == "D" else "datetime",
        value=timestamp,
    )

def native_datetime_epoch_nanoseconds(
    value: object,
) -> tuple[int, int | None]:
    """Extract exact epoch nanoseconds and native UTC offset."""
    from datetime import date, datetime

    import pandas as pd

    offset_minutes = validate_native_timezone(value)

    try:
        if not 1 <= value.year <= 9999:
            raise DatetimeSafetyError(
                "Native datetime exceeds supported calendar boundaries."
            )

        calendar_date = date(
            value.year,
            value.month,
            value.day,
        )

        days = (
            calendar_date.toordinal()
            - date(1970, 1, 1).toordinal()
        )

        nanosecond = (
            value.nanosecond
            if type(value) is pd.Timestamp
            else 0
        )

        wall_nanoseconds = (
            days * 86_400_000_000_000
            + value.hour * 3_600_000_000_000
            + value.minute * 60_000_000_000
            + value.second * 1_000_000_000
            + value.microsecond * 1_000
            + nanosecond
        )

        epoch_nanoseconds = wall_nanoseconds

        if offset_minutes is not None:
            epoch_nanoseconds -= (
                offset_minutes * 60_000_000_000
            )

        # Validate both local and UTC calendar boundaries.
        epoch_ordinal = date(1970, 1, 1).toordinal()

        minimum_ns = (
            date.min.toordinal() - epoch_ordinal
        ) * 86_400_000_000_000

        maximum_ns = (
            date.max.toordinal() - epoch_ordinal + 1
        ) * 86_400_000_000_000 - 1

        if not (
            minimum_ns <= wall_nanoseconds <= maximum_ns
        ):
            raise DatetimeSafetyError(
                "Native datetime exceeds local calendar boundaries."
            )

        if not (
            minimum_ns <= epoch_nanoseconds <= maximum_ns
        ):
            raise DatetimeSafetyError(
                "Native datetime exceeds UTC calendar boundaries."
            )

        if type(value) is pd.Timestamp:

            stored_epoch = numpy_datetime_epoch_nanoseconds(
                value.asm8
            )

            if stored_epoch != epoch_nanoseconds:
                raise DatetimeSafetyError(
                    "Native Timestamp components disagree "
                    "with its stored epoch value."
                )

    except DatetimeSafetyError:
        raise

    except (
        TypeError,
        ValueError,
        OverflowError,
        RuntimeWarning,
    ) as exc:
        raise DatetimeSafetyError(
            "Unable to extract native datetime safely."
        ) from exc

    return epoch_nanoseconds, offset_minutes


def parse_native_datetime(
    value: object,
) -> ParsedDatetimeValue:
    """Convert a supported Python or Pandas datetime exactly."""
    from datetime import timedelta, timezone

    import pandas as pd

    epoch_nanoseconds, offset_minutes = (
        native_datetime_epoch_nanoseconds(value)
    )

    target_unit, target_ticks = select_exact_datetime_unit(
        epoch_nanoseconds
    )

    native_timezone = (
        None
        if offset_minutes is None
        else timezone(timedelta(minutes=offset_minutes))
    )

    try:
        timestamp = pd.Timestamp(
            target_ticks,
            unit=target_unit,
            tz=native_timezone,
        )

        if type(timestamp) is not pd.Timestamp:
            raise DatetimeSafetyError(
                "Native datetime construction returned "
                "an invalid scalar."
            )

        actual_epoch, actual_offset = (
            native_datetime_epoch_nanoseconds(timestamp)
        )

        if actual_epoch != epoch_nanoseconds:
            raise DatetimeSafetyError(
                "Native datetime construction changed "
                "the exact epoch value."
            )

        if actual_offset != offset_minutes:
            raise DatetimeSafetyError(
                "Native datetime construction changed "
                "the UTC offset."
            )

        expected_components = (
            value.year,
            value.month,
            value.day,
            value.hour,
            value.minute,
            value.second,
            value.microsecond,
            getattr(value, "nanosecond", 0),
            value.fold,
        )

        actual_components = (
            timestamp.year,
            timestamp.month,
            timestamp.day,
            timestamp.hour,
            timestamp.minute,
            timestamp.second,
            timestamp.microsecond,
            timestamp.nanosecond,
            timestamp.fold,
        )

        if actual_components != expected_components:
            raise DatetimeSafetyError(
                "Native datetime construction changed "
                "calendar or precision components."
            )

    except DatetimeSafetyError:
        raise

    except (
        TypeError,
        ValueError,
        OverflowError,
        RuntimeWarning,
    ) as exc:
        raise DatetimeSafetyError(
            "Native datetime cannot be represented safely."
        ) from exc

    return ParsedDatetimeValue(
        kind="datetime",
        value=timestamp,
    )


def parse_datetime_scalar(
    value: object,
    date_format: str | None = None,
) -> ParsedDatetimeValue:
    """Parse a supported datetime scalar without implicit guessing."""
    from datetime import date, datetime

    import numpy as np
    import pandas as pd

    # Validate configuration even when the value is missing
    # or already represented as a native datetime.
    validate_datetime_format(date_format)

    if value is None or value is pd.NA or value is pd.NaT:
        return ParsedDatetimeValue(
            kind="missing",
            value=None,
        )

    if type(value) is np.datetime64:
        return parse_numpy_datetime(value)

    if type(value) is np.timedelta64:
        raise DatetimeSafetyError(
            "Duration values cannot be converted into datetimes."
        )

    if type(value) is float or isinstance(value, np.floating):

        if bool(np.isnan(value)):
            return ParsedDatetimeValue(
                kind="missing",
                value=None,
            )

        raise DatetimeSafetyError(
            "Numeric datetime values require an explicit "
            "timestamp-unit conversion operation."
        )

    if type(value) in (pd.Timestamp, datetime):
        return parse_native_datetime(value)

    if type(value) is date:

        native_value = datetime(
            value.year,
            value.month,
            value.day,
        )

        parsed = parse_native_datetime(native_value)

        return ParsedDatetimeValue(
            kind="date",
            value=parsed.value,
        )

    if type(value) in (str, np.str_):
        return parse_datetime_text(
            str(value),
            date_format,
        )

    raise DatetimeSafetyError(
        "Unsupported datetime scalar type: "
        f"{type(value).__name__}."
    )


# ============================================================
# Datetime column feasibility analysis
# ============================================================


@dataclass(frozen=True, slots=True)
class DatetimeColumnAnalysis:
    """Immutable evidence describing datetime column feasibility.

    Parsed observations remain in their original row order.

    This object describes conversion feasibility without
    modifying the source DataFrame or materializing a
    converted datetime column.
    """

    column: str
    source_dtype: str
    date_format: str | None
    errors: DatetimeErrorPolicy
    utc: bool

    parsed_values: tuple[ParsedDatetimeValue, ...]
    coerced_positions: tuple[int, ...]

    total_count: int
    original_missing_count: int
    valid_count: int
    invalid_count: int

    date_count: int
    datetime_count: int

    naive_count: int
    aware_count: int

    timezone_offsets: tuple[int, ...]

    @property
    def projected_missing_count(self) -> int:
        """Return the expected missing count after conversion."""

        return (
            self.original_missing_count
            + self.invalid_count
        )

    @property
    def non_missing_count(self) -> int:
        """Return the number of originally observed values."""

        return (
            self.total_count
            - self.original_missing_count
        )

    @property
    def conversion_percentage(self) -> float:
        """Return success percentage among observed values."""

        if self.non_missing_count == 0:
            return 0.0

        return (
            self.valid_count
            / self.non_missing_count
            * 100.0
        )


def validate_datetime_column(
    df: pd.DataFrame,
    column: str,
    *,
    date_format: str | None = None,
    errors: DatetimeErrorPolicy = "raise",
    utc: bool = False,
) -> pd.Series:
    """Validate datetime column conversion configuration.

    Return the selected Series without modifying the source
    DataFrame or converting any observations.

    Configuration violations are hard safety errors and
    cannot be suppressed through the coercion policy.
    """

    if not isinstance(df, pd.DataFrame):
        raise DatetimeSafetyError(
            "Datetime conversion requires a pandas DataFrame."
        )

    if df.empty:
        raise DatetimeSafetyError(
            "Datetime conversion requires a non-empty DataFrame."
        )

    if isinstance(df.columns, pd.MultiIndex):
        raise DatetimeSafetyError(
            "MultiIndex columns are unsupported."
        )

    if not df.columns.is_unique:
        raise DatetimeSafetyError(
            "Duplicate DataFrame column names are unsupported."
        )

    if any(
        type(name) is not str
        for name in df.columns
    ):
        raise DatetimeSafetyError(
            "DataFrame column names must be strings."
        )

    if type(column) is not str:
        raise DatetimeSafetyError(
            "Target column name must be a string."
        )

    if not column.strip():
        raise DatetimeSafetyError(
            "Target column name cannot be blank."
        )

    if column not in df.columns:
        raise DatetimeSafetyError(
            f"Target column does not exist: {column!r}."
        )

    if type(errors) is not str:
        raise DatetimeSafetyError(
            "Datetime error policy must be a string."
        )

    if errors not in ("raise", "coerce"):
        raise DatetimeSafetyError(
            "Datetime error policy must be raise or coerce."
        )

    if type(utc) is not bool:
        raise DatetimeSafetyError(
            "UTC configuration must be a Boolean."
        )

    validate_datetime_format(date_format)

    series = df[column]

    if not isinstance(series, pd.Series):
        raise DatetimeSafetyError(
            "Target column must resolve to a pandas Series."
        )

    return series


def validate_datetime_timezone_compatibility(
    *,
    naive_count: int,
    aware_count: int,
    timezone_offsets: tuple[int, ...],
    utc: bool,
) -> None:
    """Validate timezone compatibility for parsed observations."""

    if naive_count > 0 and aware_count > 0:
        raise DatetimeSafetyError(
            "Mixed timezone-naive and timezone-aware "
            "observations are unsupported."
        )

    if utc and naive_count > 0:
        raise DatetimeSafetyError(
            "UTC normalization requires timezone-aware "
            "observations. Implicit timezone localization "
            "is unsupported."
        )

    if not utc and len(timezone_offsets) > 1:
        raise DatetimeSafetyError(
            "Different timezone offsets require utc=True."
        )


def analyze_datetime_column(
    df: pd.DataFrame,
    column: str,
    *,
    date_format: str | None = None,
    errors: DatetimeErrorPolicy = "raise",
    utc: bool = False,
) -> DatetimeColumnAnalysis:
    """Analyze datetime conversion feasibility without mutation.

    Only ordinary parsing failures may be coerced.

    Hard safety violations always terminate analysis,
    regardless of the requested error policy.
    """

    series = validate_datetime_column(
        df,
        column,
        date_format=date_format,
        errors=errors,
        utc=utc,
    )

    parsed_values: list[ParsedDatetimeValue] = []
    coerced_positions: list[int] = []

    original_missing_count = 0
    valid_count = 0
    invalid_count = 0

    date_count = 0
    datetime_count = 0

    naive_count = 0
    aware_count = 0

    timezone_offsets: set[int] = set()

    total_count = len(series)
    source_dtype = str(series.dtype)

    for position, value in enumerate(series):

        try:
            parsed = parse_datetime_scalar(
                value,
                date_format=date_format,
            )

        except DatetimeParsingError as exc:

            if errors == "raise":
                raise DatetimeParsingError(
                    f"Column {column!r}, row position "
                    f"{position}: datetime parsing failed."
                ) from exc

            invalid_count += 1
            coerced_positions.append(position)

            parsed_values.append(
                ParsedDatetimeValue("missing", None)
            )

            continue

        except DatetimeSafetyError as exc:
            raise DatetimeSafetyError(
                f"Column {column!r}, row position "
                f"{position}: {exc}"
            ) from exc

        if type(parsed) is not ParsedDatetimeValue:
            raise DatetimeSafetyError(
                "Unexpected datetime parser result."
            )

        if parsed.kind == "missing":

            if parsed.value is not None:
                raise DatetimeSafetyError(
                    "Missing datetime result contains a value."
                )

            original_missing_count += 1
            parsed_values.append(parsed)

            continue

        if parsed.kind not in ("date", "datetime"):
            raise DatetimeSafetyError(
                "Unsupported parsed datetime classification."
            )

        if type(parsed.value) is not pd.Timestamp:
            raise DatetimeSafetyError(
                "Valid datetime result must contain "
                "a pandas Timestamp."
            )

        _, offset_minutes = (
            native_datetime_epoch_nanoseconds(
                parsed.value
            )
        )

        if parsed.kind == "date":
            date_count += 1
        else:
            datetime_count += 1

        if offset_minutes is None:
            naive_count += 1
        else:
            aware_count += 1
            timezone_offsets.add(offset_minutes)

        valid_count += 1
        parsed_values.append(parsed)

    if original_missing_count == total_count:
        raise DatetimeSafetyError(
            "Datetime column contains only missing values."
        )

    if valid_count == 0:
        raise DatetimeSafetyError(
            "Datetime column contains no valid observations."
        )

    if total_count != (
        original_missing_count
        + valid_count
        + invalid_count
    ):
        raise DatetimeSafetyError(
            "Datetime observation conservation failed."
        )

    if len(parsed_values) != total_count:
        raise DatetimeSafetyError(
            "Parsed observation count mismatch."
        )

    if len(coerced_positions) != invalid_count:
        raise DatetimeSafetyError(
            "Coerced observation count mismatch."
        )

    if valid_count != date_count + datetime_count:
        raise DatetimeSafetyError(
            "Temporal classification conservation failed."
        )

    if valid_count != naive_count + aware_count:
        raise DatetimeSafetyError(
            "Timezone classification conservation failed."
        )

    distinct_offsets = tuple(sorted(timezone_offsets))

    validate_datetime_timezone_compatibility(
        naive_count=naive_count,
        aware_count=aware_count,
        timezone_offsets=distinct_offsets,
        utc=utc,
    )

    return DatetimeColumnAnalysis(
        column=column,
        source_dtype=source_dtype,
        date_format=date_format,
        errors=errors,
        utc=utc,
        parsed_values=tuple(parsed_values),
        coerced_positions=tuple(coerced_positions),
        total_count=total_count,
        original_missing_count=original_missing_count,
        valid_count=valid_count,
        invalid_count=invalid_count,
        date_count=date_count,
        datetime_count=datetime_count,
        naive_count=naive_count,
        aware_count=aware_count,
        timezone_offsets=distinct_offsets,
    )


@dataclass(frozen=True, slots=True)
class DatetimeStoragePlan:
    """Immutable evidence for exact datetime column storage.

    Storage ticks represent epoch offsets in the selected unit.

    For timezone-aware observations, ticks represent absolute
    UTC instants. Timezone metadata determines the displayed
    local wall-clock values.

    Missing observations use the reserved signed int64 NaT tick.

    This model describes a proposed storage plan. Independent
    validation is required before datetime materialization.
    """

    column: str
    target_unit: DatetimeStorageUnit
    timezone_offset_minutes: int | None
    utc: bool

    storage_ticks: tuple[int, ...]
    missing_positions: tuple[int, ...]
    coerced_positions: tuple[int, ...]

    total_count: int
    valid_count: int
    original_missing_count: int
    invalid_count: int

    @property
    def target_dtype(self) -> str:
        """Return the expected pandas dtype representation."""

        offset = self.timezone_offset_minutes

        if offset is None:
            return f"datetime64[{self.target_unit}]"

        if offset == 0:
            return f"datetime64[{self.target_unit}, UTC]"

        sign = "+" if offset > 0 else "-"

        hours, minutes = divmod(abs(offset), 60)

        timezone_name = (
            f"UTC{sign}{hours:02d}:{minutes:02d}"
        )

        return (
            f"datetime64[{self.target_unit}, "
            f"{timezone_name}]"
        )

    @property
    def missing_count(self) -> int:
        """Return the projected number of missing observations."""

        return (
            self.original_missing_count
            + self.invalid_count
        )

    @property
    def is_timezone_aware(self) -> bool:
        """Return whether timezone metadata is present."""

        return self.timezone_offset_minutes is not None

    @property
    def is_utc(self) -> bool:
        """Return whether the output timezone has zero offset."""

        return self.timezone_offset_minutes == 0


# ==========================================================
# EXACT DATETIME STORAGE FEASIBILITY
# ==========================================================


DATETIME_NAT_TICK = -(2 ** 63)

DATETIME_MIN_VALID_TICK = DATETIME_NAT_TICK + 1

DATETIME_MAX_VALID_TICK = (2 ** 63) - 1


DATETIME_STORAGE_FACTORS = (
    ("s", 1_000_000_000),
    ("ms", 1_000_000),
    ("us", 1_000),
    ("ns", 1),
)


def validate_storage_unit(
    unit: object,
) -> int:
    """Validate a storage unit and return nanoseconds per tick."""

    if type(unit) is not str:
        raise DatetimeSafetyError(
            "Datetime storage unit must be a string."
        )

    for supported_unit, factor in DATETIME_STORAGE_FACTORS:

        if unit == supported_unit:
            return factor

    raise DatetimeSafetyError(
        f"Unsupported datetime storage unit: {unit!r}."
    )


def validate_epoch_nanoseconds(
    epoch_nanoseconds: object,
) -> None:
    """Validate exact epoch evidence and supported calendar range."""

    if type(epoch_nanoseconds) is not int:
        raise DatetimeSafetyError(
            "Datetime epoch must be a native Python integer."
        )

    # Reuse the existing verified scalar selector to enforce
    # the supported calendar and scalar storage boundaries.
    select_exact_datetime_unit(epoch_nanoseconds)


def calculate_exact_storage_ticks(
    epoch_nanoseconds: int,
    unit: DatetimeStorageUnit,
) -> int | None:
    """Return exact storage ticks or None if the unit is infeasible."""

    validate_epoch_nanoseconds(epoch_nanoseconds)

    factor = validate_storage_unit(unit)

    ticks, remainder = divmod(
        epoch_nanoseconds,
        factor,
    )

    if remainder != 0:
        return None

    if not (
        DATETIME_MIN_VALID_TICK
        <= ticks
        <= DATETIME_MAX_VALID_TICK
    ):
        return None

    return ticks


def get_feasible_storage_units(
    epoch_nanoseconds: int,
) -> tuple[DatetimeStorageUnit, ...]:
    """Return feasible storage units from coarsest to finest."""

    validate_epoch_nanoseconds(epoch_nanoseconds)

    feasible = []

    for unit, factor in DATETIME_STORAGE_FACTORS:

        ticks, remainder = divmod(
            epoch_nanoseconds,
            factor,
        )

        if remainder != 0:
            continue

        if not (
            DATETIME_MIN_VALID_TICK
            <= ticks
            <= DATETIME_MAX_VALID_TICK
        ):
            continue

        feasible.append(unit)

    return tuple(feasible)


# ==========================================================
# COMMON DATETIME STORAGE RESOLUTION
# ==========================================================


def get_common_storage_units(
    epochs: tuple[int, ...],
) -> tuple[DatetimeStorageUnit, ...]:
    """Return exact storage units shared by all valid epochs.

    Every epoch must be a validated native Python integer.

    Missing observations must be excluded by the caller.

    Results are ordered from coarsest to finest resolution.
    An empty result indicates incompatible storage requirements.
    """

    if type(epochs) is not tuple:
        raise DatetimeSafetyError(
            "Datetime epoch evidence must be a tuple."
        )

    if not epochs:
        raise DatetimeSafetyError(
            "At least one valid datetime epoch is required."
        )

    candidates = {
        unit
        for unit, _ in DATETIME_STORAGE_FACTORS
    }

    for position, epoch in enumerate(epochs):

        try:
            feasible = get_feasible_storage_units(epoch)

        except DatetimeSafetyError as exc:
            raise DatetimeSafetyError(
                f"Invalid datetime epoch evidence "
                f"at position {position}."
            ) from exc

        candidates.intersection_update(feasible)

    return tuple(
        unit
        for unit, _ in DATETIME_STORAGE_FACTORS
        if unit in candidates
    )


def select_common_datetime_unit(
    epochs: tuple[int, ...],
) -> DatetimeStorageUnit:
    """Select the coarsest exact common datetime resolution."""

    common_units = get_common_storage_units(epochs)

    if not common_units:
        raise DatetimeSafetyError(
            "No exact common datetime storage resolution exists."
        )

    return common_units[0]


# ==========================================================
# TIMEZONE-AWARE DATETIME STORAGE PLANNING
# ==========================================================


def resolve_datetime_target_timezone(
    *,
    naive_count: int,
    aware_count: int,
    timezone_offsets: tuple[int, ...],
    utc: bool,
) -> int | None:
    """Resolve the target timezone using validated evidence."""

    if type(utc) is not bool:
        raise DatetimeSafetyError(
            "UTC policy must be a native boolean."
        )

    for count in (naive_count, aware_count):

        if type(count) is not int or count < 0:
            raise DatetimeSafetyError(
                "Invalid datetime timezone count."
            )

    if naive_count + aware_count == 0:
        raise DatetimeSafetyError(
            "No valid timezone evidence exists."
        )

    if type(timezone_offsets) is not tuple:
        raise DatetimeSafetyError(
            "Timezone offsets must be a tuple."
        )

    for offset in timezone_offsets:

        if type(offset) is not int:
            raise DatetimeSafetyError(
                "Timezone offset must be a native integer."
            )

        if not -1439 <= offset <= 1439:
            raise DatetimeSafetyError(
                "Timezone offset is outside the supported range."
            )

    if timezone_offsets != tuple(
        sorted(set(timezone_offsets))
    ):
        raise DatetimeSafetyError(
            "Timezone offsets must be sorted and unique."
        )

    if bool(aware_count) != bool(timezone_offsets):
        raise DatetimeSafetyError(
            "Timezone offset evidence is inconsistent."
        )

    if len(timezone_offsets) > aware_count:
        raise DatetimeSafetyError(
            "Timezone offset count exceeds aware observations."
        )

    validate_datetime_timezone_compatibility(
        naive_count=naive_count,
        aware_count=aware_count,
        timezone_offsets=timezone_offsets,
        utc=utc,
    )

    if naive_count:
        return None

    if utc:
        return 0

    return timezone_offsets[0]


def extract_datetime_storage_evidence(
    analysis: DatetimeColumnAnalysis,
) -> tuple[
    tuple[int | None, ...],
    tuple[int, ...],
    int | None,
]:
    """Extract positional epochs and verify analysis evidence."""

    if type(analysis) is not DatetimeColumnAnalysis:
        raise DatetimeSafetyError(
            "Invalid datetime column analysis."
        )

    if (
        type(analysis.column) is not str
        or not analysis.column.strip()
    ):
        raise DatetimeSafetyError(
            "Invalid datetime analysis column."
        )

    if (
        type(analysis.source_dtype) is not str
        or not analysis.source_dtype.strip()
    ):
        raise DatetimeSafetyError(
            "Invalid datetime source dtype evidence."
        )

    if (
        type(analysis.errors) is not str
        or analysis.errors not in ("raise", "coerce")
    ):
        raise DatetimeSafetyError(
            "Invalid datetime error policy."
        )

    validate_datetime_format(analysis.date_format)

    count_fields = (
        analysis.total_count,
        analysis.valid_count,
        analysis.original_missing_count,
        analysis.invalid_count,
        analysis.date_count,
        analysis.datetime_count,
        analysis.naive_count,
        analysis.aware_count,
    )

    if any(
        type(count) is not int or count < 0
        for count in count_fields
    ):
        raise DatetimeSafetyError(
            "Invalid datetime analysis counts."
        )

    if (
        analysis.total_count == 0
        or analysis.valid_count == 0
    ):
        raise DatetimeSafetyError(
            "Datetime analysis contains no valid observations."
        )

    if type(analysis.parsed_values) is not tuple:
        raise DatetimeSafetyError(
            "Parsed datetime evidence must be a tuple."
        )

    if len(analysis.parsed_values) != analysis.total_count:
        raise DatetimeSafetyError(
            "Parsed datetime evidence length mismatch."
        )

    if type(analysis.coerced_positions) is not tuple:
        raise DatetimeSafetyError(
            "Coerced positions must be a tuple."
        )

    for position in analysis.coerced_positions:

        if (
            type(position) is not int
            or not 0 <= position < analysis.total_count
        ):
            raise DatetimeSafetyError(
                "Invalid coerced datetime position."
            )

    if analysis.coerced_positions != tuple(
        sorted(set(analysis.coerced_positions))
    ):
        raise DatetimeSafetyError(
            "Coerced positions must be sorted and unique."
        )

    if (
        analysis.errors == "raise"
        and analysis.coerced_positions
    ):
        raise DatetimeSafetyError(
            "Raise policy cannot contain coerced observations."
        )

    epochs = []
    missing_positions = []
    offsets = set()

    date_count = 0
    datetime_count = 0
    naive_count = 0
    aware_count = 0

    for position, parsed in enumerate(
        analysis.parsed_values
    ):

        if type(parsed) is not ParsedDatetimeValue:
            raise DatetimeSafetyError(
                f"Invalid parsed evidence at position {position}."
            )

        if type(parsed.kind) is not str:
            raise DatetimeSafetyError(
                f"Invalid datetime kind at position {position}."
            )

        if parsed.kind == "missing":

            if parsed.value is not None:
                raise DatetimeSafetyError(
                    f"Invalid missing evidence at position {position}."
                )

            epochs.append(None)
            missing_positions.append(position)
            continue

        if parsed.kind not in ("date", "datetime"):
            raise DatetimeSafetyError(
                f"Unsupported datetime kind at position {position}."
            )

        if type(parsed.value) is not pd.Timestamp:
            raise DatetimeSafetyError(
                f"Invalid timestamp at position {position}."
            )

        epoch, offset = native_datetime_epoch_nanoseconds(
            parsed.value
        )

        validate_epoch_nanoseconds(epoch)

        if parsed.kind == "date":

            if (
                offset is not None
                or parsed.value.hour != 0
                or parsed.value.minute != 0
                or parsed.value.second != 0
                or parsed.value.microsecond != 0
                or parsed.value.nanosecond != 0
            ):
                raise DatetimeSafetyError(
                    "Date-only evidence must represent naive midnight."
                )

            date_count += 1

        else:
            datetime_count += 1

        if offset is None:
            naive_count += 1

        else:
            aware_count += 1
            offsets.add(offset)

        epochs.append(epoch)

    missing_tuple = tuple(missing_positions)
    missing_set = set(missing_tuple)

    if not set(
        analysis.coerced_positions
    ).issubset(missing_set):
        raise DatetimeSafetyError(
            "Coerced observations must be missing."
        )

    actual_invalid_count = len(
        analysis.coerced_positions
    )

    actual_original_missing_count = (
        len(missing_tuple) - actual_invalid_count
    )

    actual_valid_count = (
        len(epochs) - len(missing_tuple)
    )

    expected_counts = (
        len(epochs),
        actual_valid_count,
        actual_original_missing_count,
        actual_invalid_count,
        date_count,
        datetime_count,
        naive_count,
        aware_count,
    )

    if count_fields != expected_counts:
        raise DatetimeSafetyError(
            "Datetime analysis count evidence mismatch."
        )

    actual_offsets = tuple(sorted(offsets))

    target_offset = resolve_datetime_target_timezone(
        naive_count=analysis.naive_count,
        aware_count=analysis.aware_count,
        timezone_offsets=analysis.timezone_offsets,
        utc=analysis.utc,
    )

    if analysis.timezone_offsets != actual_offsets:
        raise DatetimeSafetyError(
            "Datetime timezone offset evidence mismatch."
        )

    return (
        tuple(epochs),
        missing_tuple,
        target_offset,
    )


def build_datetime_storage_plan(
    analysis: DatetimeColumnAnalysis,
) -> DatetimeStoragePlan:
    """Build an exact, mathematically validated datetime storage plan."""

    (
        epochs,
        missing_positions,
        target_offset,
    ) = extract_datetime_storage_evidence(analysis)

    if type(epochs) is not tuple:
        raise DatetimeSafetyError(
            "Datetime epoch evidence must be a tuple."
        )

    if len(epochs) != analysis.total_count:
        raise DatetimeSafetyError(
            "Datetime epoch evidence length mismatch."
        )

    if type(missing_positions) is not tuple:
        raise DatetimeSafetyError(
            "Missing datetime positions must be a tuple."
        )

    for position in missing_positions:

        if (
            type(position) is not int
            or not 0 <= position < len(epochs)
        ):
            raise DatetimeSafetyError(
                "Invalid missing datetime position."
            )

    actual_missing_positions = tuple(
        position
        for position, epoch in enumerate(epochs)
        if epoch is None
    )

    if missing_positions != actual_missing_positions:
        raise DatetimeSafetyError(
            "Datetime missing-position evidence mismatch."
        )

    valid_epochs = tuple(
        epoch
        for epoch in epochs
        if epoch is not None
    )

    if len(valid_epochs) != analysis.valid_count:
        raise DatetimeSafetyError(
            "Datetime valid epoch count mismatch."
        )

    target_unit = select_common_datetime_unit(
        valid_epochs
    )

    factor = validate_datetime_storage_context(
        target_unit,
        target_offset,
    )

    offset_ns = (
        0
        if target_offset is None
        else target_offset * 60 * 1_000_000_000
    )

    storage_ticks = []

    for position, epoch in enumerate(epochs):

        is_missing = epoch is None

        if is_missing:

            ticks = DATETIME_NAT_TICK

        else:

            validate_epoch_nanoseconds(epoch)

            ticks = calculate_exact_storage_ticks(
                epoch,
                target_unit,
            )

            if (
                type(ticks) is not int
                or not DATETIME_MIN_VALID_TICK
                <= ticks
                <= DATETIME_MAX_VALID_TICK
                or ticks * factor != epoch
            ):
                raise DatetimeSafetyError(
                    f"Unsafe datetime storage ticks "
                    f"at position {position}."
                )

        try:

            verified_epoch, verified_wall = (
                validate_datetime_storage_tick(
                    ticks,
                    unit=target_unit,
                    timezone_offset_minutes=target_offset,
                    is_missing=is_missing,
                )
            )

        except DatetimeSafetyError as exc:

            raise DatetimeSafetyError(
                f"Unsafe datetime storage at position "
                f"{position}: {exc}"
            ) from exc

        if is_missing:

            if (
                verified_epoch is not None
                or verified_wall is not None
            ):
                raise DatetimeSafetyError(
                    f"Invalid missing storage evidence "
                    f"at position {position}."
                )

        else:

            if (
                type(verified_epoch) is not int
                or type(verified_wall) is not int
            ):
                raise DatetimeSafetyError(
                    f"Invalid verified datetime evidence "
                    f"at position {position}."
                )

            if verified_epoch != epoch:
                raise DatetimeSafetyError(
                    f"Datetime storage epoch mismatch "
                    f"at position {position}."
                )

            if verified_wall != epoch + offset_ns:
                raise DatetimeSafetyError(
                    f"Datetime storage wall-clock mismatch "
                    f"at position {position}."
                )

        storage_ticks.append(ticks)

    if len(storage_ticks) != analysis.total_count:
        raise DatetimeSafetyError(
            "Datetime storage tick count mismatch."
        )

    actual_nat_positions = tuple(
        position
        for position, tick in enumerate(storage_ticks)
        if tick == DATETIME_NAT_TICK
    )

    if actual_nat_positions != missing_positions:
        raise DatetimeSafetyError(
            "Datetime NaT position mismatch."
        )

    return DatetimeStoragePlan(
        column=analysis.column,
        target_unit=target_unit,
        timezone_offset_minutes=target_offset,
        utc=analysis.utc,
        storage_ticks=tuple(storage_ticks),
        missing_positions=missing_positions,
        coerced_positions=analysis.coerced_positions,
        total_count=analysis.total_count,
        valid_count=analysis.valid_count,
        original_missing_count=analysis.original_missing_count,
        invalid_count=analysis.invalid_count,
    )


def validate_datetime_storage_context(
    unit: str,
    timezone_offset_minutes: int | None,
) -> int:
    """Validate storage configuration and return its ns factor."""

    factors = {
        "s": 1_000_000_000,
        "ms": 1_000_000,
        "us": 1_000,
        "ns": 1,
    }

    if type(unit) is not str:
        raise DatetimeSafetyError(
            "Datetime storage unit must be a string."
        )

    if unit not in factors:
        raise DatetimeSafetyError(
            f"Unsupported datetime storage unit: {unit!r}."
        )

    if timezone_offset_minutes is not None:

        if type(timezone_offset_minutes) is not int:
            raise DatetimeSafetyError(
                "Timezone offset must be a native integer."
            )

        if not -1439 <= timezone_offset_minutes <= 1439:
            raise DatetimeSafetyError(
                "Timezone offset exceeds supported boundaries."
            )

    return factors[unit]


def validate_datetime_storage_tick(
    tick: int,
    *,
    unit: str,
    timezone_offset_minutes: int | None,
    is_missing: bool = False,
) -> tuple[int | None, int | None]:
    """Validate a storage tick using exact integer arithmetic.

    Returns:
        A tuple containing absolute epoch nanoseconds and
        local wall-clock epoch nanoseconds.

        For a verified missing value, returns (None, None).

    Raises:
        DatetimeSafetyError:
            If configuration, missing evidence, integer
            boundaries or calendar boundaries are invalid.
    """

    factor = validate_datetime_storage_context(
        unit,
        timezone_offset_minutes,
    )

    if type(tick) is not int:
        raise DatetimeSafetyError(
            "Datetime storage tick must be a native integer."
        )

    if type(is_missing) is not bool:
        raise DatetimeSafetyError(
            "Missing-value evidence must be boolean."
        )

    if is_missing:

        if tick != DATETIME_NAT_TICK:
            raise DatetimeSafetyError(
                "Missing observation must use the NaT sentinel."
            )

        return None, None

    if tick == DATETIME_NAT_TICK:
        raise DatetimeSafetyError(
            "Non-missing observation uses the NaT sentinel."
        )

    if not (
        DATETIME_MIN_VALID_TICK
        <= tick
        <= DATETIME_MAX_VALID_TICK
    ):
        raise DatetimeSafetyError(
            "Datetime storage tick exceeds signed int64 boundaries."
        )

    epoch_ns = tick * factor

    offset_minutes = (
        0
        if timezone_offset_minutes is None
        else timezone_offset_minutes
    )

    offset_ns = (
        offset_minutes * 60 * 1_000_000_000
    )

    wall_ns = epoch_ns + offset_ns

    wall_tick, remainder = divmod(
        wall_ns,
        factor,
    )

    if remainder != 0:
        raise DatetimeSafetyError(
            "Timezone adjustment requires precision loss."
        )

    if not (
        DATETIME_MIN_VALID_TICK
        <= wall_tick
        <= DATETIME_MAX_VALID_TICK
    ):
        raise DatetimeSafetyError(
            "Timezone-adjusted datetime exceeds signed int64 boundaries."
        )

    epoch_ordinal = date(1970, 1, 1).toordinal()

    nanoseconds_per_day = (
        86_400 * 1_000_000_000
    )

    minimum_calendar_ns = (
        (date.min.toordinal() - epoch_ordinal)
        * nanoseconds_per_day
    )

    maximum_calendar_ns = (
        (date.max.toordinal() - epoch_ordinal + 1)
        * nanoseconds_per_day
        - 1
    )

    if not (
        minimum_calendar_ns
        <= epoch_ns
        <= maximum_calendar_ns
    ):
        raise DatetimeSafetyError(
            "Datetime epoch exceeds supported calendar boundaries."
        )

    if not (
        minimum_calendar_ns
        <= wall_ns
        <= maximum_calendar_ns
    ):
        raise DatetimeSafetyError(
            "Local datetime exceeds supported calendar boundaries."
        )

    return epoch_ns, wall_ns


def derive_datetime_wall_components(
    wall_nanoseconds: int,
) -> tuple[int, int, int, int, int, int, int, int]:
    """Derive exact calendar components using integer arithmetic."""

    if type(wall_nanoseconds) is not int:
        raise DatetimeSafetyError(
            "Wall-clock nanoseconds must be a native integer."
        )

    nanoseconds_per_second = 1_000_000_000
    nanoseconds_per_day = 86_400 * nanoseconds_per_second

    epoch_ordinal = date(1970, 1, 1).toordinal()

    days, remaining_ns = divmod(
        wall_nanoseconds,
        nanoseconds_per_day,
    )

    ordinal = epoch_ordinal + days

    if not date.min.toordinal() <= ordinal <= date.max.toordinal():
        raise DatetimeSafetyError(
            "Wall-clock datetime exceeds supported calendar boundaries."
        )

    calendar_date = date.fromordinal(ordinal)

    seconds, fractional_ns = divmod(
        remaining_ns,
        nanoseconds_per_second,
    )

    hour, seconds = divmod(seconds, 3600)
    minute, second = divmod(seconds, 60)

    microsecond, nanosecond = divmod(
        fractional_ns,
        1000,
    )

    return (
        calendar_date.year,
        calendar_date.month,
        calendar_date.day,
        hour,
        minute,
        second,
        microsecond,
        nanosecond,
    )


def reconstruct_datetime_timestamp(
    tick: int,
    *,
    unit: DatetimeStorageUnit,
    timezone_offset_minutes: int | None,
    is_missing: bool = False,
) -> pd.Timestamp | type(pd.NaT):
    """Reconstruct a timestamp from mathematically validated storage."""

    validate_datetime_storage_tick(
        tick,
        unit=unit,
        timezone_offset_minutes=timezone_offset_minutes,
        is_missing=is_missing,
    )

    if is_missing:
        validate_datetime_round_trip(
            pd.NaT,
            tick=tick,
            unit=unit,
            timezone_offset_minutes=timezone_offset_minutes,
            is_missing=True,
        )

        return pd.NaT

    target_timezone = (
        None
        if timezone_offset_minutes is None
        else timezone(
            timedelta(minutes=timezone_offset_minutes)
        )
    )

    try:
        reconstructed = pd.Timestamp(
            tick,
            unit=unit,
            tz=target_timezone,
        )

    except (
        ValueError,
        TypeError,
        OverflowError,
        RuntimeWarning,
    ) as exc:
        raise DatetimeSafetyError(
            "Pandas timestamp reconstruction failed."
        ) from exc

    if reconstructed is pd.NaT:
        raise DatetimeSafetyError(
            "Non-missing storage tick reconstructed as NaT."
        )

    if type(reconstructed) is not pd.Timestamp:
        raise DatetimeSafetyError(
            "Unexpected reconstructed timestamp type."
        )

    validate_datetime_round_trip(
        reconstructed,
        tick=tick,
        unit=unit,
        timezone_offset_minutes=timezone_offset_minutes,
        is_missing=False,
    )

    return reconstructed


def validate_datetime_round_trip(
    reconstructed: object,
    *,
    tick: int,
    unit: DatetimeStorageUnit,
    timezone_offset_minutes: int | None,
    is_missing: bool = False,
) -> None:
    """Verify reconstructed datetime evidence against exact storage."""

    expected_epoch, expected_wall = validate_datetime_storage_tick(
        tick,
        unit=unit,
        timezone_offset_minutes=timezone_offset_minutes,
        is_missing=is_missing,
    )

    if is_missing:

        if reconstructed is not pd.NaT:
            raise DatetimeSafetyError(
                "Missing observation did not reconstruct as NaT."
            )

        return

    if reconstructed is pd.NaT:
        raise DatetimeSafetyError(
            "Non-missing observation reconstructed as NaT."
        )

    if type(reconstructed) is not pd.Timestamp:
        raise DatetimeSafetyError(
            "Round-trip validation requires a Pandas Timestamp."
        )

    if expected_epoch is None or expected_wall is None:
        raise DatetimeSafetyError(
            "Missing expected datetime evidence."
        )

    try:
        actual_epoch, actual_offset = (
            native_datetime_epoch_nanoseconds(reconstructed)
        )

        actual_components = (
            reconstructed.year,
            reconstructed.month,
            reconstructed.day,
            reconstructed.hour,
            reconstructed.minute,
            reconstructed.second,
            reconstructed.microsecond,
            reconstructed.nanosecond,
        )

        expected_components = derive_datetime_wall_components(
            expected_wall
        )

    except DatetimeSafetyError:
        raise

    except (
        ValueError,
        TypeError,
        OverflowError,
        RuntimeWarning,
    ) as exc:
        raise DatetimeSafetyError(
            "Unable to extract datetime round-trip evidence."
        ) from exc

    if type(actual_epoch) is not int:
        raise DatetimeSafetyError(
            "Invalid reconstructed epoch evidence."
        )

    if actual_epoch != expected_epoch:
        raise DatetimeSafetyError(
            "Datetime round-trip epoch mismatch."
        )

    if actual_offset is not None and type(actual_offset) is not int:
        raise DatetimeSafetyError(
            "Invalid reconstructed timezone evidence."
        )

    if actual_offset != timezone_offset_minutes:
        raise DatetimeSafetyError(
            "Datetime round-trip timezone mismatch."
        )

    if actual_components != expected_components:
        raise DatetimeSafetyError(
            "Datetime round-trip calendar component mismatch."
        )

    if reconstructed.fold != 0:
        raise DatetimeSafetyError(
            "Unexpected datetime fold value."
        )

    factor = validate_datetime_storage_context(
        unit,
        timezone_offset_minutes,
    )

    recovered_tick, remainder = divmod(
        actual_epoch,
        factor,
    )

    if remainder != 0 or recovered_tick != tick:
        raise DatetimeSafetyError(
            "Datetime round-trip storage tick mismatch."
        )


def validate_datetime_plan_metadata(
    analysis: DatetimeColumnAnalysis,
    plan: DatetimeStoragePlan,
) -> None:
    """Validate datetime plan types and metadata.

    This function verifies structural metadata only.
    Source observations, counts, positional evidence,
    and mathematical correctness are validated separately.
    """

    if type(analysis) is not DatetimeColumnAnalysis:
        raise DatetimeSafetyError(
            "Expected a DatetimeColumnAnalysis instance."
        )

    if type(plan) is not DatetimeStoragePlan:
        raise DatetimeSafetyError(
            "Expected a DatetimeStoragePlan instance."
        )

    if (
        type(analysis.column) is not str
        or not analysis.column.strip()
    ):
        raise DatetimeSafetyError(
            "Invalid datetime analysis column."
        )

    if (
        type(plan.column) is not str
        or not plan.column.strip()
    ):
        raise DatetimeSafetyError(
            "Invalid datetime storage plan column."
        )

    if plan.column != analysis.column:
        raise DatetimeSafetyError(
            "Datetime plan column mismatch."
        )

    if (
        type(analysis.source_dtype) is not str
        or not analysis.source_dtype.strip()
    ):
        raise DatetimeSafetyError(
            "Invalid datetime analysis source dtype."
        )

    if (
        type(analysis.errors) is not str
        or analysis.errors not in ("raise", "coerce")
    ):
        raise DatetimeSafetyError(
            "Invalid datetime analysis error policy."
        )

    validate_datetime_format(
        analysis.date_format
    )

    if type(analysis.utc) is not bool:
        raise DatetimeSafetyError(
            "Datetime analysis UTC flag must be Boolean."
        )

    if type(plan.utc) is not bool:
        raise DatetimeSafetyError(
            "Datetime plan UTC flag must be Boolean."
        )

    if plan.utc != analysis.utc:
        raise DatetimeSafetyError(
            "Datetime plan UTC configuration mismatch."
        )

    validate_datetime_storage_context(
        plan.target_unit,
        plan.timezone_offset_minutes,
    )

    if (
        plan.utc
        and plan.timezone_offset_minutes != 0
    ):
        raise DatetimeSafetyError(
            "UTC normalization requires a zero "
            "timezone offset."
        )


def validate_datetime_count(
    name: str,
    value: object,
    *,
    positive: bool = False,
) -> None:
    """Validate a native integer datetime observation count."""

    if type(value) is not int:
        raise DatetimeSafetyError(
            f"{name} must be a native Python integer."
        )

    if value < 0:
        raise DatetimeSafetyError(
            f"{name} must not be negative."
        )

    if positive and value == 0:
        raise DatetimeSafetyError(
            f"{name} must be positive."
        )


def validate_datetime_plan_counts(
    analysis: DatetimeColumnAnalysis,
    plan: DatetimeStoragePlan,
) -> None:
    """Validate observation conservation and count consistency.

    This function validates count evidence without trusting
    computed dataclass properties or rebuilding the plan.
    """

    validate_datetime_plan_metadata(
        analysis,
        plan,
    )

    shared_fields = (
        "total_count",
        "valid_count",
        "original_missing_count",
        "invalid_count",
    )

    semantic_fields = (
        "date_count",
        "datetime_count",
        "naive_count",
        "aware_count",
    )

    positive_fields = (
        "total_count",
        "valid_count",
    )

    for field in shared_fields + semantic_fields:

        validate_datetime_count(
            f"Analysis {field}",
            getattr(analysis, field),
            positive=field in positive_fields,
        )

    for field in shared_fields:

        validate_datetime_count(
            f"Plan {field}",
            getattr(plan, field),
            positive=field in positive_fields,
        )

    if analysis.total_count != (
        analysis.valid_count
        + analysis.original_missing_count
        + analysis.invalid_count
    ):
        raise DatetimeSafetyError(
            "Datetime analysis observation "
            "conservation mismatch."
        )

    if plan.total_count != (
        plan.valid_count
        + plan.original_missing_count
        + plan.invalid_count
    ):
        raise DatetimeSafetyError(
            "Datetime plan observation "
            "conservation mismatch."
        )

    if analysis.valid_count != (
        analysis.date_count
        + analysis.datetime_count
    ):
        raise DatetimeSafetyError(
            "Datetime semantic count mismatch."
        )

    if analysis.valid_count != (
        analysis.naive_count
        + analysis.aware_count
    ):
        raise DatetimeSafetyError(
            "Datetime timezone count mismatch."
        )

    if (
        analysis.errors == "raise"
        and (
            analysis.invalid_count != 0
            or plan.invalid_count != 0
        )
    ):
        raise DatetimeSafetyError(
            "Raise policy prohibits invalid "
            "datetime observations."
        )

    for field in shared_fields:

        if getattr(analysis, field) != getattr(plan, field):
            raise DatetimeSafetyError(
                f"Datetime plan count mismatch: {field}."
            )


def validate_datetime_positions(
    name: str,
    positions: object,
    *,
    total_count: int,
    expected_count: int,
) -> None:
    """Validate a strictly increasing tuple of row positions."""

    validate_datetime_count(
        "Total count",
        total_count,
        positive=True,
    )

    validate_datetime_count(
        "Expected position count",
        expected_count,
    )

    if expected_count > total_count:
        raise DatetimeSafetyError(
            f"{name} expected count exceeds total count."
        )

    if type(positions) is not tuple:
        raise DatetimeSafetyError(
            f"{name} must be a tuple."
        )

    if len(positions) != expected_count:
        raise DatetimeSafetyError(
            f"{name} count mismatch."
        )

    previous_position = -1

    for position in positions:

        if type(position) is not int:
            raise DatetimeSafetyError(
                f"{name} must contain native Python integers."
            )

        if not 0 <= position < total_count:
            raise DatetimeSafetyError(
                f"{name} contains an out-of-bounds position."
            )

        if position <= previous_position:
            raise DatetimeSafetyError(
                f"{name} must be strictly increasing "
                "and contain no duplicates."
            )

        previous_position = position


def validate_datetime_plan_positions(
    analysis: DatetimeColumnAnalysis,
    plan: DatetimeStoragePlan,
) -> None:
    """Validate positional evidence against parsed observations.

    This function checks internal structural consistency.
    It does not independently reparse the original DataFrame
    or validate mathematical storage tick correctness.
    """

    validate_datetime_plan_counts(
        analysis,
        plan,
    )

    total_count = analysis.total_count

    expected_missing_count = (
        analysis.original_missing_count
        + analysis.invalid_count
    )

    validate_datetime_positions(
        "Analysis coerced positions",
        analysis.coerced_positions,
        total_count=total_count,
        expected_count=analysis.invalid_count,
    )

    validate_datetime_positions(
        "Plan missing positions",
        plan.missing_positions,
        total_count=total_count,
        expected_count=expected_missing_count,
    )

    validate_datetime_positions(
        "Plan coerced positions",
        plan.coerced_positions,
        total_count=total_count,
        expected_count=plan.invalid_count,
    )

    if plan.coerced_positions != analysis.coerced_positions:
        raise DatetimeSafetyError(
            "Datetime coerced position evidence mismatch."
        )

    missing_positions = set(plan.missing_positions)

    if not all(
        position in missing_positions
        for position in plan.coerced_positions
    ):
        raise DatetimeSafetyError(
            "Coerced positions must also be missing."
        )

    if type(analysis.parsed_values) is not tuple:
        raise DatetimeSafetyError(
            "Parsed datetime observations must be a tuple."
        )

    if len(analysis.parsed_values) != total_count:
        raise DatetimeSafetyError(
            "Parsed datetime observation length mismatch."
        )

    observed_missing_positions = []

    for position, parsed in enumerate(
        analysis.parsed_values
    ):

        if type(parsed) is not ParsedDatetimeValue:
            raise DatetimeSafetyError(
                f"Invalid parsed datetime observation "
                f"at position {position}."
            )

        if (
            type(parsed.kind) is not str
            or parsed.kind not in (
                "missing",
                "date",
                "datetime",
            )
        ):
            raise DatetimeSafetyError(
                f"Invalid parsed datetime kind "
                f"at position {position}."
            )

        if parsed.kind == "missing":

            if parsed.value is not None:
                raise DatetimeSafetyError(
                    f"Missing datetime observation contains "
                    f"a value at position {position}."
                )

            observed_missing_positions.append(position)

        elif type(parsed.value) is not pd.Timestamp:
            raise DatetimeSafetyError(
                f"Valid datetime observation must contain "
                f"a Timestamp at position {position}."
            )

    if (
        tuple(observed_missing_positions)
        != plan.missing_positions
    ):
        raise DatetimeSafetyError(
            "Datetime missing position evidence mismatch."
        )


def validate_datetime_tick_structure(
    tick: object,
    *,
    is_missing: bool,
) -> None:
    """Validate a datetime tick's integer and sentinel structure.

    Calendar bounds, resolution feasibility, timezone
    arithmetic and epoch correctness are intentionally
    excluded from this structural validation.
    """

    if type(is_missing) is not bool:
        raise DatetimeSafetyError(
            "Expected missing status must be a Boolean."
        )

    if type(tick) is not int:
        raise DatetimeSafetyError(
            "Datetime storage tick must be "
            "a native Python integer."
        )

    if is_missing:

        if tick != DATETIME_NAT_TICK:
            raise DatetimeSafetyError(
                "Missing datetime observation must "
                "contain the NaT sentinel."
            )

        return

    if tick == DATETIME_NAT_TICK:
        raise DatetimeSafetyError(
            "Nonmissing datetime observation must "
            "not contain the NaT sentinel."
        )

    if not (
        DATETIME_MIN_VALID_TICK
        <= tick
        <= DATETIME_MAX_VALID_TICK
    ):
        raise DatetimeSafetyError(
            "Datetime storage tick exceeds "
            "the valid signed int64 range."
        )


def validate_datetime_plan_ticks(
    analysis: DatetimeColumnAnalysis,
    plan: DatetimeStoragePlan,
) -> None:
    """Validate storage tick structure and NaT placement.

    Positional validation is mandatory before inspecting
    the integer storage payload.

    This function does not establish that a valid integer
    tick represents the correct source datetime.
    """

    validate_datetime_plan_positions(
        analysis,
        plan,
    )

    ticks = plan.storage_ticks

    if type(ticks) is not tuple:
        raise DatetimeSafetyError(
            "Datetime storage ticks must be a tuple."
        )

    if len(ticks) != analysis.total_count:
        raise DatetimeSafetyError(
            "Datetime storage tick length mismatch."
        )

    missing_iterator = iter(plan.missing_positions)

    next_missing_position = next(
        missing_iterator,
        None,
    )

    for position, tick in enumerate(ticks):

        is_missing = (
            position == next_missing_position
        )

        try:

            validate_datetime_tick_structure(
                tick,
                is_missing=is_missing,
            )

        except DatetimeSafetyError as exc:

            raise DatetimeSafetyError(
                f"Invalid datetime storage tick "
                f"at position {position}: {exc}"
            ) from exc

        if is_missing:

            next_missing_position = next(
                missing_iterator,
                None,
            )


def validate_datetime_plan_structure(
    analysis: DatetimeColumnAnalysis,
    plan: DatetimeStoragePlan,
) -> None:
    """Validate the internal structure of datetime evidence.

    Validates object metadata, observation counts,
    positional evidence, storage tick types, integer
    bounds and NaT sentinel placement.

    Successful validation returns None.

    Structural validation does not establish equivalence
    to the original source observations, exact epoch
    correctness, calendar feasibility or optimal
    storage resolution.
    """

    validate_datetime_plan_ticks(
        analysis,
        plan,
    )


def validate_datetime_source_contract(
    df: pd.DataFrame,
    analysis: DatetimeColumnAnalysis,
    plan: DatetimeStoragePlan,
    *,
    column: str,
    date_format: str | None = None,
    errors: DatetimeErrorPolicy = "raise",
    utc: bool = False,
) -> pd.Series:
    """Validate datetime evidence against the requested source contract.

    The DataFrame and explicit conversion arguments are authoritative.
    Analysis and storage plan metadata must agree with these inputs.

    This function validates structure, source identity, conversion
    policy, source dtype and observation count.

    Individual source observations, coercion origins, epoch values
    and storage resolution are verified by subsequent validators.

    The returned Series must be treated as read-only by callers.
    """
    validate_datetime_plan_structure(
        analysis,
        plan,
    )

    source = validate_datetime_column(
        df,
        column,
        date_format=date_format,
        errors=errors,
        utc=utc,
    )

    if analysis.column != column or plan.column != column:
        raise DatetimeSafetyError(
            "Datetime evidence column does not match "
            "the requested source column."
        )

    if analysis.date_format != date_format:
        raise DatetimeSafetyError(
            "Datetime analysis format does not match "
            "the requested date format."
        )

    if analysis.errors != errors:
        raise DatetimeSafetyError(
            "Datetime analysis error policy does not match "
            "the requested error policy."
        )

    if analysis.utc != utc or plan.utc != utc:
        raise DatetimeSafetyError(
            "Datetime evidence UTC policy does not match "
            "the requested UTC policy."
        )

    if analysis.source_dtype != str(source.dtype):
        raise DatetimeSafetyError(
            "Datetime analysis source dtype does not match "
            "the actual source dtype."
        )

    actual_count = len(source)

    if (
        analysis.total_count != actual_count
        or plan.total_count != actual_count
    ):
        raise DatetimeSafetyError(
            "Datetime evidence observation count does not "
            "match the actual source observation count."
        )

    return source


@dataclass(frozen=True, slots=True)
class DatetimeSourceEvidence:
    """Independently reconstructed datetime source evidence.

    Positions refer to zero-based observation positions,
    not DataFrame index labels.

    Counts are derived from immutable positional evidence
    rather than stored as redundant independent fields.

    Construction alone does not establish source correctness.
    Evidence must originate from the verified extraction path.
    """

    column: str
    source_dtype: str
    date_format: str | None
    errors: DatetimeErrorPolicy
    utc: bool

    parsed_values: tuple[ParsedDatetimeValue, ...]

    original_missing_positions: tuple[int, ...]
    coerced_positions: tuple[int, ...]

    date_positions: tuple[int, ...]
    datetime_positions: tuple[int, ...]

    naive_positions: tuple[int, ...]
    aware_positions: tuple[int, ...]

    timezone_offsets: tuple[int, ...]

    @property
    def total_count(self) -> int:
        """Return the total number of source observations."""
        return len(self.parsed_values)

    @property
    def original_missing_count(self) -> int:
        """Return the number of originally missing observations."""
        return len(self.original_missing_positions)

    @property
    def invalid_count(self) -> int:
        """Return the number of coerced parsing failures."""
        return len(self.coerced_positions)

    @property
    def date_count(self) -> int:
        """Return the number of valid date-only observations."""
        return len(self.date_positions)

    @property
    def datetime_count(self) -> int:
        """Return the number of valid datetime observations."""
        return len(self.datetime_positions)

    @property
    def valid_count(self) -> int:
        """Return the number of valid parsed observations."""
        return self.date_count + self.datetime_count

    @property
    def naive_count(self) -> int:
        """Return the number of timezone-naive observations."""
        return len(self.naive_positions)

    @property
    def aware_count(self) -> int:
        """Return the number of timezone-aware observations."""
        return len(self.aware_positions)

    @property
    def non_missing_count(self) -> int:
        """Return the number of originally nonmissing observations."""
        return self.total_count - self.original_missing_count

    @property
    def projected_missing_count(self) -> int:
        """Return the number of missing observations after coercion."""
        return self.original_missing_count + self.invalid_count

    @property
    def missing_positions(self) -> tuple[int, ...]:
        """Return all missing positions in source observation order."""
        return tuple(
            sorted(
                self.original_missing_positions
                + self.coerced_positions
            )
        )


def extract_independent_datetime_source_evidence(
    source: pd.Series,
    *,
    date_format: str | None = None,
    errors: DatetimeErrorPolicy = "raise",
    utc: bool = False,
) -> DatetimeSourceEvidence:
    """Reconstruct datetime evidence directly from source observations.

    This function does not consume column analysis or storage plans.

    Scalar parsing semantics are shared with the conversion engine,
    but observation classification and evidence aggregation are
    performed independently.

    The source Series is treated as read-only.
    """
    if not isinstance(source, pd.Series):
        raise DatetimeSafetyError(
            "Datetime source must be a pandas Series."
        )

    if type(source.name) is not str or not source.name.strip():
        raise DatetimeSafetyError(
            "Datetime source must have a nonblank string name."
        )

    if source.empty:
        raise DatetimeSafetyError(
            "Datetime source must not be empty."
        )

    if type(errors) is not str or errors not in (
        "raise",
        "coerce",
    ):
        raise DatetimeSafetyError(
            "Unsupported datetime source error policy."
        )

    if type(utc) is not bool:
        raise DatetimeSafetyError(
            "Datetime source UTC policy must be a Boolean."
        )

    validate_datetime_format(date_format)

    parsed_values = []

    original_missing_positions = []
    coerced_positions = []

    date_positions = []
    datetime_positions = []

    naive_positions = []
    aware_positions = []

    timezone_offsets = set()

    for position, observation in enumerate(source):

        try:
            parsed = parse_datetime_scalar(
                observation,
                date_format=date_format,
            )

        except DatetimeParsingError as exc:

            if errors == "raise":
                raise DatetimeParsingError(
                    f"Datetime source parsing failed "
                    f"at position {position}: {exc}"
                ) from exc

            coerced_positions.append(position)

            parsed_values.append(
                ParsedDatetimeValue(
                    kind="missing",
                    value=None,
                )
            )

            continue

        except DatetimeSafetyError as exc:

            raise DatetimeSafetyError(
                f"Datetime source safety violation "
                f"at position {position}: {exc}"
            ) from exc

        if type(parsed) is not ParsedDatetimeValue:
            raise DatetimeSafetyError(
                f"Invalid parsed source evidence "
                f"at position {position}."
            )

        if type(parsed.kind) is not str or parsed.kind not in (
            "missing",
            "date",
            "datetime",
        ):
            raise DatetimeSafetyError(
                f"Invalid parsed source classification "
                f"at position {position}."
            )

        if parsed.kind == "missing":

            if parsed.value is not None:
                raise DatetimeSafetyError(
                    f"Invalid missing source evidence "
                    f"at position {position}."
                )

            original_missing_positions.append(position)
            parsed_values.append(parsed)

            continue

        if type(parsed.value) is not pd.Timestamp:
            raise DatetimeSafetyError(
                f"Invalid source timestamp "
                f"at position {position}."
            )

        _, offset = native_datetime_epoch_nanoseconds(
            parsed.value
        )

        if parsed.kind == "date":

            if offset is not None or any((
                parsed.value.hour,
                parsed.value.minute,
                parsed.value.second,
                parsed.value.microsecond,
                parsed.value.nanosecond,
            )):
                raise DatetimeSafetyError(
                    f"Invalid date-only source evidence "
                    f"at position {position}."
                )

            date_positions.append(position)

        else:
            datetime_positions.append(position)

        if offset is None:
            naive_positions.append(position)

        else:
            aware_positions.append(position)
            timezone_offsets.add(offset)

        parsed_values.append(parsed)

    evidence = DatetimeSourceEvidence(
        column=source.name,
        source_dtype=str(source.dtype),
        date_format=date_format,
        errors=errors,
        utc=utc,
        parsed_values=tuple(parsed_values),
        original_missing_positions=tuple(
            original_missing_positions
        ),
        coerced_positions=tuple(coerced_positions),
        date_positions=tuple(date_positions),
        datetime_positions=tuple(datetime_positions),
        naive_positions=tuple(naive_positions),
        aware_positions=tuple(aware_positions),
        timezone_offsets=tuple(sorted(timezone_offsets)),
    )

    if evidence.total_count != len(source):
        raise DatetimeSafetyError(
            "Datetime source observation count was not preserved."
        )

    if evidence.non_missing_count == 0:
        raise DatetimeSafetyError(
            "Datetime source contains only missing observations."
        )

    if evidence.valid_count == 0:
        raise DatetimeSafetyError(
            "Datetime source contains no valid observations."
        )

    if (
        evidence.valid_count
        + evidence.original_missing_count
        + evidence.invalid_count
        != evidence.total_count
    ):
        raise DatetimeSafetyError(
            "Datetime source observation counts are inconsistent."
        )

    if (
        evidence.naive_count + evidence.aware_count
        != evidence.valid_count
    ):
        raise DatetimeSafetyError(
            "Datetime source timezone counts are inconsistent."
        )

    validate_datetime_timezone_compatibility(
        naive_count=evidence.naive_count,
        aware_count=evidence.aware_count,
        timezone_offsets=evidence.timezone_offsets,
        utc=utc,
    )

    return evidence


def validate_datetime_source_metadata_and_counts(
    evidence: DatetimeSourceEvidence,
    analysis: DatetimeColumnAnalysis,
    plan: DatetimeStoragePlan,
) -> None:
    """Compare conversion metadata and counts with source evidence.

    The evidence must originate from the independent source
    extraction path.

    This validator checks metadata, observation counts and
    distinct source timezone offsets. It does not establish
    positional observation identity or storage tick correctness.
    """
    if type(evidence) is not DatetimeSourceEvidence:
        raise DatetimeSafetyError(
            "Invalid independent datetime source evidence."
        )

    if type(analysis) is not DatetimeColumnAnalysis:
        raise DatetimeSafetyError(
            "Invalid datetime column analysis."
        )

    if type(plan) is not DatetimeStoragePlan:
        raise DatetimeSafetyError(
            "Invalid datetime storage plan."
        )

    analysis_metadata_fields = (
        "column",
        "source_dtype",
        "date_format",
        "errors",
        "utc",
    )

    plan_metadata_fields = (
        "column",
        "utc",
    )

    for field in analysis_metadata_fields:

        expected = getattr(evidence, field)
        actual = getattr(analysis, field)

        if (
            type(actual) is not type(expected)
            or actual != expected
        ):
            raise DatetimeSafetyError(
                f"Datetime analysis metadata mismatch: {field}."
            )

    for field in plan_metadata_fields:

        expected = getattr(evidence, field)
        actual = getattr(plan, field)

        if (
            type(actual) is not type(expected)
            or actual != expected
        ):
            raise DatetimeSafetyError(
                f"Datetime storage plan metadata mismatch: {field}."
            )

    shared_count_fields = (
        "total_count",
        "valid_count",
        "original_missing_count",
        "invalid_count",
    )

    analysis_count_fields = (
        "date_count",
        "datetime_count",
        "naive_count",
        "aware_count",
    )

    for field in shared_count_fields:

        expected = getattr(evidence, field)

        analysis_count = getattr(analysis, field)
        plan_count = getattr(plan, field)

        if (
            type(analysis_count) is not int
            or analysis_count != expected
        ):
            raise DatetimeSafetyError(
                f"Datetime analysis count mismatch: {field}."
            )

        if (
            type(plan_count) is not int
            or plan_count != expected
        ):
            raise DatetimeSafetyError(
                f"Datetime storage plan count mismatch: {field}."
            )

    for field in analysis_count_fields:

        expected = getattr(evidence, field)
        actual = getattr(analysis, field)

        if type(actual) is not int or actual != expected:
            raise DatetimeSafetyError(
                f"Datetime analysis count mismatch: {field}."
            )

    if (
        type(analysis.projected_missing_count) is not int
        or analysis.projected_missing_count
        != evidence.projected_missing_count
    ):
        raise DatetimeSafetyError(
            "Datetime analysis projected missing count mismatch."
        )

    if (
        type(plan.missing_count) is not int
        or plan.missing_count
        != evidence.projected_missing_count
    ):
        raise DatetimeSafetyError(
            "Datetime storage plan missing count mismatch."
        )

    positional_count_checks = (
        (
            analysis.parsed_values,
            evidence.total_count,
            "Datetime analysis parsed values count mismatch.",
        ),
        (
            analysis.coerced_positions,
            evidence.invalid_count,
            "Datetime analysis coerced positions count mismatch.",
        ),
        (
            plan.coerced_positions,
            evidence.invalid_count,
            "Datetime storage plan coerced positions count mismatch.",
        ),
        (
            plan.missing_positions,
            evidence.projected_missing_count,
            "Datetime storage plan missing count mismatch.",
        ),
    )

    for container, expected_count, message in positional_count_checks:

        if (
            type(container) is not tuple
            or len(container) != expected_count
        ):
            raise DatetimeSafetyError(message)

    if (
        type(analysis.timezone_offsets) is not tuple
        or any(
            type(offset) is not int
            for offset in analysis.timezone_offsets
        )
        or analysis.timezone_offsets
        != evidence.timezone_offsets
    ):
        raise DatetimeSafetyError(
            "Datetime analysis source timezone offsets mismatch."
        )


def validate_datetime_source_positions(
    evidence: DatetimeSourceEvidence,
    analysis: DatetimeColumnAnalysis,
    plan: DatetimeStoragePlan,
) -> None:
    """Verify missing and coercion origins against source evidence.

    Validate independently extracted positional evidence before
    comparing it with the primary analysis and storage plan.

    This function does not reparse source observations or verify
    timestamp values and mathematical storage tick correctness.
    """

    if type(evidence) is not DatetimeSourceEvidence:
        raise DatetimeSafetyError(
            "Invalid independent datetime source evidence."
        )

    if type(evidence.parsed_values) is not tuple:
        raise DatetimeSafetyError(
            "Source parsed datetime observations must be a tuple."
        )

    total_count = len(evidence.parsed_values)

    validate_datetime_count(
        "Source observation count",
        total_count,
        positive=True,
    )

    source_position_groups = (
        (
            "Source originally missing positions",
            evidence.original_missing_positions,
        ),
        (
            "Source coerced positions",
            evidence.coerced_positions,
        ),
    )

    for name, positions in source_position_groups:

        if type(positions) is not tuple:
            raise DatetimeSafetyError(
                f"{name} must be a tuple."
            )

        validate_datetime_positions(
            name,
            positions,
            total_count=total_count,
            expected_count=len(positions),
        )

    original_missing = set(
        evidence.original_missing_positions
    )

    coerced = set(
        evidence.coerced_positions
    )

    if not original_missing.isdisjoint(coerced):
        raise DatetimeSafetyError(
            "Source original missing and coerced positions overlap."
        )

    expected_missing = original_missing | coerced

    observed_missing_positions = []

    for position, parsed in enumerate(
        evidence.parsed_values
    ):

        if type(parsed) is not ParsedDatetimeValue:
            raise DatetimeSafetyError(
                f"Invalid source parsed observation "
                f"at position {position}."
            )

        if (
            type(parsed.kind) is not str
            or parsed.kind not in (
                "missing",
                "date",
                "datetime",
            )
        ):
            raise DatetimeSafetyError(
                f"Invalid source parsed observation kind "
                f"at position {position}."
            )

        if parsed.kind == "missing":

            if parsed.value is not None:
                raise DatetimeSafetyError(
                    f"Source missing observation contains "
                    f"a value at position {position}."
                )

            observed_missing_positions.append(position)

        elif type(parsed.value) is not pd.Timestamp:
            raise DatetimeSafetyError(
                f"Source valid observation must contain "
                f"a Timestamp at position {position}."
            )

    if set(observed_missing_positions) != expected_missing:
        raise DatetimeSafetyError(
            "Source parsed missing position evidence mismatch."
        )

    source_missing_positions = tuple(
        observed_missing_positions
    )

    validate_datetime_source_metadata_and_counts(
        evidence,
        analysis,
        plan,
    )

    validate_datetime_plan_positions(
        analysis,
        plan,
    )

    if plan.missing_positions != source_missing_positions:
        raise DatetimeSafetyError(
            "Datetime source missing position identity mismatch."
        )

    if analysis.coerced_positions != evidence.coerced_positions:
        raise DatetimeSafetyError(
            "Datetime analysis source coercion origin mismatch."
        )

    # The structural validator has already established that
    # analysis and plan coercion positions are identical.

    planned_coerced = set(
        plan.coerced_positions
    )

    planned_original_missing = tuple(
        position
        for position in plan.missing_positions
        if position not in planned_coerced
    )

    if (
        planned_original_missing
        != evidence.original_missing_positions
    ):
        raise DatetimeSafetyError(
            "Datetime source original missing origin mismatch."
        )


def extract_datetime_observation_identity(
    parsed: object,
) -> tuple[DatetimeKind, int | None, int | None]:
    """Return the exact semantic identity of a parsed observation.

    Identity consists of the observation kind, exact epoch
    nanoseconds and original UTC offset in minutes.

    Lossless differences in internal timestamp resolution
    do not affect identity.

    Raises:
        DatetimeSafetyError: If the observation or its
            datetime evidence violates the identity contract.
    """

    if type(parsed) is not ParsedDatetimeValue:
        raise DatetimeSafetyError(
            "Invalid parsed observation."
        )

    kind = parsed.kind

    if (
        type(kind) is not str
        or kind not in ("missing", "date", "datetime")
    ):
        raise DatetimeSafetyError(
            "Invalid observation kind."
        )

    value = parsed.value

    if kind == "missing":

        if value is not None:
            raise DatetimeSafetyError(
                "Missing observation contains a value."
            )

        return ("missing", None, None)

    if type(value) is not pd.Timestamp:
        raise DatetimeSafetyError(
            "Valid observation requires a Timestamp."
        )

    epoch, offset = native_datetime_epoch_nanoseconds(
        value
    )

    if type(epoch) is not int:
        raise DatetimeSafetyError(
            "Invalid epoch evidence."
        )

    if offset is not None:

        if (
            type(offset) is not int
            or not -1440 < offset < 1440
        ):
            raise DatetimeSafetyError(
                "Invalid timezone offset evidence."
            )

    if kind == "date":

        if offset is not None:
            raise DatetimeSafetyError(
                "Date-only observation cannot be timezone-aware."
            )

        if epoch % 86_400_000_000_000 != 0:
            raise DatetimeSafetyError(
                "Date-only observation must represent midnight."
            )

    return (
        kind,
        epoch,
        offset,
    )


def _validate_datetime_observation_identity_result(
    identity: object,
    parsed: ParsedDatetimeValue,
) -> None:
    """Validate extracted identity evidence before comparison.

    Identity agreement alone is insufficient because malformed
    values may compare equally to valid native Python values.
    """

    if type(identity) is not tuple or len(identity) != 3:
        raise DatetimeSafetyError(
            "Invalid datetime observation identity result."
        )

    kind, epoch, original_offset = identity

    if type(kind) is not str or kind not in (
        "missing",
        "date",
        "datetime",
    ):
        raise DatetimeSafetyError(
            "Invalid datetime observation identity kind."
        )

    if kind != parsed.kind:
        raise DatetimeSafetyError(
            "Datetime observation identity kind mismatch."
        )

    if original_offset is not None:
        if type(original_offset) is not int:
            raise DatetimeSafetyError(
                "Invalid datetime observation identity offset type."
            )

        if not -1440 < original_offset < 1440:
            raise DatetimeSafetyError(
                "Invalid datetime observation identity offset range."
            )

    if kind == "missing":
        if (
            parsed.value is not None
            or epoch is not None
            or original_offset is not None
        ):
            raise DatetimeSafetyError(
                "Invalid missing datetime observation identity."
            )

        return

    if type(epoch) is not int:
        raise DatetimeSafetyError(
            "Invalid datetime observation identity epoch type."
        )

    validate_epoch_nanoseconds(epoch)

    if type(parsed.value) is not pd.Timestamp:
        raise DatetimeSafetyError(
            "Invalid datetime observation timestamp."
        )

    reference_offset = validate_native_timezone(
        parsed.value
    )

    if reference_offset is not None:
        if (
            type(reference_offset) is not int
            or not -1440 < reference_offset < 1440
        ):
            raise DatetimeSafetyError(
                "Invalid reference datetime timezone offset."
            )

    if original_offset != reference_offset:
        raise DatetimeSafetyError(
            "Datetime observation identity offset mismatch."
        )

    if kind == "date":
        if (
            original_offset is not None
            or epoch % 86_400_000_000_000 != 0
        ):
            raise DatetimeSafetyError(
                "Invalid date-only datetime observation identity."
            )

    # Reconstruct the reference epoch independently using
    # exact calendar arithmetic rather than the identity
    # extraction dependency or floating-point timestamps.
    timestamp = parsed.value

    days_since_epoch = (
        timestamp.toordinal() - 719163
    )

    seconds_since_midnight = (
        timestamp.hour * 3600
        + timestamp.minute * 60
        + timestamp.second
    )

    wall_epoch = (
        (
            days_since_epoch * 86400
            + seconds_since_midnight
        ) * 1_000_000_000
        + timestamp.microsecond * 1000
        + timestamp.nanosecond
    )

    reference_offset_ns = (
        0
        if reference_offset is None
        else reference_offset * 60 * 1_000_000_000
    )

    reference_epoch = wall_epoch - reference_offset_ns

    if epoch != reference_epoch:
        raise DatetimeSafetyError(
            "Datetime observation identity epoch mismatch."
        )


def validate_datetime_source_observations(
    evidence: DatetimeSourceEvidence,
    analysis: DatetimeColumnAnalysis,
    plan: DatetimeStoragePlan,
) -> None:
    """Verify parsed observations against independent source evidence.

    Observations are compared positionally using their exact
    semantic kind, epoch nanoseconds and original UTC offset.

    The function does not reparse source data, modify supplied
    evidence or require identical internal timestamp resolutions.

    Raises:
        DatetimeSafetyError: If observation evidence is invalid
            or any positional identity comparison fails.
    """

    if type(evidence) is not DatetimeSourceEvidence:
        raise DatetimeSafetyError(
            "Invalid independent datetime source evidence."
        )

    if type(analysis) is not DatetimeColumnAnalysis:
        raise DatetimeSafetyError(
            "Invalid datetime column analysis."
        )

    if type(plan) is not DatetimeStoragePlan:
        raise DatetimeSafetyError(
            "Invalid datetime storage plan."
        )

    expected_values = evidence.parsed_values
    actual_values = analysis.parsed_values

    if type(expected_values) is not tuple:
        raise DatetimeSafetyError(
            "Source parsed observations must be a tuple."
        )

    if type(actual_values) is not tuple:
        raise DatetimeSafetyError(
            "Analysis parsed observations must be a tuple."
        )

    if len(expected_values) != len(actual_values):
        raise DatetimeSafetyError(
            "Parsed observation count mismatch."
        )

    validate_datetime_source_positions(
        evidence,
        analysis,
        plan,
    )

    for position, (expected, actual) in enumerate(
        zip(
            expected_values,
            actual_values,
            strict=True,
        )
    ):

        try:

            expected_identity = (
                extract_datetime_observation_identity(
                    expected
                )
            )
            _validate_datetime_observation_identity_result(expected_identity, expected)

        except DatetimeSafetyError as exc:

            raise DatetimeSafetyError(
                "Invalid source observation identity "
                f"at position {position}: {exc}"
            ) from exc

        try:

            actual_identity = (
                extract_datetime_observation_identity(
                    actual
                )
            )
            _validate_datetime_observation_identity_result(actual_identity, actual)

        except DatetimeSafetyError as exc:

            raise DatetimeSafetyError(
                "Invalid analysis observation identity "
                f"at position {position}: {exc}"
            ) from exc

        if expected_identity[0] != actual_identity[0]:
            raise DatetimeSafetyError(
                "Observation semantic kind mismatch "
                f"at position {position}."
            )

        if expected_identity[1] != actual_identity[1]:
            raise DatetimeSafetyError(
                "Observation epoch nanoseconds mismatch "
                f"at position {position}."
            )

        if expected_identity[2] != actual_identity[2]:
            raise DatetimeSafetyError(
                "Observation timezone offset mismatch "
                f"at position {position}."
            )

def validate_datetime_source_storage_ticks(
    evidence: DatetimeSourceEvidence,
    analysis: DatetimeColumnAnalysis,
    plan: DatetimeStoragePlan,
) -> None:
    """Verify storage ticks against independent source observations.

    Every valid storage tick must represent the exact epoch
    nanoseconds of its corresponding source observation.

    Missing and coerced observations must use the reserved
    NaT sentinel.

    Storage ticks represent absolute epoch nanoseconds.
    The target timezone offset affects local wall-clock
    evidence but must not alter the absolute epoch.

    This validator does not establish whether the selected
    storage resolution is optimal or whether the target
    timezone satisfies the requested conversion policy.

    Evidence must originate from the independent source
    extraction path.

    The supplied evidence, analysis and storage plan are
    treated as read-only and are never regenerated.

    Raises:
        DatetimeSafetyError: If source and storage evidence
            violate the exact storage contract.
    """

    if type(evidence) is not DatetimeSourceEvidence:
        raise DatetimeSafetyError(
            "Invalid independent datetime source evidence."
        )

    if type(analysis) is not DatetimeColumnAnalysis:
        raise DatetimeSafetyError(
            "Invalid datetime column analysis."
        )

    if type(plan) is not DatetimeStoragePlan:
        raise DatetimeSafetyError(
            "Invalid datetime storage plan."
        )

    validate_datetime_plan_structure(
        analysis,
        plan,
    )

    validate_datetime_source_metadata_and_counts(
        evidence,
        analysis,
        plan,
    )

    validate_datetime_source_positions(
        evidence,
        analysis,
        plan,
    )

    validate_datetime_source_observations(
        evidence,
        analysis,
        plan,
    )

    unit = plan.target_unit
    target_offset = plan.timezone_offset_minutes



    factor = validate_datetime_storage_context(
        unit,
        target_offset,
    )

    if type(factor) is not int or factor <= 0:
        raise DatetimeSafetyError(
            "Invalid datetime storage factor evidence."
        )

    reference_factor = validate_storage_unit(unit)

    if (
        type(reference_factor) is not int
        or reference_factor <= 0
        or factor != reference_factor
    ):
        raise DatetimeSafetyError(
            "Invalid datetime storage factor evidence."
        )




    source_values = evidence.parsed_values
    storage_ticks = plan.storage_ticks

    if type(source_values) is not tuple:
        raise DatetimeSafetyError(
            "Independent datetime observations must be a tuple."
        )

    if type(storage_ticks) is not tuple:
        raise DatetimeSafetyError(
            "Datetime storage ticks must be a tuple."
        )

    if (
        len(source_values) != evidence.total_count
        or len(storage_ticks) != evidence.total_count
    ):
        raise DatetimeSafetyError(
            "Source and storage observation count mismatch."
        )

    offset_ns = (
        0
        if target_offset is None
        else target_offset * 60 * 1_000_000_000
    )

    for position, (parsed, recorded_tick) in enumerate(
        zip(
            source_values,
            storage_ticks,
            strict=True,
        )
    ):

        identity_result = extract_datetime_observation_identity(
            parsed
        )

        if (
            type(identity_result) is not tuple
            or len(identity_result) != 3
        ):
            raise DatetimeSafetyError(
                "Invalid datetime observation identity result "
                f"at position {position}."
            )

        kind, expected_epoch, original_offset = identity_result

        if (
            type(kind) is not str
            or kind not in ("missing", "date", "datetime")
        ):
            raise DatetimeSafetyError(
                "Invalid datetime observation identity kind "
                f"at position {position}."
            )

        if kind != parsed.kind:
            raise DatetimeSafetyError(
                "Datetime observation identity kind mismatch "
                f"at position {position}."
            )

        if (
            original_offset is not None
            and type(original_offset) is not int
        ):
            raise DatetimeSafetyError(
                "Invalid datetime observation identity offset type "
                f"at position {position}."
            )

        if (
            original_offset is not None
            and not -1440 < original_offset < 1440
        ):
            raise DatetimeSafetyError(
                "Invalid datetime observation identity offset range "
                f"at position {position}."
            )

        expected_original_offset = None

        if kind != "missing":
            source_offset_delta = parsed.value.utcoffset()

            if source_offset_delta is not None:
                offset_microseconds = (
                    (
                        source_offset_delta.days * 86400
                        + source_offset_delta.seconds
                    ) * 1_000_000
                    + source_offset_delta.microseconds
                )

                expected_original_offset, remainder = divmod(
                    offset_microseconds,
                    60_000_000,
                )

                if (
                    remainder != 0
                    or not -1440 < expected_original_offset < 1440
                ):
                    raise DatetimeSafetyError(
                        "Invalid original source timezone offset "
                        f"at position {position}."
                    )

        if original_offset != expected_original_offset:
            raise DatetimeSafetyError(
                "Datetime observation identity offset mismatch "
                f"at position {position}."
            )

        is_missing = kind == "missing"

        validate_datetime_tick_structure(
            recorded_tick,
            is_missing=is_missing,
        )

        if is_missing:

            if (
                expected_epoch is not None
                or recorded_tick != DATETIME_NAT_TICK
            ):
                raise DatetimeSafetyError(
                    "Invalid missing source storage evidence "
                    f"at position {position}."
                )

        else:

            if kind not in ("date", "datetime"):
                raise DatetimeSafetyError(
                    "Invalid source observation kind "
                    f"at position {position}."
                )

            if type(expected_epoch) is not int:
                raise DatetimeSafetyError(
                    "Invalid source epoch evidence "
                    f"at position {position}."
                )

            if (
                kind == "date"
                and expected_epoch % 86_400_000_000_000 != 0
            ):
                raise DatetimeSafetyError(
                    "Invalid date-only source epoch midnight alignment "
                    f"at position {position}."
                )

            expected_tick = calculate_exact_storage_ticks(
                expected_epoch,
                unit,
            )

            if expected_tick is None:
                raise DatetimeSafetyError(
                    "Source epoch is not exactly representable "
                    f"at position {position}."
                )

            if (
                type(expected_tick) is not int
                or not DATETIME_MIN_VALID_TICK
                <= expected_tick
                <= DATETIME_MAX_VALID_TICK
                or expected_tick * factor != expected_epoch
            ):
                raise DatetimeSafetyError(
                    "Invalid calculated source storage tick "
                    f"at position {position}."
                )

            if recorded_tick != expected_tick:
                raise DatetimeSafetyError(
                    "Source storage tick mismatch "
                    f"at position {position}."
                )


        verification_result = validate_datetime_storage_tick(
            recorded_tick,
            unit=unit,
            timezone_offset_minutes=target_offset,
            is_missing=is_missing,
        )

        if (
            type(verification_result) is not tuple
            or len(verification_result) != 2
        ):
            raise DatetimeSafetyError(
                "Invalid datetime storage verification result "
                f"at position {position}."
            )

        verified_epoch, verified_wall = verification_result


        if is_missing:

            if (
                verified_epoch is not None
                or verified_wall is not None
            ):
                raise DatetimeSafetyError(
                    "Invalid verified missing storage evidence "
                    f"at position {position}."
                )

            continue

        if (
            type(verified_epoch) is not int
            or type(verified_wall) is not int
        ):
            raise DatetimeSafetyError(
                "Invalid verified source storage evidence "
                f"at position {position}."
            )

        if verified_epoch != expected_epoch:
            raise DatetimeSafetyError(
                "Source storage epoch mismatch "
                f"at position {position}."
            )

        if verified_wall != expected_epoch + offset_ns:
            raise DatetimeSafetyError(
                "Source storage wall-clock mismatch "
                f"at position {position}."
            )


def validate_datetime_source_storage_policy(
    evidence: DatetimeSourceEvidence,
    analysis: DatetimeColumnAnalysis,
    plan: DatetimeStoragePlan,
) -> None:
    """Verify the requested timezone and coarsest exact resolution.

    Independent source observations are authoritative.

    This validator also independently compares recorded storage
    ticks against calendar-derived epoch evidence.

    Inputs are treated as read-only.
    """

    validate_datetime_source_storage_ticks(
        evidence,
        analysis,
        plan,
    )

    # Independent reference constants deliberately avoid
    # the planner's storage-unit selection dependencies.
    reference_factors = (
        ("s", 1_000_000_000),
        ("ms", 1_000_000),
        ("us", 1_000),
        ("ns", 1),
    )

    min_tick = -(2 ** 63) + 1
    max_tick = 2 ** 63 - 1
    nat_tick = -(2 ** 63)

    candidates = {
        unit
        for unit, _ in reference_factors
    }

    valid_count = 0
    naive_count = 0
    aware_count = 0
    observed_offsets = set()

    selected_factor = next(
        (
            factor
            for unit, factor in reference_factors
            if unit == plan.target_unit
        ),
        None,
    )

    if selected_factor is None:
        raise DatetimeSafetyError(
            "Invalid source storage policy unit."
        )

    for position, (parsed, recorded_tick) in enumerate(
        zip(
            evidence.parsed_values,
            plan.storage_ticks,
            strict=True,
        )
    ):
        if parsed.kind == "missing":
            if recorded_tick != nat_tick:
                raise DatetimeSafetyError(
                    "Invalid source policy missing tick "
                    f"at position {position}."
                )

            continue

        timestamp = parsed.value

        if type(timestamp) is not pd.Timestamp:
            raise DatetimeSafetyError(
                "Invalid source policy timestamp "
                f"at position {position}."
            )

        offset_delta = timestamp.utcoffset()

        if offset_delta is None:
            naive_count += 1
            offset_minutes = None

        else:
            offset_microseconds = (
                (
                    offset_delta.days * 86400
                    + offset_delta.seconds
                ) * 1_000_000
                + offset_delta.microseconds
            )

            offset_minutes, remainder = divmod(
                offset_microseconds,
                60_000_000,
            )

            if (
                remainder != 0
                or not -1440 < offset_minutes < 1440
            ):
                raise DatetimeSafetyError(
                    "Invalid source policy timezone offset "
                    f"at position {position}."
                )

            aware_count += 1
            observed_offsets.add(offset_minutes)

        valid_count += 1

        # Derive the epoch directly from calendar components.
        # No floating-point timestamp conversion is used.
        wall_epoch = (
            (
                (timestamp.toordinal() - 719163) * 86400
                + timestamp.hour * 3600
                + timestamp.minute * 60
                + timestamp.second
            ) * 1_000_000_000
            + timestamp.microsecond * 1000
            + timestamp.nanosecond
        )

        offset_ns = (
            0
            if offset_minutes is None
            else offset_minutes * 60 * 1_000_000_000
        )

        epoch = wall_epoch - offset_ns

        # Independently verify the selected storage tick.
        reference_tick, remainder = divmod(
            epoch,
            selected_factor,
        )

        if (
            remainder != 0
            or not min_tick <= reference_tick <= max_tick
            or type(recorded_tick) is not int
            or recorded_tick != reference_tick
        ):
            raise DatetimeSafetyError(
                "Independent source policy tick mismatch "
                f"at position {position}."
            )

        feasible_units = set()

        for unit, factor in reference_factors:
            tick, remainder = divmod(
                epoch,
                factor,
            )

            if (
                remainder == 0
                and min_tick <= tick <= max_tick
            ):
                feasible_units.add(unit)

        candidates.intersection_update(
            feasible_units
        )

    if valid_count == 0:
        raise DatetimeSafetyError(
            "No valid source storage policy observations."
        )

    if (
        valid_count != evidence.valid_count
        or naive_count != evidence.naive_count
        or aware_count != evidence.aware_count
        or tuple(sorted(observed_offsets))
        != evidence.timezone_offsets
    ):
        raise DatetimeSafetyError(
            "Independent source timezone evidence mismatch."
        )

    if naive_count and aware_count:
        raise DatetimeSafetyError(
            "Mixed naive and aware source observations."
        )

    if type(evidence.utc) is not bool:
        raise DatetimeSafetyError(
            "Invalid source UTC policy."
        )

    if naive_count:
        if evidence.utc:
            raise DatetimeSafetyError(
                "UTC normalization requires aware observations."
            )

        expected_offset = None

    elif evidence.utc:
        expected_offset = 0

    else:
        if len(observed_offsets) != 1:
            raise DatetimeSafetyError(
                "Mixed source offsets require UTC normalization."
            )

        expected_offset = next(
            iter(observed_offsets)
        )

    if plan.timezone_offset_minutes != expected_offset:
        raise DatetimeSafetyError(
            "Source storage timezone policy mismatch."
        )

    expected_unit = next(
        (
            unit
            for unit, _ in reference_factors
            if unit in candidates
        ),
        None,
    )

    if expected_unit is None:
        raise DatetimeSafetyError(
            "No exact common source storage resolution."
        )

    if plan.target_unit != expected_unit:
        raise DatetimeSafetyError(
            "Source storage resolution policy mismatch."
        )


def build_verified_datetime_plan(
    df: pd.DataFrame,
    column: str,
    *,
    date_format: str | None = None,
    errors: DatetimeErrorPolicy = "raise",
    utc: bool = False,
) -> tuple[
    DatetimeColumnAnalysis,
    DatetimeStoragePlan,
]:
    """Build and independently verify a datetime storage plan.

    The original DataFrame remains authoritative.
    No converted data is materialized by this function.
    """

    analysis = analyze_datetime_column(
        df,
        column,
        date_format=date_format,
        errors=errors,
        utc=utc,
    )

    plan = build_datetime_storage_plan(
        analysis
    )

    source = validate_datetime_source_contract(
        df,
        analysis,
        plan,
        column=column,
        date_format=date_format,
        errors=errors,
        utc=utc,
    )

    evidence = (
        extract_independent_datetime_source_evidence(
            source,
            date_format=date_format,
            errors=errors,
            utc=utc,
        )
    )

    validate_datetime_source_storage_policy(
        evidence,
        analysis,
        plan,
    )

    return analysis, plan


def validate_materialized_datetime_series(
    source: pd.Series,
    converted: pd.Series,
    analysis: DatetimeColumnAnalysis,
    plan: DatetimeStoragePlan,
) -> None:
    """Verify the materialized datetime representation.

    This validates output integrity against an independently
    verified storage plan. It does not establish source
    provenance on its own.
    """

    import numpy as np

    if type(source) is not pd.Series:
        raise DatetimeSafetyError(
            "Invalid source datetime Series."
        )

    if type(converted) is not pd.Series:
        raise DatetimeSafetyError(
            "Invalid materialized datetime Series."
        )

    validate_datetime_plan_structure(
        analysis,
        plan,
    )

    if (
        len(source) != plan.total_count
        or len(converted) != plan.total_count
    ):
        raise DatetimeSafetyError(
            "Materialized datetime observation count mismatch."
        )

    if (
        type(source.name) is not str
        or source.name != plan.column
        or type(converted.name) is not str
        or converted.name != source.name
    ):
        raise DatetimeSafetyError(
            "Materialized datetime column name mismatch."
        )

    if str(source.dtype) != analysis.source_dtype:
        raise DatetimeSafetyError(
            "Materialized datetime source dtype mismatch."
        )

    try:
        pd.testing.assert_index_equal(
            converted.index,
            source.index,
            exact=True,
            check_names=True,
            check_exact=True,
        )

    except AssertionError as exc:
        raise DatetimeSafetyError(
            "Materialized datetime index mismatch."
        ) from exc

    if str(converted.dtype) != plan.target_dtype:
        raise DatetimeSafetyError(
            "Materialized datetime dtype mismatch."
        )

    array = converted.array

    if type(array) is not pd.arrays.DatetimeArray:
        raise DatetimeSafetyError(
            "Invalid materialized datetime array."
        )

    raw_ticks = array.asi8

    if (
        type(raw_ticks) is not np.ndarray
        or raw_ticks.ndim != 1
        or raw_ticks.dtype != np.dtype("int64")
        or len(raw_ticks) != plan.total_count
    ):
        raise DatetimeSafetyError(
            "Invalid materialized datetime tick array."
        )

    actual_ticks = tuple(
        int(tick)
        for tick in raw_ticks
    )

    if actual_ticks != plan.storage_ticks:
        raise DatetimeSafetyError(
            "Materialized datetime storage tick mismatch."
        )

    actual_missing_positions = tuple(
        position
        for position, missing in enumerate(
            converted.isna().to_numpy()
        )
        if missing
    )

    if (
        actual_missing_positions
        != plan.missing_positions
    ):
        raise DatetimeSafetyError(
            "Materialized datetime missing positions mismatch."
        )

    missing_positions = set(
        plan.missing_positions
    )

    for position, tick in enumerate(
        plan.storage_ticks
    ):
        validate_datetime_round_trip(
            converted.iloc[position],
            tick=tick,
            unit=plan.target_unit,
            timezone_offset_minutes=(
                plan.timezone_offset_minutes
            ),
            is_missing=(
                position in missing_positions
            ),
        )


def materialize_datetime_series(
    source: pd.Series,
    analysis: DatetimeColumnAnalysis,
    plan: DatetimeStoragePlan,
) -> pd.Series:
    """Materialize a datetime Series from verified storage ticks.

    The caller must independently verify source provenance
    and storage policy before invoking this function.

    The source Series is treated as read-only.
    """

    import numpy as np

    if type(source) is not pd.Series:
        raise DatetimeSafetyError(
            "Invalid source datetime Series."
        )

    validate_datetime_plan_structure(
        analysis,
        plan,
    )

    if len(source) != plan.total_count:
        raise DatetimeSafetyError(
            "Source datetime observation count mismatch."
        )

    if (
        type(source.name) is not str
        or source.name != plan.column
    ):
        raise DatetimeSafetyError(
            "Source datetime column name mismatch."
        )

    if str(source.dtype) != analysis.source_dtype:
        raise DatetimeSafetyError(
            "Source datetime dtype mismatch."
        )

    unit = plan.target_unit
    offset = plan.timezone_offset_minutes

    validate_datetime_storage_context(
        unit,
        offset,
    )

    # Validate every tick before constructing the array.
    missing_positions = set(
        plan.missing_positions
    )

    for position, tick in enumerate(
        plan.storage_ticks
    ):
        validate_datetime_storage_tick(
            tick,
            unit=unit,
            timezone_offset_minutes=offset,
            is_missing=(
                position in missing_positions
            ),
        )

    try:
        raw_ticks = np.array(
            plan.storage_ticks,
            dtype=np.int64,
        )

        raw_datetime = raw_ticks.view(
            f"datetime64[{unit}]"
        )

        if offset is None:
            array = pd.array(
                raw_datetime,
                dtype=f"datetime64[{unit}]",
            )

        else:
            target_timezone = timezone(
                timedelta(minutes=offset)
            )

            array = (
                pd.DatetimeIndex(raw_datetime)
                .tz_localize(timezone.utc)
                .tz_convert(target_timezone)
                .array
            )

        converted = pd.Series(
            array,
            index=source.index.copy(deep=True),
            name=source.name,
            copy=True,
        )

    except (
        TypeError,
        ValueError,
        OverflowError,
        RuntimeWarning,
    ) as exc:
        raise DatetimeSafetyError(
            "Unable to materialize the datetime Series."
        ) from exc

    validate_materialized_datetime_series(
        source,
        converted,
        analysis,
        plan,
    )

    return converted


def validate_datetime_operation(
    df: pd.DataFrame,
    operation: object,
):
    """Validate the public datetime conversion request."""

    from app.schemas.cleaning import ConvertDatetimeOperation

    if type(operation) is not ConvertDatetimeOperation:
        raise DatetimeSafetyError(
            "Invalid datetime conversion operation."
        )

    if type(df) is not pd.DataFrame:
        raise DatetimeSafetyError(
            "Invalid datetime source DataFrame."
        )

    if (
        type(operation.operation) is not str
        or operation.operation != "convert_datetime"
    ):
        raise DatetimeSafetyError(
            "Invalid datetime operation discriminator."
        )

    # Revalidate the actual fields rather than relying
    # exclusively on prior Pydantic construction.
    validate_datetime_column(
        df,
        operation.column,
        date_format=operation.date_format,
        errors=operation.errors,
        utc=operation.utc,
    )

    return operation


def validate_datetime_dataframe_integrity(
    source: pd.DataFrame,
    converted: pd.DataFrame,
    column: str,
    analysis: DatetimeColumnAnalysis,
    plan: DatetimeStoragePlan,
) -> None:
    """Verify complete DataFrame integration integrity."""

    if type(source) is not pd.DataFrame:
        raise DatetimeSafetyError(
            "Invalid source datetime DataFrame."
        )

    if type(converted) is not pd.DataFrame:
        raise DatetimeSafetyError(
            "Invalid converted datetime DataFrame."
        )

    if source is converted:
        raise DatetimeSafetyError(
            "Converted DataFrame aliases the source."
        )

    validate_datetime_plan_structure(
        analysis,
        plan,
    )

    if (
        type(column) is not str
        or column != analysis.column
        or column != plan.column
    ):
        raise DatetimeSafetyError(
            "Datetime DataFrame target column mismatch."
        )

    if source.shape != converted.shape:
        raise DatetimeSafetyError(
            "Datetime DataFrame shape mismatch."
        )

    try:
        pd.testing.assert_index_equal(
            source.index,
            converted.index,
            exact=True,
            check_names=True,
            check_exact=True,
        )

        pd.testing.assert_index_equal(
            source.columns,
            converted.columns,
            exact=True,
            check_names=True,
            check_exact=True,
        )

    except AssertionError as exc:
        raise DatetimeSafetyError(
            "Datetime DataFrame axis integrity mismatch."
        ) from exc

    target_positions = [
        position
        for position, label in enumerate(source.columns)
        if type(label) is str and label == column
    ]

    if len(target_positions) != 1:
        raise DatetimeSafetyError(
            "Datetime target column must be unique."
        )

    target_position = target_positions[0]

    unaffected_positions = [
        position
        for position in range(source.shape[1])
        if position != target_position
    ]

    try:
        pd.testing.assert_frame_equal(
            source.iloc[:, unaffected_positions],
            converted.iloc[:, unaffected_positions],
            check_dtype=True,
            check_exact=True,
            check_index_type=True,
            check_column_type=True,
            check_names=True,
            check_like=False,
        )

    except AssertionError as exc:
        raise DatetimeSafetyError(
            "Unaffected DataFrame columns were modified."
        ) from exc

    validate_materialized_datetime_series(
        source.iloc[:, target_position],
        converted.iloc[:, target_position],
        analysis,
        plan,
    )


def convert_datetime_column(
    df: pd.DataFrame,
    operation: object,
) -> tuple[
    pd.DataFrame,
    DatetimeColumnAnalysis,
    DatetimeStoragePlan,
]:
    """Safely convert one column without mutating its source.

    Returns:
        Converted DataFrame, datetime analysis and storage plan.

    Conversion results are returned only after independent
    source, storage and final output verification.
    """

    validated = validate_datetime_operation(
        df,
        operation,
    )

    column = validated.column

    snapshot = df.copy(deep=True)

    analysis, plan = build_verified_datetime_plan(
        snapshot,
        column,
        date_format=validated.date_format,
        errors=validated.errors,
        utc=validated.utc,
    )

    source = snapshot[column]

    converted_series = materialize_datetime_series(
        source,
        analysis,
        plan,
    )

    try:
        converted = snapshot.copy(deep=True)

        # Assign the ExtensionArray positionally rather
        # than aligning Series labels.
        converted[column] = converted_series.array.copy()

    except (
        TypeError,
        ValueError,
        OverflowError,
        RuntimeWarning,
    ) as exc:
        raise DatetimeSafetyError(
            "Unable to integrate the converted datetime column."
        ) from exc

    validate_datetime_dataframe_integrity(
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
        raise DatetimeSafetyError(
            "Original source DataFrame was modified."
        ) from exc

    return converted, analysis, plan
