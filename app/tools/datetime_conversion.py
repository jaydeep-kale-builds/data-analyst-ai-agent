"""Strict, lossless datetime conversion utilities."""

from __future__ import annotations

import re

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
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
