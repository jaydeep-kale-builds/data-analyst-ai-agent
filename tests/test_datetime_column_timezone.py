"""Permanent timezone and epoch integrity tests."""

from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from app.tools.datetime_conversion import (
    DatetimeSafetyError,
    analyze_datetime_column,
    native_datetime_epoch_nanoseconds,
)


def make_dataframe(values):
    """Preserve scalar types and duplicate index labels."""

    df = pd.DataFrame({
        "Date": pd.Series(values, dtype=object),
        "Sales": list(range(len(values))),
    })

    df.index = [
        position // 2
        for position in range(len(df))
    ]

    return df


def assert_timezone_evidence(
    result,
    *,
    offsets,
    naive_count,
    aware_count,
    missing_count=0,
    coerced_positions=(),
):
    """Verify timezone and observation conservation."""

    assert result.timezone_offsets == offsets

    assert result.naive_count == naive_count
    assert result.aware_count == aware_count

    assert result.original_missing_count == missing_count

    assert result.coerced_positions == coerced_positions

    assert result.invalid_count == len(coerced_positions)

    assert result.valid_count == (
        naive_count + aware_count
    )

    assert result.projected_missing_count == (
        missing_count + len(coerced_positions)
    )

    assert result.total_count == (
        result.valid_count
        + missing_count
        + len(coerced_positions)
    )

    assert len(result.parsed_values) == result.total_count

    observed_offsets = set()
    observed_naive = 0
    observed_aware = 0
    observed_missing = 0

    for parsed in result.parsed_values:

        if parsed.kind == "missing":
            assert parsed.value is None
            observed_missing += 1
            continue

        _, offset = native_datetime_epoch_nanoseconds(
            parsed.value
        )

        if offset is None:
            observed_naive += 1
        else:
            observed_aware += 1
            observed_offsets.add(offset)

    assert tuple(sorted(observed_offsets)) == offsets

    assert observed_naive == naive_count
    assert observed_aware == aware_count

    assert observed_missing == (
        result.projected_missing_count
    )


# ==========================================================
# GROUP 1: TIMEZONE POLICY MATRIX
# ==========================================================


@pytest.mark.parametrize(
    "values,offsets,allow_false,allow_true",
    [
        (
            ["2026-12-01", "2026-12-02"],
            (),
            True,
            False,
        ),
        (
            [
                "2026-12-01T10:30:00",
                "2026-12-02T11:45:00",
            ],
            (),
            True,
            False,
        ),
        (
            [
                "2026-12-01T10:30:00Z",
                "2026-12-02T10:30:00+00:00",
            ],
            (0,),
            True,
            True,
        ),
        (
            [
                "2026-12-01T10:30:00+05:30",
                "2026-12-02T10:30:00+05:30",
            ],
            (330,),
            True,
            True,
        ),
        (
            [
                "2026-12-01T10:30:00-04:00",
                "2026-12-02T10:30:00-04:00",
            ],
            (-240,),
            True,
            True,
        ),
        (
            [
                "2026-12-01T10:30:00+05:30",
                "2026-12-02T10:30:00+05:45",
            ],
            (330, 345),
            False,
            True,
        ),
        (
            [
                "2026-12-01T10:30:00+05:30",
                "2026-12-02T10:30:00-04:00",
            ],
            (-240, 330),
            False,
            True,
        ),
        (
            [
                "2026-12-01T10:30:00",
                "2026-12-02T10:30:00Z",
            ],
            (),
            False,
            False,
        ),
        (
            [
                "2026-12-01",
                "2026-12-02T10:30:00Z",
            ],
            (),
            False,
            False,
        ),
        (
            [None, pd.NA, pd.NaT],
            (),
            False,
            False,
        ),
    ],
    ids=[
        "naive-dates",
        "naive-datetimes",
        "utc-aware",
        "uniform-positive-offset",
        "uniform-negative-offset",
        "different-positive-offsets",
        "different-signed-offsets",
        "mixed-awareness",
        "date-and-aware-datetime",
        "all-missing",
    ],
)
@pytest.mark.parametrize("utc", [False, True])
@pytest.mark.parametrize("errors", ["raise", "coerce"])
def test_timezone_policy_matrix(
    values,
    offsets,
    allow_false,
    allow_true,
    utc,
    errors,
):
    df = make_dataframe(values)
    before = df.copy(deep=True)

    should_accept = (
        allow_true if utc else allow_false
    )

    if should_accept:

        result = analyze_datetime_column(
            df,
            "Date",
            utc=utc,
            errors=errors,
        )

        assert result.utc is utc
        assert result.errors == errors

        assert_timezone_evidence(
            result,
            offsets=offsets,
            naive_count=0 if offsets else len(values),
            aware_count=len(values) if offsets else 0,
        )

    else:

        with pytest.raises(DatetimeSafetyError):
            analyze_datetime_column(
                df,
                "Date",
                utc=utc,
                errors=errors,
            )

    pd.testing.assert_frame_equal(
        df,
        before,
        check_exact=True,
    )


# ==========================================================
# GROUP 2: NATIVE FIXED OFFSETS
# ==========================================================


@pytest.mark.parametrize(
    "minutes",
    [
        -1439,
        -720,
        -240,
        -30,
        0,
        30,
        330,
        345,
        840,
        1439,
    ],
)
@pytest.mark.parametrize("utc", [False, True])
@pytest.mark.parametrize("errors", ["raise", "coerce"])
def test_native_fixed_offsets(
    minutes,
    utc,
    errors,
):
    tz = timezone(
        timedelta(minutes=minutes)
    )

    values = [
        datetime(
            2026, 12, 1, 10, 30,
            tzinfo=tz,
        ),
        pd.Timestamp(
            datetime(
                2026, 12, 2, 12, 45,
                tzinfo=tz,
            )
        ),
    ]

    df = make_dataframe(values)
    before = df.copy(deep=True)

    result = analyze_datetime_column(
        df,
        "Date",
        utc=utc,
        errors=errors,
    )

    assert_timezone_evidence(
        result,
        offsets=(minutes,),
        naive_count=0,
        aware_count=2,
    )

    pd.testing.assert_frame_equal(
        df,
        before,
        check_exact=True,
    )


# ==========================================================
# GROUP 3: MISSING OBSERVATIONS
# ==========================================================


@pytest.mark.parametrize(
    "missing",
    [
        None,
        pd.NA,
        pd.NaT,
        np.nan,
        np.datetime64("NaT"),
    ],
)
@pytest.mark.parametrize("utc", [False, True])
@pytest.mark.parametrize("errors", ["raise", "coerce"])
def test_missing_observations_with_aware_values(
    missing,
    utc,
    errors,
):
    df = make_dataframe([
        missing,
        "2026-12-01T10:30:00+05:30",
        "2026-12-02T10:30:00+05:30",
    ])

    before = df.copy(deep=True)

    result = analyze_datetime_column(
        df,
        "Date",
        utc=utc,
        errors=errors,
    )

    assert_timezone_evidence(
        result,
        offsets=(330,),
        naive_count=0,
        aware_count=2,
        missing_count=1,
    )

    assert result.parsed_values[0].kind == "missing"
    assert result.parsed_values[0].value is None

    pd.testing.assert_frame_equal(
        df,
        before,
        check_exact=True,
    )


# ==========================================================
# GROUP 4: COERCION AND TIMEZONE INTERACTION
# ==========================================================


@pytest.mark.parametrize(
    (
        "values,offsets,naive_count,aware_count,"
        "missing_count,allow_false,allow_true"
    ),
    [
        (
            [
                "2026-12-01T10:30:00+05:30",
                "invalid_date",
                None,
            ],
            (330,),
            0,
            1,
            1,
            True,
            True,
        ),
        (
            [
                "2026-12-01T10:30:00+05:30",
                "invalid_date",
                "2026-12-02T10:30:00-04:00",
            ],
            (-240, 330),
            0,
            2,
            0,
            False,
            True,
        ),
        (
            [
                "2026-12-01T10:30:00",
                "invalid_date",
                "2026-12-02T10:30:00Z",
            ],
            (),
            1,
            1,
            0,
            False,
            False,
        ),
        (
            [
                "2026-12-01",
                "invalid_date",
            ],
            (),
            1,
            0,
            0,
            True,
            False,
        ),
    ],
    ids=[
        "uniform-offset",
        "different-offsets",
        "mixed-awareness",
        "naive-observations",
    ],
)
@pytest.mark.parametrize("utc", [False, True])
def test_coercion_timezone_interaction(
    values,
    offsets,
    naive_count,
    aware_count,
    missing_count,
    allow_false,
    allow_true,
    utc,
):
    df = make_dataframe(values)
    before = df.copy(deep=True)

    should_accept = (
        allow_true if utc else allow_false
    )

    if should_accept:

        result = analyze_datetime_column(
            df,
            "Date",
            utc=utc,
            errors="coerce",
        )

        assert_timezone_evidence(
            result,
            offsets=offsets,
            naive_count=naive_count,
            aware_count=aware_count,
            missing_count=missing_count,
            coerced_positions=(1,),
        )

        assert result.parsed_values[1].kind == "missing"

    else:

        with pytest.raises(DatetimeSafetyError):
            analyze_datetime_column(
                df,
                "Date",
                utc=utc,
                errors="coerce",
            )

    pd.testing.assert_frame_equal(
        df,
        before,
        check_exact=True,
    )


# ==========================================================
# GROUP 5: UNSAFE TIMEZONE REPRESENTATIONS
# ==========================================================


@pytest.mark.parametrize(
    "unsafe",
    [
        "2026-12-01T10:30:00-00:00",
        "2026-12-01T10:30:00+24:00",
        "2026-12-01T10:30:00+05:60",
        datetime(
            2026, 12, 1, 10, 30,
            tzinfo=timezone(
                timedelta(seconds=30)
            ),
        ),
        datetime(
            2026, 12, 1, 10, 30,
            tzinfo=timezone(
                timedelta(microseconds=1)
            ),
        ),
        datetime(
            2026, 12, 1, 10, 30,
            tzinfo=timezone.utc,
            fold=1,
        ),
    ],
)
@pytest.mark.parametrize("utc", [False, True])
@pytest.mark.parametrize("errors", ["raise", "coerce"])
def test_unsafe_timezone_is_never_coerced(
    unsafe,
    utc,
    errors,
):
    df = make_dataframe([
        "2026-12-01T10:30:00Z",
        unsafe,
    ])

    before = df.copy(deep=True)

    with pytest.raises(DatetimeSafetyError):
        analyze_datetime_column(
            df,
            "Date",
            utc=utc,
            errors=errors,
        )

    pd.testing.assert_frame_equal(
        df,
        before,
        check_exact=True,
    )


# ==========================================================
# GROUP 6: EXPLICIT TIMEZONE FORMATS
# ==========================================================


@pytest.mark.parametrize(
    "values,offsets,uniform",
    [
        (
            [
                "01/12/2026 10:30:00 +0530",
                "02/12/2026 11:45:00 +05:30",
            ],
            (330,),
            True,
        ),
        (
            [
                "01/12/2026 10:30:00 +0530",
                "02/12/2026 11:45:00 -0400",
            ],
            (-240, 330),
            False,
        ),
    ],
)
@pytest.mark.parametrize("utc", [False, True])
@pytest.mark.parametrize("errors", ["raise", "coerce"])
def test_explicit_timezone_formats(
    values,
    offsets,
    uniform,
    utc,
    errors,
):
    df = make_dataframe(values)
    before = df.copy(deep=True)

    date_format = "%d/%m/%Y %H:%M:%S %z"

    if uniform or utc:

        result = analyze_datetime_column(
            df,
            "Date",
            utc=utc,
            errors=errors,
            date_format=date_format,
        )

        assert result.date_format == date_format

        assert_timezone_evidence(
            result,
            offsets=offsets,
            naive_count=0,
            aware_count=2,
        )

    else:

        with pytest.raises(DatetimeSafetyError):
            analyze_datetime_column(
                df,
                "Date",
                utc=utc,
                errors=errors,
                date_format=date_format,
            )

    pd.testing.assert_frame_equal(
        df,
        before,
        check_exact=True,
    )


# ==========================================================
# GROUP 7: EXACT EPOCH PRESERVATION
# ==========================================================


@pytest.mark.parametrize(
    "value,expected_epoch,expected_offset",
    [
        (
            "1970-01-01T05:30:00+05:30",
            0,
            330,
        ),
        (
            "1969-12-31T20:00:00-04:00",
            0,
            -240,
        ),
        (
            "1970-01-01T00:00:00.000000001Z",
            1,
            0,
        ),
        (
            "1969-12-31T23:59:59.999999999Z",
            -1,
            0,
        ),
        (
            "1970-01-01T05:45:00.123456789+05:45",
            123456789,
            345,
        ),
        (
            "1969-12-31T19:59:59.999999999-04:00",
            -1,
            -240,
        ),
    ],
)
@pytest.mark.parametrize("utc", [False, True])
def test_exact_epoch_preservation(
    value,
    expected_epoch,
    expected_offset,
    utc,
):
    df = make_dataframe([value])
    before = df.copy(deep=True)

    result = analyze_datetime_column(
        df,
        "Date",
        utc=utc,
    )

    timestamp = result.parsed_values[0].value

    actual_epoch, actual_offset = (
        native_datetime_epoch_nanoseconds(
            timestamp
        )
    )

    assert actual_epoch == expected_epoch
    assert actual_offset == expected_offset

    assert_timezone_evidence(
        result,
        offsets=(expected_offset,),
        naive_count=0,
        aware_count=1,
    )

    pd.testing.assert_frame_equal(
        df,
        before,
        check_exact=True,
    )


# ==========================================================
# GROUP 8: NAMED TIMEZONE SAFETY
# ==========================================================


@pytest.mark.parametrize("utc", [False, True])
@pytest.mark.parametrize("errors", ["raise", "coerce"])
def test_named_timezone_requires_separate_policy(
    utc,
    errors,
):
    tz = ZoneInfo("UTC")

    df = make_dataframe([
        datetime(
            2026, 12, 1, 10, 30,
            tzinfo=tz,
        ),
    ])

    before = df.copy(deep=True)

    with pytest.raises(DatetimeSafetyError):
        analyze_datetime_column(
            df,
            "Date",
            utc=utc,
            errors=errors,
        )

    pd.testing.assert_frame_equal(
        df,
        before,
        check_exact=True,
    )


# ==========================================================
# GROUP 9: EQUIVALENT ABSOLUTE INSTANTS
# ==========================================================


@pytest.mark.parametrize("errors", ["raise", "coerce"])
def test_different_offsets_same_absolute_instant(errors):
    df = make_dataframe([
        "1970-01-01T05:30:00+05:30",
        "1970-01-01T00:00:00Z",
        "1969-12-31T20:00:00-04:00",
    ])

    before = df.copy(deep=True)

    result = analyze_datetime_column(
        df,
        "Date",
        utc=True,
        errors=errors,
    )

    epochs = tuple(
        native_datetime_epoch_nanoseconds(
            parsed.value
        )[0]
        for parsed in result.parsed_values
    )

    assert epochs == (0, 0, 0)

    assert_timezone_evidence(
        result,
        offsets=(-240, 0, 330),
        naive_count=0,
        aware_count=3,
    )

    pd.testing.assert_frame_equal(
        df,
        before,
        check_exact=True,
    )
