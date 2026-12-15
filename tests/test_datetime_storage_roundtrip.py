"""Permanent datetime reconstruction and round-trip tests."""

from datetime import timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from app.tools import datetime_conversion as dc


NAT = -(2 ** 63)
MIN_TICK = NAT + 1
MAX_TICK = (2 ** 63) - 1

FACTORS = {
    "s": 1_000_000_000,
    "ms": 1_000_000,
    "us": 1_000,
    "ns": 1,
}


class TestDatetimeTimestampReconstruction:

    @pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
    @pytest.mark.parametrize("tick", [-123456, -1, 0, 1, 123456])
    @pytest.mark.parametrize("offset", [None, 0, 330, -240, 1439, -1439])
    def test_exact_timestamp_reconstruction(
        self, unit, tick, offset
    ):

        result = dc.reconstruct_datetime_timestamp(
            tick,
            unit=unit,
            timezone_offset_minutes=offset,
        )

        assert type(result) is pd.Timestamp
        assert result is not pd.NaT

        raw = result.asm8

        actual_unit, multiplier = np.datetime_data(raw.dtype)

        assert multiplier == 1
        assert actual_unit in FACTORS

        actual_epoch = (
            int(raw.astype("int64"))
            * FACTORS[actual_unit]
        )

        assert actual_epoch == tick * FACTORS[unit]

        if offset is None:
            assert result.tzinfo is None
        else:
            assert result.utcoffset() == timedelta(
                minutes=offset
            )

        dc.validate_datetime_round_trip(
            result,
            tick=tick,
            unit=unit,
            timezone_offset_minutes=offset,
        )

    @pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
    @pytest.mark.parametrize("offset", [None, 0, 330, -240, 1439, -1439])
    def test_missing_timestamp(self, unit, offset):

        result = dc.reconstruct_datetime_timestamp(
            NAT,
            unit=unit,
            timezone_offset_minutes=offset,
            is_missing=True,
        )

        assert result is pd.NaT

        dc.validate_datetime_round_trip(
            result,
            tick=NAT,
            unit=unit,
            timezone_offset_minutes=offset,
            is_missing=True,
        )

    @pytest.mark.parametrize(
        "tick, unit, expected",
        [
            (-1, "s", "1969-12-31T23:59:59"),
            (-1, "ms", "1969-12-31T23:59:59.999"),
            (-1, "us", "1969-12-31T23:59:59.999999"),
            (-1, "ns", "1969-12-31T23:59:59.999999999"),
            (0, "s", "1970-01-01T00:00:00"),
            (1, "s", "1970-01-01T00:00:01"),
            (1, "ms", "1970-01-01T00:00:00.001"),
            (1, "us", "1970-01-01T00:00:00.000001"),
            (1, "ns", "1970-01-01T00:00:00.000000001"),
        ],
    )
    def test_independent_calendar_expectations(
        self, tick, unit, expected
    ):

        result = dc.reconstruct_datetime_timestamp(
            tick,
            unit=unit,
            timezone_offset_minutes=None,
        )

        assert result == pd.Timestamp(expected)

    @pytest.mark.parametrize(
        "offset, expected",
        [
            (0, (1970, 1, 1, 0, 0, 0)),
            (330, (1970, 1, 1, 5, 30, 0)),
            (-240, (1969, 12, 31, 20, 0, 0)),
            (1439, (1970, 1, 1, 23, 59, 0)),
            (-1439, (1969, 12, 31, 0, 1, 0)),
        ],
    )
    def test_independent_wall_clock_expectations(
        self, offset, expected
    ):

        result = dc.reconstruct_datetime_timestamp(
            1,
            unit="ns",
            timezone_offset_minutes=offset,
        )

        actual = (
            result.year,
            result.month,
            result.day,
            result.hour,
            result.minute,
            result.second,
        )

        assert actual == expected
        assert result.microsecond == 0
        assert result.nanosecond == 1

    @pytest.mark.parametrize(
        "unit, factor",
        [
            ("s", 1),
            ("ms", 1000),
            ("us", 1_000_000),
        ],
    )
    @pytest.mark.parametrize("boundary", ["minimum", "maximum"])
    def test_calendar_boundaries(
        self, unit, factor, boundary
    ):

        if boundary == "minimum":
            tick = -62135596800 * factor
            expected_year = 1
        else:
            tick = 253402300800 * factor - 1
            expected_year = 9999

        result = dc.reconstruct_datetime_timestamp(
            tick,
            unit=unit,
            timezone_offset_minutes=None,
        )

        assert result.year == expected_year

        raw = result.asm8
        actual_unit, multiplier = np.datetime_data(raw.dtype)

        assert multiplier == 1

        assert (
            int(raw.astype("int64")) * FACTORS[actual_unit]
            == tick * FACTORS[unit]
        )

        dc.validate_datetime_round_trip(
            result,
            tick=tick,
            unit=unit,
            timezone_offset_minutes=None,
        )

    @pytest.mark.parametrize(
        "tick, offset",
        [
            (MIN_TICK, None),
            (MIN_TICK, 0),
            (MIN_TICK, 330),
            (MAX_TICK, None),
            (MAX_TICK, 0),
            (MAX_TICK, -240),
        ],
    )
    def test_valid_nanosecond_boundaries(
        self, tick, offset
    ):

        result = dc.reconstruct_datetime_timestamp(
            tick,
            unit="ns",
            timezone_offset_minutes=offset,
        )

        assert result.value == tick

        dc.validate_datetime_round_trip(
            result,
            tick=tick,
            unit="ns",
            timezone_offset_minutes=offset,
        )

    @pytest.mark.parametrize(
        "tick, unit, offset, is_missing",
        [
            (NAT, "ns", None, False),
            (0, "ns", None, True),
            (MIN_TICK - 1, "ns", None, False),
            (MAX_TICK + 1, "ns", None, False),
            (MIN_TICK, "ns", -1, False),
            (MAX_TICK, "ns", 1, False),
            (-62135596801, "s", None, False),
            (253402300800, "s", None, False),
            (-62135596800, "s", -1, False),
            (253402300799, "s", 1, False),
            (1, "invalid", None, False),
            (1, "ns", 1440, False),
            (1, "ns", -1440, False),
            (True, "ns", None, False),
            (1.5, "ns", None, False),
            (np.int64(1), "ns", None, False),
            (1, "ns", True, False),
            (1, "ns", None, 1),
        ],
    )
    def test_unsafe_reconstruction_rejected(
        self, tick, unit, offset, is_missing
    ):

        with pytest.raises(dc.DatetimeSafetyError):
            dc.reconstruct_datetime_timestamp(
                tick,
                unit=unit,
                timezone_offset_minutes=offset,
                is_missing=is_missing,
            )


class TestDatetimeRoundTripValidation:

    @pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
    @pytest.mark.parametrize("tick", [-1, 0, 1])
    def test_independently_constructed_timestamp(
        self, unit, tick
    ):

        timestamp = pd.Timestamp(tick, unit=unit)

        dc.validate_datetime_round_trip(
            timestamp,
            tick=tick,
            unit=unit,
            timezone_offset_minutes=None,
        )

    @pytest.mark.parametrize(
        "offset",
        [0, 330, -240, 1439, -1439],
    )
    def test_independent_aware_timestamp(self, offset):

        timestamp = pd.Timestamp(
            1,
            unit="ns",
            tz=timezone(timedelta(minutes=offset)),
        )

        dc.validate_datetime_round_trip(
            timestamp,
            tick=1,
            unit="ns",
            timezone_offset_minutes=offset,
        )

    @pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
    @pytest.mark.parametrize("tick", [-1, 0, 1])
    def test_changed_epoch_rejected(self, unit, tick):

        timestamp = pd.Timestamp(tick + 1, unit=unit)

        with pytest.raises(dc.DatetimeSafetyError):
            dc.validate_datetime_round_trip(
                timestamp,
                tick=tick,
                unit=unit,
                timezone_offset_minutes=None,
            )

    @pytest.mark.parametrize(
        "actual_offset, expected_offset",
        [
            (None, 0),
            (0, None),
            (330, 0),
            (0, 330),
            (-240, 330),
            (330, -240),
        ],
    )
    def test_changed_timezone_rejected(
        self, actual_offset, expected_offset
    ):

        tz = (
            None
            if actual_offset is None
            else timezone(timedelta(minutes=actual_offset))
        )

        timestamp = pd.Timestamp(0, unit="s", tz=tz)

        with pytest.raises(dc.DatetimeSafetyError):
            dc.validate_datetime_round_trip(
                timestamp,
                tick=0,
                unit="s",
                timezone_offset_minutes=expected_offset,
            )

    @pytest.mark.parametrize(
        "tick, unit, timestamp",
        [
            (1, "ns", pd.Timestamp(0, unit="us")),
            (1001, "ns", pd.Timestamp(1, unit="us")),
            (-1, "ns", pd.Timestamp(0, unit="us")),
            (1, "us", pd.Timestamp(0, unit="ms")),
            (1, "ms", pd.Timestamp(0, unit="s")),
        ],
    )
    def test_precision_loss_rejected(
        self, tick, unit, timestamp
    ):

        with pytest.raises(dc.DatetimeSafetyError):
            dc.validate_datetime_round_trip(
                timestamp,
                tick=tick,
                unit=unit,
                timezone_offset_minutes=None,
            )

    @pytest.mark.parametrize(
        "timestamp, tick, is_missing",
        [
            (pd.NaT, 0, False),
            (pd.Timestamp(0, unit="ns"), NAT, True),
            (pd.NaT, NAT, False),
            (pd.NaT, 0, True),
        ],
    )
    def test_missing_evidence_mismatch(
        self, timestamp, tick, is_missing
    ):

        with pytest.raises(dc.DatetimeSafetyError):
            dc.validate_datetime_round_trip(
                timestamp,
                tick=tick,
                unit="ns",
                timezone_offset_minutes=None,
                is_missing=is_missing,
            )

    @pytest.mark.parametrize(
        "value",
        [
            None,
            pd.NA,
            "1970-01-01",
            0,
            True,
            np.datetime64("1970-01-01"),
            float("nan"),
            [],
            {},
        ],
    )
    def test_invalid_reconstructed_type(self, value):

        with pytest.raises(dc.DatetimeSafetyError):
            dc.validate_datetime_round_trip(
                value,
                tick=0,
                unit="s",
                timezone_offset_minutes=None,
            )
