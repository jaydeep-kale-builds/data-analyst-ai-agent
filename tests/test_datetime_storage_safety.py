"""Permanent tests for exact datetime storage safety."""

import numpy as np
import pytest

import app.tools.datetime_conversion as dc


FACTORS = {
    "s": 1_000_000_000,
    "ms": 1_000_000,
    "us": 1_000,
    "ns": 1,
}

UNITS = tuple(FACTORS)

OFFSETS = (
    None,
    0,
    -240,
    330,
    -1439,
    1439,
)

NAT = -(2**63)
MIN_TICK = NAT + 1
MAX_TICK = 2**63 - 1

MIN_CALENDAR_NS = -62135596800000000000
MAX_CALENDAR_NS = 253402300799999999999


class TestDatetimeStorageContext:

    @pytest.mark.parametrize("unit", UNITS)
    @pytest.mark.parametrize("offset", OFFSETS)
    def test_valid_context(self, unit, offset):

        result = dc.validate_datetime_storage_context(
            unit,
            offset,
        )

        assert type(result) is int
        assert result == FACTORS[unit]

    @pytest.mark.parametrize(
        "unit",
        [
            None,
            True,
            1,
            "",
            "NS",
            "D",
            "m",
            "ps",
        ],
    )
    def test_invalid_unit(self, unit):

        with pytest.raises(dc.DatetimeSafetyError):

            dc.validate_datetime_storage_context(
                unit,
                None,
            )

    @pytest.mark.parametrize(
        "offset",
        [
            True,
            False,
            330.0,
            "330",
            np.int64(330),
            -1440,
            1440,
        ],
    )
    def test_invalid_offset(self, offset):

        with pytest.raises(dc.DatetimeSafetyError):

            dc.validate_datetime_storage_context(
                "ns",
                offset,
            )


class TestExactDatetimeStorageTicks:

    @pytest.mark.parametrize("unit", UNITS)
    @pytest.mark.parametrize("offset", OFFSETS)
    @pytest.mark.parametrize("tick", [-1, 0, 1])
    def test_exact_epoch_and_wall_clock(
        self,
        unit,
        offset,
        tick,
    ):

        epoch, wall = dc.validate_datetime_storage_tick(
            tick,
            unit=unit,
            timezone_offset_minutes=offset,
        )

        expected_epoch = tick * FACTORS[unit]

        expected_wall = (
            expected_epoch
            + (0 if offset is None else offset)
            * 60
            * 1_000_000_000
        )

        assert type(epoch) is int
        assert type(wall) is int

        assert epoch == expected_epoch
        assert wall == expected_wall

    @pytest.mark.parametrize(
        "tick",
        [
            True,
            False,
            None,
            1.0,
            "1",
            np.int64(1),
            [],
            {},
            NAT,
            NAT - 1,
            MAX_TICK + 1,
            10**100,
            -(10**100),
        ],
    )
    def test_invalid_nonmissing_ticks(self, tick):

        with pytest.raises(dc.DatetimeSafetyError):

            dc.validate_datetime_storage_tick(
                tick,
                unit="ns",
                timezone_offset_minutes=None,
            )


class TestDatetimeMissingStorage:

    @pytest.mark.parametrize("unit", UNITS)
    @pytest.mark.parametrize("offset", OFFSETS)
    def test_valid_missing_storage(self, unit, offset):

        result = dc.validate_datetime_storage_tick(
            NAT,
            unit=unit,
            timezone_offset_minutes=offset,
            is_missing=True,
        )

        assert result == (None, None)

    @pytest.mark.parametrize(
        "tick",
        [0, 1, -1, MIN_TICK, MAX_TICK],
    )
    def test_missing_requires_nat_sentinel(self, tick):

        with pytest.raises(dc.DatetimeSafetyError):

            dc.validate_datetime_storage_tick(
                tick,
                unit="ns",
                timezone_offset_minutes=None,
                is_missing=True,
            )

    @pytest.mark.parametrize(
        "missing_flag",
        [None, 0, 1, "true", np.bool_(True)],
    )
    def test_invalid_missing_flag(self, missing_flag):

        with pytest.raises(dc.DatetimeSafetyError):

            dc.validate_datetime_storage_tick(
                NAT,
                unit="ns",
                timezone_offset_minutes=None,
                is_missing=missing_flag,
            )


class TestNanosecondStorageBoundaries:

    @pytest.mark.parametrize(
        "tick, offset",
        [
            (MIN_TICK, None),
            (MAX_TICK, None),
            (MIN_TICK, 0),
            (MAX_TICK, 0),
            (MIN_TICK, 330),
            (MAX_TICK, -240),
        ],
    )
    def test_valid_nanosecond_boundaries(
        self,
        tick,
        offset,
    ):

        epoch, wall = dc.validate_datetime_storage_tick(
            tick,
            unit="ns",
            timezone_offset_minutes=offset,
        )

        assert epoch == tick

        assert wall == (
            tick
            + (0 if offset is None else offset)
            * 60
            * 1_000_000_000
        )

    @pytest.mark.parametrize(
        "tick, offset",
        [
            (MIN_TICK, -240),
            (MAX_TICK, 330),
            (MIN_TICK, -1),
            (MAX_TICK, 1),
        ],
    )
    def test_timezone_adjusted_overflow(
        self,
        tick,
        offset,
    ):

        with pytest.raises(dc.DatetimeSafetyError):

            dc.validate_datetime_storage_tick(
                tick,
                unit="ns",
                timezone_offset_minutes=offset,
            )


class TestDatetimeCalendarBoundaries:

    @pytest.mark.parametrize(
        "unit",
        ["s", "ms", "us"],
    )
    def test_minimum_calendar_boundary(self, unit):

        factor = FACTORS[unit]
        tick = MIN_CALENDAR_NS // factor

        epoch, wall = dc.validate_datetime_storage_tick(
            tick,
            unit=unit,
            timezone_offset_minutes=None,
        )

        assert epoch == MIN_CALENDAR_NS
        assert wall == MIN_CALENDAR_NS

    @pytest.mark.parametrize(
        "unit",
        ["s", "ms", "us"],
    )
    def test_maximum_calendar_boundary(self, unit):

        factor = FACTORS[unit]
        tick = MAX_CALENDAR_NS // factor

        epoch, wall = dc.validate_datetime_storage_tick(
            tick,
            unit=unit,
            timezone_offset_minutes=None,
        )

        assert epoch == tick * factor
        assert wall == epoch

    @pytest.mark.parametrize(
        "unit",
        ["s", "ms", "us"],
    )
    def test_below_minimum_calendar(self, unit):

        tick = MIN_CALENDAR_NS // FACTORS[unit] - 1

        with pytest.raises(dc.DatetimeSafetyError):

            dc.validate_datetime_storage_tick(
                tick,
                unit=unit,
                timezone_offset_minutes=None,
            )

    @pytest.mark.parametrize(
        "unit",
        ["s", "ms", "us"],
    )
    def test_above_maximum_calendar(self, unit):

        tick = MAX_CALENDAR_NS // FACTORS[unit] + 1

        with pytest.raises(dc.DatetimeSafetyError):

            dc.validate_datetime_storage_tick(
                tick,
                unit=unit,
                timezone_offset_minutes=None,
            )

    @pytest.mark.parametrize(
        "tick, offset, valid",
        [
            (-62135596800, -1, False),
            (-62135596800, 1, True),
            (253402300799, 1, False),
            (253402300799, -1, True),
        ],
    )
    def test_local_calendar_boundaries(
        self,
        tick,
        offset,
        valid,
    ):

        if not valid:

            with pytest.raises(dc.DatetimeSafetyError):

                dc.validate_datetime_storage_tick(
                    tick,
                    unit="s",
                    timezone_offset_minutes=offset,
                )

            return

        epoch, wall = dc.validate_datetime_storage_tick(
            tick,
            unit="s",
            timezone_offset_minutes=offset,
        )

        assert epoch == tick * 1_000_000_000

        assert wall == (
            epoch + offset * 60 * 1_000_000_000
        )
