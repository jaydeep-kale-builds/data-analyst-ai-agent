"""Tests for datetime storage models and exact feasibility."""

from dataclasses import FrozenInstanceError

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

NAT = -(2**63)
MIN_TICK = NAT + 1
MAX_TICK = 2**63 - 1

MIN_CALENDAR_NS = -62135596800000000000
MAX_CALENDAR_NS = 253402300799999999999


def make_plan(unit="s", offset=None, utc=False):

    return dc.DatetimeStoragePlan(
        column="event_date",
        target_unit=unit,
        timezone_offset_minutes=offset,
        utc=utc,
        storage_ticks=(1, NAT, -1, NAT),
        missing_positions=(1, 3),
        coerced_positions=(3,),
        total_count=4,
        valid_count=2,
        original_missing_count=1,
        invalid_count=1,
    )


class TestDatetimeStoragePlanModel:

    @pytest.mark.parametrize("unit", UNITS)
    @pytest.mark.parametrize(
        "offset, timezone_name",
        [
            (None, None),
            (0, "UTC"),
            (330, "UTC+05:30"),
            (-240, "UTC-04:00"),
            (1, "UTC+00:01"),
            (-1, "UTC-00:01"),
            (1439, "UTC+23:59"),
            (-1439, "UTC-23:59"),
        ],
    )
    def test_target_dtype(
        self,
        unit,
        offset,
        timezone_name,
    ):

        plan = make_plan(unit, offset)

        expected = (
            f"datetime64[{unit}]"
            if timezone_name is None
            else f"datetime64[{unit}, {timezone_name}]"
        )

        assert plan.target_dtype == expected

    @pytest.mark.parametrize(
        "offset, aware, is_utc",
        [
            (None, False, False),
            (0, True, True),
            (330, True, False),
            (-240, True, False),
        ],
    )
    def test_timezone_properties(
        self,
        offset,
        aware,
        is_utc,
    ):

        plan = make_plan(offset=offset)

        assert plan.is_timezone_aware is aware
        assert plan.is_utc is is_utc

    def test_missing_count(self):

        plan = make_plan()

        assert plan.missing_count == 2
        assert plan.valid_count + plan.missing_count == 4

    def test_positional_evidence(self):

        plan = make_plan()

        assert plan.storage_ticks == (1, NAT, -1, NAT)
        assert plan.missing_positions == (1, 3)
        assert plan.coerced_positions == (3,)

    def test_utc_policy_is_distinct_from_offset(self):

        plan = make_plan(offset=0, utc=False)

        assert plan.utc is False
        assert plan.is_utc is True

    @pytest.mark.parametrize(
        "field, value",
        [
            ("column", "other"),
            ("target_unit", "ns"),
            ("storage_ticks", (0,)),
            ("missing_positions", ()),
            ("total_count", 100),
        ],
    )
    def test_plan_is_frozen(self, field, value):

        plan = make_plan()

        with pytest.raises(FrozenInstanceError):
            setattr(plan, field, value)

    def test_plan_has_no_instance_dictionary(self):

        assert not hasattr(make_plan(), "__dict__")


class TestStorageUnitValidation:

    @pytest.mark.parametrize("unit", UNITS)
    def test_supported_units(self, unit):

        factor = dc.validate_storage_unit(unit)

        assert type(factor) is int
        assert factor == FACTORS[unit]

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
            [],
            np.str_("ns"),
        ],
    )
    def test_unsupported_units(self, unit):

        with pytest.raises(dc.DatetimeSafetyError):
            dc.validate_storage_unit(unit)


class TestEpochFeasibility:

    @pytest.mark.parametrize(
        "epoch",
        [
            0,
            1,
            -1,
            1000,
            -1000,
            MIN_TICK,
            MAX_TICK,
            MIN_CALENDAR_NS,
            MAX_CALENDAR_NS - 999,
        ],
    )
    def test_valid_epochs(self, epoch):

        dc.validate_epoch_nanoseconds(epoch)

    @pytest.mark.parametrize(
        "epoch",
        [
            None,
            True,
            False,
            1.0,
            "1",
            np.int64(1),
            [],
            {},
            NAT,
            MAX_TICK + 1,
            MIN_CALENDAR_NS - 1,
            MAX_CALENDAR_NS + 1,
            MAX_CALENDAR_NS,
            10**100,
            -(10**100),
        ],
    )
    def test_invalid_epochs(self, epoch):

        with pytest.raises(dc.DatetimeSafetyError):
            dc.validate_epoch_nanoseconds(epoch)


class TestExactStorageTickCalculation:

    @pytest.mark.parametrize("unit", UNITS)
    @pytest.mark.parametrize("tick", [-100, -1, 0, 1, 100])
    def test_exact_ticks(self, unit, tick):

        epoch = tick * FACTORS[unit]

        result = dc.calculate_exact_storage_ticks(
            epoch,
            unit,
        )

        assert type(result) is int
        assert result == tick

    @pytest.mark.parametrize("unit", ["s", "ms", "us"])
    @pytest.mark.parametrize("epoch", [-1, 1])
    def test_fractional_ticks_rejected(self, unit, epoch):

        assert dc.calculate_exact_storage_ticks(
            epoch,
            unit,
        ) is None

    @pytest.mark.parametrize(
        "epoch, unit",
        [
            (MIN_TICK, "ns"),
            (MAX_TICK, "ns"),
            (MIN_CALENDAR_NS, "s"),
            (MAX_CALENDAR_NS - 999, "us"),
        ],
    )
    def test_exact_boundary_ticks(self, epoch, unit):

        assert dc.calculate_exact_storage_ticks(
            epoch,
            unit,
        ) == epoch // FACTORS[unit]

    @pytest.mark.parametrize(
        "epoch",
        [
            MIN_CALENDAR_NS,
            MAX_CALENDAR_NS - 999,
        ],
    )
    def test_nanosecond_range_overflow(self, epoch):

        assert dc.calculate_exact_storage_ticks(
            epoch,
            "ns",
        ) is None


class TestFeasibleStorageUnits:

    @pytest.mark.parametrize(
        "epoch, expected",
        [
            (0, ("s", "ms", "us", "ns")),
            (1, ("ns",)),
            (-1, ("ns",)),
            (1000, ("us", "ns")),
            (-1000, ("us", "ns")),
            (1_000_000, ("ms", "us", "ns")),
            (-1_000_000, ("ms", "us", "ns")),
            (1_000_000_000, UNITS),
            (-1_000_000_000, UNITS),
            (MIN_TICK, ("ns",)),
            (MAX_TICK, ("ns",)),
            (MIN_CALENDAR_NS, ("s", "ms", "us")),
            (MAX_CALENDAR_NS - 999, ("us",)),
        ],
    )
    def test_feasible_units(self, epoch, expected):

        result = dc.get_feasible_storage_units(epoch)

        assert type(result) is tuple
        assert result == expected


class TestCommonStorageResolution:

    @pytest.mark.parametrize(
        "epochs, expected",
        [
            ((0,), UNITS),
            ((0, 1), ("ns",)),
            ((1000, -1000), ("us", "ns")),
            (
                (1_000_000, -1_000_000),
                ("ms", "us", "ns"),
            ),
            (
                (1_000_000_000, -1_000_000_000),
                UNITS,
            ),
            (
                (1_000_000_000, 1_001_000_000, 1_001_001_000),
                ("us", "ns"),
            ),
            (
                (MIN_CALENDAR_NS, 0),
                ("s", "ms", "us"),
            ),
            (
                (MIN_CALENDAR_NS, 1000),
                ("us",),
            ),
            (
                (MIN_CALENDAR_NS, MAX_CALENDAR_NS - 999),
                ("us",),
            ),
            (
                (MIN_CALENDAR_NS, 1),
                (),
            ),
            (
                (MAX_TICK, MIN_TICK),
                ("ns",),
            ),
        ],
    )
    def test_common_units(self, epochs, expected):

        assert dc.get_common_storage_units(
            epochs
        ) == expected

    @pytest.mark.parametrize(
        "epochs, expected",
        [
            ((0,), "s"),
            ((1,), "ns"),
            ((1000,), "us"),
            ((1_000_000,), "ms"),
            ((1_000_000_000,), "s"),
            ((MIN_CALENDAR_NS, 0), "s"),
            ((MIN_CALENDAR_NS, 1000), "us"),
            ((MIN_TICK, MAX_TICK), "ns"),
        ],
    )
    def test_coarsest_exact_resolution(
        self,
        epochs,
        expected,
    ):

        assert dc.select_common_datetime_unit(
            epochs
        ) == expected

    def test_no_common_resolution(self):

        with pytest.raises(dc.DatetimeSafetyError):

            dc.select_common_datetime_unit(
                (MIN_CALENDAR_NS, 1)
            )

    @pytest.mark.parametrize(
        "epochs",
        [
            (),
            [],
            [0, 1],
            None,
            "0",
            (True,),
            (1.0,),
            (np.int64(1),),
            (NAT,),
            (0, None),
            (MIN_CALENDAR_NS, 1, True),
        ],
    )
    def test_invalid_epoch_collections(self, epochs):

        with pytest.raises(dc.DatetimeSafetyError):
            dc.get_common_storage_units(epochs)

    def test_order_independence(self):

        epochs = (0, 1000, 1_000_000)

        assert dc.get_common_storage_units(
            epochs
        ) == dc.get_common_storage_units(
            tuple(reversed(epochs))
        )

    def test_duplicate_epoch_independence(self):

        assert dc.get_common_storage_units(
            (1000,)
        ) == dc.get_common_storage_units(
            (1000, 1000, 1000)
        )


class TestTargetTimezoneResolution:

    @pytest.mark.parametrize(
        "naive, aware, offsets, utc, expected",
        [
            (1, 0, (), False, None),
            (100, 0, (), False, None),
            (0, 1, (0,), False, 0),
            (0, 2, (330,), False, 330),
            (0, 2, (-240,), False, -240),
            (0, 1, (-1439,), False, -1439),
            (0, 1, (1439,), False, 1439),
            (0, 1, (330,), True, 0),
            (0, 2, (-240, 330), True, 0),
            (0, 3, (-240, 0, 330), True, 0),
            (0, 2, (0,), True, 0),
        ],
    )
    def test_valid_timezone_resolution(
        self,
        naive,
        aware,
        offsets,
        utc,
        expected,
    ):

        result = dc.resolve_datetime_target_timezone(
            naive_count=naive,
            aware_count=aware,
            timezone_offsets=offsets,
            utc=utc,
        )

        assert result == expected

        if result is not None:
            assert type(result) is int

    @pytest.mark.parametrize(
        "naive, aware, offsets, utc",
        [
            (0, 0, (), False),
            (-1, 1, (0,), False),
            (1, -1, (), False),
            (True, 0, (), False),
            (1.0, 0, (), False),
            (1, 0, (), 0),
            (1, 0, (), "false"),
            (1, 0, (0,), False),
            (0, 1, (), False),
            (0, 1, [0], False),
            (0, 1, (True,), False),
            (0, 1, (330.0,), False),
            (0, 1, (np.int64(330),), False),
            (0, 1, (-1440,), False),
            (0, 1, (1440,), False),
            (0, 2, (330, -240), True),
            (0, 2, (330, 330), True),
            (0, 1, (-240, 330), True),
            (1, 1, (0,), False),
            (1, 1, (0,), True),
            (1, 0, (), True),
            (0, 2, (-240, 330), False),
        ],
    )
    def test_unsafe_timezone_resolution(
        self,
        naive,
        aware,
        offsets,
        utc,
    ):

        with pytest.raises(dc.DatetimeSafetyError):

            dc.resolve_datetime_target_timezone(
                naive_count=naive,
                aware_count=aware,
                timezone_offsets=offsets,
                utc=utc,
            )


import pandas as pd


def create_storage_analysis(
    values,
    *,
    errors="raise",
    utc=False,
    date_format=None,
):

    df = pd.DataFrame({
        "event_date": pd.Series(values, dtype=object),
        "quantity": list(range(len(values))),
    })

    snapshot = df.copy(deep=True)

    analysis = dc.analyze_datetime_column(
        df,
        column="event_date",
        errors=errors,
        utc=utc,
        date_format=date_format,
    )

    pd.testing.assert_frame_equal(
        df,
        snapshot,
        check_exact=True,
    )

    return df, analysis


class TestDatetimeStoragePlannerIntegration:

    @pytest.mark.parametrize(
        "value, unit, tick",
        [
            ("1970-01-01", "s", 0),
            ("1970-01-01T00:00:01", "s", 1),
            ("1969-12-31T23:59:59", "s", -1),
            ("1970-01-01T00:00:00.001", "ms", 1),
            ("1969-12-31T23:59:59.999", "ms", -1),
            ("1970-01-01T00:00:00.000001", "us", 1),
            ("1969-12-31T23:59:59.999999", "us", -1),
            ("1970-01-01T00:00:00.000000001", "ns", 1),
            ("1969-12-31T23:59:59.999999999", "ns", -1),
            ("0001-01-01", "s", -62135596800),
            ("9999-12-31T23:59:59", "s", 253402300799),
        ],
    )
    def test_single_observation(self, value, unit, tick):

        df, analysis = create_storage_analysis([value])

        snapshot = df.copy(deep=True)

        plan = dc.build_datetime_storage_plan(analysis)

        assert type(plan) is dc.DatetimeStoragePlan
        assert plan.column == "event_date"
        assert plan.target_unit == unit
        assert plan.target_dtype == f"datetime64[{unit}]"
        assert plan.storage_ticks == (tick,)
        assert plan.timezone_offset_minutes is None
        assert plan.missing_positions == ()
        assert plan.coerced_positions == ()
        assert plan.total_count == 1
        assert plan.valid_count == 1
        assert plan.original_missing_count == 0
        assert plan.invalid_count == 0

        pd.testing.assert_frame_equal(
            df,
            snapshot,
            check_exact=True,
        )

    @pytest.mark.parametrize(
        "values, unit, expected_ticks",
        [
            (
                ["1970-01-01", "1970-01-02"],
                "s",
                (0, 86400),
            ),
            (
                [
                    "1970-01-01T00:00:01",
                    "1970-01-01T00:00:00.001",
                ],
                "ms",
                (1000, 1),
            ),
            (
                [
                    "1970-01-01T00:00:00.001",
                    "1970-01-01T00:00:00.000001",
                ],
                "us",
                (1000, 1),
            ),
            (
                [
                    "1970-01-01T00:00:00.000001",
                    "1970-01-01T00:00:00.000000001",
                ],
                "ns",
                (1000, 1),
            ),
            (
                [
                    "0001-01-01",
                    "1970-01-01T00:00:00.000001",
                ],
                "us",
                (-62135596800000000, 1),
            ),
            (
                [
                    "1969-12-31T23:59:59.999",
                    "1970-01-01T00:00:00.001",
                ],
                "ms",
                (-1, 1),
            ),
        ],
    )
    def test_common_resolution_integration(
        self,
        values,
        unit,
        expected_ticks,
    ):

        _, analysis = create_storage_analysis(values)

        plan = dc.build_datetime_storage_plan(analysis)

        assert plan.target_unit == unit
        assert plan.storage_ticks == expected_ticks
        assert plan.total_count == len(values)
        assert plan.valid_count == len(values)
        assert plan.missing_count == 0

    @pytest.mark.parametrize(
        "missing_value",
        [
            None,
            pd.NA,
            pd.NaT,
            float("nan"),
            np.datetime64("NaT"),
        ],
    )
    @pytest.mark.parametrize("errors", ["raise", "coerce"])
    def test_original_missing_positions(
        self,
        missing_value,
        errors,
    ):

        _, analysis = create_storage_analysis(
            [
                missing_value,
                "1970-01-01T00:00:01",
                missing_value,
                "1970-01-01T00:00:02",
            ],
            errors=errors,
        )

        plan = dc.build_datetime_storage_plan(analysis)

        assert plan.storage_ticks == (NAT, 1, NAT, 2)
        assert plan.missing_positions == (0, 2)
        assert plan.coerced_positions == ()
        assert plan.total_count == 4
        assert plan.valid_count == 2
        assert plan.original_missing_count == 2
        assert plan.invalid_count == 0
        assert plan.missing_count == 2

    @pytest.mark.parametrize(
        "invalid_value",
        [
            "invalid",
            "",
            "not a date",
            "2026-02-30",
        ],
    )
    def test_coerced_missing_positions(self, invalid_value):

        _, analysis = create_storage_analysis(
            [
                "1970-01-01T00:00:01",
                None,
                "1970-01-01T00:00:00.001",
                invalid_value,
            ],
            errors="coerce",
        )

        plan = dc.build_datetime_storage_plan(analysis)

        assert plan.target_unit == "ms"
        assert plan.storage_ticks == (1000, NAT, 1, NAT)
        assert plan.missing_positions == (1, 3)
        assert plan.coerced_positions == (3,)
        assert plan.original_missing_count == 1
        assert plan.invalid_count == 1
        assert plan.valid_count == 2
        assert plan.total_count == 4

    @pytest.mark.parametrize(
        "value, offset, expected_tick",
        [
            ("1970-01-01T00:00:00Z", 0, 0),
            ("1970-01-01T05:30:00+05:30", 330, 0),
            ("1969-12-31T20:00:00-04:00", -240, 0),
            ("1970-01-01T00:01:00+00:01", 1, 0),
            ("1969-12-31T23:59:00-00:01", -1, 0),
            ("1970-01-01T23:59:00+23:59", 1439, 0),
            ("1969-12-31T00:01:00-23:59", -1439, 0),
        ],
    )
    @pytest.mark.parametrize("utc", [False, True])
    def test_timezone_preservation_and_normalization(
        self,
        value,
        offset,
        expected_tick,
        utc,
    ):

        _, analysis = create_storage_analysis(
            [value, None],
            utc=utc,
        )

        plan = dc.build_datetime_storage_plan(analysis)

        expected_offset = 0 if utc else offset

        assert plan.target_unit == "s"
        assert plan.storage_ticks == (expected_tick, NAT)
        assert plan.timezone_offset_minutes == expected_offset
        assert plan.utc is utc
        assert plan.is_timezone_aware is True
        assert plan.is_utc is (expected_offset == 0)
        assert plan.missing_positions == (1,)

    def test_mixed_offsets_normalized_to_utc(self):

        _, analysis = create_storage_analysis(
            [
                "1970-01-01T05:30:00+05:30",
                "1969-12-31T20:00:00-04:00",
                "1970-01-01T00:00:01Z",
                None,
            ],
            utc=True,
        )

        plan = dc.build_datetime_storage_plan(analysis)

        assert plan.target_dtype == "datetime64[s, UTC]"
        assert plan.storage_ticks == (0, 0, 1, NAT)
        assert plan.timezone_offset_minutes == 0
        assert plan.valid_count == 3
        assert plan.original_missing_count == 1

    @pytest.mark.parametrize(
        "values, expected_epochs, expected_missing, expected_offset",
        [
            (
                ["1970-01-01", None],
                (0, None),
                (1,),
                None,
            ),
            (
                [
                    "1970-01-01T00:00:00.001",
                    "1969-12-31T23:59:59.999",
                ],
                (1000000, -1000000),
                (),
                None,
            ),
            (
                ["1970-01-01T05:30:00+05:30"],
                (0,),
                (),
                330,
            ),
            (
                ["1969-12-31T20:00:00-04:00", None],
                (0, None),
                (1,),
                -240,
            ),
        ],
    )
    def test_storage_evidence_extraction(
        self,
        values,
        expected_epochs,
        expected_missing,
        expected_offset,
    ):

        _, analysis = create_storage_analysis(values)

        epochs, missing, offset = (
            dc.extract_datetime_storage_evidence(analysis)
        )

        assert epochs == expected_epochs
        assert missing == expected_missing
        assert offset == expected_offset

        assert all(
            epoch is None or type(epoch) is int
            for epoch in epochs
        )

    @pytest.mark.parametrize("errors", ["raise", "coerce"])
    @pytest.mark.parametrize(
        "values",
        [
            [
                "0001-01-01",
                "1970-01-01T00:00:00.000000001",
            ],
            [
                "9999-12-31",
                "1970-01-01T00:00:00.000000001",
            ],
            [
                "1500-01-01",
                "2500-01-01",
                "1970-01-01T00:00:00.000000001",
            ],
        ],
    )
    def test_incompatible_resolution_rejected(
        self,
        values,
        errors,
    ):

        _, analysis = create_storage_analysis(
            values,
            errors=errors,
        )

        with pytest.raises(dc.DatetimeSafetyError):
            dc.build_datetime_storage_plan(analysis)

    def test_explicit_format_integration(self):

        _, analysis = create_storage_analysis(
            ["01/01/1970", "02/01/1970", None],
            date_format="%d/%m/%Y",
        )

        plan = dc.build_datetime_storage_plan(analysis)

        assert plan.target_unit == "s"
        assert plan.storage_ticks == (0, 86400, NAT)

    def test_duplicate_index_preserves_positions(self):

        df = pd.DataFrame(
            {
                "event_date": [
                    "1970-01-01T00:00:02",
                    None,
                    "1970-01-01T00:00:01",
                ],
                "quantity": [10, 20, 30],
            },
            index=[7, 7, 3],
        )

        snapshot = df.copy(deep=True)

        analysis = dc.analyze_datetime_column(
            df,
            column="event_date",
            errors="raise",
            utc=False,
            date_format=None,
        )

        plan = dc.build_datetime_storage_plan(analysis)

        assert plan.storage_ticks == (2, NAT, 1)
        assert plan.missing_positions == (1,)

        pd.testing.assert_frame_equal(
            df,
            snapshot,
            check_exact=True,
        )

    def test_deterministic_plan_generation(self):

        _, analysis = create_storage_analysis(
            [
                "1970-01-01T00:00:01",
                None,
                "1970-01-01T00:00:00.001",
            ]
        )

        first = dc.build_datetime_storage_plan(analysis)
        second = dc.build_datetime_storage_plan(analysis)

        assert first == second
        assert first is not second

    def test_duplicate_values_preserved(self):

        _, analysis = create_storage_analysis(
            [
                "1970-01-01",
                "1970-01-01",
                None,
                "1970-01-01",
            ]
        )

        plan = dc.build_datetime_storage_plan(analysis)

        assert plan.storage_ticks == (0, 0, NAT, 0)
        assert plan.total_count == 4
        assert plan.valid_count == 3

    def test_storage_count_conservation(self):

        _, analysis = create_storage_analysis(
            [
                "1970-01-01",
                None,
                "invalid",
                "1970-01-02",
                None,
            ],
            errors="coerce",
        )

        plan = dc.build_datetime_storage_plan(analysis)

        assert len(plan.storage_ticks) == plan.total_count

        assert (
            plan.valid_count
            + plan.original_missing_count
            + plan.invalid_count
            == plan.total_count
        )

        assert (
            plan.original_missing_count
            + plan.invalid_count
            == plan.missing_count
        )

        assert tuple(
            i for i, tick in enumerate(plan.storage_ticks)
            if tick == NAT
        ) == plan.missing_positions

        assert set(plan.coerced_positions).issubset(
            plan.missing_positions
        )
