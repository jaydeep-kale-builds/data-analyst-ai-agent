
"""Tests for independent datetime source-to-storage verification."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from app.tools import datetime_conversion as dc
from unittest.mock import Mock

NAT_TICK = -(2**63)


@pytest.fixture
def storage_evidence_factory():
    """Build source evidence, primary analysis and storage plan."""

    def build(
        values,
        *,
        column="event_time",
        date_format=None,
        errors="raise",
        utc=False,
        index=None,
    ):

        source_series = pd.Series(
            values,
            dtype=object,
            index=index,
        )

        df = source_series.to_frame(name=column)

        analysis = dc.analyze_datetime_column(
            df,
            column,
            date_format=date_format,
            errors=errors,
            utc=utc,
        )

        plan = dc.build_datetime_storage_plan(
            analysis
        )

        source = dc.validate_datetime_source_contract(
            df,
            analysis,
            plan,
            column=column,
            date_format=date_format,
            errors=errors,
            utc=utc,
        )

        evidence = (
            dc.extract_independent_datetime_source_evidence(
                source,
                date_format=date_format,
                errors=errors,
                utc=utc,
            )
        )

        return df, evidence, analysis, plan

    return build


class TestSourceStorageMissingValues:
    """Verify exact storage for original missing observations."""

    @pytest.mark.parametrize(
        "missing_value",
        [
            pytest.param(None, id="none"),
            pytest.param(pd.NA, id="pandas-na"),
            pytest.param(pd.NaT, id="pandas-nat"),
            pytest.param(float("nan"), id="float-nan"),
            pytest.param(np.nan, id="numpy-nan"),
            pytest.param(
                np.datetime64("NaT"),
                id="numpy-datetime-nat",
            ),
        ],
    )
    def test_original_missing_representations(
        self,
        storage_evidence_factory,
        missing_value,
    ):

        _, evidence, analysis, plan = (
            storage_evidence_factory([
                "1970-01-01T00:00:01",
                missing_value,
                "1970-01-01T00:00:02",
            ])
        )

        assert dc.DATETIME_NAT_TICK == NAT_TICK
        assert plan.target_unit == "s"
        assert plan.storage_ticks == (
            1,
            NAT_TICK,
            2,
        )

        result = dc.validate_datetime_source_storage_ticks(
            evidence,
            analysis,
            plan,
        )

        assert result is None

    @pytest.mark.parametrize(
        "values, expected_ticks",
        [
            pytest.param(
                [
                    None,
                    "1970-01-01T00:00:01",
                    "1970-01-01T00:00:02",
                ],
                (NAT_TICK, 1, 2),
                id="leading-missing",
            ),
            pytest.param(
                [
                    "1970-01-01T00:00:01",
                    None,
                    "1970-01-01T00:00:02",
                ],
                (1, NAT_TICK, 2),
                id="middle-missing",
            ),
            pytest.param(
                [
                    "1970-01-01T00:00:01",
                    "1970-01-01T00:00:02",
                    None,
                ],
                (1, 2, NAT_TICK),
                id="trailing-missing",
            ),
            pytest.param(
                [
                    None,
                    "1970-01-01T00:00:01",
                    pd.NaT,
                    "1970-01-01T00:00:02",
                    pd.NA,
                ],
                (
                    NAT_TICK,
                    1,
                    NAT_TICK,
                    2,
                    NAT_TICK,
                ),
                id="multiple-missing",
            ),
        ],
    )
    def test_missing_positional_identity(
        self,
        storage_evidence_factory,
        values,
        expected_ticks,
    ):

        _, evidence, analysis, plan = (
            storage_evidence_factory(values)
        )

        assert plan.target_unit == "s"
        assert plan.storage_ticks == expected_ticks

        assert (
            dc.validate_datetime_source_storage_ticks(
                evidence,
                analysis,
                plan,
            )
            is None
        )


class TestSourceStorageCoercion:
    """Verify storage for observations coerced to missing."""

    @pytest.mark.parametrize(
        "invalid_value",
        [
            pytest.param(
                "invalid-date",
                id="invalid-text",
            ),
            pytest.param(
                "2026-02-30",
                id="invalid-calendar-date",
            ),
            pytest.param(
                "2026-13-01",
                id="invalid-month",
            ),
        ],
    )
    def test_coerced_invalid_observation(
        self,
        storage_evidence_factory,
        invalid_value,
    ):

        _, evidence, analysis, plan = (
            storage_evidence_factory(
                [
                    "1970-01-01T00:00:01",
                    invalid_value,
                    "1970-01-01T00:00:02",
                ],
                errors="coerce",
            )
        )

        assert plan.target_unit == "s"
        assert plan.storage_ticks == (
            1,
            NAT_TICK,
            2,
        )

        assert (
            dc.validate_datetime_source_storage_ticks(
                evidence,
                analysis,
                plan,
            )
            is None
        )

    def test_mixed_missing_and_coerced_observations(
        self,
        storage_evidence_factory,
    ):

        _, evidence, analysis, plan = (
            storage_evidence_factory(
                [
                    None,
                    "1970-01-01T00:00:01",
                    "invalid-date",
                    pd.NaT,
                    "1970-01-01T00:00:02",
                    "2026-02-30",
                ],
                errors="coerce",
            )
        )

        assert plan.target_unit == "s"

        assert plan.storage_ticks == (
            NAT_TICK,
            1,
            NAT_TICK,
            NAT_TICK,
            2,
            NAT_TICK,
        )

        assert (
            dc.validate_datetime_source_storage_ticks(
                evidence,
                analysis,
                plan,
            )
            is None
        )

    def test_missing_and_coercion_with_duplicate_index(
        self,
        storage_evidence_factory,
    ):

        df, evidence, analysis, plan = (
            storage_evidence_factory(
                [
                    "1970-01-01T00:00:01",
                    None,
                    "invalid-date",
                    "1970-01-01T00:00:02",
                ],
                errors="coerce",
                index=[7, 7, 3, 7],
            )
        )

        assert df.index.tolist() == [7, 7, 3, 7]

        assert plan.storage_ticks == (
            1,
            NAT_TICK,
            NAT_TICK,
            2,
        )

        assert (
            dc.validate_datetime_source_storage_ticks(
                evidence,
                analysis,
                plan,
            )
            is None
        )


class TestSourceStorageMissingCorruption:
    """Reject invalid sentinel placement and tick corruption."""

    @pytest.mark.parametrize(
        "corrupted_ticks",
        [
            pytest.param(
                (NAT_TICK, NAT_TICK, NAT_TICK, 2),
                id="valid-replaced-with-nat",
            ),
            pytest.param(
                (1, 0, NAT_TICK, 2),
                id="original-missing-replaced-with-zero",
            ),
            pytest.param(
                (1, NAT_TICK, 0, 2),
                id="coerced-replaced-with-zero",
            ),
            pytest.param(
                (NAT_TICK, 1, NAT_TICK, 2),
                id="swapped-original-missing",
            ),
            pytest.param(
                (1, NAT_TICK, 2, NAT_TICK),
                id="swapped-coerced-missing",
            ),
            pytest.param(
                (NAT_TICK, NAT_TICK, NAT_TICK, NAT_TICK),
                id="all-ticks-replaced-with-nat",
            ),
        ],
    )
    def test_reject_corrupted_missing_ticks(
        self,
        storage_evidence_factory,
        corrupted_ticks,
    ):

        _, evidence, analysis, plan = (
            storage_evidence_factory(
                [
                    "1970-01-01T00:00:01",
                    None,
                    "invalid-date",
                    "1970-01-01T00:00:02",
                ],
                errors="coerce",
            )
        )

        assert plan.storage_ticks == (
            1,
            NAT_TICK,
            NAT_TICK,
            2,
        )

        corrupted_plan = replace(
            plan,
            storage_ticks=corrupted_ticks,
        )

        with pytest.raises(dc.DatetimeSafetyError):

            dc.validate_datetime_source_storage_ticks(
                evidence,
                analysis,
                corrupted_plan,
            )

    def test_reject_wrong_epoch_with_correct_missing_ticks(
        self,
        storage_evidence_factory,
    ):

        _, evidence, analysis, plan = (
            storage_evidence_factory(
                [
                    "1970-01-01T00:00:01",
                    None,
                    "invalid-date",
                    "1970-01-01T00:00:02",
                ],
                errors="coerce",
            )
        )

        corrupted_plan = replace(
            plan,
            storage_ticks=(
                1,
                NAT_TICK,
                NAT_TICK,
                3,
            ),
        )

        with pytest.raises(
            dc.DatetimeSafetyError,
            match="Source storage tick mismatch at position 3",
        ):

            dc.validate_datetime_source_storage_ticks(
                evidence,
                analysis,
                corrupted_plan,
            )

class TestSourceStorageExactArithmetic:
    """Verify exact source epoch and storage tick equivalence."""

    @pytest.mark.parametrize(
        "unit, expected_ticks",
        [
            pytest.param(
                "s",
                (-1, 0, 1),
                id="seconds",
            ),
            pytest.param(
                "ms",
                (-1000, 0, 1000),
                id="milliseconds",
            ),
            pytest.param(
                "us",
                (-1_000_000, 0, 1_000_000),
                id="microseconds",
            ),
            pytest.param(
                "ns",
                (-1_000_000_000, 0, 1_000_000_000),
                id="nanoseconds",
            ),
        ],
    )
    def test_exact_resolution_across_epoch_signs(
        self,
        storage_evidence_factory,
        unit,
        expected_ticks,
    ):

        _, evidence, analysis, plan = (
            storage_evidence_factory([
                "1969-12-31T23:59:59",
                "1970-01-01T00:00:00",
                "1970-01-01T00:00:01",
            ])
        )

        assert plan.target_unit == "s"
        assert plan.storage_ticks == (-1, 0, 1)

        candidate_plan = replace(
            plan,
            target_unit=unit,
            storage_ticks=expected_ticks,
        )

        assert (
            dc.validate_datetime_source_storage_ticks(
                evidence,
                analysis,
                candidate_plan,
            )
            is None
        )

    @pytest.mark.parametrize(
        "values, expected_unit, expected_ticks",
        [
            pytest.param(
                [
                    "1970-01-01T00:00:00.001",
                    "1970-01-01T00:00:00.002",
                ],
                "ms",
                (1, 2),
                id="positive-milliseconds",
            ),
            pytest.param(
                [
                    "1970-01-01T00:00:00.000001",
                    "1970-01-01T00:00:00.000002",
                ],
                "us",
                (1, 2),
                id="positive-microseconds",
            ),
            pytest.param(
                [
                    "1970-01-01T00:00:00.000000001",
                    "1970-01-01T00:00:00.000000002",
                ],
                "ns",
                (1, 2),
                id="positive-nanoseconds",
            ),
            pytest.param(
                [
                    "1969-12-31T23:59:59.999",
                    "1970-01-01T00:00:00.001",
                ],
                "ms",
                (-1, 1),
                id="negative-milliseconds",
            ),
            pytest.param(
                [
                    "1969-12-31T23:59:59.999999",
                    "1970-01-01T00:00:00.000001",
                ],
                "us",
                (-1, 1),
                id="negative-microseconds",
            ),
            pytest.param(
                [
                    "1969-12-31T23:59:59.999999999",
                    "1970-01-01T00:00:00.000000001",
                ],
                "ns",
                (-1, 1),
                id="negative-nanoseconds",
            ),
        ],
    )
    def test_exact_fractional_epoch_precision(
        self,
        storage_evidence_factory,
        values,
        expected_unit,
        expected_ticks,
    ):

        _, evidence, analysis, plan = (
            storage_evidence_factory(values)
        )

        assert plan.target_unit == expected_unit
        assert plan.storage_ticks == expected_ticks

        assert (
            dc.validate_datetime_source_storage_ticks(
                evidence,
                analysis,
                plan,
            )
            is None
        )

    @pytest.mark.parametrize(
        "target_unit, corrupted_ticks",
        [
            pytest.param(
                "s",
                (1, 2),
                id="nanoseconds-to-seconds",
            ),
            pytest.param(
                "ms",
                (1000, 2000),
                id="nanoseconds-to-milliseconds",
            ),
            pytest.param(
                "us",
                (1_000_000, 2_000_000),
                id="nanoseconds-to-microseconds",
            ),
        ],
    )
    def test_reject_inexact_coarser_resolution(
        self,
        storage_evidence_factory,
        target_unit,
        corrupted_ticks,
    ):

        _, evidence, analysis, plan = (
            storage_evidence_factory([
                "1970-01-01T00:00:01.000000001",
                "1970-01-01T00:00:02.000000001",
            ])
        )

        assert plan.target_unit == "ns"
        assert plan.storage_ticks == (
            1_000_000_001,
            2_000_000_001,
        )

        corrupted_plan = replace(
            plan,
            target_unit=target_unit,
            storage_ticks=corrupted_ticks,
        )

        with pytest.raises(
            dc.DatetimeSafetyError,
            match=(
                "Source epoch is not exactly "
                "representable at position 0"
            ),
        ):
            dc.validate_datetime_source_storage_ticks(
                evidence,
                analysis,
                corrupted_plan,
            )

    @pytest.mark.parametrize(
        "corrupted_ticks, expected_position",
        [
            pytest.param(
                (3, 2),
                0,
                id="incorrect-first-tick",
            ),
            pytest.param(
                (1, 3),
                1,
                id="incorrect-second-tick",
            ),
            pytest.param(
                (2, 1),
                0,
                id="swapped-ticks",
            ),
            pytest.param(
                (-1, 2),
                0,
                id="incorrect-sign",
            ),
            pytest.param(
                (0, 2),
                0,
                id="incorrect-zero",
            ),
            pytest.param(
                (1, 1),
                1,
                id="duplicated-tick",
            ),
        ],
    )
    def test_reject_incorrect_valid_integer_ticks(
        self,
        storage_evidence_factory,
        corrupted_ticks,
        expected_position,
    ):

        _, evidence, analysis, plan = (
            storage_evidence_factory([
                "1970-01-01T00:00:01",
                "1970-01-01T00:00:02",
            ])
        )

        assert plan.target_unit == "s"
        assert plan.storage_ticks == (1, 2)

        corrupted_plan = replace(
            plan,
            storage_ticks=corrupted_ticks,
        )

        with pytest.raises(
            dc.DatetimeSafetyError,
            match=(
                "Source storage tick mismatch "
                f"at position {expected_position}"
            ),
        ):
            dc.validate_datetime_source_storage_ticks(
                evidence,
                analysis,
                corrupted_plan,
            )

    @pytest.mark.parametrize(
        "incorrect_unit",
        [
            pytest.param("ms", id="seconds-as-milliseconds"),
            pytest.param("us", id="seconds-as-microseconds"),
            pytest.param("ns", id="seconds-as-nanoseconds"),
        ],
    )
    def test_reject_unit_change_without_tick_conversion(
        self,
        storage_evidence_factory,
        incorrect_unit,
    ):

        _, evidence, analysis, plan = (
            storage_evidence_factory([
                "1970-01-01T00:00:01",
                "1970-01-01T00:00:02",
            ])
        )

        assert plan.target_unit == "s"
        assert plan.storage_ticks == (1, 2)

        corrupted_plan = replace(
            plan,
            target_unit=incorrect_unit,
        )

        with pytest.raises(
            dc.DatetimeSafetyError,
            match="Source storage tick mismatch at position 0",
        ):
            dc.validate_datetime_source_storage_ticks(
                evidence,
                analysis,
                corrupted_plan,
            )

    @pytest.mark.parametrize(
        "target_unit, corrupted_ticks",
        [
            pytest.param(
                "s",
                (-1, 1),
                id="negative-precision-loss-seconds",
            ),
            pytest.param(
                "ms",
                (-1, 1),
                id="negative-precision-loss-milliseconds",
            ),
            pytest.param(
                "us",
                (-1, 1),
                id="negative-precision-loss-microseconds",
            ),
        ],
    )
    def test_reject_negative_epoch_precision_loss(
        self,
        storage_evidence_factory,
        target_unit,
        corrupted_ticks,
    ):

        _, evidence, analysis, plan = (
            storage_evidence_factory([
                "1969-12-31T23:59:59.999999999",
                "1970-01-01T00:00:00.000000001",
            ])
        )

        assert plan.target_unit == "ns"
        assert plan.storage_ticks == (-1, 1)

        corrupted_plan = replace(
            plan,
            target_unit=target_unit,
            storage_ticks=corrupted_ticks,
        )

        with pytest.raises(
            dc.DatetimeSafetyError,
            match=(
                "Source epoch is not exactly "
                "representable at position 0"
            ),
        ):
            dc.validate_datetime_source_storage_ticks(
                evidence,
                analysis,
                corrupted_plan,
            )

class TestSourceStorageIntegerBoundaries:
    """Verify exact storage at integer and calendar boundaries."""

    @pytest.mark.parametrize(
        "value, expected_tick",
        [
            pytest.param(
                "1677-09-21T00:12:43.145224193",
                -(2**63) + 1,
                id="minimum-valid-nanosecond",
            ),
            pytest.param(
                "1677-09-21T00:12:43.145224194",
                -(2**63) + 2,
                id="minimum-plus-one",
            ),
            pytest.param(
                "2262-04-11T23:47:16.854775806",
                (2**63) - 2,
                id="maximum-minus-one",
            ),
            pytest.param(
                "2262-04-11T23:47:16.854775807",
                (2**63) - 1,
                id="maximum-valid-nanosecond",
            ),
        ],
    )
    def test_valid_nanosecond_boundaries(
        self,
        storage_evidence_factory,
        value,
        expected_tick,
    ):
        _, evidence, analysis, plan = (
            storage_evidence_factory([value])
        )

        assert plan.target_unit == "ns"
        assert plan.storage_ticks == (expected_tick,)

        assert (
            dc.validate_datetime_source_storage_ticks(
                evidence,
                analysis,
                plan,
            )
            is None
        )

    def test_both_nanosecond_boundaries_in_same_column(
        self,
        storage_evidence_factory,
    ):
        _, evidence, analysis, plan = (
            storage_evidence_factory([
                "1677-09-21T00:12:43.145224193",
                "1970-01-01T00:00:00",
                "2262-04-11T23:47:16.854775807",
            ])
        )

        assert plan.target_unit == "ns"

        assert plan.storage_ticks == (
            -(2**63) + 1,
            0,
            (2**63) - 1,
        )

        assert (
            dc.validate_datetime_source_storage_ticks(
                evidence,
                analysis,
                plan,
            )
            is None
        )

    @pytest.mark.parametrize(
        "corrupted_tick",
        [
            pytest.param(
                -(2**63) - 1,
                id="below-int64-minimum",
            ),
            pytest.param(
                -(2**63),
                id="reserved-nat-sentinel",
            ),
            pytest.param(
                2**63,
                id="above-int64-maximum",
            ),
            pytest.param(
                10**100,
                id="arbitrary-precision-positive-overflow",
            ),
            pytest.param(
                -(10**100),
                id="arbitrary-precision-negative-overflow",
            ),
        ],
    )
    def test_reject_invalid_integer_boundaries(
        self,
        storage_evidence_factory,
        corrupted_tick,
    ):
        _, evidence, analysis, plan = (
            storage_evidence_factory([
                "1970-01-01T00:00:00.000000001",
            ])
        )

        assert plan.target_unit == "ns"
        assert plan.storage_ticks == (1,)

        corrupted_plan = replace(
            plan,
            storage_ticks=(corrupted_tick,),
        )

        with pytest.raises(dc.DatetimeSafetyError):
            dc.validate_datetime_source_storage_ticks(
                evidence,
                analysis,
                corrupted_plan,
            )

    @pytest.mark.parametrize(
        "value, expected_tick",
        [
            pytest.param(
                "1500-01-01T00:00:00",
                -14_831_769_600,
                id="before-nanosecond-calendar-range",
            ),
            pytest.param(
                "2500-01-01T00:00:00",
                16_725_225_600,
                id="after-nanosecond-calendar-range",
            ),
        ],
    )
    def test_extended_calendar_exact_seconds(
        self,
        storage_evidence_factory,
        value,
        expected_tick,
    ):
        _, evidence, analysis, plan = (
            storage_evidence_factory([value])
        )

        assert plan.target_unit == "s"
        assert plan.storage_ticks == (expected_tick,)

        assert (
            dc.validate_datetime_source_storage_ticks(
                evidence,
                analysis,
                plan,
            )
            is None
        )

    @pytest.mark.parametrize(
        "value",
        [
            pytest.param(
                "1500-01-01T00:00:00",
                id="negative-nanosecond-overflow",
            ),
            pytest.param(
                "2500-01-01T00:00:00",
                id="positive-nanosecond-overflow",
            ),
        ],
    )
    def test_reject_infeasible_finer_resolution(
        self,
        storage_evidence_factory,
        value,
    ):
        _, evidence, analysis, plan = (
            storage_evidence_factory([value])
        )

        assert plan.target_unit == "s"

        # Exact multiplication is possible in Python,
        # but the result cannot fit in signed int64.
        exact_epoch = (
            plan.storage_ticks[0] * 1_000_000_000
        )

        assert not (
            -(2**63) + 1
            <= exact_epoch
            <= (2**63) - 1
        )

        # Keep the recorded tick structurally valid
        # to exercise source representability checks.
        corrupted_plan = replace(
            plan,
            target_unit="ns",
            storage_ticks=(0,),
        )

        with pytest.raises(
            dc.DatetimeSafetyError,
            match=(
                "Source epoch is not exactly "
                "representable at position 0"
            ),
        ):
            dc.validate_datetime_source_storage_ticks(
                evidence,
                analysis,
                corrupted_plan,
            )

    @pytest.mark.parametrize(
        "value, corrupted_tick",
        [
            pytest.param(
                "1677-09-21T00:12:43.145224193",
                -(2**63) + 2,
                id="minimum-boundary-shift",
            ),
            pytest.param(
                "2262-04-11T23:47:16.854775807",
                (2**63) - 2,
                id="maximum-boundary-shift",
            ),
        ],
    )
    def test_reject_boundary_precision_corruption(
        self,
        storage_evidence_factory,
        value,
        corrupted_tick,
    ):
        _, evidence, analysis, plan = (
            storage_evidence_factory([value])
        )

        assert plan.target_unit == "ns"

        corrupted_plan = replace(
            plan,
            storage_ticks=(corrupted_tick,),
        )

        with pytest.raises(
            dc.DatetimeSafetyError,
            match="Source storage tick mismatch at position 0",
        ):
            dc.validate_datetime_source_storage_ticks(
                evidence,
                analysis,
                corrupted_plan,
            )

class TestSourceStorageTimezoneArithmetic:
    """Verify absolute epoch and local wall-clock storage safety."""

    @pytest.mark.parametrize(
        "values, expected_offset, expected_ticks",
        [
            pytest.param(
                [
                    "1970-01-01T05:30:01+05:30",
                    "1970-01-01T05:30:02+05:30",
                ],
                330,
                (1, 2),
                id="positive-five-thirty",
            ),
            pytest.param(
                [
                    "1969-12-31T19:00:01-05:00",
                    "1969-12-31T19:00:02-05:00",
                ],
                -300,
                (1, 2),
                id="negative-five-hours",
            ),
            pytest.param(
                [
                    "1970-01-01T05:45:01+05:45",
                    "1970-01-01T05:45:02+05:45",
                ],
                345,
                (1, 2),
                id="positive-five-forty-five",
            ),
            pytest.param(
                [
                    "1969-12-31T20:30:01-03:30",
                    "1969-12-31T20:30:02-03:30",
                ],
                -210,
                (1, 2),
                id="negative-three-thirty",
            ),
            pytest.param(
                [
                    "1970-01-01T00:00:01+00:00",
                    "1970-01-01T00:00:02+00:00",
                ],
                0,
                (1, 2),
                id="explicit-zero-offset",
            ),
        ],
    )
    def test_fixed_offset_absolute_epoch(
        self,
        storage_evidence_factory,
        values,
        expected_offset,
        expected_ticks,
    ):
        _, evidence, analysis, plan = (
            storage_evidence_factory(values)
        )

        assert plan.target_unit == "s"
        assert plan.timezone_offset_minutes == expected_offset
        assert plan.storage_ticks == expected_ticks

        assert (
            dc.validate_datetime_source_storage_ticks(
                evidence,
                analysis,
                plan,
            )
            is None
        )

    @pytest.mark.parametrize(
        "values, expected_ticks",
        [
            pytest.param(
                [
                    "1970-01-01T05:30:01+05:30",
                    "1969-12-31T19:00:01-05:00",
                ],
                (1, 1),
                id="same-instant-different-offsets",
            ),
            pytest.param(
                [
                    "1970-01-01T05:30:01+05:30",
                    "1969-12-31T19:00:02-05:00",
                ],
                (1, 2),
                id="different-instants-different-offsets",
            ),
            pytest.param(
                [
                    "1970-01-01T05:29:59+05:30",
                    "1969-12-31T19:00:00-05:00",
                    "1970-01-01T00:00:01+00:00",
                ],
                (-1, 0, 1),
                id="negative-zero-positive-utc",
            ),
        ],
    )
    def test_utc_normalization_preserves_instants(
        self,
        storage_evidence_factory,
        values,
        expected_ticks,
    ):
        _, evidence, analysis, plan = (
            storage_evidence_factory(
                values,
                utc=True,
            )
        )

        assert plan.utc is True
        assert plan.target_unit == "s"
        assert plan.timezone_offset_minutes == 0
        assert plan.storage_ticks == expected_ticks

        assert (
            dc.validate_datetime_source_storage_ticks(
                evidence,
                analysis,
                plan,
            )
            is None
        )

    @pytest.mark.parametrize(
        "values, expected_offset, expected_ticks",
        [
            pytest.param(
                [
                    "1970-01-01T00:00:00+05:30",
                    "1970-01-01T00:00:01+05:30",
                ],
                330,
                (-19_800, -19_799),
                id="previous-utc-calendar-day",
            ),
            pytest.param(
                [
                    "1969-12-31T23:59:59-05:00",
                    "1970-01-01T00:00:00-05:00",
                ],
                -300,
                (17_999, 18_000),
                id="next-utc-calendar-day",
            ),
        ],
    )
    def test_timezone_calendar_day_crossing(
        self,
        storage_evidence_factory,
        values,
        expected_offset,
        expected_ticks,
    ):
        _, evidence, analysis, plan = (
            storage_evidence_factory(values)
        )

        assert plan.target_unit == "s"
        assert plan.timezone_offset_minutes == expected_offset
        assert plan.storage_ticks == expected_ticks

        assert (
            dc.validate_datetime_source_storage_ticks(
                evidence,
                analysis,
                plan,
            )
            is None
        )

    @pytest.mark.parametrize(
        "values, expected_offset",
        [
            pytest.param(
                [
                    "1970-01-01T05:29:59.999999999+05:30",
                    "1970-01-01T05:30:00.000000001+05:30",
                ],
                330,
                id="positive-offset-nanoseconds",
            ),
            pytest.param(
                [
                    "1969-12-31T18:59:59.999999999-05:00",
                    "1969-12-31T19:00:00.000000001-05:00",
                ],
                -300,
                id="negative-offset-nanoseconds",
            ),
        ],
    )
    def test_timezone_nanosecond_precision(
        self,
        storage_evidence_factory,
        values,
        expected_offset,
    ):
        _, evidence, analysis, plan = (
            storage_evidence_factory(values)
        )

        assert plan.target_unit == "ns"
        assert plan.timezone_offset_minutes == expected_offset
        assert plan.storage_ticks == (-1, 1)

        assert (
            dc.validate_datetime_source_storage_ticks(
                evidence,
                analysis,
                plan,
            )
            is None
        )

    @pytest.mark.parametrize(
        "utc, expected_offset",
        [
            pytest.param(
                False,
                330,
                id="preserved-fixed-offset",
            ),
            pytest.param(
                True,
                0,
                id="normalized-utc",
            ),
        ],
    )
    def test_timezone_missing_and_coerced_values(
        self,
        storage_evidence_factory,
        utc,
        expected_offset,
    ):
        _, evidence, analysis, plan = (
            storage_evidence_factory(
                [
                    "1970-01-01T05:30:01+05:30",
                    None,
                    "invalid-date",
                    "1970-01-01T05:30:02+05:30",
                ],
                errors="coerce",
                utc=utc,
            )
        )

        assert plan.target_unit == "s"
        assert plan.timezone_offset_minutes == expected_offset

        assert plan.storage_ticks == (
            1,
            NAT_TICK,
            NAT_TICK,
            2,
        )

        assert (
            dc.validate_datetime_source_storage_ticks(
                evidence,
                analysis,
                plan,
            )
            is None
        )

    @pytest.mark.parametrize(
        "corrupted_ticks",
        [
            pytest.param(
                (19_801, 19_802),
                id="local-wall-clock-stored-as-epoch",
            ),
            pytest.param(
                (-19_799, -19_798),
                id="offset-subtracted-twice",
            ),
            pytest.param(
                (39_601, 39_602),
                id="offset-added-twice",
            ),
        ],
    )
    def test_reject_incorrect_timezone_adjusted_ticks(
        self,
        storage_evidence_factory,
        corrupted_ticks,
    ):
        _, evidence, analysis, plan = (
            storage_evidence_factory([
                "1970-01-01T05:30:01+05:30",
                "1970-01-01T05:30:02+05:30",
            ])
        )

        assert plan.target_unit == "s"
        assert plan.timezone_offset_minutes == 330
        assert plan.storage_ticks == (1, 2)

        corrupted_plan = replace(
            plan,
            storage_ticks=corrupted_ticks,
        )

        # Confirm that the corrupted ticks are structurally
        # valid before exercising source equivalence.
        dc.validate_datetime_plan_structure(
            analysis,
            corrupted_plan,
        )

        with pytest.raises(
            dc.DatetimeSafetyError,
            match="Source storage tick mismatch at position 0",
        ):
            dc.validate_datetime_source_storage_ticks(
                evidence,
                analysis,
                corrupted_plan,
            )

    @pytest.mark.parametrize(
        "value, expected_tick, target_offset",
        [
            pytest.param(
                "2262-04-11T23:47:16.854775807+00:00",
                (2**63) - 1,
                1,
                id="positive-wall-clock-overflow",
            ),
            pytest.param(
                "1677-09-21T00:12:43.145224193+00:00",
                -(2**63) + 1,
                -1,
                id="negative-wall-clock-overflow",
            ),
        ],
    )
    def test_reject_timezone_wall_clock_overflow(
        self,
        storage_evidence_factory,
        value,
        expected_tick,
        target_offset,
    ):
        _, evidence, analysis, plan = (
            storage_evidence_factory([value])
        )

        assert plan.target_unit == "ns"
        assert plan.timezone_offset_minutes == 0
        assert plan.storage_ticks == (expected_tick,)

        corrupted_plan = replace(
            plan,
            timezone_offset_minutes=target_offset,
        )

        # Absolute epoch remains unchanged, but the
        # requested local wall-clock epoch exceeds int64.
        wall_epoch = (
            expected_tick
            + target_offset * 60 * 1_000_000_000
        )

        assert not (
            -(2**63) + 1
            <= wall_epoch
            <= (2**63) - 1
        )

        with pytest.raises(dc.DatetimeSafetyError):
            dc.validate_datetime_source_storage_ticks(
                evidence,
                analysis,
                corrupted_plan,
            )

class TestSourceStorageStructuralSemanticCorruption:
    """Reject malformed and semantically inconsistent evidence."""

    @pytest.mark.parametrize(
        "argument",
        [
            "evidence",
            "analysis",
            "plan",
        ],
    )
    @pytest.mark.parametrize(
        "invalid_object",
        [
            pytest.param(None, id="none"),
            pytest.param({}, id="dictionary"),
            pytest.param(object(), id="arbitrary-object"),
        ],
    )
    def test_reject_invalid_argument_types(
        self,
        storage_evidence_factory,
        argument,
        invalid_object,
    ):
        _, evidence, analysis, plan = (
            storage_evidence_factory([
                "1970-01-01T00:00:01",
                "1970-01-01T00:00:02",
            ])
        )

        arguments = {
            "evidence": evidence,
            "analysis": analysis,
            "plan": plan,
        }

        arguments[argument] = invalid_object

        with pytest.raises(dc.DatetimeSafetyError):
            dc.validate_datetime_source_storage_ticks(
                arguments["evidence"],
                arguments["analysis"],
                arguments["plan"],
            )

    @pytest.mark.parametrize(
        "invalid_tick",
        [
            pytest.param(True, id="boolean"),
            pytest.param(1.0, id="float"),
            pytest.param("1", id="string"),
            pytest.param(None, id="none"),
            pytest.param(np.int64(1), id="numpy-int64"),
            pytest.param(np.int32(1), id="numpy-int32"),
            pytest.param(np.uint64(1), id="numpy-uint64"),
        ],
    )
    def test_reject_non_native_integer_ticks(
        self,
        storage_evidence_factory,
        invalid_tick,
    ):
        _, evidence, analysis, plan = (
            storage_evidence_factory([
                "1970-01-01T00:00:01",
                "1970-01-01T00:00:02",
            ])
        )

        assert plan.storage_ticks == (1, 2)

        corrupted_plan = replace(
            plan,
            storage_ticks=(invalid_tick, 2),
        )

        with pytest.raises(dc.DatetimeSafetyError):
            dc.validate_datetime_source_storage_ticks(
                evidence,
                analysis,
                corrupted_plan,
            )

    @pytest.mark.parametrize(
        "invalid_unit",
        [
            pytest.param("D", id="days"),
            pytest.param("h", id="hours"),
            pytest.param("m", id="minutes"),
            pytest.param("ps", id="picoseconds"),
            pytest.param("NS", id="uppercase-unit"),
            pytest.param("", id="empty-unit"),
            pytest.param(None, id="none-unit"),
            pytest.param(1, id="integer-unit"),
        ],
    )
    def test_reject_invalid_storage_units(
        self,
        storage_evidence_factory,
        invalid_unit,
    ):
        _, evidence, analysis, plan = (
            storage_evidence_factory([
                "1970-01-01T00:00:01",
                "1970-01-01T00:00:02",
            ])
        )

        corrupted_plan = replace(
            plan,
            target_unit=invalid_unit,
        )

        with pytest.raises(dc.DatetimeSafetyError):
            dc.validate_datetime_source_storage_ticks(
                evidence,
                analysis,
                corrupted_plan,
            )

    @pytest.mark.parametrize(
        "invalid_offset",
        [
            pytest.param(1440, id="positive-out-of-range"),
            pytest.param(-1440, id="negative-out-of-range"),
            pytest.param(True, id="boolean-offset"),
            pytest.param(330.0, id="float-offset"),
            pytest.param("330", id="string-offset"),
            pytest.param(
                np.int64(330),
                id="numpy-integer-offset",
            ),
        ],
    )
    def test_reject_invalid_timezone_offsets(
        self,
        storage_evidence_factory,
        invalid_offset,
    ):
        _, evidence, analysis, plan = (
            storage_evidence_factory([
                "1970-01-01T05:30:01+05:30",
                "1970-01-01T05:30:02+05:30",
            ])
        )

        assert plan.timezone_offset_minutes == 330

        corrupted_plan = replace(
            plan,
            timezone_offset_minutes=invalid_offset,
        )

        with pytest.raises(dc.DatetimeSafetyError):
            dc.validate_datetime_source_storage_ticks(
                evidence,
                analysis,
                corrupted_plan,
            )

    @pytest.mark.parametrize(
        "corrupted_ticks",
        [
            pytest.param((), id="empty-tuple"),
            pytest.param((1,), id="missing-tick"),
            pytest.param((1, 2, 3), id="additional-tick"),
            pytest.param([1, 2], id="list-container"),
            pytest.param(None, id="none-container"),
        ],
    )
    def test_reject_invalid_storage_tick_containers(
        self,
        storage_evidence_factory,
        corrupted_ticks,
    ):
        _, evidence, analysis, plan = (
            storage_evidence_factory([
                "1970-01-01T00:00:01",
                "1970-01-01T00:00:02",
            ])
        )

        corrupted_plan = replace(
            plan,
            storage_ticks=corrupted_ticks,
        )

        with pytest.raises(dc.DatetimeSafetyError):
            dc.validate_datetime_source_storage_ticks(
                evidence,
                analysis,
                corrupted_plan,
            )

    @pytest.mark.parametrize(
        "field, corrupted_value",
        [
            pytest.param(
                "total_count", 3,
                id="incorrect-total-count",
            ),
            pytest.param(
                "valid_count", 1,
                id="incorrect-valid-count",
            ),
            pytest.param(
                "original_missing_count", 1,
                id="fabricated-missing-count",
            ),
            pytest.param(
                "invalid_count", 1,
                id="fabricated-invalid-count",
            ),
            pytest.param(
                "total_count", 2.0,
                id="non-native-count",
            ),
        ],
    )
    def test_reject_corrupted_plan_counts(
        self,
        storage_evidence_factory,
        field,
        corrupted_value,
    ):
        _, evidence, analysis, plan = (
            storage_evidence_factory([
                "1970-01-01T00:00:01",
                "1970-01-01T00:00:02",
            ])
        )

        corrupted_plan = replace(
            plan,
            **{field: corrupted_value},
        )

        with pytest.raises(dc.DatetimeSafetyError):
            dc.validate_datetime_source_storage_ticks(
                evidence,
                analysis,
                corrupted_plan,
            )

    @pytest.mark.parametrize(
        "argument",
        ["evidence", "analysis", "plan"],
    )
    def test_reject_inconsistent_column_identity(
        self,
        storage_evidence_factory,
        argument,
    ):
        _, evidence, analysis, plan = (
            storage_evidence_factory([
                "1970-01-01T00:00:01",
                "1970-01-01T00:00:02",
            ])
        )

        arguments = {
            "evidence": evidence,
            "analysis": analysis,
            "plan": plan,
        }

        arguments[argument] = replace(
            arguments[argument],
            column="different_column",
        )

        with pytest.raises(dc.DatetimeSafetyError):
            dc.validate_datetime_source_storage_ticks(
                arguments["evidence"],
                arguments["analysis"],
                arguments["plan"],
            )

    @pytest.mark.parametrize(
        "argument",
        ["evidence", "analysis"],
    )
    def test_reject_swapped_source_observations(
        self,
        storage_evidence_factory,
        argument,
    ):
        _, evidence, analysis, plan = (
            storage_evidence_factory([
                "1970-01-01T00:00:01",
                "1970-01-01T00:00:02",
            ])
        )

        arguments = {
            "evidence": evidence,
            "analysis": analysis,
        }

        original = arguments[argument]

        arguments[argument] = replace(
            original,
            parsed_values=tuple(
                reversed(original.parsed_values)
            ),
        )

        with pytest.raises(dc.DatetimeSafetyError):
            dc.validate_datetime_source_storage_ticks(
                arguments["evidence"],
                arguments["analysis"],
                plan,
            )

    def test_reject_changed_source_timestamp(
        self,
        storage_evidence_factory,
    ):
        _, evidence, analysis, plan = (
            storage_evidence_factory([
                "1970-01-01T00:00:01",
                "1970-01-01T00:00:02",
            ])
        )

        _, different_evidence, _, _ = (
            storage_evidence_factory([
                "1970-01-01T00:00:03",
                "1970-01-01T00:00:02",
            ])
        )

        corrupted_evidence = replace(
            evidence,
            parsed_values=different_evidence.parsed_values,
        )

        with pytest.raises(dc.DatetimeSafetyError):
            dc.validate_datetime_source_storage_ticks(
                corrupted_evidence,
                analysis,
                plan,
            )

    def test_reject_swapped_missing_origins(
        self,
        storage_evidence_factory,
    ):
        _, evidence, analysis, plan = (
            storage_evidence_factory(
                [
                    "1970-01-01T00:00:01",
                    None,
                    "invalid-date",
                    "1970-01-01T00:00:02",
                ],
                errors="coerce",
            )
        )

        assert evidence.original_missing_positions == (1,)
        assert evidence.coerced_positions == (2,)

        assert plan.storage_ticks == (
            1,
            NAT_TICK,
            NAT_TICK,
            2,
        )

        corrupted_evidence = replace(
            evidence,
            original_missing_positions=(2,),
            coerced_positions=(1,),
        )

        # Aggregate counts remain unchanged.
        assert (
            corrupted_evidence.original_missing_count
            == evidence.original_missing_count
        )

        assert (
            corrupted_evidence.invalid_count
            == evidence.invalid_count
        )

        assert (
            corrupted_evidence.missing_positions
            == evidence.missing_positions
        )

        with pytest.raises(dc.DatetimeSafetyError):
            dc.validate_datetime_source_storage_ticks(
                corrupted_evidence,
                analysis,
                plan,
            )

    def test_reject_coordinated_analysis_plan_corruption(
        self,
        storage_evidence_factory,
    ):
        _, evidence, analysis, plan = (
            storage_evidence_factory([
                "1970-01-01T00:00:01",
                "1970-01-01T00:00:02",
            ])
        )

        _, _, different_analysis, different_plan = (
            storage_evidence_factory([
                "1970-01-01T00:00:03",
                "1970-01-01T00:00:02",
            ])
        )

        assert plan.storage_ticks == (1, 2)
        assert different_plan.storage_ticks == (3, 2)

        # The alternative analysis and plan are internally
        # consistent, but disagree with independent evidence.
        dc.validate_datetime_plan_structure(
            different_analysis,
            different_plan,
        )

        with pytest.raises(dc.DatetimeSafetyError):
            dc.validate_datetime_source_storage_ticks(
                evidence,
                different_analysis,
                different_plan,
            )

class TestSourceStorageRequiredDependencies:
    """Verify required source-storage dependency interactions."""

    @pytest.mark.parametrize(
        "values, errors, utc, expected_offset, expected_ticks",
        [
            pytest.param(
                [
                    "1970-01-01T00:00:01",
                    "1970-01-01T00:00:02",
                ],
                "raise",
                False,
                None,
                (1, 2),
                id="strict-naive-conversion",
            ),
            pytest.param(
                [
                    "1970-01-01T00:00:01",
                    None,
                    "invalid-date",
                    "1970-01-01T00:00:02",
                ],
                "coerce",
                False,
                None,
                (1, NAT_TICK, NAT_TICK, 2),
                id="missing-and-coercion",
            ),
            pytest.param(
                [
                    "1970-01-01T05:30:01+05:30",
                    "1970-01-01T05:30:02+05:30",
                ],
                "raise",
                False,
                330,
                (1, 2),
                id="fixed-timezone-offset",
            ),
            pytest.param(
                [
                    "1970-01-01T05:30:01+05:30",
                    "1969-12-31T19:00:02-05:00",
                ],
                "raise",
                True,
                0,
                (1, 2),
                id="utc-normalization",
            ),
        ],
    )
    def test_required_dependency_interactions(
        self,
        storage_evidence_factory,
        monkeypatch,
        values,
        errors,
        utc,
        expected_offset,
        expected_ticks,
    ):
        # Construct genuine evidence before installing spies.
        _, evidence, analysis, plan = (
            storage_evidence_factory(
                values,
                errors=errors,
                utc=utc,
            )
        )

        assert plan.target_unit == "s"
        assert plan.storage_ticks == expected_ticks
        assert (
            plan.timezone_offset_minutes
            == expected_offset
        )

        required_dependencies = (
            "validate_datetime_plan_structure",
            "validate_datetime_source_metadata_and_counts",
            "validate_datetime_source_positions",
            "validate_datetime_source_observations",
            "validate_datetime_storage_context",
            "validate_storage_unit",
            "extract_datetime_observation_identity",
            "validate_datetime_tick_structure",
            "calculate_exact_storage_ticks",
            "validate_datetime_storage_tick",
        )

        spies = {}

        # Preserve the real dependency implementations.
        for name in required_dependencies:
            original = getattr(dc, name)

            spy = Mock(
                name=name,
                wraps=original,
            )

            monkeypatch.setattr(dc, name, spy)

            spies[name] = spy

        result = dc.validate_datetime_source_storage_ticks(
            evidence,
            analysis,
            plan,
        )

        assert result is None

        # Every required dependency must participate.
        for name, spy in spies.items():
            assert spy.called, (
                f"Required dependency was not invoked: {name}"
            )

        # Verify structural validation receives the
        # original analysis and plan objects.
        structure_call = spies[
            "validate_datetime_plan_structure"
        ].call_args_list[0]

        assert structure_call.args[0] is analysis
        assert structure_call.args[1] is plan
        assert structure_call.kwargs == {}

        # Verify source validators receive the original
        # evidence objects, not regenerated replacements.
        source_validators = (
            "validate_datetime_source_metadata_and_counts",
            "validate_datetime_source_positions",
            "validate_datetime_source_observations",
        )

        for name in source_validators:
            spy = spies[name]

            for recorded_call in spy.call_args_list:
                assert recorded_call.args[0] is evidence
                assert recorded_call.args[1] is analysis
                assert recorded_call.args[2] is plan
                assert recorded_call.kwargs == {}

        # Verify the selected storage context.
        spies[
            "validate_datetime_storage_context"
        ].assert_any_call(
            "s",
            expected_offset,
        )

        spies[
            "validate_storage_unit"
        ].assert_any_call("s")

        # Verify independent observation identity
        # extraction receives original observations.
        identity_spy = spies[
            "extract_datetime_observation_identity"
        ]

        for parsed in evidence.parsed_values:
            assert any(
                recorded_call.args
                and recorded_call.args[0] is parsed
                for recorded_call
                in identity_spy.call_args_list
            ), "Original source observation was not verified."

        # Verify each recorded tick is checked using
        # its correct missing-value status.
        for tick in expected_ticks:
            is_missing = tick == NAT_TICK

            spies[
                "validate_datetime_tick_structure"
            ].assert_any_call(
                tick,
                is_missing=is_missing,
            )

            spies[
                "validate_datetime_storage_tick"
            ].assert_any_call(
                tick,
                unit="s",
                timezone_offset_minutes=expected_offset,
                is_missing=is_missing,
            )

        # Exact arithmetic must execute only for valid
        # observations, never for missing observations.
        arithmetic_spy = spies[
            "calculate_exact_storage_ticks"
        ]

        expected_epochs = tuple(
            tick * 1_000_000_000
            for tick in expected_ticks
            if tick != NAT_TICK
        )

        assert arithmetic_spy.call_count == len(
            expected_epochs
        )

        actual_epochs = tuple(
            recorded_call.args[0]
            for recorded_call
            in arithmetic_spy.call_args_list
        )

        assert actual_epochs == expected_epochs

        for recorded_call in arithmetic_spy.call_args_list:
            assert recorded_call.args[1] == "s"
            assert recorded_call.kwargs == {}

class TestSourceStorageForbiddenDependencies:
    """Ensure verification never regenerates source evidence."""

    @staticmethod
    def install_forbidden_guards(monkeypatch):
        """Install fail-fast guards on forbidden dependencies."""

        forbidden_dependencies = (
            "analyze_datetime_column",
            "build_datetime_storage_plan",
            "extract_independent_datetime_source_evidence",
            "extract_datetime_storage_evidence",
            "parse_datetime_scalar",
            "parse_datetime_text",
            "select_common_datetime_unit",
        )

        guards = {}

        for name in forbidden_dependencies:
            guard = Mock(
                name=name,
                side_effect=AssertionError(
                    f"Forbidden dependency invoked: {name}"
                ),
            )

            monkeypatch.setattr(dc, name, guard)

            guards[name] = guard

        return guards

    @staticmethod
    def assert_forbidden_dependencies_unused(guards):
        """Verify every forbidden dependency remained unused."""

        for name, guard in guards.items():
            assert guard.call_count == 0, (
                f"Forbidden dependency was invoked: {name}"
            )

            guard.assert_not_called()

    @pytest.mark.parametrize(
        "values, errors, utc, expected_ticks",
        [
            pytest.param(
                [
                    "1970-01-01T00:00:01",
                    "1970-01-01T00:00:02",
                ],
                "raise",
                False,
                (1, 2),
                id="strict-naive-conversion",
            ),
            pytest.param(
                [
                    "1970-01-01T00:00:01",
                    None,
                    "invalid-date",
                    "1970-01-01T00:00:02",
                ],
                "coerce",
                False,
                (1, NAT_TICK, NAT_TICK, 2),
                id="missing-and-coercion",
            ),
            pytest.param(
                [
                    "1970-01-01T05:30:01+05:30",
                    "1970-01-01T05:30:02+05:30",
                ],
                "raise",
                False,
                (1, 2),
                id="fixed-timezone-offset",
            ),
            pytest.param(
                [
                    "1970-01-01T05:30:01+05:30",
                    "1969-12-31T19:00:02-05:00",
                ],
                "raise",
                True,
                (1, 2),
                id="utc-normalization",
            ),
            pytest.param(
                [
                    "1970-01-01T00:00:00.000000001",
                    "1970-01-01T00:00:00.000000002",
                ],
                "raise",
                False,
                (1, 2),
                id="nanosecond-precision",
            ),
        ],
    )
    def test_success_does_not_regenerate_evidence(
        self,
        storage_evidence_factory,
        monkeypatch,
        values,
        errors,
        utc,
        expected_ticks,
    ):
        # Build genuine evidence before installing guards.
        _, evidence, analysis, plan = (
            storage_evidence_factory(
                values,
                errors=errors,
                utc=utc,
            )
        )

        assert plan.storage_ticks == expected_ticks

        guards = self.install_forbidden_guards(
            monkeypatch
        )

        result = dc.validate_datetime_source_storage_ticks(
            evidence,
            analysis,
            plan,
        )

        assert result is None

        self.assert_forbidden_dependencies_unused(
            guards
        )

    @pytest.mark.parametrize(
        "corruption",
        [
            pytest.param(
                "wrong-epoch",
                id="incorrect-storage-epoch",
            ),
            pytest.param(
                "swapped-ticks",
                id="swapped-storage-ticks",
            ),
            pytest.param(
                "wrong-resolution",
                id="incorrect-storage-resolution",
            ),
            pytest.param(
                "missing-sentinel",
                id="invalid-missing-sentinel",
            ),
            pytest.param(
                "missing-origin",
                id="fabricated-missing-origin",
            ),
            pytest.param(
                "source-observations",
                id="swapped-source-observations",
            ),
            pytest.param(
                "column-identity",
                id="incorrect-column-identity",
            ),
        ],
    )
    def test_rejection_does_not_regenerate_evidence(
        self,
        storage_evidence_factory,
        monkeypatch,
        corruption,
    ):
        _, evidence, analysis, plan = (
            storage_evidence_factory(
                [
                    "1970-01-01T00:00:01",
                    None,
                    "invalid-date",
                    "1970-01-01T00:00:02",
                ],
                errors="coerce",
            )
        )

        assert plan.target_unit == "s"

        assert plan.storage_ticks == (
            1,
            NAT_TICK,
            NAT_TICK,
            2,
        )

        assert evidence.original_missing_positions == (1,)
        assert evidence.coerced_positions == (2,)

        # Introduce corruption before installing guards.
        if corruption == "wrong-epoch":
            plan = replace(
                plan,
                storage_ticks=(
                    3,
                    NAT_TICK,
                    NAT_TICK,
                    2,
                ),
            )

        elif corruption == "swapped-ticks":
            plan = replace(
                plan,
                storage_ticks=(
                    2,
                    NAT_TICK,
                    NAT_TICK,
                    1,
                ),
            )

        elif corruption == "wrong-resolution":
            plan = replace(
                plan,
                target_unit="ms",
            )

        elif corruption == "missing-sentinel":
            plan = replace(
                plan,
                storage_ticks=(
                    1,
                    0,
                    NAT_TICK,
                    2,
                ),
            )

        elif corruption == "missing-origin":
            evidence = replace(
                evidence,
                original_missing_positions=(2,),
                coerced_positions=(1,),
            )

        elif corruption == "source-observations":
            evidence = replace(
                evidence,
                parsed_values=tuple(
                    reversed(evidence.parsed_values)
                ),
            )

        elif corruption == "column-identity":
            plan = replace(
                plan,
                column="different_column",
            )

        else:
            pytest.fail(
                f"Unknown corruption scenario: {corruption}"
            )

        guards = self.install_forbidden_guards(
            monkeypatch
        )

        with pytest.raises(dc.DatetimeSafetyError):
            dc.validate_datetime_source_storage_ticks(
                evidence,
                analysis,
                plan,
            )

        self.assert_forbidden_dependencies_unused(
            guards
        )

    def test_exact_finer_resolution_is_not_reselected(
        self,
        storage_evidence_factory,
        monkeypatch,
    ):
        _, evidence, analysis, plan = (
            storage_evidence_factory([
                "1970-01-01T00:00:01",
                "1970-01-01T00:00:02",
            ])
        )

        assert plan.target_unit == "s"
        assert plan.storage_ticks == (1, 2)

        # A finer resolution can represent the same
        # absolute epochs without any precision loss.
        finer_plan = replace(
            plan,
            target_unit="ms",
            storage_ticks=(1000, 2000),
        )

        guards = self.install_forbidden_guards(
            monkeypatch
        )

        result = dc.validate_datetime_source_storage_ticks(
            evidence,
            analysis,
            finer_plan,
        )

        assert result is None

        self.assert_forbidden_dependencies_unused(
            guards
        )

class TestSourceStorageArithmeticFaultInjection:
    """Reject corrupted exact storage arithmetic results."""

    @pytest.mark.parametrize(
        "corrupted_result, expected_message",
        [
            pytest.param(
                None,
                "Source epoch is not exactly representable",
                id="unexpected-none",
            ),
            pytest.param(
                True,
                "Invalid calculated source storage tick",
                id="boolean-result",
            ),
            pytest.param(
                1.0,
                "Invalid calculated source storage tick",
                id="floating-point-result",
            ),
            pytest.param(
                "1",
                "Invalid calculated source storage tick",
                id="string-result",
            ),
            pytest.param(
                np.int64(1),
                "Invalid calculated source storage tick",
                id="numpy-integer-result",
            ),
            pytest.param(
                0,
                "Invalid calculated source storage tick",
                id="incorrect-zero",
            ),
            pytest.param(
                -1,
                "Invalid calculated source storage tick",
                id="incorrect-sign",
            ),
            pytest.param(
                2,
                "Invalid calculated source storage tick",
                id="incorrect-positive-tick",
            ),
            pytest.param(
                -(2**63),
                "Invalid calculated source storage tick",
                id="reserved-nat-sentinel",
            ),
            pytest.param(
                2**63,
                "Invalid calculated source storage tick",
                id="int64-overflow",
            ),
            pytest.param(
                -(2**63) - 1,
                "Invalid calculated source storage tick",
                id="int64-underflow",
            ),
            pytest.param(
                10**100,
                "Invalid calculated source storage tick",
                id="arbitrary-precision-overflow",
            ),
        ],
    )
    def test_reject_corrupted_arithmetic_result(
        self,
        storage_evidence_factory,
        monkeypatch,
        corrupted_result,
        expected_message,
    ):
        # Construct valid evidence before injecting faults.
        _, evidence, analysis, plan = (
            storage_evidence_factory([
                "1970-01-01T00:00:01",
                "1970-01-01T00:00:02",
            ])
        )

        assert plan.target_unit == "s"
        assert plan.storage_ticks == (1, 2)

        # Establish a valid baseline.
        assert (
            dc.validate_datetime_source_storage_ticks(
                evidence,
                analysis,
                plan,
            )
            is None
        )

        arithmetic_mock = Mock(
            return_value=corrupted_result,
        )

        monkeypatch.setattr(
            dc,
            "calculate_exact_storage_ticks",
            arithmetic_mock,
        )

        with pytest.raises(
            dc.DatetimeSafetyError,
            match=expected_message + " at position 0",
        ):
            dc.validate_datetime_source_storage_ticks(
                evidence,
                analysis,
                plan,
            )

        # Validation must stop at the first corrupted result.
        arithmetic_mock.assert_called_once_with(
            1_000_000_000,
            "s",
        )

    def test_reject_corrupted_later_arithmetic_result(
        self,
        storage_evidence_factory,
        monkeypatch,
    ):
        _, evidence, analysis, plan = (
            storage_evidence_factory([
                "1970-01-01T00:00:01",
                "1970-01-01T00:00:02",
                "1970-01-01T00:00:03",
            ])
        )

        assert plan.target_unit == "s"
        assert plan.storage_ticks == (1, 2, 3)

        arithmetic_mock = Mock(
            side_effect=[
                1,   # Correct first observation.
                99,  # Corrupted second observation.
                3,   # Must never be reached.
            ],
        )

        monkeypatch.setattr(
            dc,
            "calculate_exact_storage_ticks",
            arithmetic_mock,
        )

        with pytest.raises(
            dc.DatetimeSafetyError,
            match=(
                "Invalid calculated source storage tick "
                "at position 1"
            ),
        ):
            dc.validate_datetime_source_storage_ticks(
                evidence,
                analysis,
                plan,
            )

        assert arithmetic_mock.call_count == 2

        actual_epochs = tuple(
            recorded_call.args[0]
            for recorded_call
            in arithmetic_mock.call_args_list
        )

        assert actual_epochs == (
            1_000_000_000,
            2_000_000_000,
        )

    def test_correct_arithmetic_results_with_missing_values(
        self,
        storage_evidence_factory,
        monkeypatch,
    ):
        _, evidence, analysis, plan = (
            storage_evidence_factory(
                [
                    "1970-01-01T00:00:01",
                    None,
                    "invalid-date",
                    "1970-01-01T00:00:02",
                ],
                errors="coerce",
            )
        )

        assert plan.storage_ticks == (
            1,
            NAT_TICK,
            NAT_TICK,
            2,
        )

        arithmetic_mock = Mock(
            side_effect=[1, 2],
        )

        monkeypatch.setattr(
            dc,
            "calculate_exact_storage_ticks",
            arithmetic_mock,
        )

        result = dc.validate_datetime_source_storage_ticks(
            evidence,
            analysis,
            plan,
        )

        assert result is None
        assert arithmetic_mock.call_count == 2

        actual_epochs = tuple(
            recorded_call.args[0]
            for recorded_call
            in arithmetic_mock.call_args_list
        )

        assert actual_epochs == (
            1_000_000_000,
            2_000_000_000,
        )

class TestSourceStorageFactorFaultInjection:
    """Verify defensive handling of corrupted storage factors."""

    @pytest.mark.parametrize(
        "corrupted_factor",
        [
            pytest.param(None, id="none"),
            pytest.param(True, id="boolean"),
            pytest.param(
                1_000_000_000.0,
                id="floating-point",
            ),
            pytest.param(
                "1000000000",
                id="string",
            ),
            pytest.param(
                np.int64(1_000_000_000),
                id="numpy-integer",
            ),
            pytest.param(0, id="zero"),
            pytest.param(-1, id="negative"),
            pytest.param(1, id="incorrect-positive"),
            pytest.param(
                1_000_000,
                id="milliseconds-factor-for-seconds",
            ),
            pytest.param(
                10**100,
                id="arbitrary-precision-factor",
            ),
        ],
    )
    def test_reject_corrupted_context_factor(
        self,
        storage_evidence_factory,
        monkeypatch,
        corrupted_factor,
    ):
        _, evidence, analysis, plan = (
            storage_evidence_factory([
                "1970-01-01T00:00:01",
                "1970-01-01T00:00:02",
            ])
        )

        assert plan.target_unit == "s"
        assert plan.storage_ticks == (1, 2)

        context_mock = Mock(
            return_value=corrupted_factor,
        )

        arithmetic_mock = Mock(
            side_effect=AssertionError(
                "Arithmetic must not execute "
                "after invalid factor evidence."
            ),
        )

        monkeypatch.setattr(
            dc,
            "validate_datetime_storage_context",
            context_mock,
        )

        monkeypatch.setattr(
            dc,
            "calculate_exact_storage_ticks",
            arithmetic_mock,
        )

        with pytest.raises(
            dc.DatetimeSafetyError,
            match="Invalid datetime storage factor evidence",
        ):
            dc.validate_datetime_source_storage_ticks(
                evidence,
                analysis,
                plan,
            )

        context_mock.assert_any_call("s", None)
        arithmetic_mock.assert_not_called()

    @pytest.mark.parametrize(
        "corrupted_factor",
        [
            pytest.param(None, id="none"),
            pytest.param(0, id="zero"),
            pytest.param(-1, id="negative"),
            pytest.param(2, id="incorrect-positive"),
            pytest.param("1", id="string"),
            pytest.param(True, id="boolean-equal-to-one"),
            pytest.param(1.0, id="float-equal-to-one"),
            pytest.param(
                np.int64(1),
                id="numpy-integer-equal-to-one",
            ),
        ],
    )
    def test_reject_corrupted_reference_factor(
        self,
        storage_evidence_factory,
        monkeypatch,
        corrupted_factor,
    ):
        _, evidence, analysis, plan = (
            storage_evidence_factory([
                "1970-01-01T00:00:00.000000001",
                "1970-01-01T00:00:00.000000002",
            ])
        )

        assert plan.target_unit == "ns"
        assert plan.storage_ticks == (1, 2)

        # Confirm the genuine baseline is valid.
        assert (
            dc.validate_datetime_source_storage_ticks(
                evidence,
                analysis,
                plan,
            )
            is None
        )


        reference_mock = Mock(
            return_value=corrupted_factor,
        )

        arithmetic_mock = Mock(
            side_effect=AssertionError(
                "Arithmetic must not execute "
                "after invalid reference factor evidence."
            ),
        )

        monkeypatch.setattr(
            dc,
            "validate_storage_unit",
            reference_mock,
        )

        monkeypatch.setattr(
            dc,
            "calculate_exact_storage_ticks",
            arithmetic_mock,
        )

        with pytest.raises(
            dc.DatetimeSafetyError,
            match="Invalid datetime storage factor evidence",
        ):
            dc.validate_datetime_source_storage_ticks(
                evidence,
                analysis,
                plan,
            )

        reference_mock.assert_any_call("ns")
        arithmetic_mock.assert_not_called()


    @pytest.mark.parametrize(
        "unit, factor, expected_ticks",
        [
            pytest.param(
                "s",
                1_000_000_000,
                (1, 2),
                id="seconds",
            ),
            pytest.param(
                "ms",
                1_000_000,
                (1000, 2000),
                id="milliseconds",
            ),
            pytest.param(
                "us",
                1000,
                (1_000_000, 2_000_000),
                id="microseconds",
            ),
            pytest.param(
                "ns",
                1,
                (1_000_000_000, 2_000_000_000),
                id="nanoseconds",
            ),
        ],
    )
    def test_accept_correct_storage_factors(
        self,
        storage_evidence_factory,
        monkeypatch,
        unit,
        factor,
        expected_ticks,
    ):
        _, evidence, analysis, plan = (
            storage_evidence_factory([
                "1970-01-01T00:00:01",
                "1970-01-01T00:00:02",
            ])
        )

        candidate_plan = replace(
            plan,
            target_unit=unit,
            storage_ticks=expected_ticks,
        )

        context_spy = Mock(
            wraps=dc.validate_datetime_storage_context,
        )

        reference_spy = Mock(
            wraps=dc.validate_storage_unit,
        )

        monkeypatch.setattr(
            dc,
            "validate_datetime_storage_context",
            context_spy,
        )

        monkeypatch.setattr(
            dc,
            "validate_storage_unit",
            reference_spy,
        )

        assert type(factor) is int

        assert (
            dc.validate_datetime_source_storage_ticks(
                evidence,
                analysis,
                candidate_plan,
            )
            is None
        )

        context_spy.assert_any_call(unit, None)
        reference_spy.assert_any_call(unit)

        # Independently verify the mathematical invariant.
        assert tuple(
            tick * factor
            for tick in candidate_plan.storage_ticks
        ) == (
            1_000_000_000,
            2_000_000_000,
        )

class TestSourceStorageVerifiedEpochFaultInjection:
    """Reject corrupted epoch and wall-clock evidence."""

    @pytest.mark.parametrize(
        "corrupted_result, expected_message",
        [
            pytest.param(
                (None, 1_000_000_000),
                "Invalid verified source storage evidence",
                id="missing-absolute-epoch",
            ),
            pytest.param(
                (1_000_000_000, None),
                "Invalid verified source storage evidence",
                id="missing-wall-clock-epoch",
            ),
            pytest.param(
                (None, None),
                "Invalid verified source storage evidence",
                id="both-epochs-missing",
            ),
            pytest.param(
                (True, 1_000_000_000),
                "Invalid verified source storage evidence",
                id="boolean-absolute-epoch",
            ),
            pytest.param(
                (1_000_000_000, True),
                "Invalid verified source storage evidence",
                id="boolean-wall-clock-epoch",
            ),
            pytest.param(
                (1_000_000_000.0, 1_000_000_000),
                "Invalid verified source storage evidence",
                id="floating-point-absolute-epoch",
            ),
            pytest.param(
                (1_000_000_000, 1_000_000_000.0),
                "Invalid verified source storage evidence",
                id="floating-point-wall-clock-epoch",
            ),
            pytest.param(
                (np.int64(1_000_000_000), 1_000_000_000),
                "Invalid verified source storage evidence",
                id="numpy-absolute-epoch",
            ),
            pytest.param(
                (1_000_000_000, np.int64(1_000_000_000)),
                "Invalid verified source storage evidence",
                id="numpy-wall-clock-epoch",
            ),
            pytest.param(
                ("1000000000", 1_000_000_000),
                "Invalid verified source storage evidence",
                id="string-absolute-epoch",
            ),
            pytest.param(
                (1_000_000_000, "1000000000"),
                "Invalid verified source storage evidence",
                id="string-wall-clock-epoch",
            ),
            pytest.param(
                (0, 1_000_000_000),
                "Source storage epoch mismatch",
                id="incorrect-zero-absolute-epoch",
            ),
            pytest.param(
                (-1_000_000_000, 1_000_000_000),
                "Source storage epoch mismatch",
                id="incorrect-negative-absolute-epoch",
            ),
            pytest.param(
                (1_000_000_001, 1_000_000_000),
                "Source storage epoch mismatch",
                id="absolute-epoch-one-nanosecond-error",
            ),
            pytest.param(
                (1_000_000_000, 0),
                "Source storage wall-clock mismatch",
                id="incorrect-zero-wall-clock-epoch",
            ),
            pytest.param(
                (1_000_000_000, 1_000_000_001),
                "Source storage wall-clock mismatch",
                id="wall-clock-one-nanosecond-error",
            ),
            pytest.param(
                (2_000_000_000, 2_000_000_000),
                "Source storage epoch mismatch",
                id="coordinated-incorrect-epochs",
            ),
        ],
    )
    def test_reject_corrupted_verified_epochs(
        self,
        storage_evidence_factory,
        monkeypatch,
        corrupted_result,
        expected_message,
    ):
        _, evidence, analysis, plan = (
            storage_evidence_factory([
                "1970-01-01T00:00:01",
                "1970-01-01T00:00:02",
            ])
        )

        assert plan.target_unit == "s"
        assert plan.timezone_offset_minutes is None
        assert plan.storage_ticks == (1, 2)

        # Confirm valid evidence before injecting faults.
        assert (
            dc.validate_datetime_source_storage_ticks(
                evidence,
                analysis,
                plan,
            )
            is None
        )

        verification_mock = Mock(
            return_value=corrupted_result,
        )

        monkeypatch.setattr(
            dc,
            "validate_datetime_storage_tick",
            verification_mock,
        )

        with pytest.raises(
            dc.DatetimeSafetyError,
            match=expected_message + " at position 0",
        ):
            dc.validate_datetime_source_storage_ticks(
                evidence,
                analysis,
                plan,
            )

        verification_mock.assert_called_once_with(
            1,
            unit="s",
            timezone_offset_minutes=None,
            is_missing=False,
        )

    @pytest.mark.parametrize(
        "corrupted_result, expected_message",
        [
            pytest.param(
                (
                    1_000_000_000,
                    1_000_000_000,
                ),
                "Source storage wall-clock mismatch",
                id="timezone-offset-omitted",
            ),
            pytest.param(
                (
                    1_000_000_000,
                    39_601_000_000_000,
                ),
                "Source storage wall-clock mismatch",
                id="timezone-offset-applied-twice",
            ),
            pytest.param(
                (
                    1_000_000_000,
                    -19_799_000_000_000,
                ),
                "Source storage wall-clock mismatch",
                id="timezone-offset-wrong-sign",
            ),
            pytest.param(
                (
                    19_801_000_000_000,
                    19_801_000_000_000,
                ),
                "Source storage epoch mismatch",
                id="wall-clock-used-as-absolute-epoch",
            ),
            pytest.param(
                (
                    1_000_000_000,
                    19_801_000_000_001,
                ),
                "Source storage wall-clock mismatch",
                id="timezone-wall-clock-precision-error",
            ),
        ],
    )
    def test_reject_corrupted_timezone_epochs(
        self,
        storage_evidence_factory,
        monkeypatch,
        corrupted_result,
        expected_message,
    ):
        _, evidence, analysis, plan = (
            storage_evidence_factory([
                "1970-01-01T05:30:01+05:30",
                "1970-01-01T05:30:02+05:30",
            ])
        )

        assert plan.target_unit == "s"
        assert plan.timezone_offset_minutes == 330
        assert plan.storage_ticks == (1, 2)

        verification_mock = Mock(
            return_value=corrupted_result,
        )

        monkeypatch.setattr(
            dc,
            "validate_datetime_storage_tick",
            verification_mock,
        )

        with pytest.raises(
            dc.DatetimeSafetyError,
            match=expected_message + " at position 0",
        ):
            dc.validate_datetime_source_storage_ticks(
                evidence,
                analysis,
                plan,
            )

        verification_mock.assert_called_once_with(
            1,
            unit="s",
            timezone_offset_minutes=330,
            is_missing=False,
        )

    def test_reject_corruption_at_later_observation(
        self,
        storage_evidence_factory,
        monkeypatch,
    ):
        _, evidence, analysis, plan = (
            storage_evidence_factory([
                "1970-01-01T00:00:01",
                "1970-01-01T00:00:02",
                "1970-01-01T00:00:03",
            ])
        )

        assert plan.storage_ticks == (1, 2, 3)

        verification_mock = Mock(
            side_effect=[
                (1_000_000_000, 1_000_000_000),
                (2_000_000_000, 2_000_000_001),
                (3_000_000_000, 3_000_000_000),
            ],
        )

        monkeypatch.setattr(
            dc,
            "validate_datetime_storage_tick",
            verification_mock,
        )

        with pytest.raises(
            dc.DatetimeSafetyError,
            match=(
                "Source storage wall-clock mismatch "
                "at position 1"
            ),
        ):
            dc.validate_datetime_source_storage_ticks(
                evidence,
                analysis,
                plan,
            )

        assert verification_mock.call_count == 2

        actual_ticks = tuple(
            recorded_call.args[0]
            for recorded_call
            in verification_mock.call_args_list
        )

        assert actual_ticks == (1, 2)

    @pytest.mark.parametrize(
        "values, expected_offset, verified_results",
        [
            pytest.param(
                [
                    "1970-01-01T00:00:01",
                    "1970-01-01T00:00:02",
                ],
                None,
                [
                    (1_000_000_000, 1_000_000_000),
                    (2_000_000_000, 2_000_000_000),
                ],
                id="correct-naive-epochs",
            ),
            pytest.param(
                [
                    "1970-01-01T05:30:01+05:30",
                    "1970-01-01T05:30:02+05:30",
                ],
                330,
                [
                    (
                        1_000_000_000,
                        19_801_000_000_000,
                    ),
                    (
                        2_000_000_000,
                        19_802_000_000_000,
                    ),
                ],
                id="correct-positive-offset-epochs",
            ),
            pytest.param(
                [
                    "1969-12-31T19:00:01-05:00",
                    "1969-12-31T19:00:02-05:00",
                ],
                -300,
                [
                    (
                        1_000_000_000,
                        -17_999_000_000_000,
                    ),
                    (
                        2_000_000_000,
                        -17_998_000_000_000,
                    ),
                ],
                id="correct-negative-offset-epochs",
            ),
        ],
    )
    def test_accept_correct_verified_epochs(
        self,
        storage_evidence_factory,
        monkeypatch,
        values,
        expected_offset,
        verified_results,
    ):
        _, evidence, analysis, plan = (
            storage_evidence_factory(values)
        )

        assert plan.target_unit == "s"
        assert plan.storage_ticks == (1, 2)

        assert (
            plan.timezone_offset_minutes
            == expected_offset
        )

        verification_mock = Mock(
            side_effect=verified_results,
        )

        monkeypatch.setattr(
            dc,
            "validate_datetime_storage_tick",
            verification_mock,
        )

        result = dc.validate_datetime_source_storage_ticks(
            evidence,
            analysis,
            plan,
        )

        assert result is None
        assert verification_mock.call_count == 2

        for position, recorded_call in enumerate(
            verification_mock.call_args_list
        ):
            assert recorded_call.args == (
                plan.storage_ticks[position],
            )

            assert recorded_call.kwargs == {
                "unit": "s",
                "timezone_offset_minutes": expected_offset,
                "is_missing": False,
            }

class TestSourceStorageMissingEpochFaultInjection:
    """Verify missing-observation dependency return contracts."""

    @pytest.mark.parametrize(
        "missing_value, errors",
        [
            pytest.param(
                None,
                "raise",
                id="original-missing",
            ),
            pytest.param(
                "invalid-date",
                "coerce",
                id="coerced-invalid",
            ),
        ],
    )
    @pytest.mark.parametrize(
        "corrupted_result",
        [
            pytest.param(
                (0, None),
                id="zero-absolute-epoch",
            ),
            pytest.param(
                (None, 0),
                id="zero-wall-clock-epoch",
            ),
            pytest.param(
                (0, 0),
                id="both-zero-epochs",
            ),
            pytest.param(
                (False, None),
                id="boolean-absolute-epoch",
            ),
            pytest.param(
                (None, False),
                id="boolean-wall-clock-epoch",
            ),
            pytest.param(
                (1_000_000_000, None),
                id="valid-absolute-epoch",
            ),
            pytest.param(
                (None, 1_000_000_000),
                id="valid-wall-clock-epoch",
            ),
            pytest.param(
                (NAT_TICK, NAT_TICK),
                id="sentinel-used-as-epoch",
            ),
            pytest.param(
                (pd.NaT, None),
                id="pandas-nat-absolute-epoch",
            ),
            pytest.param(
                (None, pd.NA),
                id="pandas-na-wall-clock-epoch",
            ),
            pytest.param(
                (np.nan, None),
                id="nan-absolute-epoch",
            ),
            pytest.param(
                (None, "None"),
                id="string-wall-clock-epoch",
            ),
        ],
    )
    def test_reject_corrupted_missing_epoch_results(
        self,
        storage_evidence_factory,
        monkeypatch,
        missing_value,
        errors,
        corrupted_result,
    ):
        _, evidence, analysis, plan = (
            storage_evidence_factory(
                [
                    "1970-01-01T00:00:01",
                    missing_value,
                    "1970-01-01T00:00:02",
                ],
                errors=errors,
            )
        )

        assert plan.target_unit == "s"

        assert plan.storage_ticks == (
            1,
            NAT_TICK,
            2,
        )

        if errors == "raise":
            assert evidence.original_missing_positions == (1,)
            assert evidence.coerced_positions == ()
        else:
            assert evidence.original_missing_positions == ()
            assert evidence.coerced_positions == (1,)

        # Establish a genuine valid baseline.
        assert (
            dc.validate_datetime_source_storage_ticks(
                evidence,
                analysis,
                plan,
            )
            is None
        )

        verification_mock = Mock(
            side_effect=[
                (
                    1_000_000_000,
                    1_000_000_000,
                ),
                corrupted_result,
                (
                    2_000_000_000,
                    2_000_000_000,
                ),
            ],
        )

        monkeypatch.setattr(
            dc,
            "validate_datetime_storage_tick",
            verification_mock,
        )

        arithmetic_spy = Mock(
            wraps=dc.calculate_exact_storage_ticks,
        )

        monkeypatch.setattr(
            dc,
            "calculate_exact_storage_ticks",
            arithmetic_spy,
        )

        with pytest.raises(
            dc.DatetimeSafetyError,
            match=(
                "Invalid verified missing storage evidence "
                "at position 1"
            ),
        ):
            dc.validate_datetime_source_storage_ticks(
                evidence,
                analysis,
                plan,
            )

        # The first valid observation and the corrupted
        # missing observation must be verified.
        assert verification_mock.call_count == 2

        first_call = verification_mock.call_args_list[0]

        assert first_call.args == (1,)

        assert first_call.kwargs == {
            "unit": "s",
            "timezone_offset_minutes": None,
            "is_missing": False,
        }

        missing_call = verification_mock.call_args_list[1]

        assert missing_call.args == (NAT_TICK,)

        assert missing_call.kwargs == {
            "unit": "s",
            "timezone_offset_minutes": None,
            "is_missing": True,
        }

        # Missing observations must bypass arithmetic.
        # The final valid observation must not be reached.
        arithmetic_spy.assert_called_once_with(
            1_000_000_000,
            "s",
        )

    @pytest.mark.parametrize(
        "utc, expected_offset, expected_results",
        [
            pytest.param(
                False,
                330,
                [
                    (
                        1_000_000_000,
                        19_801_000_000_000,
                    ),
                    (None, None),
                    (None, None),
                    (
                        2_000_000_000,
                        19_802_000_000_000,
                    ),
                ],
                id="preserved-fixed-offset",
            ),
            pytest.param(
                True,
                0,
                [
                    (
                        1_000_000_000,
                        1_000_000_000,
                    ),
                    (None, None),
                    (None, None),
                    (
                        2_000_000_000,
                        2_000_000_000,
                    ),
                ],
                id="normalized-utc",
            ),
        ],
    )
    def test_accept_correct_missing_epoch_results(
        self,
        storage_evidence_factory,
        monkeypatch,
        utc,
        expected_offset,
        expected_results,
    ):
        _, evidence, analysis, plan = (
            storage_evidence_factory(
                [
                    "1970-01-01T05:30:01+05:30",
                    None,
                    "invalid-date",
                    "1970-01-01T05:30:02+05:30",
                ],
                errors="coerce",
                utc=utc,
            )
        )

        assert plan.target_unit == "s"

        assert plan.storage_ticks == (
            1,
            NAT_TICK,
            NAT_TICK,
            2,
        )

        assert evidence.original_missing_positions == (1,)
        assert evidence.coerced_positions == (2,)

        assert (
            plan.timezone_offset_minutes
            == expected_offset
        )

        verification_mock = Mock(
            side_effect=expected_results,
        )

        monkeypatch.setattr(
            dc,
            "validate_datetime_storage_tick",
            verification_mock,
        )

        arithmetic_spy = Mock(
            wraps=dc.calculate_exact_storage_ticks,
        )

        monkeypatch.setattr(
            dc,
            "calculate_exact_storage_ticks",
            arithmetic_spy,
        )

        result = dc.validate_datetime_source_storage_ticks(
            evidence,
            analysis,
            plan,
        )

        assert result is None

        assert verification_mock.call_count == 4

        for position, recorded_call in enumerate(
            verification_mock.call_args_list
        ):
            tick = plan.storage_ticks[position]

            assert recorded_call.args == (tick,)

            assert recorded_call.kwargs == {
                "unit": "s",
                "timezone_offset_minutes": expected_offset,
                "is_missing": tick == NAT_TICK,
            }

        # Only the two valid observations require
        # exact epoch-to-tick arithmetic.
        assert arithmetic_spy.call_count == 2

        actual_epochs = tuple(
            recorded_call.args[0]
            for recorded_call
            in arithmetic_spy.call_args_list
        )

        assert actual_epochs == (
            1_000_000_000,
            2_000_000_000,
        )

class TestSourceStorageMalformedVerificationResults:
    """Reject malformed storage verification return structures."""

    @pytest.mark.parametrize(
        "corrupted_result",
        [
            pytest.param(
                None,
                id="none-result",
            ),
            pytest.param(
                True,
                id="boolean-result",
            ),
            pytest.param(
                1_000_000_000,
                id="scalar-integer-result",
            ),
            pytest.param(
                (),
                id="empty-tuple",
            ),
            pytest.param(
                (1_000_000_000,),
                id="single-element-tuple",
            ),
            pytest.param(
                (
                    1_000_000_000,
                    1_000_000_000,
                    None,
                ),
                id="three-element-tuple",
            ),
            pytest.param(
                [
                    1_000_000_000,
                    1_000_000_000,
                ],
                id="correct-values-in-list",
            ),
            pytest.param(
                np.array(
                    [
                        1_000_000_000,
                        1_000_000_000,
                    ],
                    dtype=object,
                ),
                id="numpy-object-array",
            ),
            pytest.param(
                "12",
                id="two-character-string",
            ),
            pytest.param(
                b"12",
                id="two-byte-result",
            ),
            pytest.param(
                {
                    "epoch": 1_000_000_000,
                    "wall": 1_000_000_000,
                },
                id="dictionary-result",
            ),
            pytest.param(
                object(),
                id="arbitrary-object",
            ),
        ],
    )
    def test_reject_malformed_valid_verification_result(
        self,
        storage_evidence_factory,
        monkeypatch,
        corrupted_result,
    ):
        _, evidence, analysis, plan = (
            storage_evidence_factory([
                "1970-01-01T00:00:01",
                "1970-01-01T00:00:02",
            ])
        )

        assert plan.target_unit == "s"
        assert plan.storage_ticks == (1, 2)

        # Confirm the genuine baseline is valid.
        assert (
            dc.validate_datetime_source_storage_ticks(
                evidence,
                analysis,
                plan,
            )
            is None
        )

        verification_mock = Mock(
            return_value=corrupted_result,
        )

        monkeypatch.setattr(
            dc,
            "validate_datetime_storage_tick",
            verification_mock,
        )

        with pytest.raises(dc.DatetimeSafetyError):
            dc.validate_datetime_source_storage_ticks(
                evidence,
                analysis,
                plan,
            )

        # No later observation may be processed.
        verification_mock.assert_called_once_with(
            1,
            unit="s",
            timezone_offset_minutes=None,
            is_missing=False,
        )

    @pytest.mark.parametrize(
        "corrupted_result",
        [
            pytest.param(
                None,
                id="none-result",
            ),
            pytest.param(
                (),
                id="empty-tuple",
            ),
            pytest.param(
                (None,),
                id="single-element-tuple",
            ),
            pytest.param(
                (None, None, None),
                id="three-element-tuple",
            ),
            pytest.param(
                [None, None],
                id="correct-missing-values-in-list",
            ),
            pytest.param(
                np.array(
                    [None, None],
                    dtype=object,
                ),
                id="numpy-missing-array",
            ),
        ],
    )
    def test_reject_malformed_missing_verification_result(
        self,
        storage_evidence_factory,
        monkeypatch,
        corrupted_result,
    ):
        _, evidence, analysis, plan = (
            storage_evidence_factory([
                "1970-01-01T00:00:01",
                None,
                "1970-01-01T00:00:02",
            ])
        )

        assert plan.target_unit == "s"

        assert plan.storage_ticks == (
            1,
            NAT_TICK,
            2,
        )

        assert evidence.original_missing_positions == (1,)

        verification_mock = Mock(
            side_effect=[
                (
                    1_000_000_000,
                    1_000_000_000,
                ),
                corrupted_result,
                (
                    2_000_000_000,
                    2_000_000_000,
                ),
            ],
        )

        monkeypatch.setattr(
            dc,
            "validate_datetime_storage_tick",
            verification_mock,
        )

        with pytest.raises(dc.DatetimeSafetyError):
            dc.validate_datetime_source_storage_ticks(
                evidence,
                analysis,
                plan,
            )

        assert verification_mock.call_count == 2

        missing_call = verification_mock.call_args_list[1]

        assert missing_call.args == (NAT_TICK,)

        assert missing_call.kwargs == {
            "unit": "s",
            "timezone_offset_minutes": None,
            "is_missing": True,
        }

    def test_reject_tuple_subclass_result(
        self,
        storage_evidence_factory,
        monkeypatch,
    ):
        class VerificationTuple(tuple):
            """Non-native tuple container."""

        _, evidence, analysis, plan = (
            storage_evidence_factory([
                "1970-01-01T00:00:01",
                "1970-01-01T00:00:02",
            ])
        )

        corrupted_result = VerificationTuple((
            1_000_000_000,
            1_000_000_000,
        ))

        assert isinstance(corrupted_result, tuple)
        assert type(corrupted_result) is not tuple

        verification_mock = Mock(
            return_value=corrupted_result,
        )

        monkeypatch.setattr(
            dc,
            "validate_datetime_storage_tick",
            verification_mock,
        )

        with pytest.raises(dc.DatetimeSafetyError):
            dc.validate_datetime_source_storage_ticks(
                evidence,
                analysis,
                plan,
            )

        verification_mock.assert_called_once_with(
            1,
            unit="s",
            timezone_offset_minutes=None,
            is_missing=False,
        )

    def test_accept_native_verification_tuples(
        self,
        storage_evidence_factory,
        monkeypatch,
    ):
        _, evidence, analysis, plan = (
            storage_evidence_factory(
                [
                    "1970-01-01T00:00:01",
                    None,
                    "invalid-date",
                    "1970-01-01T00:00:02",
                ],
                errors="coerce",
            )
        )

        expected_results = [
            (
                1_000_000_000,
                1_000_000_000,
            ),
            (None, None),
            (None, None),
            (
                2_000_000_000,
                2_000_000_000,
            ),
        ]

        assert plan.storage_ticks == (
            1,
            NAT_TICK,
            NAT_TICK,
            2,
        )

        verification_mock = Mock(
            side_effect=expected_results,
        )

        monkeypatch.setattr(
            dc,
            "validate_datetime_storage_tick",
            verification_mock,
        )

        result = dc.validate_datetime_source_storage_ticks(
            evidence,
            analysis,
            plan,
        )

        assert result is None
        assert verification_mock.call_count == 4

        actual_ticks = tuple(
            recorded_call.args[0]
            for recorded_call
            in verification_mock.call_args_list
        )

        assert actual_ticks == (
            1,
            NAT_TICK,
            NAT_TICK,
            2,
        )

class TestSourceStorageMalformedIdentityResults:
    """Verify defensive handling of malformed identity containers."""

    @pytest.mark.parametrize(
        "corrupted_identity",
        [
            pytest.param(
                None,
                id="none-result",
            ),
            pytest.param(
                True,
                id="boolean-result",
            ),
            pytest.param(
                1_000_000_000,
                id="integer-result",
            ),
            pytest.param(
                (),
                id="empty-tuple",
            ),
            pytest.param(
                ("datetime",),
                id="single-element-tuple",
            ),
            pytest.param(
                ("datetime", 1_000_000_000),
                id="two-element-tuple",
            ),
            pytest.param(
                ("datetime", 1_000_000_000, None, None),
                id="four-element-tuple",
            ),
            pytest.param(
                ["datetime", 1_000_000_000, None],
                id="correct-values-in-list",
            ),
            pytest.param(
                np.array(
                    ["datetime", 1_000_000_000, None],
                    dtype=object,
                ),
                id="numpy-object-array",
            ),
            pytest.param(
                "abc",
                id="three-character-string",
            ),
            pytest.param(
                b"abc",
                id="three-byte-result",
            ),
            pytest.param(
                {
                    "kind": "datetime",
                    "epoch": 1_000_000_000,
                    "offset": None,
                },
                id="dictionary-result",
            ),
            pytest.param(
                object(),
                id="arbitrary-object",
            ),
        ],
    )
    def test_reject_malformed_identity_container(
        self,
        storage_evidence_factory,
        monkeypatch,
        corrupted_identity,
    ):
        """Reject malformed identities before storage arithmetic."""

        _, evidence, analysis, plan = storage_evidence_factory(
            [
                "1970-01-01T00:00:01",
                "1970-01-01T00:00:02",
            ]
        )

        assert plan.target_unit == "s"
        assert plan.storage_ticks == (1, 2)

        original_observation_validator = (
            dc.validate_datetime_source_observations
        )

        identity_mock = Mock(
            return_value=corrupted_identity
        )

        arithmetic_mock = Mock(
            side_effect=AssertionError(
                "Storage arithmetic must not execute "
                "after malformed identity evidence."
            )
        )

        verification_mock = Mock(
            side_effect=AssertionError(
                "Storage verification must not execute "
                "after malformed identity evidence."
            )
        )

        def validate_then_inject(*args, **kwargs):
            original_observation_validator(
                *args,
                **kwargs,
            )

            monkeypatch.setattr(
                dc,
                "extract_datetime_observation_identity",
                identity_mock,
            )

        observation_spy = Mock(
            side_effect=validate_then_inject
        )

        monkeypatch.setattr(
            dc,
            "validate_datetime_source_observations",
            observation_spy,
        )

        monkeypatch.setattr(
            dc,
            "calculate_exact_storage_ticks",
            arithmetic_mock,
        )

        monkeypatch.setattr(
            dc,
            "validate_datetime_storage_tick",
            verification_mock,
        )

        with pytest.raises(
            dc.DatetimeSafetyError,
            match=(
                "Invalid datetime observation identity result "
                "at position 0"
            ),
        ):
            dc.validate_datetime_source_storage_ticks(
                evidence,
                analysis,
                plan,
            )

        observation_spy.assert_called_once_with(
            evidence,
            analysis,
            plan,
        )

        identity_mock.assert_called_once()

        assert (
            identity_mock.call_args.args[0]
            is evidence.parsed_values[0]
        )

        arithmetic_mock.assert_not_called()
        verification_mock.assert_not_called()

class TestSourceStorageIdentityKindFaultInjection:
    """Verify defensive validation of observation classifications."""

    @pytest.mark.parametrize(
        "corrupted_kind",
        [
            pytest.param(None, id="none-kind"),
            pytest.param(True, id="boolean-kind"),
            pytest.param(1, id="integer-kind"),
            pytest.param("", id="empty-kind"),
            pytest.param("unknown", id="unknown-kind"),
            pytest.param("DATETIME", id="uppercase-kind"),
            pytest.param(" datetime", id="leading-whitespace"),
            pytest.param("datetime ", id="trailing-whitespace"),
            pytest.param(b"datetime", id="bytes-kind"),
            pytest.param(
                np.str_("datetime"),
                id="numpy-string-kind",
            ),
            pytest.param(
                "date",
                id="incorrect-date-classification",
            ),
            pytest.param(
                "missing",
                id="incorrect-missing-classification",
            ),
        ],
    )
    def test_reject_corrupted_observation_kind(
        self,
        storage_evidence_factory,
        monkeypatch,
        corrupted_kind,
    ):
        """Reject incorrect kinds before storage arithmetic."""

        _, evidence, analysis, plan = storage_evidence_factory(
            [
                "1970-01-01T00:00:01",
                "1970-01-01T00:00:02",
            ]
        )

        assert plan.target_unit == "s"
        assert plan.storage_ticks == (1, 2)
        assert evidence.parsed_values[0].kind == "datetime"

        # Establish a genuine baseline before fault injection.
        assert dc.validate_datetime_source_storage_ticks(
            evidence,
            analysis,
            plan,
        ) is None

        original_observation_validator = (
            dc.validate_datetime_source_observations
        )

        identity_mock = Mock(
            return_value=(
                corrupted_kind,
                1_000_000_000,
                None,
            )
        )

        arithmetic_mock = Mock(
            side_effect=AssertionError(
                "Storage arithmetic must not execute "
                "after invalid observation classification."
            )
        )

        verification_mock = Mock(
            side_effect=AssertionError(
                "Storage verification must not execute "
                "after invalid observation classification."
            )
        )

        def validate_then_inject(*args, **kwargs):
            original_observation_validator(
                *args,
                **kwargs,
            )

            monkeypatch.setattr(
                dc,
                "extract_datetime_observation_identity",
                identity_mock,
            )

        observation_spy = Mock(
            side_effect=validate_then_inject
        )

        monkeypatch.setattr(
            dc,
            "validate_datetime_source_observations",
            observation_spy,
        )

        monkeypatch.setattr(
            dc,
            "calculate_exact_storage_ticks",
            arithmetic_mock,
        )

        monkeypatch.setattr(
            dc,
            "validate_datetime_storage_tick",
            verification_mock,
        )

        if (
            type(corrupted_kind) is str
            and corrupted_kind in ("missing", "date")
        ):
            expected_message = (
                "Datetime observation identity kind mismatch "
                "at position 0"
            )
        else:
            expected_message = (
                "Invalid datetime observation identity kind "
                "at position 0"
            )

        with pytest.raises(
            dc.DatetimeSafetyError,
            match=expected_message,
        ):
            dc.validate_datetime_source_storage_ticks(
                evidence,
                analysis,
                plan,
            )

        observation_spy.assert_called_once_with(
            evidence,
            analysis,
            plan,
        )

        identity_mock.assert_called_once()

        assert (
            identity_mock.call_args.args[0]
            is evidence.parsed_values[0]
        )

        arithmetic_mock.assert_not_called()
        verification_mock.assert_not_called()


class TestSourceStorageIdentityEpochTypeFaultInjection:
    """Reject malformed epoch types at the identity boundary."""

    @pytest.mark.parametrize(
        "corrupted_epoch",
        [
            pytest.param(None, id="none-epoch"),
            pytest.param(True, id="true-epoch"),
            pytest.param(False, id="false-epoch"),
            pytest.param(
                1_000_000_000.0,
                id="equal-float-epoch",
            ),
            pytest.param(
                float("nan"),
                id="nan-epoch",
            ),
            pytest.param(
                float("inf"),
                id="positive-infinity",
            ),
            pytest.param(
                float("-inf"),
                id="negative-infinity",
            ),
            pytest.param(
                "1000000000",
                id="numeric-string",
            ),
            pytest.param(
                b"1000000000",
                id="numeric-bytes",
            ),
            pytest.param(
                np.int64(1_000_000_000),
                id="numpy-int64",
            ),
            pytest.param(
                np.int32(1_000_000_000),
                id="numpy-int32",
            ),
            pytest.param(
                np.uint64(1_000_000_000),
                id="numpy-uint64",
            ),
            pytest.param(
                np.float64(1_000_000_000),
                id="numpy-float64",
            ),
            pytest.param(
                np.bool_(True),
                id="numpy-boolean",
            ),
            pytest.param(
                1_000_000_000 + 0j,
                id="complex-epoch",
            ),
            pytest.param(
                [1_000_000_000],
                id="list-epoch",
            ),
            pytest.param(
                (1_000_000_000,),
                id="tuple-epoch",
            ),
            pytest.param(
                {"epoch": 1_000_000_000},
                id="dictionary-epoch",
            ),
            pytest.param(
                np.array(1_000_000_000),
                id="numpy-scalar-array",
            ),
            pytest.param(
                object(),
                id="arbitrary-object",
            ),
        ],
    )
    def test_reject_non_native_epoch(
        self,
        storage_evidence_factory,
        monkeypatch,
        corrupted_epoch,
    ):
        """Malformed epochs must never reach storage arithmetic."""

        _, evidence, analysis, plan = storage_evidence_factory(
            [
                "1970-01-01T00:00:01",
                "1970-01-01T00:00:02",
            ]
        )

        assert plan.target_unit == "s"
        assert plan.storage_ticks == (1, 2)

        assert dc.validate_datetime_source_storage_ticks(
            evidence,
            analysis,
            plan,
        ) is None

        original_observation_validator = (
            dc.validate_datetime_source_observations
        )

        identity_mock = Mock(
            return_value=(
                "datetime",
                corrupted_epoch,
                None,
            )
        )

        arithmetic_mock = Mock(
            side_effect=AssertionError(
                "Storage arithmetic must not execute "
                "after invalid epoch type evidence."
            )
        )

        verification_mock = Mock(
            side_effect=AssertionError(
                "Storage verification must not execute "
                "after invalid epoch type evidence."
            )
        )

        def validate_then_inject(*args, **kwargs):
            original_observation_validator(
                *args,
                **kwargs,
            )

            monkeypatch.setattr(
                dc,
                "extract_datetime_observation_identity",
                identity_mock,
            )

        observation_spy = Mock(
            side_effect=validate_then_inject
        )

        monkeypatch.setattr(
            dc,
            "validate_datetime_source_observations",
            observation_spy,
        )

        monkeypatch.setattr(
            dc,
            "calculate_exact_storage_ticks",
            arithmetic_mock,
        )

        monkeypatch.setattr(
            dc,
            "validate_datetime_storage_tick",
            verification_mock,
        )

        with pytest.raises(
            dc.DatetimeSafetyError,
            match=(
                "Invalid source epoch evidence "
                "at position 0"
            ),
        ):
            dc.validate_datetime_source_storage_ticks(
                evidence,
                analysis,
                plan,
            )

        observation_spy.assert_called_once_with(
            evidence,
            analysis,
            plan,
        )

        identity_mock.assert_called_once()

        assert (
            identity_mock.call_args.args[0]
            is evidence.parsed_values[0]
        )

        arithmetic_mock.assert_not_called()
        verification_mock.assert_not_called()


class TestSourceStorageIdentityEpochValueFaultInjection:
    """Reject incorrect native integer epoch evidence."""

    @pytest.mark.parametrize(
        "corrupted_epoch, expected_tick, expected_message",
        [
            pytest.param(
                0,
                0,
                "Source storage tick mismatch",
                id="incorrect-zero-epoch",
            ),
            pytest.param(
                -1_000_000_000,
                -1,
                "Source storage tick mismatch",
                id="incorrect-negative-epoch",
            ),
            pytest.param(
                2_000_000_000,
                2,
                "Source storage tick mismatch",
                id="another-observation-epoch",
            ),
            pytest.param(
                3_000_000_000,
                3,
                "Source storage tick mismatch",
                id="incorrect-future-epoch",
            ),
            pytest.param(
                1_000_000_001,
                None,
                "Source epoch is not exactly representable",
                id="positive-precision-mismatch",
            ),
            pytest.param(
                999_999_999,
                None,
                "Source epoch is not exactly representable",
                id="negative-precision-mismatch",
            ),
        ],
    )
    def test_reject_incorrect_native_epoch(
        self,
        storage_evidence_factory,
        monkeypatch,
        corrupted_epoch,
        expected_tick,
        expected_message,
    ):
        """Reject incorrect epochs using genuine storage arithmetic."""

        _, evidence, analysis, plan = storage_evidence_factory(
            [
                "1970-01-01T00:00:01",
                "1970-01-01T00:00:02",
            ]
        )

        assert plan.target_unit == "s"
        assert plan.storage_ticks == (1, 2)

        assert type(corrupted_epoch) is int
        assert corrupted_epoch != 1_000_000_000

        # Verify the genuine baseline.
        assert dc.validate_datetime_source_storage_ticks(
            evidence,
            analysis,
            plan,
        ) is None

        original_observation_validator = (
            dc.validate_datetime_source_observations
        )

        original_arithmetic = (
            dc.calculate_exact_storage_ticks
        )

        assert original_arithmetic(
            corrupted_epoch,
            plan.target_unit,
        ) == expected_tick

        identity_mock = Mock(
            return_value=(
                "datetime",
                corrupted_epoch,
                None,
            )
        )

        arithmetic_spy = Mock(
            wraps=original_arithmetic
        )

        verification_mock = Mock(
            side_effect=AssertionError(
                "Storage verification must not execute "
                "after incorrect source epoch evidence."
            )
        )

        def validate_then_inject(*args, **kwargs):
            original_observation_validator(
                *args,
                **kwargs,
            )

            monkeypatch.setattr(
                dc,
                "extract_datetime_observation_identity",
                identity_mock,
            )

            monkeypatch.setattr(
                dc,
                "calculate_exact_storage_ticks",
                arithmetic_spy,
            )

            monkeypatch.setattr(
                dc,
                "validate_datetime_storage_tick",
                verification_mock,
            )

        observation_spy = Mock(
            side_effect=validate_then_inject
        )

        monkeypatch.setattr(
            dc,
            "validate_datetime_source_observations",
            observation_spy,
        )

        with pytest.raises(
            dc.DatetimeSafetyError,
            match=f"{expected_message} at position 0",
        ):
            dc.validate_datetime_source_storage_ticks(
                evidence,
                analysis,
                plan,
            )

        observation_spy.assert_called_once_with(
            evidence,
            analysis,
            plan,
        )

        identity_mock.assert_called_once()

        assert (
            identity_mock.call_args.args[0]
            is evidence.parsed_values[0]
        )

        arithmetic_spy.assert_called_once_with(
            corrupted_epoch,
            plan.target_unit,
        )

        verification_mock.assert_not_called()


class TestSourceStorageIdentityEpochBoundaryFaultInjection:
    """Reject epoch evidence outside supported calendar bounds."""

    @pytest.mark.parametrize(
        "corrupted_epoch",
        [
            pytest.param(
                -62_135_596_800_000_000_001,
                id="one-nanosecond-before-year-one",
            ),
            pytest.param(
                -62_135_596_801_000_000_000,
                id="one-second-before-year-one",
            ),
            pytest.param(
                253_402_300_800_000_000_000,
                id="first-instant-of-year-ten-thousand",
            ),
            pytest.param(
                253_402_300_801_000_000_000,
                id="one-second-beyond-upper-boundary",
            ),
            pytest.param(
                10**100,
                id="extremely-large-positive-epoch",
            ),
            pytest.param(
                -(10**100),
                id="extremely-large-negative-epoch",
            ),
        ],
    )
    def test_reject_out_of_calendar_epoch(
        self,
        storage_evidence_factory,
        monkeypatch,
        corrupted_epoch,
    ):
        """Reject invalid calendar epochs through genuine arithmetic."""

        _, evidence, analysis, plan = storage_evidence_factory(
            [
                "1970-01-01T00:00:01",
                "1970-01-01T00:00:02",
            ]
        )

        assert plan.target_unit == "s"
        assert plan.storage_ticks == (1, 2)
        assert type(corrupted_epoch) is int

        # Establish a genuine baseline.
        assert dc.validate_datetime_source_storage_ticks(
            evidence,
            analysis,
            plan,
        ) is None

        original_observation_validator = (
            dc.validate_datetime_source_observations
        )

        original_arithmetic = (
            dc.calculate_exact_storage_ticks
        )

        # Independently verify the arithmetic dependency contract.
        with pytest.raises(dc.DatetimeSafetyError):
            original_arithmetic(
                corrupted_epoch,
                plan.target_unit,
            )

        identity_mock = Mock(
            return_value=(
                "datetime",
                corrupted_epoch,
                None,
            )
        )

        arithmetic_spy = Mock(
            wraps=original_arithmetic
        )

        verification_mock = Mock(
            side_effect=AssertionError(
                "Storage verification must not execute "
                "after invalid calendar epoch evidence."
            )
        )

        def validate_then_inject(*args, **kwargs):
            original_observation_validator(
                *args,
                **kwargs,
            )

            monkeypatch.setattr(
                dc,
                "extract_datetime_observation_identity",
                identity_mock,
            )

            monkeypatch.setattr(
                dc,
                "calculate_exact_storage_ticks",
                arithmetic_spy,
            )

            monkeypatch.setattr(
                dc,
                "validate_datetime_storage_tick",
                verification_mock,
            )

        observation_spy = Mock(
            side_effect=validate_then_inject
        )

        monkeypatch.setattr(
            dc,
            "validate_datetime_source_observations",
            observation_spy,
        )

        with pytest.raises(dc.DatetimeSafetyError):
            dc.validate_datetime_source_storage_ticks(
                evidence,
                analysis,
                plan,
            )

        observation_spy.assert_called_once_with(
            evidence,
            analysis,
            plan,
        )

        identity_mock.assert_called_once()

        assert (
            identity_mock.call_args.args[0]
            is evidence.parsed_values[0]
        )

        arithmetic_spy.assert_called_once_with(
            corrupted_epoch,
            plan.target_unit,
        )

        verification_mock.assert_not_called()


class TestSourceStorageIdentityOffsetTypeFaultInjection:
    """Reject malformed original timezone offset evidence."""

    @pytest.mark.parametrize(
        "corrupted_offset",
        [
            pytest.param(True, id="boolean-true"),
            pytest.param(False, id="boolean-false"),
            pytest.param(0.0, id="float-zero"),
            pytest.param(330.0, id="float-offset"),
            pytest.param(float("nan"), id="float-nan"),
            pytest.param(float("inf"), id="float-infinity"),
            pytest.param("330", id="string-offset"),
            pytest.param("", id="empty-string"),
            pytest.param(b"330", id="bytes-offset"),
            pytest.param(np.int64(330), id="numpy-int64"),
            pytest.param(np.int32(330), id="numpy-int32"),
            pytest.param(np.uint64(330), id="numpy-uint64"),
            pytest.param(np.float64(330), id="numpy-float64"),
            pytest.param(np.bool_(True), id="numpy-boolean"),
            pytest.param([], id="list-offset"),
            pytest.param((), id="tuple-offset"),
            pytest.param({}, id="dictionary-offset"),
            pytest.param(object(), id="arbitrary-object"),
        ],
    )
    def test_reject_malformed_original_offset(
        self,
        storage_evidence_factory,
        monkeypatch,
        corrupted_offset,
    ):
        """Reject malformed offsets before storage arithmetic."""

        _, evidence, analysis, plan = storage_evidence_factory(
            [
                "1970-01-01T05:30:01+05:30",
                "1970-01-01T05:30:02+05:30",
            ]
        )

        assert plan.target_unit == "s"
        assert plan.storage_ticks == (1, 2)
        assert plan.timezone_offset_minutes == 330

        assert corrupted_offset is not None
        assert type(corrupted_offset) is not int

        genuine_identity = (
            dc.extract_datetime_observation_identity(
                evidence.parsed_values[0]
            )
        )

        assert genuine_identity == (
            "datetime",
            1_000_000_000,
            330,
        )

        # Establish a genuine baseline.
        assert dc.validate_datetime_source_storage_ticks(
            evidence,
            analysis,
            plan,
        ) is None

        original_observation_validator = (
            dc.validate_datetime_source_observations
        )

        identity_mock = Mock(
            return_value=(
                "datetime",
                1_000_000_000,
                corrupted_offset,
            )
        )

        arithmetic_mock = Mock(
            side_effect=AssertionError(
                "Storage arithmetic must not execute "
                "after malformed original timezone offset."
            )
        )

        verification_mock = Mock(
            side_effect=AssertionError(
                "Storage verification must not execute "
                "after malformed original timezone offset."
            )
        )

        def validate_then_inject(*args, **kwargs):
            original_observation_validator(
                *args,
                **kwargs,
            )

            monkeypatch.setattr(
                dc,
                "extract_datetime_observation_identity",
                identity_mock,
            )

            monkeypatch.setattr(
                dc,
                "calculate_exact_storage_ticks",
                arithmetic_mock,
            )

            monkeypatch.setattr(
                dc,
                "validate_datetime_storage_tick",
                verification_mock,
            )

        observation_spy = Mock(
            side_effect=validate_then_inject
        )

        monkeypatch.setattr(
            dc,
            "validate_datetime_source_observations",
            observation_spy,
        )

        with pytest.raises(
            dc.DatetimeSafetyError,
            match=(
                "Invalid datetime observation identity offset type "
                "at position 0"
            ),
        ):
            dc.validate_datetime_source_storage_ticks(
                evidence,
                analysis,
                plan,
            )

        observation_spy.assert_called_once_with(
            evidence,
            analysis,
            plan,
        )

        identity_mock.assert_called_once()

        assert (
            identity_mock.call_args.args[0]
            is evidence.parsed_values[0]
        )

        arithmetic_mock.assert_not_called()
        verification_mock.assert_not_called()


class TestSourceStorageIdentityOffsetRangeFaultInjection:
    """Reject original timezone offsets outside valid bounds."""

    @pytest.mark.parametrize(
        "corrupted_offset",
        [
            pytest.param(-1440, id="negative-24-hours"),
            pytest.param(1440, id="positive-24-hours"),
            pytest.param(-1441, id="below-negative-boundary"),
            pytest.param(1441, id="above-positive-boundary"),
            pytest.param(-2880, id="negative-48-hours"),
            pytest.param(2880, id="positive-48-hours"),
            pytest.param(-(2**63), id="int64-minimum"),
            pytest.param(2**63 - 1, id="int64-maximum"),
            pytest.param(-(10**100), id="huge-negative-offset"),
            pytest.param(10**100, id="huge-positive-offset"),
        ],
    )
    def test_reject_out_of_range_original_offset(
        self,
        storage_evidence_factory,
        monkeypatch,
        corrupted_offset,
    ):
        """Reject out-of-range offsets before storage arithmetic."""

        _, evidence, analysis, plan = storage_evidence_factory(
            [
                "1970-01-01T05:30:01+05:30",
                "1970-01-01T05:30:02+05:30",
            ]
        )

        assert plan.target_unit == "s"
        assert plan.storage_ticks == (1, 2)
        assert plan.timezone_offset_minutes == 330

        assert corrupted_offset is not None
        assert type(corrupted_offset) is int
        assert not -1440 < corrupted_offset < 1440

        genuine_identity = (
            dc.extract_datetime_observation_identity(
                evidence.parsed_values[0]
            )
        )

        assert genuine_identity == (
            "datetime",
            1_000_000_000,
            330,
        )

        # Establish a genuine baseline.
        assert dc.validate_datetime_source_storage_ticks(
            evidence,
            analysis,
            plan,
        ) is None

        original_observation_validator = (
            dc.validate_datetime_source_observations
        )

        identity_mock = Mock(
            return_value=(
                "datetime",
                1_000_000_000,
                corrupted_offset,
            )
        )

        arithmetic_mock = Mock(
            side_effect=AssertionError(
                "Storage arithmetic must not execute "
                "after out-of-range original timezone offset."
            )
        )

        verification_mock = Mock(
            side_effect=AssertionError(
                "Storage verification must not execute "
                "after out-of-range original timezone offset."
            )
        )

        def validate_then_inject(*args, **kwargs):
            original_observation_validator(
                *args,
                **kwargs,
            )

            monkeypatch.setattr(
                dc,
                "extract_datetime_observation_identity",
                identity_mock,
            )

            monkeypatch.setattr(
                dc,
                "calculate_exact_storage_ticks",
                arithmetic_mock,
            )

            monkeypatch.setattr(
                dc,
                "validate_datetime_storage_tick",
                verification_mock,
            )

        observation_spy = Mock(
            side_effect=validate_then_inject
        )

        monkeypatch.setattr(
            dc,
            "validate_datetime_source_observations",
            observation_spy,
        )

        with pytest.raises(
            dc.DatetimeSafetyError,
            match=(
                "Invalid datetime observation identity offset range "
                "at position 0"
            ),
        ):
            dc.validate_datetime_source_storage_ticks(
                evidence,
                analysis,
                plan,
            )

        observation_spy.assert_called_once_with(
            evidence,
            analysis,
            plan,
        )

        identity_mock.assert_called_once()

        assert (
            identity_mock.call_args.args[0]
            is evidence.parsed_values[0]
        )

        arithmetic_mock.assert_not_called()
        verification_mock.assert_not_called()


class TestSourceStorageIdentityOffsetAgreement:
    """Verify original timezone offset agreement."""

    @pytest.mark.parametrize(
        "source_text, genuine_offset, corrupted_offset, utc",
        [
            pytest.param(
                "1970-01-01T05:30:01+05:30",
                330, 60, False,
                id="incorrect-positive-offset",
            ),
            pytest.param(
                "1970-01-01T05:30:01+05:30",
                330, -330, False,
                id="incorrect-negative-offset",
            ),
            pytest.param(
                "1970-01-01T05:30:01+05:30",
                330, 0, False,
                id="incorrect-zero-offset",
            ),
            pytest.param(
                "1970-01-01T05:30:01+05:30",
                330, None, False,
                id="aware-to-naive",
            ),
            pytest.param(
                "1970-01-01T05:30:01+05:30",
                330, 1439, False,
                id="incorrect-positive-boundary",
            ),
            pytest.param(
                "1970-01-01T05:30:01+05:30",
                330, -1439, False,
                id="incorrect-negative-boundary",
            ),
            pytest.param(
                "1970-01-01T00:00:01",
                None, 0, False,
                id="naive-to-zero-offset",
            ),
            pytest.param(
                "1970-01-01T00:00:01",
                None, 330, False,
                id="naive-to-positive-offset",
            ),
            pytest.param(
                "1970-01-01T00:00:01+00:00",
                0, None, False,
                id="utc-aware-to-naive",
            ),
            pytest.param(
                "1970-01-01T00:00:01+00:00",
                0, 60, False,
                id="utc-aware-to-positive-offset",
            ),
            pytest.param(
                "1970-01-01T05:30:01+05:30",
                330, 0, True,
                id="source-offset-replaced-by-target-utc",
            ),
        ],
    )
    def test_reject_incorrect_original_offset(
        self,
        storage_evidence_factory,
        monkeypatch,
        source_text,
        genuine_offset,
        corrupted_offset,
        utc,
    ):
        """Reject validly typed but incorrect source offsets."""

        _, evidence, analysis, plan = storage_evidence_factory(
            [source_text, source_text],
            utc=utc,
        )

        genuine_identity = (
            dc.extract_datetime_observation_identity(
                evidence.parsed_values[0]
            )
        )

        assert genuine_identity == (
            "datetime",
            1_000_000_000,
            genuine_offset,
        )

        assert corrupted_offset != genuine_offset

        assert (
            corrupted_offset is None
            or (
                type(corrupted_offset) is int
                and -1440 < corrupted_offset < 1440
            )
        )

        assert plan.target_unit == "s"
        assert plan.storage_ticks == (1, 1)

        assert dc.validate_datetime_source_storage_ticks(
            evidence,
            analysis,
            plan,
        ) is None

        original_observation_validator = (
            dc.validate_datetime_source_observations
        )

        identity_mock = Mock(
            return_value=(
                genuine_identity[0],
                genuine_identity[1],
                corrupted_offset,
            )
        )

        arithmetic_mock = Mock(
            side_effect=AssertionError(
                "Storage arithmetic must not execute "
                "after incorrect original timezone offset."
            )
        )

        verification_mock = Mock(
            side_effect=AssertionError(
                "Storage verification must not execute "
                "after incorrect original timezone offset."
            )
        )

        def validate_then_inject(*args, **kwargs):
            original_observation_validator(
                *args,
                **kwargs,
            )

            monkeypatch.setattr(
                dc,
                "extract_datetime_observation_identity",
                identity_mock,
            )

            monkeypatch.setattr(
                dc,
                "calculate_exact_storage_ticks",
                arithmetic_mock,
            )

            monkeypatch.setattr(
                dc,
                "validate_datetime_storage_tick",
                verification_mock,
            )

        observation_spy = Mock(
            side_effect=validate_then_inject
        )

        monkeypatch.setattr(
            dc,
            "validate_datetime_source_observations",
            observation_spy,
        )

        with pytest.raises(
            dc.DatetimeSafetyError,
            match=(
                "Datetime observation identity offset mismatch "
                "at position 0"
            ),
        ):
            dc.validate_datetime_source_storage_ticks(
                evidence,
                analysis,
                plan,
            )

        observation_spy.assert_called_once_with(
            evidence,
            analysis,
            plan,
        )

        identity_mock.assert_called_once()

        assert (
            identity_mock.call_args.args[0]
            is evidence.parsed_values[0]
        )

        arithmetic_mock.assert_not_called()
        verification_mock.assert_not_called()

    @pytest.mark.parametrize(
        "source_text, source_offset, target_offset, utc",
        [
            pytest.param(
                "1970-01-01T05:30:01+05:30",
                330, 330, False,
                id="preserve-positive-offset",
            ),
            pytest.param(
                "1970-01-01T05:30:01+05:30",
                330, 0, True,
                id="normalize-positive-offset",
            ),
            pytest.param(
                "1970-01-01T00:00:01",
                None, None, False,
                id="preserve-naive-observation",
            ),
            pytest.param(
                "1969-12-31T19:00:01-05:00",
                -300, 0, True,
                id="normalize-negative-offset",
            ),
        ],
    )
    def test_accept_genuine_source_offset(
        self,
        storage_evidence_factory,
        source_text,
        source_offset,
        target_offset,
        utc,
    ):
        """Preserve source identity during storage normalization."""

        _, evidence, analysis, plan = storage_evidence_factory(
            [source_text, source_text],
            utc=utc,
        )

        assert plan.target_unit == "s"
        assert plan.storage_ticks == (1, 1)
        assert plan.timezone_offset_minutes == target_offset

        for parsed in evidence.parsed_values:
            assert dc.extract_datetime_observation_identity(
                parsed
            ) == (
                "datetime",
                1_000_000_000,
                source_offset,
            )

        assert dc.validate_datetime_source_storage_ticks(
            evidence,
            analysis,
            plan,
        ) is None

    def test_reject_implicit_naive_utc_localization(
        self,
        storage_evidence_factory,
    ):
        """Preserve the existing explicit timezone policy."""

        with pytest.raises(
            dc.DatetimeSafetyError,
            match=(
                "UTC normalization requires "
                "timezone-aware observations"
            ),
        ):
            storage_evidence_factory(
                [
                    "1970-01-01T00:00:01",
                    "1970-01-01T00:00:02",
                ],
                utc=True,
            )


class TestSourceStorageIdentityKindInvariants:
    """Verify missing and date-only identity invariants."""

    @pytest.mark.parametrize(
        "values, errors, genuine_identity, corrupted_identity",
        [
            pytest.param(
                [None, "1970-01-02"],
                "raise",
                ("missing", None, None),
                ("missing", 0, None),
                id="missing-zero-epoch",
            ),
            pytest.param(
                [None, "1970-01-02"],
                "raise",
                ("missing", None, None),
                ("missing", 1, None),
                id="missing-positive-epoch",
            ),
            pytest.param(
                [None, "1970-01-02"],
                "raise",
                ("missing", None, None),
                ("missing", -1, None),
                id="missing-negative-epoch",
            ),
            pytest.param(
                ["invalid-date", "1970-01-02"],
                "coerce",
                ("missing", None, None),
                ("missing", 0, None),
                id="coerced-missing-epoch",
            ),
            pytest.param(
                [None, "1970-01-02"],
                "raise",
                ("missing", None, None),
                ("missing", None, 0),
                id="missing-zero-offset",
            ),
            pytest.param(
                [None, "1970-01-02"],
                "raise",
                ("missing", None, None),
                ("missing", None, 330),
                id="missing-positive-offset",
            ),
            pytest.param(
                ["invalid-date", "1970-01-02"],
                "coerce",
                ("missing", None, None),
                ("missing", None, -300),
                id="coerced-missing-negative-offset",
            ),
            pytest.param(
                ["1970-01-02", "1970-01-03"],
                "raise",
                ("date", 86_400_000_000_000, None),
                ("date", 86_400_000_000_000, 0),
                id="date-zero-offset",
            ),
            pytest.param(
                ["1970-01-02", "1970-01-03"],
                "raise",
                ("date", 86_400_000_000_000, None),
                ("date", 86_400_000_000_000, 330),
                id="date-positive-offset",
            ),
            pytest.param(
                ["1970-01-02", "1970-01-03"],
                "raise",
                ("date", 86_400_000_000_000, None),
                ("date", 86_400_000_000_000, -300),
                id="date-negative-offset",
            ),
            pytest.param(
                ["1970-01-02", "1970-01-03"],
                "raise",
                ("date", 86_400_000_000_000, None),
                ("date", 86_400_000_000_001, None),
                id="date-one-nanosecond-after-midnight",
            ),
            pytest.param(
                ["1970-01-02", "1970-01-03"],
                "raise",
                ("date", 86_400_000_000_000, None),
                ("date", 86_399_999_999_999, None),
                id="date-one-nanosecond-before-midnight",
            ),
            pytest.param(
                ["1970-01-02", "1970-01-03"],
                "raise",
                ("date", 86_400_000_000_000, None),
                ("date", 86_401_000_000_000, None),
                id="date-one-second-after-midnight",
            ),
            pytest.param(
                ["1969-12-31", "1970-01-01"],
                "raise",
                ("date", -86_400_000_000_000, None),
                ("date", -86_399_999_999_999, None),
                id="negative-date-after-midnight",
            ),
            pytest.param(
                ["1969-12-31", "1970-01-01"],
                "raise",
                ("date", -86_400_000_000_000, None),
                ("date", -86_400_000_000_001, None),
                id="negative-date-before-midnight",
            ),
            pytest.param(
                ["1970-01-01", "1970-01-02"],
                "raise",
                ("date", 0, None),
                ("date", 1, None),
                id="epoch-date-after-midnight",
            ),
        ],
    )
    def test_reject_corrupted_kind_invariants(
        self,
        storage_evidence_factory,
        monkeypatch,
        values,
        errors,
        genuine_identity,
        corrupted_identity,
    ):
        """Reject semantic corruption before storage arithmetic."""

        _, evidence, analysis, plan = storage_evidence_factory(
            values,
            errors=errors,
        )

        assert dc.extract_datetime_observation_identity(
            evidence.parsed_values[0]
        ) == genuine_identity

        assert corrupted_identity != genuine_identity

        assert dc.validate_datetime_source_storage_ticks(
            evidence,
            analysis,
            plan,
        ) is None

        original_observation_validator = (
            dc.validate_datetime_source_observations
        )

        identity_mock = Mock(
            return_value=corrupted_identity
        )

        arithmetic_mock = Mock(
            side_effect=AssertionError(
                "Storage arithmetic must not execute "
                "after corrupted kind-specific identity."
            )
        )

        verification_mock = Mock(
            side_effect=AssertionError(
                "Storage verification must not execute "
                "after corrupted kind-specific identity."
            )
        )

        def validate_then_inject(*args, **kwargs):
            original_observation_validator(
                *args,
                **kwargs,
            )

            monkeypatch.setattr(
                dc,
                "extract_datetime_observation_identity",
                identity_mock,
            )

            monkeypatch.setattr(
                dc,
                "calculate_exact_storage_ticks",
                arithmetic_mock,
            )

            monkeypatch.setattr(
                dc,
                "validate_datetime_storage_tick",
                verification_mock,
            )

        observation_spy = Mock(
            side_effect=validate_then_inject
        )

        monkeypatch.setattr(
            dc,
            "validate_datetime_source_observations",
            observation_spy,
        )

        with pytest.raises(dc.DatetimeSafetyError):
            dc.validate_datetime_source_storage_ticks(
                evidence,
                analysis,
                plan,
            )

        observation_spy.assert_called_once_with(
            evidence,
            analysis,
            plan,
        )

        identity_mock.assert_called_once()

        assert (
            identity_mock.call_args.args[0]
            is evidence.parsed_values[0]
        )

        arithmetic_mock.assert_not_called()
        verification_mock.assert_not_called()

    @pytest.mark.parametrize(
        "values, errors, expected_identity",
        [
            pytest.param(
                [None, "1970-01-02"],
                "raise",
                ("missing", None, None),
                id="genuine-original-missing",
            ),
            pytest.param(
                ["invalid-date", "1970-01-02"],
                "coerce",
                ("missing", None, None),
                id="genuine-coerced-missing",
            ),
            pytest.param(
                ["1970-01-02", "1970-01-03"],
                "raise",
                ("date", 86_400_000_000_000, None),
                id="genuine-positive-date",
            ),
            pytest.param(
                ["1969-12-31", "1970-01-01"],
                "raise",
                ("date", -86_400_000_000_000, None),
                id="genuine-negative-date",
            ),
        ],
    )
    def test_accept_genuine_kind_invariants(
        self,
        storage_evidence_factory,
        values,
        errors,
        expected_identity,
    ):
        """Preserve genuine missing and date-only evidence."""

        _, evidence, analysis, plan = storage_evidence_factory(
            values,
            errors=errors,
        )

        assert dc.extract_datetime_observation_identity(
            evidence.parsed_values[0]
        ) == expected_identity

        assert dc.validate_datetime_source_storage_ticks(
            evidence,
            analysis,
            plan,
        ) is None


class TestUpstreamObservationIdentityBoundary:
    """Verify upstream identity validation before comparison."""

    @pytest.mark.parametrize(
        "corrupted_identity",
        [
            pytest.param(None, id="none"),
            pytest.param(True, id="boolean-container"),
            pytest.param(100, id="integer-container"),
            pytest.param((), id="empty-tuple"),
            pytest.param(
                ("datetime",),
                id="one-field-tuple",
            ),
            pytest.param(
                ("datetime", 1_000_000_000),
                id="two-field-tuple",
            ),
            pytest.param(
                ("datetime", 1_000_000_000, None, None),
                id="four-field-tuple",
            ),
            pytest.param(
                ["datetime", 1_000_000_000, None],
                id="list-container",
            ),
            pytest.param(
                np.array(
                    ["datetime", 1_000_000_000, None],
                    dtype=object,
                ),
                id="numpy-array-container",
            ),
            pytest.param(
                "abc",
                id="string-container",
            ),
            pytest.param(
                b"abc",
                id="bytes-container",
            ),
            pytest.param(
                object(),
                id="unsupported-container",
            ),
            pytest.param(
                (np.str_("datetime"), 1_000_000_000, None),
                id="numpy-kind",
            ),
            pytest.param(
                ("unknown", 1_000_000_000, None),
                id="unknown-kind",
            ),
            pytest.param(
                ("date", 1_000_000_000, None),
                id="incorrect-kind",
            ),
            pytest.param(
                ("datetime", True, None),
                id="boolean-epoch",
            ),
            pytest.param(
                ("datetime", 1_000_000_000.0, None),
                id="float-epoch",
            ),
            pytest.param(
                ("datetime", np.int64(1_000_000_000), None),
                id="numpy-epoch",
            ),
            pytest.param(
                ("datetime", None, None),
                id="missing-valid-epoch",
            ),
            pytest.param(
                ("datetime", 10**100, None),
                id="out-of-calendar-epoch",
            ),
            pytest.param(
                ("datetime", 1_000_000_000, True),
                id="boolean-offset",
            ),
            pytest.param(
                ("datetime", 1_000_000_000, 0.0),
                id="float-offset",
            ),
            pytest.param(
                ("datetime", 1_000_000_000, np.int64(0)),
                id="numpy-offset",
            ),
            pytest.param(
                ("datetime", 1_000_000_000, 1440),
                id="positive-offset-boundary",
            ),
            pytest.param(
                ("datetime", 1_000_000_000, -1440),
                id="negative-offset-boundary",
            ),
            pytest.param(
                ("datetime", 1_000_000_000, 0),
                id="implicit-localization",
            ),
            pytest.param(
                ("datetime", 1_000_000_000, 330),
                id="incorrect-original-offset",
            ),
        ],
    )
    @pytest.mark.parametrize(
        "corruption_side",
        ["source", "analysis", "both"],
    )
    def test_reject_corrupted_upstream_identity(
        self,
        storage_evidence_factory,
        monkeypatch,
        corrupted_identity,
        corruption_side,
    ):
        """Reject invalid identities before semantic comparison."""

        _, evidence, analysis, plan = storage_evidence_factory(
            [
                "1970-01-01T00:00:01",
                "1970-01-01T00:00:02",
            ]
        )

        original_extractor = (
            dc.extract_datetime_observation_identity
        )

        expected = evidence.parsed_values[0]
        actual = analysis.parsed_values[0]

        genuine_identity = (
            "datetime",
            1_000_000_000,
            None,
        )

        assert original_extractor(expected) == genuine_identity
        assert original_extractor(actual) == genuine_identity

        assert dc.validate_datetime_source_observations(
            evidence,
            analysis,
            plan,
        ) is None

        def inject_identity(parsed):
            call_number = identity_mock.call_count

            if call_number == 1:
                assert parsed is expected

                if corruption_side in ("source", "both"):
                    return corrupted_identity

                return original_extractor(parsed)

            if call_number == 2:
                assert parsed is actual

                if corruption_side in ("analysis", "both"):
                    return corrupted_identity

                return original_extractor(parsed)

            raise AssertionError(
                "Identity extraction continued after "
                "corrupted first-position evidence."
            )

        identity_mock = Mock(
            side_effect=inject_identity
        )

        monkeypatch.setattr(
            dc,
            "extract_datetime_observation_identity",
            identity_mock,
        )

        with pytest.raises(dc.DatetimeSafetyError):
            dc.validate_datetime_source_observations(
                evidence,
                analysis,
                plan,
            )

        expected_call_count = (
            2 if corruption_side == "analysis" else 1
        )

        assert identity_mock.call_count == expected_call_count

        assert identity_mock.call_args_list[0].args[0] is expected

        if corruption_side == "analysis":
            assert identity_mock.call_args_list[1].args[0] is actual

    @pytest.mark.parametrize(
        "values, errors, utc",
        [
            pytest.param(
                [
                    "1970-01-01T00:00:01",
                    "1970-01-01T00:00:02",
                ],
                "raise",
                False,
                id="naive-datetime",
            ),
            pytest.param(
                [
                    "1970-01-01T05:30:01+05:30",
                    "1970-01-01T05:30:02+05:30",
                ],
                "raise",
                False,
                id="positive-fixed-offset",
            ),
            pytest.param(
                [
                    "1969-12-31T19:00:01-05:00",
                    "1969-12-31T19:00:02-05:00",
                ],
                "raise",
                False,
                id="negative-fixed-offset",
            ),
            pytest.param(
                [
                    "1970-01-01T05:30:01+05:30",
                    "1969-12-31T19:00:02-05:00",
                ],
                "raise",
                True,
                id="utc-normalization",
            ),
            pytest.param(
                [None, "1970-01-02"],
                "raise",
                False,
                id="original-missing",
            ),
            pytest.param(
                ["invalid-date", "1970-01-02"],
                "coerce",
                False,
                id="coerced-missing",
            ),
            pytest.param(
                ["1970-01-01", "1970-01-02"],
                "raise",
                False,
                id="positive-date",
            ),
            pytest.param(
                ["1969-12-31", "1970-01-01"],
                "raise",
                False,
                id="negative-date",
            ),
        ],
    )
    def test_accept_genuine_upstream_identities(
        self,
        storage_evidence_factory,
        monkeypatch,
        values,
        errors,
        utc,
    ):
        """Preserve valid identity extraction and comparison."""

        _, evidence, analysis, plan = storage_evidence_factory(
            values,
            errors=errors,
            utc=utc,
        )

        original_extractor = (
            dc.extract_datetime_observation_identity
        )

        identity_spy = Mock(
            side_effect=original_extractor
        )

        monkeypatch.setattr(
            dc,
            "extract_datetime_observation_identity",
            identity_spy,
        )

        assert dc.validate_datetime_source_observations(
            evidence,
            analysis,
            plan,
        ) is None

        assert identity_spy.call_count == 2 * len(values)

        for position in range(len(values)):
            source_call = identity_spy.call_args_list[
                2 * position
            ]

            analysis_call = identity_spy.call_args_list[
                2 * position + 1
            ]

            assert (
                source_call.args[0]
                is evidence.parsed_values[position]
            )

            assert (
                analysis_call.args[0]
                is analysis.parsed_values[position]
            )


class TestUpstreamObservationIdentitySemantics:
    """Verify identity semantics independently of equality."""

    @pytest.mark.parametrize(
        "source_value, errors, corrupted_identity",
        [
            pytest.param(
                "1970-01-01T00:00:01",
                "raise",
                ("datetime", 0, None),
                id="datetime-zero-epoch",
            ),
            pytest.param(
                "1970-01-01T00:00:01",
                "raise",
                ("datetime", -1_000_000_000, None),
                id="datetime-negative-epoch",
            ),
            pytest.param(
                "1970-01-01T00:00:01",
                "raise",
                ("datetime", 2_000_000_000, None),
                id="datetime-wrong-second",
            ),
            pytest.param(
                "1970-01-01T00:00:01",
                "raise",
                ("datetime", 1_000_000_001, None),
                id="datetime-nanosecond-increase",
            ),
            pytest.param(
                "1970-01-01T00:00:01",
                "raise",
                ("datetime", 999_999_999, None),
                id="datetime-nanosecond-decrease",
            ),
            pytest.param(
                None,
                "raise",
                ("missing", 0, None),
                id="original-missing-zero-epoch",
            ),
            pytest.param(
                None,
                "raise",
                ("missing", 1_000_000_000, None),
                id="original-missing-valid-epoch",
            ),
            pytest.param(
                None,
                "raise",
                ("missing", None, 0),
                id="original-missing-offset",
            ),
            pytest.param(
                "invalid-date",
                "coerce",
                ("missing", 0, None),
                id="coerced-missing-zero-epoch",
            ),
            pytest.param(
                "invalid-date",
                "coerce",
                ("missing", 1_000_000_000, None),
                id="coerced-missing-valid-epoch",
            ),
            pytest.param(
                "invalid-date",
                "coerce",
                ("missing", None, 330),
                id="coerced-missing-offset",
            ),
            pytest.param(
                "1970-01-01",
                "raise",
                ("date", 1, None),
                id="date-positive-nanosecond",
            ),
            pytest.param(
                "1970-01-01",
                "raise",
                ("date", -1, None),
                id="date-negative-nanosecond",
            ),
            pytest.param(
                "1970-01-01",
                "raise",
                ("date", 1_000_000_000, None),
                id="date-non-midnight-second",
            ),
            pytest.param(
                "1970-01-01",
                "raise",
                ("date", 86_400_000_000_000, None),
                id="date-next-calendar-day",
            ),
            pytest.param(
                "1970-01-01",
                "raise",
                ("date", -86_400_000_000_000, None),
                id="date-previous-calendar-day",
            ),
            pytest.param(
                "1970-01-01",
                "raise",
                ("date", 0, 0),
                id="date-utc-localization",
            ),
            pytest.param(
                "1970-01-01",
                "raise",
                ("date", 0, 330),
                id="date-fixed-offset",
            ),
        ],
    )
    @pytest.mark.parametrize(
        "corruption_side",
        ["source", "analysis", "both"],
    )
    def test_reject_semantically_corrupted_identity(
        self,
        storage_evidence_factory,
        monkeypatch,
        source_value,
        errors,
        corrupted_identity,
        corruption_side,
    ):
        """Reject corrupted identities at the earliest boundary."""

        second_value = (
            "1970-01-02T00:00:00"
            if source_value == "1970-01-01T00:00:01"
            else "1970-01-02"
        )

        _, evidence, analysis, plan = storage_evidence_factory(
            [source_value, second_value],
            errors=errors,
        )

        original_extractor = (
            dc.extract_datetime_observation_identity
        )

        expected = evidence.parsed_values[0]
        actual = analysis.parsed_values[0]

        genuine_identity = original_extractor(expected)

        assert original_extractor(actual) == genuine_identity
        assert corrupted_identity != genuine_identity

        assert dc.validate_datetime_source_observations(
            evidence,
            analysis,
            plan,
        ) is None

        def inject_identity(parsed):
            call_number = identity_mock.call_count

            if call_number == 1:
                assert parsed is expected

                if corruption_side in ("source", "both"):
                    return corrupted_identity

                return original_extractor(parsed)

            if call_number == 2:
                assert parsed is actual

                if corruption_side in ("analysis", "both"):
                    return corrupted_identity

                return original_extractor(parsed)

            raise AssertionError(
                "Identity extraction continued after "
                "corrupted first-position evidence."
            )

        identity_mock = Mock(
            side_effect=inject_identity
        )

        monkeypatch.setattr(
            dc,
            "extract_datetime_observation_identity",
            identity_mock,
        )

        with pytest.raises(dc.DatetimeSafetyError):
            dc.validate_datetime_source_observations(
                evidence,
                analysis,
                plan,
            )

        expected_calls = (
            2 if corruption_side == "analysis" else 1
        )

        assert identity_mock.call_count == expected_calls

        assert identity_mock.call_args_list[0].args[0] is expected

        if corruption_side == "analysis":
            assert identity_mock.call_args_list[1].args[0] is actual

    @pytest.mark.parametrize(
        "values, errors, utc",
        [
            pytest.param(
                [
                    "1970-01-01T00:00:00.000000001",
                    "1970-01-01T00:00:00.000000002",
                ],
                "raise",
                False,
                id="positive-nanosecond-epochs",
            ),
            pytest.param(
                [
                    "1969-12-31T23:59:59.999999999",
                    "1970-01-01T00:00:00",
                ],
                "raise",
                False,
                id="negative-nanosecond-epoch",
            ),
            pytest.param(
                ["1969-12-31", "1970-01-01"],
                "raise",
                False,
                id="negative-and-zero-date-epochs",
            ),
            pytest.param(
                [None, "1970-01-02"],
                "raise",
                False,
                id="genuine-original-missing",
            ),
            pytest.param(
                ["invalid-date", "1970-01-02"],
                "coerce",
                False,
                id="genuine-coerced-missing",
            ),
            pytest.param(
                [
                    "1970-01-01T05:30:01+05:30",
                    "1969-12-31T19:00:02-05:00",
                ],
                "raise",
                True,
                id="genuine-utc-normalization",
            ),
        ],
    )
    def test_accept_genuine_semantic_identities(
        self,
        storage_evidence_factory,
        monkeypatch,
        values,
        errors,
        utc,
    ):
        """Preserve genuine semantic identities."""

        _, evidence, analysis, plan = storage_evidence_factory(
            values,
            errors=errors,
            utc=utc,
        )

        original_extractor = (
            dc.extract_datetime_observation_identity
        )

        identity_spy = Mock(
            side_effect=original_extractor
        )

        monkeypatch.setattr(
            dc,
            "extract_datetime_observation_identity",
            identity_spy,
        )

        assert dc.validate_datetime_source_observations(
            evidence,
            analysis,
            plan,
        ) is None

        assert identity_spy.call_count == 2 * len(values)


class TestSourceStorageDependencyExceptions:
    """Verify fail-fast propagation at direct dependency boundaries."""

    DEPENDENCIES = (
        "validate_datetime_plan_structure",
        "validate_datetime_source_metadata_and_counts",
        "validate_datetime_source_positions",
        "validate_datetime_source_observations",
        "validate_datetime_storage_context",
        "validate_storage_unit",
        "extract_datetime_observation_identity",
        "validate_datetime_tick_structure",
        "calculate_exact_storage_ticks",
        "validate_datetime_storage_tick",
    )

    @staticmethod
    def capture_direct_calls(evidence, analysis, plan, monkeypatch):
        """Capture genuine direct calls without nested-call interference."""

        import sys

        validator = dc.validate_datetime_source_storage_ticks
        validator_code = validator.__code__

        dependencies = (
            TestSourceStorageDependencyExceptions.DEPENDENCIES
        )

        trace = []

        def build_wrapper(name, original):
            def wrapper(*args, **kwargs):
                is_direct = (
                    sys._getframe(1).f_code is validator_code
                )

                result = original(*args, **kwargs)

                if is_direct:
                    trace.append(
                        (name, args, kwargs, result)
                    )

                return result

            return wrapper

        with monkeypatch.context() as patch:
            for name in dependencies:
                original = getattr(dc, name)

                patch.setattr(
                    dc,
                    name,
                    build_wrapper(name, original),
                )

            assert validator(
                evidence,
                analysis,
                plan,
            ) is None

        assert trace

        assert {
            entry[0] for entry in trace
        } == set(dependencies)

        return trace

    @staticmethod
    def install_replay(
        monkeypatch,
        trace,
        *,
        failed_dependency=None,
        injected_error=None,
    ):
        """Replay genuine direct results until the injected failure."""

        observed = []
        mocks = {}

        def build_replay(name):
            def replay(*args, **kwargs):
                position = len(observed)

                if position >= len(trace):
                    raise AssertionError(
                        "Unexpected additional dependency call."
                    )

                expected_name, expected_args, expected_kwargs, result = (
                    trace[position]
                )

                assert name == expected_name

                assert len(args) == len(expected_args)

                for actual_arg, expected_arg in zip(
                    args,
                    expected_args,
                    strict=True,
                ):
                    assert (
                        actual_arg is expected_arg
                        or actual_arg == expected_arg
                    )

                assert kwargs == expected_kwargs

                observed.append(name)

                if name == failed_dependency:
                    raise injected_error

                return result

            return replay

        for name in (
            TestSourceStorageDependencyExceptions.DEPENDENCIES
        ):
            mock = Mock(
                side_effect=build_replay(name)
            )

            monkeypatch.setattr(dc, name, mock)

            mocks[name] = mock

        return observed, mocks

    @pytest.mark.parametrize(
        "dependency",
        DEPENDENCIES,
    )
    @pytest.mark.parametrize(
        "exception_type",
        [
            pytest.param(
                dc.DatetimeSafetyError,
                id="domain-exception",
            ),
            pytest.param(
                RuntimeError,
                id="runtime-exception",
            ),
            pytest.param(
                TypeError,
                id="type-exception",
            ),
        ],
    )
    def test_propagate_dependency_exception(
        self,
        storage_evidence_factory,
        monkeypatch,
        dependency,
        exception_type,
    ):
        """Preserve exceptions and terminate subsequent execution."""

        _, evidence, analysis, plan = storage_evidence_factory(
            [
                "1970-01-01T00:00:01",
                "1970-01-01T00:00:02",
            ]
        )

        trace = self.capture_direct_calls(
            evidence,
            analysis,
            plan,
            monkeypatch,
        )

        injected_error = exception_type(
            f"Injected dependency failure: {dependency}"
        )

        observed, mocks = self.install_replay(
            monkeypatch,
            trace,
            failed_dependency=dependency,
            injected_error=injected_error,
        )

        with pytest.raises(exception_type) as caught:
            dc.validate_datetime_source_storage_ticks(
                evidence,
                analysis,
                plan,
            )

        # Direct storage dependencies must propagate the
        # original exception without replacing it.
        assert caught.value is injected_error

        expected_names = [
            entry[0] for entry in trace
        ]

        failure_position = expected_names.index(
            dependency
        )

        expected_prefix = expected_names[
            :failure_position + 1
        ]

        assert observed == expected_prefix

        for name, mock in mocks.items():
            assert mock.call_count == expected_prefix.count(
                name
            )

    def test_accept_genuine_dependency_replay(
        self,
        storage_evidence_factory,
        monkeypatch,
    ):
        """Verify that the isolation harness preserves valid execution."""

        _, evidence, analysis, plan = storage_evidence_factory(
            [
                "1970-01-01T00:00:01",
                "1970-01-01T00:00:02",
            ]
        )

        trace = self.capture_direct_calls(
            evidence,
            analysis,
            plan,
            monkeypatch,
        )

        observed, mocks = self.install_replay(
            monkeypatch,
            trace,
        )

        assert dc.validate_datetime_source_storage_ticks(
            evidence,
            analysis,
            plan,
        ) is None

        expected_names = [
            entry[0] for entry in trace
        ]

        assert observed == expected_names

        for name, mock in mocks.items():
            assert mock.call_count == expected_names.count(
                name
            )


def _capture_storage_timestamp_state(value):
    """Capture timestamp semantics without nanosecond overflow."""

    if value is None:
        return None

    return (
        type(value),
        value.isoformat(),
        str(value.asm8.dtype),
        int(value.asm8.astype("int64")),
        str(value.tzinfo),
        value.utcoffset(),
        value.fold,
    )


def _capture_storage_input_snapshot(
    df,
    evidence,
    analysis,
    plan,
):
    """Capture independent values and original field references."""

    from copy import deepcopy
    from dataclasses import fields

    snapshot = {
        "frame": df.copy(deep=True),
        "objects": {},
    }

    for name, obj in (
        ("evidence", evidence),
        ("analysis", analysis),
        ("plan", plan),
    ):
        values = {
            field.name: deepcopy(getattr(obj, field.name))
            for field in fields(obj)
        }

        references = {
            field.name: getattr(obj, field.name)
            for field in fields(obj)
        }

        object_snapshot = {
            "object": obj,
            "values": values,
            "references": references,
        }

        if name in ("evidence", "analysis"):
            object_snapshot["observations"] = tuple(
                (
                    observation,
                    observation.kind,
                    observation.value,
                    _capture_storage_timestamp_state(
                        observation.value
                    ),
                )
                for observation in obj.parsed_values
            )

        snapshot["objects"][name] = object_snapshot

    return snapshot


def _assert_storage_inputs_preserved(
    df,
    evidence,
    analysis,
    plan,
    snapshot,
):
    """Verify field values, references and timestamp semantics."""

    from dataclasses import fields

    pd.testing.assert_frame_equal(
        df,
        snapshot["frame"],
        check_exact=True,
        check_dtype=True,
        check_index_type=True,
        check_column_type=True,
        check_names=True,
    )

    for name, obj in (
        ("evidence", evidence),
        ("analysis", analysis),
        ("plan", plan),
    ):
        original = snapshot["objects"][name]

        assert obj is original["object"], (
            f"{name} object replaced"
        )

        for field in fields(obj):
            current = getattr(obj, field.name)

            assert current == original["values"][field.name], (
                f"{name} value changed: {field.name}"
            )

            assert current is original["references"][field.name], (
                f"{name} reference changed: {field.name}"
            )

        if name not in ("evidence", "analysis"):
            continue

        assert len(obj.parsed_values) == len(
            original["observations"]
        )

        for position, (current, saved) in enumerate(
            zip(
                obj.parsed_values,
                original["observations"],
                strict=True,
            )
        ):
            observation, kind, timestamp, state = saved

            assert current is observation, (
                f"{name} observation replaced at {position}"
            )

            assert current.kind == kind, (
                f"{name} observation kind changed at {position}"
            )

            assert current.value is timestamp, (
                f"{name} timestamp replaced at {position}"
            )

            assert (
                _capture_storage_timestamp_state(current.value)
                == state
            ), f"{name} timestamp state changed at {position}"


class TestSourceStoragePreservationHelpers:
    """Verify that preservation assertions detect actual changes."""

    def test_accept_unchanged_inputs(
        self,
        storage_evidence_factory,
    ):
        inputs = storage_evidence_factory(
            ["1970-01-02", "1970-01-03"]
        )

        snapshot = _capture_storage_input_snapshot(*inputs)

        _assert_storage_inputs_preserved(
            *inputs,
            snapshot,
        )

    @pytest.mark.parametrize(
        "mutation",
        [
            "frame-value",
            "evidence-field",
            "evidence-container",
            "nested-timestamp",
        ],
    )
    def test_detect_input_mutation(
        self,
        storage_evidence_factory,
        mutation,
    ):
        df, evidence, analysis, plan = (
            storage_evidence_factory(
                [
                    "1970-01-01T00:00:01",
                    "1970-01-01T00:00:02",
                ]
            )
        )

        snapshot = _capture_storage_input_snapshot(
            df, evidence, analysis, plan
        )

        if mutation == "frame-value":
            df.iloc[0, 0] = "2000-01-01"

        elif mutation == "evidence-field":
            object.__setattr__(
                evidence,
                "column",
                "changed_column",
            )

        elif mutation == "evidence-container":
            replacement = tuple(
                list(evidence.parsed_values)
            )

            assert replacement == evidence.parsed_values
            assert replacement is not evidence.parsed_values

            object.__setattr__(
                evidence,
                "parsed_values",
                replacement,
            )

        elif mutation == "nested-timestamp":
            observation = evidence.parsed_values[0]

            replacement = pd.Timestamp(
                "2000-01-01T00:00:00"
            )

            object.__setattr__(
                observation,
                "value",
                replacement,
            )

        with pytest.raises(AssertionError):
            _assert_storage_inputs_preserved(
                df,
                evidence,
                analysis,
                plan,
                snapshot,
            )


class TestSourceStorageSuccessPreservation:
    """Verify non-mutation across valid conversion policies."""

    @pytest.mark.parametrize(
        "values, options",
        [
            pytest.param(
                ["1970-01-02", "1970-01-03"],
                {},
                id="date-only",
            ),
            pytest.param(
                [
                    "1969-12-31T23:59:59",
                    "1970-01-01T00:00:01",
                ],
                {},
                id="negative-positive-epoch",
            ),
            pytest.param(
                [None, "1970-01-02", "1970-01-03"],
                {},
                id="original-missing",
            ),
            pytest.param(
                ["invalid-date", "1970-01-02", None],
                {"errors": "coerce"},
                id="coercion-and-missing",
            ),
            pytest.param(
                [
                    "1970-01-01T05:30:01+05:30",
                    "1970-01-01T05:30:02+05:30",
                ],
                {},
                id="fixed-timezone",
            ),
            pytest.param(
                [
                    "1970-01-01T05:30:01+05:30",
                    "1969-12-31T19:00:02-05:00",
                ],
                {"utc": True},
                id="mixed-offset-utc",
            ),
            pytest.param(
                [
                    "1970-01-01T00:00:00.000000001",
                    "1970-01-01T00:00:00.000000002",
                ],
                {},
                id="nanosecond-precision",
            ),
            pytest.param(
                ["0001-01-01", "9999-12-31"],
                {"index": [7, 7]},
                id="extended-calendar-duplicate-index",
            ),
        ],
    )
    def test_success_preserves_all_inputs(
        self,
        storage_evidence_factory,
        values,
        options,
    ):
        df, evidence, analysis, plan = (
            storage_evidence_factory(
                values,
                **options,
            )
        )

        snapshot = _capture_storage_input_snapshot(
            df, evidence, analysis, plan
        )

        # Verify repeatability using the same input objects.
        for _ in range(3):
            try:
                assert (
                    dc.validate_datetime_source_storage_ticks(
                        evidence,
                        analysis,
                        plan,
                    )
                    is None
                )

            finally:
                _assert_storage_inputs_preserved(
                    df,
                    evidence,
                    analysis,
                    plan,
                    snapshot,
                )


class TestSourceStorageRejectionPreservation:
    """Verify preservation of both valid and rejected evidence."""

    @pytest.mark.parametrize(
        "scenario",
        [
            "wrong-source-column",
            "wrong-source-dtype",
            "wrong-analysis-count",
            "wrong-plan-count",
            "wrong-first-tick",
            "wrong-last-tick",
            "swapped-ticks",
            "invalid-storage-unit",
        ],
    )
    def test_rejection_preserves_all_inputs(
        self,
        storage_evidence_factory,
        scenario,
    ):
        df, evidence, analysis, plan = (
            storage_evidence_factory(
                [
                    "1970-01-01T00:00:01",
                    "1970-01-01T00:00:02",
                    "1970-01-01T00:00:03",
                ]
            )
        )

        assert dc.validate_datetime_source_storage_ticks(
            evidence,
            analysis,
            plan,
        ) is None

        baseline = _capture_storage_input_snapshot(
            df, evidence, analysis, plan
        )

        rejected_evidence = evidence
        rejected_analysis = analysis
        rejected_plan = plan

        if scenario == "wrong-source-column":
            rejected_evidence = replace(
                evidence,
                column="incorrect_column",
            )

        elif scenario == "wrong-source-dtype":
            rejected_evidence = replace(
                evidence,
                source_dtype="incorrect_dtype",
            )

        elif scenario == "wrong-analysis-count":
            rejected_analysis = replace(
                analysis,
                total_count=analysis.total_count + 1,
            )

        elif scenario == "wrong-plan-count":
            rejected_plan = replace(
                plan,
                total_count=plan.total_count + 1,
            )

        elif scenario == "wrong-first-tick":
            ticks = list(plan.storage_ticks)
            ticks[0] += 1

            rejected_plan = replace(
                plan,
                storage_ticks=tuple(ticks),
            )

        elif scenario == "wrong-last-tick":
            ticks = list(plan.storage_ticks)
            ticks[-1] += 1

            rejected_plan = replace(
                plan,
                storage_ticks=tuple(ticks),
            )

        elif scenario == "swapped-ticks":
            ticks = list(plan.storage_ticks)
            ticks[0], ticks[-1] = ticks[-1], ticks[0]

            rejected_plan = replace(
                plan,
                storage_ticks=tuple(ticks),
            )

        elif scenario == "invalid-storage-unit":
            rejected_plan = replace(
                plan,
                target_unit="invalid",
            )

        rejected_snapshot = _capture_storage_input_snapshot(
            df,
            rejected_evidence,
            rejected_analysis,
            rejected_plan,
        )

        try:
            with pytest.raises(dc.DatetimeSafetyError):
                dc.validate_datetime_source_storage_ticks(
                    rejected_evidence,
                    rejected_analysis,
                    rejected_plan,
                )

        finally:
            _assert_storage_inputs_preserved(
                df,
                rejected_evidence,
                rejected_analysis,
                rejected_plan,
                rejected_snapshot,
            )

            _assert_storage_inputs_preserved(
                df,
                evidence,
                analysis,
                plan,
                baseline,
            )


class TestSourceStorageExceptionPreservation:
    """Verify non-mutation during isolated dependency failures."""

    @pytest.mark.parametrize(
        "dependency",
        [
            "validate_datetime_plan_structure",
            "extract_datetime_observation_identity",
            "validate_datetime_storage_tick",
        ],
    )
    @pytest.mark.parametrize(
        "exception_type",
        [
            dc.DatetimeSafetyError,
            RuntimeError,
        ],
    )
    def test_dependency_exception_preserves_inputs(
        self,
        storage_evidence_factory,
        monkeypatch,
        dependency,
        exception_type,
    ):
        df, evidence, analysis, plan = (
            storage_evidence_factory(
                [
                    "1970-01-01T00:00:01",
                    "1970-01-01T00:00:02",
                ]
            )
        )

        snapshot = _capture_storage_input_snapshot(
            df, evidence, analysis, plan
        )

        harness = TestSourceStorageDependencyExceptions

        trace = harness.capture_direct_calls(
            evidence,
            analysis,
            plan,
            monkeypatch,
        )

        injected_error = exception_type(
            f"Injected preservation failure: {dependency}"
        )

        observed, mocks = harness.install_replay(
            monkeypatch,
            trace,
            failed_dependency=dependency,
            injected_error=injected_error,
        )

        try:
            with pytest.raises(exception_type) as caught:
                dc.validate_datetime_source_storage_ticks(
                    evidence,
                    analysis,
                    plan,
                )

            assert caught.value is injected_error
            assert observed[-1] == dependency
            assert mocks[dependency].call_count == 1

        finally:
            _assert_storage_inputs_preserved(
                df,
                evidence,
                analysis,
                plan,
                snapshot,
            )


class TestSourceStoragePolicy:
    """Verify independent timezone and resolution selection."""

    @pytest.mark.parametrize(
        "values, options, expected_unit, expected_offset",
        [
            (
                ["1970-01-01", "1970-01-02"],
                {},
                "s",
                None,
            ),
            (
                ["1970-01-01T00:00:00.001", None],
                {},
                "ms",
                None,
            ),
            (
                ["1970-01-01T00:00:00.000001", None],
                {},
                "us",
                None,
            ),
            (
                [
                    "1969-12-31T23:59:59.999999999",
                    "1970-01-01T00:00:00.000000001",
                ],
                {},
                "ns",
                None,
            ),
            (
                ["0001-01-01", "9999-12-31"],
                {},
                "s",
                None,
            ),
            (
                [
                    "1970-01-01T05:30:01+05:30",
                    None,
                ],
                {},
                "s",
                330,
            ),
            (
                [
                    "1969-12-31T19:00:01-05:00",
                    None,
                ],
                {},
                "s",
                -300,
            ),
            (
                [
                    "1970-01-01T05:30:01+05:30",
                    "1969-12-31T19:00:02-05:00",
                ],
                {"utc": True},
                "s",
                0,
            ),
            (
                ["invalid-date", "1970-01-02", None],
                {"errors": "coerce"},
                "s",
                None,
            ),
            (
                [
                    "1970-01-01T00:00:01Z",
                    "1970-01-01T00:00:02Z",
                ],
                {},
                "s",
                0,
            ),
        ],
    )
    def test_accept_correct_storage_policy(
        self,
        storage_evidence_factory,
        values,
        options,
        expected_unit,
        expected_offset,
    ):
        df, evidence, analysis, plan = (
            storage_evidence_factory(
                values,
                **options,
            )
        )

        assert plan.target_unit == expected_unit

        assert (
            plan.timezone_offset_minutes
            == expected_offset
        )

        snapshot = _capture_storage_input_snapshot(
            df, evidence, analysis, plan
        )

        try:
            assert (
                dc.validate_datetime_source_storage_policy(
                    evidence,
                    analysis,
                    plan,
                )
                is None
            )

        finally:
            _assert_storage_inputs_preserved(
                df,
                evidence,
                analysis,
                plan,
                snapshot,
            )

    @pytest.mark.parametrize(
        "wrong_unit, multiplier",
        [
            ("ms", 1000),
            ("us", 1_000_000),
            ("ns", 1_000_000_000),
        ],
    )
    def test_reject_exact_but_nonoptimal_resolution(
        self,
        storage_evidence_factory,
        wrong_unit,
        multiplier,
    ):
        df, evidence, analysis, plan = (
            storage_evidence_factory(
                [
                    "1969-12-31T23:59:59",
                    None,
                    "1970-01-01T00:00:02",
                ]
            )
        )

        assert plan.target_unit == "s"

        corrupted = replace(
            plan,
            target_unit=wrong_unit,
            storage_ticks=tuple(
                tick
                if tick == NAT_TICK
                else tick * multiplier
                for tick in plan.storage_ticks
            ),
        )

        # Exact storage verification alone accepts this plan.
        assert (
            dc.validate_datetime_source_storage_ticks(
                evidence,
                analysis,
                corrupted,
            )
            is None
        )

        with pytest.raises(
            dc.DatetimeSafetyError,
            match="Source storage resolution policy mismatch",
        ):
            dc.validate_datetime_source_storage_policy(
                evidence,
                analysis,
                corrupted,
            )

    @pytest.mark.parametrize(
        "values, utc, wrong_offset",
        [
            (
                ["1970-01-01T00:00:01"],
                False,
                0,
            ),
            (
                ["1970-01-01T00:00:01"],
                False,
                330,
            ),
            (
                ["1970-01-01T05:30:01+05:30"],
                False,
                None,
            ),
            (
                ["1970-01-01T05:30:01+05:30"],
                False,
                0,
            ),
            (
                ["1970-01-01T05:30:01+05:30"],
                False,
                -300,
            ),
            (
                ["1970-01-01T05:30:01+05:30"],
                True,
                330,
            ),
            (
                ["1970-01-01T05:30:01+05:30"],
                True,
                None,
            ),
        ],
    )
    def test_reject_wrong_target_timezone(
        self,
        storage_evidence_factory,
        values,
        utc,
        wrong_offset,
    ):
        _, evidence, analysis, plan = (
            storage_evidence_factory(
                values,
                utc=utc,
            )
        )

        assert (
            plan.timezone_offset_minutes
            != wrong_offset
        )

        corrupted = replace(
            plan,
            timezone_offset_minutes=wrong_offset,
        )

        with pytest.raises(dc.DatetimeSafetyError):
            dc.validate_datetime_source_storage_policy(
                evidence,
                analysis,
                corrupted,
            )

    def test_policy_does_not_regenerate_plan(
        self,
        storage_evidence_factory,
        monkeypatch,
    ):
        _, evidence, analysis, plan = (
            storage_evidence_factory(
                ["1970-01-01", "1970-01-02"]
            )
        )

        forbidden = (
            "analyze_datetime_column",
            "build_datetime_storage_plan",
            "extract_independent_datetime_source_evidence",
            "select_common_datetime_unit",
            "get_common_storage_units",
            "resolve_datetime_target_timezone",
        )

        guards = {}

        for name in forbidden:
            guard = Mock(
                side_effect=AssertionError(
                    f"Unexpected dependency: {name}"
                )
            )

            monkeypatch.setattr(dc, name, guard)
            guards[name] = guard

        assert (
            dc.validate_datetime_source_storage_policy(
                evidence,
                analysis,
                plan,
            )
            is None
        )

        for guard in guards.values():
            guard.assert_not_called()

    def test_reject_coordinated_tick_identity_corruption(
        self,
        storage_evidence_factory,
        monkeypatch,
    ):
        _, evidence, analysis, plan = (
            storage_evidence_factory(
                [
                    "1970-01-01T00:00:01",
                    "1970-01-01T00:00:02",
                ]
            )
        )

        corrupted = replace(
            plan,
            storage_ticks=(3, 2),
        )

        original_extractor = (
            dc.extract_datetime_observation_identity
        )

        original_observation_validator = (
            dc.validate_datetime_source_observations
        )

        def corrupt_identity(parsed):
            identity = original_extractor(parsed)

            if parsed is evidence.parsed_values[0]:
                return ("datetime", 3_000_000_000, None)

            return identity

        def validate_then_inject(*args, **kwargs):
            result = original_observation_validator(
                *args,
                **kwargs,
            )

            monkeypatch.setattr(
                dc,
                "extract_datetime_observation_identity",
                corrupt_identity,
            )

            return result

        monkeypatch.setattr(
            dc,
            "validate_datetime_source_observations",
            validate_then_inject,
        )

        with pytest.raises(
            dc.DatetimeSafetyError,
            match="Independent source policy tick mismatch",
        ):
            dc.validate_datetime_source_storage_policy(
                evidence,
                analysis,
                corrupted,
            )
