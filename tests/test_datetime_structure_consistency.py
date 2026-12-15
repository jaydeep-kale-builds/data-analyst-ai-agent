"""Permanent datetime cross-evidence consistency tests."""

from dataclasses import replace

import pandas as pd
import pytest

from app.tools import datetime_conversion as dc


NAT = dc.DATETIME_NAT_TICK


@pytest.fixture
def evidence():
    """Create valid evidence containing original and coerced missing values."""

    df = pd.DataFrame({
        "event_time": [
            "1970-01-01",
            None,
            "invalid-date",
            "1970-01-02",
            "bad-date",
            "1969-12-31",
        ],
        "sales": [100, 200, 300, 400, 500, 600],
    })

    analysis = dc.analyze_datetime_column(
        df,
        "event_time",
        errors="coerce",
    )

    plan = dc.build_datetime_storage_plan(analysis)

    assert analysis.coerced_positions == (2, 4)
    assert plan.coerced_positions == (2, 4)
    assert plan.missing_positions == (1, 2, 4)

    return df, analysis, plan


def replace_at(values, position, replacement):
    """Replace one positional value without mutating the original tuple."""

    return (
        values[:position]
        + (replacement,)
        + values[position + 1:]
    )


class TestValidCrossEvidence:

    @pytest.mark.parametrize(
        "values, errors, expected_missing, expected_coerced",
        [
            (
                ["1970-01-01", "1970-01-02"],
                "raise",
                (),
                (),
            ),
            (
                ["1970-01-01", None],
                "raise",
                (1,),
                (),
            ),
            (
                ["1970-01-01", "invalid-date"],
                "coerce",
                (1,),
                (1,),
            ),
            (
                ["1970-01-01", None, "invalid-date"],
                "coerce",
                (1, 2),
                (2,),
            ),
        ],
    )
    def test_accept_consistent_evidence(
        self,
        values,
        errors,
        expected_missing,
        expected_coerced,
    ):

        df = pd.DataFrame({"event_time": values})

        analysis = dc.analyze_datetime_column(
            df,
            "event_time",
            errors=errors,
        )

        plan = dc.build_datetime_storage_plan(analysis)

        assert analysis.coerced_positions == expected_coerced
        assert plan.coerced_positions == expected_coerced
        assert plan.missing_positions == expected_missing

        assert analysis.total_count == (
            analysis.valid_count
            + analysis.original_missing_count
            + analysis.invalid_count
        )

        assert len(expected_missing) == (
            analysis.original_missing_count
            + analysis.invalid_count
        )

        assert tuple(
            i
            for i, tick in enumerate(plan.storage_ticks)
            if tick == NAT
        ) == expected_missing

        assert dc.validate_datetime_plan_structure(
            analysis,
            plan,
        ) is None


class TestCoercionDisagreement:

    @pytest.mark.parametrize(
        "target",
        ["analysis", "plan"],
    )
    @pytest.mark.parametrize(
        "positions",
        [(1, 2), (1, 4), (0, 4)],
    )
    def test_reject_disagreeing_coerced_positions(
        self,
        evidence,
        target,
        positions,
    ):

        _, analysis, plan = evidence

        dc.validate_datetime_positions(
            "Coerced positions",
            positions,
            total_count=6,
            expected_count=2,
        )

        if target == "analysis":

            analysis = replace(
                analysis,
                coerced_positions=positions,
            )

        else:

            plan = replace(
                plan,
                coerced_positions=positions,
            )

        assert (
            analysis.coerced_positions
            != plan.coerced_positions
        )

        with pytest.raises(dc.DatetimeSafetyError):

            dc.validate_datetime_plan_structure(
                analysis,
                plan,
            )


class TestCoercionMissingSubset:

    @pytest.mark.parametrize(
        "positions",
        [(0, 2), (2, 3), (4, 5), (0, 5)],
    )
    def test_reject_coercion_outside_missing_positions(
        self,
        evidence,
        positions,
    ):

        _, analysis, plan = evidence

        modified_analysis = replace(
            analysis,
            coerced_positions=positions,
        )

        modified_plan = replace(
            plan,
            coerced_positions=positions,
        )

        dc.validate_datetime_positions(
            "Coerced positions",
            positions,
            total_count=6,
            expected_count=2,
        )

        assert (
            modified_analysis.coerced_positions
            == modified_plan.coerced_positions
        )

        assert not set(positions).issubset(
            modified_plan.missing_positions
        )

        with pytest.raises(dc.DatetimeSafetyError):

            dc.validate_datetime_plan_structure(
                modified_analysis,
                modified_plan,
            )


class TestParsedObservationConsistency:

    @pytest.mark.parametrize(
        "position, replacement",
        [
            (0, dc.ParsedDatetimeValue("unknown", None)),
            (0, dc.ParsedDatetimeValue("date", None)),
            (0, dc.ParsedDatetimeValue("datetime", pd.NaT)),
            (0, dc.ParsedDatetimeValue("date", "1970-01-01")),
            (1, dc.ParsedDatetimeValue("missing", pd.Timestamp("1970-01-01"))),
            (1, dc.ParsedDatetimeValue("missing", pd.NaT)),
            (1, dc.ParsedDatetimeValue("missing", pd.NA)),
            (0, None),
        ],
    )
    def test_reject_inconsistent_parsed_observation(
        self,
        evidence,
        position,
        replacement,
    ):

        _, analysis, plan = evidence

        modified_values = replace_at(
            analysis.parsed_values,
            position,
            replacement,
        )

        modified_analysis = replace(
            analysis,
            parsed_values=modified_values,
        )

        assert len(modified_values) == analysis.total_count

        with pytest.raises(dc.DatetimeSafetyError):

            dc.validate_datetime_plan_structure(
                modified_analysis,
                plan,
            )


class TestMissingPositionAgreement:

    @pytest.mark.parametrize(
        "valid_position, missing_position",
        [(0, 1), (3, 2), (5, 4), (5, 1)],
    )
    def test_reject_swapped_parsed_missing_positions(
        self,
        evidence,
        valid_position,
        missing_position,
    ):

        _, analysis, plan = evidence

        values = list(analysis.parsed_values)

        values[valid_position], values[missing_position] = (
            values[missing_position],
            values[valid_position],
        )

        modified_analysis = replace(
            analysis,
            parsed_values=tuple(values),
        )

        actual_missing = tuple(
            i
            for i, item in enumerate(values)
            if item.kind == "missing"
        )

        assert len(actual_missing) == len(
            plan.missing_positions
        )

        assert actual_missing != plan.missing_positions

        with pytest.raises(dc.DatetimeSafetyError):

            dc.validate_datetime_plan_structure(
                modified_analysis,
                plan,
            )


class TestSentinelConsistency:

    @pytest.mark.parametrize(
        "position",
        [0, 3, 5],
    )
    def test_reject_nat_at_valid_position(
        self,
        evidence,
        position,
    ):

        _, analysis, plan = evidence

        assert position not in plan.missing_positions

        modified_plan = replace(
            plan,
            storage_ticks=replace_at(
                plan.storage_ticks,
                position,
                NAT,
            ),
        )

        with pytest.raises(dc.DatetimeSafetyError):

            dc.validate_datetime_plan_structure(
                analysis,
                modified_plan,
            )

    @pytest.mark.parametrize(
        "position",
        [1, 2, 4],
    )
    def test_reject_valid_tick_at_missing_position(
        self,
        evidence,
        position,
    ):

        _, analysis, plan = evidence

        assert position in plan.missing_positions

        modified_plan = replace(
            plan,
            storage_ticks=replace_at(
                plan.storage_ticks,
                position,
                0,
            ),
        )

        with pytest.raises(dc.DatetimeSafetyError):

            dc.validate_datetime_plan_structure(
                analysis,
                modified_plan,
            )


class TestCompensatingCountCorruption:

    @pytest.mark.parametrize(
        "target",
        ["analysis", "plan"],
    )
    @pytest.mark.parametrize(
        "original_missing_count, invalid_count",
        [(2, 1), (0, 3)],
    )
    def test_reject_conserved_but_disagreeing_counts(
        self,
        evidence,
        target,
        original_missing_count,
        invalid_count,
    ):

        _, analysis, plan = evidence

        changes = {
            "original_missing_count": original_missing_count,
            "invalid_count": invalid_count,
        }

        assert (
            analysis.valid_count
            + original_missing_count
            + invalid_count
            == analysis.total_count
        )

        if target == "analysis":

            analysis = replace(
                analysis,
                **changes,
            )

        else:

            plan = replace(
                plan,
                **changes,
            )

        with pytest.raises(dc.DatetimeSafetyError):

            dc.validate_datetime_plan_structure(
                analysis,
                plan,
            )


class TestStructuralScopeBoundaries:

    def test_wrong_epoch_can_be_structurally_valid(
        self,
        evidence,
    ):

        _, analysis, plan = evidence

        modified_plan = replace(
            plan,
            storage_ticks=replace_at(
                plan.storage_ticks,
                0,
                1,
            ),
        )

        assert modified_plan.storage_ticks[0] != (
            plan.storage_ticks[0]
        )

        # Structural validation does not establish epoch correctness.
        assert dc.validate_datetime_plan_structure(
            analysis,
            modified_plan,
        ) is None

    def test_swapped_valid_ticks_can_be_structurally_valid(
        self,
        evidence,
    ):

        _, analysis, plan = evidence

        ticks = list(plan.storage_ticks)

        ticks[0], ticks[3] = ticks[3], ticks[0]

        modified_plan = replace(
            plan,
            storage_ticks=tuple(ticks),
        )

        assert modified_plan.storage_ticks != plan.storage_ticks

        assert dc.validate_datetime_plan_structure(
            analysis,
            modified_plan,
        ) is None

    def test_fabricated_coercion_origin_can_be_consistent(
        self,
        evidence,
    ):

        _, analysis, plan = evidence

        modified_analysis = replace(
            analysis,
            coerced_positions=(1, 4),
        )

        modified_plan = replace(
            plan,
            coerced_positions=(1, 4),
        )

        # Position 1 was originally missing, not coerced.
        # Both objects now agree on the same incorrect origin.
        assert dc.validate_datetime_plan_structure(
            modified_analysis,
            modified_plan,
        ) is None


class TestCrossEvidencePreservation:

    def test_original_evidence_and_source_are_preserved(
        self,
        evidence,
    ):

        df, analysis, plan = evidence

        before = df.copy(deep=True)

        original_values = analysis.parsed_values
        original_ticks = plan.storage_ticks

        corrupted = replace(
            plan,
            coerced_positions=(1, 4),
        )

        with pytest.raises(dc.DatetimeSafetyError):

            dc.validate_datetime_plan_structure(
                analysis,
                corrupted,
            )

        assert analysis.parsed_values is original_values
        assert plan.storage_ticks is original_ticks

        assert analysis.coerced_positions == (2, 4)
        assert plan.coerced_positions == (2, 4)
        assert plan.missing_positions == (1, 2, 4)

        assert plan.storage_ticks == (
            0,
            NAT,
            NAT,
            86400,
            NAT,
            -86400,
        )

        pd.testing.assert_frame_equal(
            df,
            before,
            check_exact=True,
        )

        assert dc.validate_datetime_plan_structure(
            analysis,
            plan,
        ) is None

class TestTickMissingFlagTypeSafety:
    """Verify strict native Boolean missing-status validation."""

    @pytest.mark.parametrize(
        "flag",
        [
            pytest.param(None, id="none"),
            pytest.param(0, id="integer-zero"),
            pytest.param(1, id="integer-one"),
            pytest.param(0.0, id="float-zero"),
            pytest.param(1.0, id="float-one"),
            pytest.param("True", id="string-true"),
            pytest.param("False", id="string-false"),
            pytest.param([], id="empty-list"),
            pytest.param({}, id="empty-dictionary"),
        ],
    )
    def test_reject_invalid_missing_flag(self, flag):

        with pytest.raises(
            dc.DatetimeSafetyError,
            match="Expected missing status must be a Boolean",
        ):
            dc.validate_datetime_tick_structure(
                0,
                is_missing=flag,
            )

    @pytest.mark.parametrize(
        "value",
        [True, False],
    )
    def test_reject_numpy_boolean(self, value):

        import numpy as np

        with pytest.raises(
            dc.DatetimeSafetyError,
            match="Expected missing status must be a Boolean",
        ):
            dc.validate_datetime_tick_structure(
                0,
                is_missing=np.bool_(value),
            )

    def test_reject_decimal_flag(self):

        from decimal import Decimal

        with pytest.raises(
            dc.DatetimeSafetyError,
            match="Expected missing status must be a Boolean",
        ):
            dc.validate_datetime_tick_structure(
                0,
                is_missing=Decimal("1"),
            )

    @pytest.mark.parametrize(
        "tick, flag",
        [
            (0, False),
            (dc.DATETIME_NAT_TICK, True),
        ],
    )
    def test_accept_native_boolean(self, tick, flag):

        assert dc.validate_datetime_tick_structure(
            tick,
            is_missing=flag,
        ) is None
