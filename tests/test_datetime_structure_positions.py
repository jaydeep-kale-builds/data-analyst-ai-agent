"""Permanent datetime positional integrity tests."""

from dataclasses import replace
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from app.tools import datetime_conversion as dc


class IntegerSubclass(int):
    """Integer subclass for exact-type validation."""


POSITION_FIELDS = (
    ("analysis", "coerced_positions"),
    ("plan", "missing_positions"),
    ("plan", "coerced_positions"),
)


INVALID_POSITION_VALUES = (
    pytest.param(True, id="boolean-true"),
    pytest.param(False, id="boolean-false"),
    pytest.param(1.0, id="integral-float"),
    pytest.param(1.5, id="fractional-float"),
    pytest.param("1", id="string"),
    pytest.param(None, id="none"),
    pytest.param(np.int64(1), id="numpy-int64"),
    pytest.param(np.uint64(1), id="numpy-uint64"),
    pytest.param(Decimal("1"), id="decimal"),
    pytest.param(IntegerSubclass(1), id="int-subclass"),
)


@pytest.fixture
def evidence():
    """Create valid evidence with multiple coerced positions."""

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

    return df, analysis, plan


class TestValidPositions:

    @pytest.mark.parametrize(
        "positions, total_count, expected_count",
        [
            ((), 1, 0),
            ((0,), 1, 1),
            ((5,), 6, 1),
            ((0, 2, 5), 6, 3),
            ((0, 1, 2), 3, 3),
        ],
    )
    def test_accept_valid_positions(
        self,
        positions,
        total_count,
        expected_count,
    ):

        assert dc.validate_datetime_positions(
            "Test positions",
            positions,
            total_count=total_count,
            expected_count=expected_count,
        ) is None


class TestInvalidPositionTypes:

    @pytest.mark.parametrize(
        "value",
        INVALID_POSITION_VALUES,
    )
    def test_reject_non_native_integer(self, value):

        with pytest.raises(
            dc.DatetimeSafetyError,
            match="native Python integers",
        ):
            dc.validate_datetime_positions(
                "Test positions",
                (value,),
                total_count=6,
                expected_count=1,
            )


class TestInvalidPositionBounds:

    @pytest.mark.parametrize(
        "position",
        [-1, -100, 6, 2 ** 100],
    )
    def test_reject_out_of_bounds(self, position):

        with pytest.raises(
            dc.DatetimeSafetyError,
            match="out-of-bounds",
        ):
            dc.validate_datetime_positions(
                "Test positions",
                (position,),
                total_count=6,
                expected_count=1,
            )


class TestInvalidPositionOrdering:

    @pytest.mark.parametrize(
        "positions",
        [
            (1, 1),
            (3, 1),
            (0, 2, 2),
            (0, 3, 2),
        ],
    )
    def test_reject_duplicate_or_unsorted(self, positions):

        with pytest.raises(
            dc.DatetimeSafetyError,
            match="strictly increasing",
        ):
            dc.validate_datetime_positions(
                "Test positions",
                positions,
                total_count=6,
                expected_count=len(positions),
            )


class TestInvalidCountConfiguration:

    @pytest.mark.parametrize(
        "total_count, expected_count",
        [
            (0, 0),
            (-1, 0),
            (True, 0),
            (6.0, 0),
            (np.int64(6), 0),
            (6, -1),
            (6, True),
            (6, 1.0),
            (6, np.int64(1)),
            (6, 7),
        ],
    )
    def test_reject_invalid_counts(
        self,
        total_count,
        expected_count,
    ):

        with pytest.raises(dc.DatetimeSafetyError):
            dc.validate_datetime_positions(
                "Test positions",
                (),
                total_count=total_count,
                expected_count=expected_count,
            )


class TestIntegratedPositionFaults:

    @pytest.mark.parametrize(
        "target, field",
        POSITION_FIELDS,
    )
    @pytest.mark.parametrize(
        "fault",
        [
            "negative",
            "upper-bound",
            "duplicate",
            "unsorted",
            "boolean-true",
            "boolean-false",
            "integral-float",
            "fractional-float",
            "string",
            "none",
            "numpy-int64",
            "numpy-uint64",
            "decimal",
            "int-subclass",
        ],
    )
    def test_reject_corrupted_position(
        self,
        evidence,
        target,
        field,
        fault,
    ):

        _, analysis, plan = evidence

        owner = analysis if target == "analysis" else plan

        original = getattr(owner, field)

        assert len(original) >= 2

        replacements = {
            "negative": -1,
            "upper-bound": analysis.total_count,
            "duplicate": original[1],
            "unsorted": original[1],
            "boolean-true": True,
            "boolean-false": False,
            "integral-float": float(original[0]),
            "fractional-float": 1.5,
            "string": str(original[0]),
            "none": None,
            "numpy-int64": np.int64(original[0]),
            "numpy-uint64": np.uint64(original[0]),
            "decimal": Decimal(original[0]),
            "int-subclass": IntegerSubclass(original[0]),
        }

        if fault == "unsorted":

            corrupted = (
                original[1],
                original[0],
                *original[2:],
            )

        else:

            corrupted = (
                replacements[fault],
                *original[1:],
            )

        assert type(corrupted) is tuple
        assert len(corrupted) == len(original)

        if target == "analysis":

            modified_analysis = replace(
                analysis,
                **{field: corrupted},
            )

            modified_plan = plan

        else:

            modified_analysis = analysis

            modified_plan = replace(
                plan,
                **{field: corrupted},
            )

        if fault in ("negative", "upper-bound"):

            expected_message = "out-of-bounds"

        elif fault in ("duplicate", "unsorted"):

            expected_message = "strictly increasing"

        else:

            expected_message = "native Python integers"

        with pytest.raises(
            dc.DatetimeSafetyError,
            match=expected_message,
        ):
            dc.validate_datetime_plan_structure(
                modified_analysis,
                modified_plan,
            )

        assert dc.validate_datetime_plan_structure(
            analysis,
            plan,
        ) is None


class TestValidIntegratedPositions:

    def test_valid_multiple_coerced_positions(self, evidence):

        _, analysis, plan = evidence

        assert analysis.total_count == 6
        assert analysis.valid_count == 3
        assert analysis.original_missing_count == 1
        assert analysis.invalid_count == 2

        assert analysis.coerced_positions == (2, 4)
        assert plan.coerced_positions == (2, 4)
        assert plan.missing_positions == (1, 2, 4)

        assert plan.storage_ticks == (
            0,
            dc.DATETIME_NAT_TICK,
            dc.DATETIME_NAT_TICK,
            86400,
            dc.DATETIME_NAT_TICK,
            -86400,
        )

        assert dc.validate_datetime_plan_structure(
            analysis,
            plan,
        ) is None


class TestPositionIndexIndependence:

    def test_positions_are_not_dataframe_index_labels(self):

        df = pd.DataFrame(
            {
                "event_time": [
                    "1970-01-01",
                    None,
                    "invalid-date",
                    "1970-01-02",
                    "bad-date",
                    "1969-12-31",
                ],
            },
            index=[100, 100, -5, 900, 42, 7],
        )

        before = df.copy(deep=True)

        analysis = dc.analyze_datetime_column(
            df,
            "event_time",
            errors="coerce",
        )

        plan = dc.build_datetime_storage_plan(analysis)

        assert analysis.coerced_positions == (2, 4)
        assert plan.coerced_positions == (2, 4)
        assert plan.missing_positions == (1, 2, 4)

        assert dc.validate_datetime_plan_structure(
            analysis,
            plan,
        ) is None

        pd.testing.assert_frame_equal(
            df,
            before,
            check_exact=True,
        )
