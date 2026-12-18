"""Regression tests for distinct-value semantic reconciliation.

Floating-point infinity evidence is physical evidence.
Distinct-value evidence follows supported equality semantics.

Different physical types do not necessarily represent
different distinct values.
"""

from decimal import Decimal
from itertools import combinations_with_replacement
from math import comb

import pandas as pd
import pytest

from pydantic import ValidationError

from app.schemas.data_quality import (
    ColumnQualityEvidence,
    ColumnTypeEvidence,
    InfinityQualityEvidence,
    TextQualityEvidence,
)


POS = float("inf")
NEG = float("-inf")


def make_payload(values, distinct):
    """Construct aggregate evidence for the controlled scalar domain."""

    series = pd.Series(values, dtype=object)

    missing_mask = series.isna().tolist()

    present = [
        value
        for value, missing in zip(
            series,
            missing_mask,
            strict=True,
        )
        if not missing
    ]

    rows = len(series)
    missing = sum(missing_mask)

    integers = sum(
        type(value) is int
        for value in present
    )

    floats = sum(
        type(value) is float
        for value in present
    )

    booleans = sum(
        type(value) is bool
        for value in present
    )

    others = (
        len(present)
        - integers
        - floats
        - booleans
    )

    positive = sum(
        type(value) is float and value == POS
        for value in present
    )

    negative = sum(
        type(value) is float and value == NEG
        for value in present
    )

    return {
        "column": "observations",
        "dtype": "object",
        "row_count": rows,
        "missing_count": missing,
        "distinct_non_missing_count": distinct,
        "type_evidence": ColumnTypeEvidence(
            row_count=rows,
            missing_count=missing,
            string_count=0,
            integer_count=integers,
            float_count=floats,
            boolean_count=booleans,
            datetime_count=0,
            date_count=0,
            other_count=others,
        ),
        "text_evidence": TextQualityEvidence(
            row_count=rows,
            missing_count=missing,
            string_count=0,
            outer_whitespace_count=0,
            empty_string_count=0,
            whitespace_only_count=0,
            repeated_internal_whitespace_count=0,
            affected_string_count=0,
        ),
        "infinity_evidence": InfinityQualityEvidence(
            row_count=rows,
            missing_count=missing,
            positive_infinity_count=positive,
            negative_infinity_count=negative,
        ),
    }


class TestDistinctEqualityReconciliation:

    @pytest.mark.parametrize(
        "values, expected_distinct, expected_unknown_status",
        [
            pytest.param(
                (POS, POS),
                1,
                True,
                id="repeated-positive-infinity",
            ),
            pytest.param(
                (NEG, NEG),
                1,
                True,
                id="repeated-negative-infinity",
            ),
            pytest.param(
                (POS, NEG),
                2,
                False,
                id="opposite-infinity-signs",
            ),
            pytest.param(
                (POS, 10),
                2,
                False,
                id="infinity-and-integer",
            ),
            pytest.param(
                (NEG, 10.0),
                2,
                False,
                id="infinity-and-finite-float",
            ),
            pytest.param(
                (POS, Decimal("Infinity")),
                1,
                None,
                id="decimal-positive-infinity-equality",
            ),
            pytest.param(
                (NEG, Decimal("-Infinity")),
                1,
                None,
                id="decimal-negative-infinity-equality",
            ),
            pytest.param(
                (POS, Decimal("10")),
                2,
                None,
                id="infinity-and-finite-decimal",
            ),
            pytest.param(
                (POS, complex(POS, 0)),
                1,
                None,
                id="complex-positive-infinity-equality",
            ),
            pytest.param(
                (NEG, complex(NEG, 0)),
                1,
                None,
                id="complex-negative-infinity-equality",
            ),
            pytest.param(
                (1, 1.0, True),
                1,
                None,
                id="mixed-numeric-equality",
            ),
            pytest.param(
                (0.0, -0.0, False),
                1,
                None,
                id="signed-zero-and-boolean",
            ),
            pytest.param(
                (None, 10),
                1,
                True,
                id="single-nonmissing-observation",
            ),
            pytest.param(
                (None, None),
                0,
                False,
                id="entirely-missing",
            ),
            pytest.param(
                (POS, NEG, Decimal("Infinity")),
                2,
                False,
                id="opposite-signs-with-other",
            ),
            pytest.param(
                (POS, 1, Decimal("Infinity")),
                2,
                False,
                id="infinity-ordinary-and-other",
            ),
        ],
    )
    def test_actual_and_unknown_distinct_evidence(
        self,
        values,
        expected_distinct,
        expected_unknown_status,
    ):
        series = pd.Series(values, dtype=object)

        actual = int(series.nunique(dropna=True))

        assert actual == expected_distinct

        known = ColumnQualityEvidence(
            **make_payload(values, actual)
        )

        assert known.is_constant is (actual == 1)

        unknown = ColumnQualityEvidence(
            **make_payload(
                values,
                None if actual else 0,
            )
        )

        assert (
            unknown.is_constant
            is expected_unknown_status
        )

        restored = (
            ColumnQualityEvidence.model_validate_json(
                unknown.model_dump_json()
            )
        )

        assert restored == unknown

        assert (
            restored.is_constant
            is expected_unknown_status
        )


class TestDistinctEvidenceBoundaries:

    @pytest.mark.parametrize(
        "values, candidate",
        [
            pytest.param(
                (POS, POS),
                2,
                id="repeated-positive-upper-bound",
            ),
            pytest.param(
                (NEG, NEG),
                2,
                id="repeated-negative-upper-bound",
            ),
            pytest.param(
                (POS, NEG),
                1,
                id="opposite-sign-lower-bound",
            ),
            pytest.param(
                (POS, NEG, POS),
                3,
                id="opposite-sign-upper-bound",
            ),
            pytest.param(
                (POS, 1),
                1,
                id="ordinary-value-lower-bound",
            ),
            pytest.param(
                (POS, NEG, 1),
                2,
                id="both-signs-and-ordinary-lower-bound",
            ),
            pytest.param(
                (POS, POS, Decimal("Infinity")),
                3,
                id="other-value-upper-bound",
            ),
            pytest.param(
                (POS, Decimal("Infinity")),
                0,
                id="nonmissing-zero-distinct",
            ),
            pytest.param(
                (None, None),
                1,
                id="all-missing-positive-distinct",
            ),
            pytest.param(
                (None, POS),
                2,
                id="single-present-upper-bound",
            ),
            pytest.param(
                (POS, NEG, Decimal("Infinity")),
                1,
                id="other-cannot-collapse-opposite-signs",
            ),
            pytest.param(
                (POS, 1, Decimal("Infinity")),
                1,
                id="other-cannot-remove-ordinary-bound",
            ),
        ],
    )
    def test_contradictory_distinct_evidence_is_rejected(
        self,
        values,
        candidate,
    ):
        with pytest.raises(ValidationError):
            ColumnQualityEvidence(
                **make_payload(values, candidate)
            )

    @pytest.mark.parametrize(
        "values, candidate",
        [
            ((POS, Decimal("Infinity")), 1),
            ((POS, Decimal("Infinity")), 2),
            ((NEG, Decimal("-Infinity")), 1),
            ((NEG, Decimal("-Infinity")), 2),
            ((POS, POS, Decimal("Infinity")), 1),
            ((POS, POS, Decimal("Infinity")), 2),
            ((POS, NEG, Decimal("Infinity")), 2),
            ((POS, NEG, Decimal("Infinity")), 3),
        ],
    )
    def test_aggregate_feasible_evidence_is_accepted(
        self,
        values,
        candidate,
    ):
        # Aggregate validation does not independently verify
        # that a reported count is factually true of its source.

        result = ColumnQualityEvidence(
            **make_payload(values, candidate)
        )

        assert result.distinct_non_missing_count == candidate

        assert result.is_constant is (candidate == 1)


class TestExhaustiveSemanticReconciliation:

    DOMAIN = (
        None,
        0,
        1,
        True,
        1.0,
        POS,
        NEG,
        Decimal("Infinity"),
        Decimal("-Infinity"),
        Decimal("1"),
        complex(POS, 0),
        complex(NEG, 0),
        complex(1, 0),
    )

    @pytest.mark.parametrize("size", range(1, 5))
    def test_exhaustive_scalar_configurations(self, size):

        configurations = 0
        candidate_checks = 0

        for values in combinations_with_replacement(
            self.DOMAIN,
            size,
        ):
            series = pd.Series(values, dtype=object)

            actual = int(
                series.nunique(dropna=True)
            )

            # Independent scalar-level reference.
            # The production private bounds helper is not used.

            present = [
                value
                for value in values
                if value is not None
            ]

            infinities = [
                value
                for value in present
                if type(value) is float
                and value in (POS, NEG)
            ]

            ordinary = [
                value
                for value in present
                if type(value) in (int, float, bool)
                and not (
                    type(value) is float
                    and value in (POS, NEG)
                )
            ]

            signs = len(set(infinities))

            minimum = max(
                int(bool(present)),
                signs + int(bool(ordinary)),
            )

            maximum = (
                len(present)
                - len(infinities)
                + signs
            )

            assert minimum <= actual <= maximum

            payload = make_payload(values, actual)

            known = ColumnQualityEvidence(**payload)

            assert known.is_constant is (actual == 1)

            unknown = ColumnQualityEvidence(
                **{
                    **payload,
                    "distinct_non_missing_count": (
                        None if present else 0
                    ),
                }
            )

            expected_status = (
                False
                if maximum == 0 or minimum > 1
                else True
                if minimum == maximum == 1
                else None
            )

            assert unknown.is_constant is expected_status

            if unknown.is_constant is not None:
                assert unknown.is_constant is (actual == 1)

            for candidate in range(size + 2):

                candidate_payload = {
                    **payload,
                    "distinct_non_missing_count": candidate,
                }

                if minimum <= candidate <= maximum:

                    result = ColumnQualityEvidence(
                        **candidate_payload
                    )

                    assert (
                        result.is_constant
                        is (candidate == 1)
                    )

                else:

                    with pytest.raises(ValidationError):
                        ColumnQualityEvidence(
                            **candidate_payload
                        )

                candidate_checks += 1

            configurations += 1

        expected_configurations = comb(
            len(self.DOMAIN) + size - 1,
            size,
        )

        assert configurations == expected_configurations

        assert candidate_checks == (
            expected_configurations * (size + 2)
        )
