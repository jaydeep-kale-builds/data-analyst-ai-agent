"""Permanent regression tests for hardened quality contracts.

These tests validate aggregate consistency and uncertainty.
They do not certify factual correspondence with a source dataset.
"""

import itertools
import json
from pathlib import Path
import runpy

import pytest
from pydantic import ValidationError

from app.schemas.data_quality import (
    ColumnQualityEvidence,
    DataQualityReport,
)


_HELPERS = runpy.run_path(
    str(
        Path(__file__).with_name(
            "test_data_quality_report.py"
        )
    )
)

make_column = _HELPERS["make_column"]
make_report = _HELPERS["make_report"]
make_duplicate = _HELPERS["make_duplicate"]
make_structural_report = _HELPERS[
    "make_structural_report"
]
validated_update = _HELPERS["validated_update"]


CONSTANT_PROPERTIES = (
    "confirmed_constant_column_count",
    "unknown_constant_column_count",
    "minimum_constant_column_count",
    "maximum_constant_column_count",
    "has_complete_constant_evidence",
)


def make_float_column(
    rows,
    missing,
    positive,
    negative,
    distinct,
):
    """Construct aggregate floating-point evidence."""

    observed = rows - missing

    payload = make_column(
        "value",
        rows,
        missing,
        observed,
    ).model_dump()

    payload["dtype"] = "float64"

    payload["distinct_non_missing_count"] = distinct

    payload["type_evidence"]["integer_count"] = 0
    payload["type_evidence"]["float_count"] = observed

    payload["infinity_evidence"][
        "positive_infinity_count"
    ] = positive

    payload["infinity_evidence"][
        "negative_infinity_count"
    ] = negative

    return ColumnQualityEvidence.model_validate(
        payload,
        strict=True,
    )


def unavailable_duplicate(rows, columns):
    """Avoid fabricating duplicate observations."""

    return make_duplicate(
        rows,
        columns,
        reason="verification_failed",
    )


class TestInfinityDistinctHardening:
    """Infinity repetitions cannot inflate distinct counts."""

    @pytest.mark.parametrize(
        "rows,missing,positive,negative,distinct",
        [
            (5, 0, 5, 0, 1),
            (5, 0, 0, 5, 1),
            (5, 0, 3, 2, 2),
            (5, 0, 3, 0, 2),
            (5, 0, 3, 0, 3),
            (6, 2, 2, 2, 2),
            (6, 2, 2, 0, 3),
            (4, 4, 0, 0, 0),
        ],
    )
    def test_valid_distinct_bounds(
        self,
        rows,
        missing,
        positive,
        negative,
        distinct,
    ):
        column = make_float_column(
            rows,
            missing,
            positive,
            negative,
            distinct,
        )

        assert column.distinct_non_missing_count == distinct

    @pytest.mark.parametrize(
        "rows,missing,positive,negative,distinct",
        [
            (5, 0, 5, 0, 2),
            (5, 0, 0, 5, 2),
            (5, 0, 3, 2, 3),
            (5, 0, 3, 0, 4),
            (6, 2, 2, 2, 3),
            (6, 2, 2, 0, 4),
        ],
    )
    def test_reject_excess_distinct_count(
        self,
        rows,
        missing,
        positive,
        negative,
        distinct,
    ):
        with pytest.raises(
            ValidationError,
            match="maximum supported by infinity",
        ):
            make_float_column(
                rows,
                missing,
                positive,
                negative,
                distinct,
            )

    @pytest.mark.parametrize(
        "positive,negative,distinct",
        [
            (2, 2, 1),
            (2, 0, 1),
            (0, 2, 1),
        ],
    )
    def test_reject_insufficient_distinct_count(
        self,
        positive,
        negative,
        distinct,
    ):
        with pytest.raises(
            ValidationError,
            match="contradicts infinity observations",
        ):
            make_float_column(
                4,
                0,
                positive,
                negative,
                distinct,
            )

    @pytest.mark.parametrize("rows", range(1, 6))
    def test_exhaustive_infinity_distinct_bounds(
        self,
        rows,
    ):
        # At most `rows` distinct finite values are needed
        # to realize every possible distinct-count outcome.
        domain = (
            None,
            float("inf"),
            float("-inf"),
            *map(float, range(rows)),
        )

        signatures = {}

        for values in itertools.product(
            domain,
            repeat=rows,
        ):
            key = (
                values.count(None),
                values.count(float("inf")),
                values.count(float("-inf")),
            )

            distinct = len({
                value
                for value in values
                if value is not None
            })

            signatures.setdefault(
                key, set()
            ).add(distinct)

        for signature, possible in signatures.items():
            missing, positive, negative = signature

            for candidate in range(rows + 1):
                if candidate in possible:
                    result = make_float_column(
                        rows,
                        missing,
                        positive,
                        negative,
                        candidate,
                    )

                    assert (
                        result.distinct_non_missing_count
                        == candidate
                    )

                else:
                    with pytest.raises(ValidationError):
                        make_float_column(
                            rows,
                            missing,
                            positive,
                            negative,
                            candidate,
                        )


class TestStructuralDuplicateHardening:
    """Original string labels determine duplicate positions."""

    @pytest.mark.parametrize(
        "names,positions",
        [
            (("sales", "sales"), (0, 1)),
            (("a", "b", "a"), (0, 2)),
            (("a", "a", "b", "b"), (0, 1, 2, 3)),
            (("", ""), (0, 1)),
        ],
    )
    def test_known_duplicate_positions(
        self,
        names,
        positions,
    ):
        kwargs = {
            "duplicate_column_positions": positions,
        }

        if "" in names:
            kwargs["blank_column_positions"] = tuple(
                i
                for i, name in enumerate(names)
                if not name.strip()
            )

        report = make_structural_report(
            0,
            names,
            **kwargs,
        )

        assert (
            report.structure.duplicate_column_positions
            == positions
        )

    @pytest.mark.parametrize(
        "names,positions",
        [
            (("a", "a"), ()),
            (("a", "a", "b"), (0, 2)),
            (("a", "b"), (0, 1)),
            (("a", "a", "b"), (0, 1, 2)),
        ],
    )
    def test_reject_contradictory_positions(
        self,
        names,
        positions,
    ):
        with pytest.raises(
            ValidationError,
            match="(?i)duplicate.*column positions",
        ):
            make_structural_report(
                0,
                names,
                duplicate_column_positions=positions,
            )

    def test_non_string_labels_preserve_uncertainty(self):
        report = make_structural_report(
            0,
            (None, None, "sales"),
            non_string_column_positions=(0, 1),
            duplicate_column_positions=(0, 1),
        )

        assert (
            report.structure.duplicate_column_positions
            == (0, 1)
        )

    def test_known_string_duplicates_remain_required(self):
        with pytest.raises(
            ValidationError,
            match="(?i)duplicate.*column positions",
        ):
            make_structural_report(
                0,
                (None, "sales", "sales"),
                non_string_column_positions=(0,),
            )


class TestSubsetMissingKeyHardening:
    """Selected and unselected missing unions must agree."""

    @staticmethod
    def build_report(
        missing_counts,
        affected_rows,
        selected,
        selected_affected,
        rows,
    ):
        report = make_report(
            missing_counts,
            rows=rows,
            affected_rows=affected_rows,
            duplicate=unavailable_duplicate(
                rows,
                len(missing_counts),
            ),
        )

        payload = report.model_dump()

        names = tuple(
            report.columns[i].column
            for i in selected
        )

        payload["duplicates"] = {
            "total_rows": rows,
            "total_columns": len(missing_counts),
            "comparison_mode": "subset",
            "comparison_columns": names,
            "status": "available",
            "counts": {
                "total_rows": rows,
                "duplicate_member_rows": 0,
                "duplicate_excess_rows": 0,
                "duplicate_groups": 0,
                "unique_rows": rows,
                "rows_with_missing_keys": selected_affected,
            },
            "unavailable_reason": None,
        }

        return DataQualityReport.model_validate(
            payload,
            strict=True,
        )

    @pytest.mark.parametrize(
        "candidate,valid",
        [
            (2, False),
            (3, False),
            (4, True),
        ],
    )
    def test_complement_lower_bound(
        self,
        candidate,
        valid,
    ):
        # Selected columns have two missing cells each.
        # Unselected column has two missing cells.
        # Six affected rows require four selected rows.
        arguments = (
            (2, 2, 2),
            6,
            (0, 1),
            candidate,
            6,
        )

        if valid:
            result = self.build_report(*arguments)

            assert (
                result.duplicates.counts.rows_with_missing_keys
                == candidate
            )

        else:
            with pytest.raises(
                ValidationError,
                match="Subset duplicate missing-key count",
            ):
                self.build_report(*arguments)

    @pytest.mark.parametrize("rows", (2, 3, 4))
    def test_exhaustive_missing_union_oracle(self, rows):
        columns = 3
        signatures = {}

        for cells in itertools.product(
            (0, 1),
            repeat=rows * columns,
        ):
            matrix = tuple(
                cells[i:i + columns]
                for i in range(0, len(cells), columns)
            )

            missing = tuple(
                sum(row[j] for row in matrix)
                for j in range(columns)
            )

            affected = sum(
                any(row) for row in matrix
            )

            for size in (1, 2):
                for selected in itertools.combinations(
                    range(columns),
                    size,
                ):
                    selected_affected = sum(
                        any(row[j] for j in selected)
                        for row in matrix
                    )

                    key = (
                        missing,
                        affected,
                        selected,
                    )

                    signatures.setdefault(
                        key, set()
                    ).add(selected_affected)

        for key, possible in signatures.items():
            missing, affected, selected = key

            for candidate in range(rows + 1):
                arguments = (
                    missing,
                    affected,
                    selected,
                    candidate,
                    rows,
                )

                if candidate in possible:
                    result = self.build_report(
                        *arguments
                    )

                    assert (
                        result.duplicates.counts
                        .rows_with_missing_keys
                        == candidate
                    )

                else:
                    with pytest.raises(
                        ValidationError,
                        match=(
                            "Subset duplicate "
                            "missing-key count"
                        ),
                    ):
                        self.build_report(*arguments)


class TestConstantStatusHardening:
    """Constant status is independent of exact distinctness."""

    @pytest.mark.parametrize(
        "rows,missing,positive,negative,distinct,expected",
        [
            (6, 6, 0, 0, 0, False),
            (6, 5, 0, 0, None, True),
            (6, 5, 1, 0, None, True),
            (6, 5, 0, 1, None, True),
            (6, 0, 0, 0, None, None),
            (6, 4, 0, 0, None, None),
            (6, 0, 6, 0, None, True),
            (6, 0, 0, 6, None, True),
            (6, 0, 3, 3, None, False),
            (6, 0, 3, 0, None, False),
            (6, 0, 0, 3, None, False),
            (6, 2, 4, 0, None, True),
            (6, 2, 0, 4, None, True),
            (6, 2, 2, 2, None, False),
            (6, 0, 0, 0, 1, True),
            (6, 0, 0, 0, 2, False),
        ],
    )
    def test_constant_status(
        self,
        rows,
        missing,
        positive,
        negative,
        distinct,
        expected,
    ):
        result = make_float_column(
            rows,
            missing,
            positive,
            negative,
            distinct,
        )

        assert result.is_constant is expected

        if distinct is None:
            assert result.distinct_percentage is None

    @pytest.mark.parametrize("rows", range(1, 7))
    def test_exhaustive_constant_status_oracle(
        self,
        rows,
    ):
        domain = (
            None,
            0.0,
            1.0,
            float("inf"),
            float("-inf"),
        )

        signatures = {}

        for values in itertools.product(
            domain,
            repeat=rows,
        ):
            key = (
                values.count(None),
                values.count(float("inf")),
                values.count(float("-inf")),
            )

            distinct = len({
                value
                for value in values
                if value is not None
            })

            signatures.setdefault(
                key, set()
            ).add(distinct == 1)

        for key, possible in signatures.items():
            missing, positive, negative = key

            expected = (
                next(iter(possible))
                if len(possible) == 1
                else None
            )

            column = make_float_column(
                rows,
                missing,
                positive,
                negative,
                0 if missing == rows else None,
            )

            assert column.is_constant is expected


class TestConstantReportHardening:
    """Only confirmed constant evidence enters the summary."""

    @pytest.mark.parametrize("columns", range(1, 6))
    def test_exhaustive_summary_reconciliation(
        self,
        columns,
    ):
        for states in itertools.product(
            (True, False, None),
            repeat=columns,
        ):
            distinct = tuple(
                1 if state is True
                else 2 if state is False
                else None
                for state in states
            )

            confirmed = states.count(True)
            unknown = states.count(None)

            report = make_report(
                (0,) * columns,
                rows=6,
                affected_rows=0,
                distinct_counts=distinct,
                duplicate=unavailable_duplicate(
                    6,
                    columns,
                ),
            )

            assert (
                report.summary.constant_column_count
                == confirmed
            )

            assert (
                report.confirmed_constant_column_count
                == confirmed
            )

            assert (
                report.unknown_constant_column_count
                == unknown
            )

            assert (
                report.minimum_constant_column_count
                == confirmed
            )

            assert (
                report.maximum_constant_column_count
                == confirmed + unknown
            )

            assert (
                report.has_complete_constant_evidence
                is (unknown == 0)
            )

            for candidate in range(columns + 1):
                summary = validated_update(
                    report.summary,
                    constant_column_count=candidate,
                )

                if candidate == confirmed:
                    assert validated_update(
                        report,
                        summary=summary,
                    ) == report

                else:
                    with pytest.raises(
                        ValidationError,
                        match=(
                            "Constant column count "
                            "contradicts column evidence"
                        ),
                    ):
                        validated_update(
                            report,
                            summary=summary,
                        )

            restored = DataQualityReport.model_validate_json(
                report.model_dump_json(),
                strict=True,
            )

            assert restored == report

            payload = json.loads(
                report.model_dump_json()
            )

            assert set(payload) == set(
                DataQualityReport.model_fields
            )

            for name in CONSTANT_PROPERTIES:
                assert name not in payload

                assert getattr(restored, name) == (
                    getattr(report, name)
                )

    @pytest.mark.parametrize(
        "rows,names",
        [
            (0, ()),
            (0, ("sales",)),
            (6, ()),
        ],
    )
    def test_structural_only_has_unknown_counts(
        self,
        rows,
        names,
    ):
        report = make_structural_report(
            rows,
            names,
        )

        for name in CONSTANT_PROPERTIES[:-1]:
            assert getattr(report, name) is None

        assert not report.has_complete_constant_evidence

    def test_singleton_constant_without_distinct_count(self):
        report = make_report(
            (5,),
            rows=6,
            affected_rows=5,
            distinct_counts=(None,),
            duplicate=unavailable_duplicate(6, 1),
        )

        assert report.columns[0].is_constant is True

        assert report.summary.constant_column_count == 1
        assert report.confirmed_constant_column_count == 1
        assert report.unknown_constant_column_count == 0
        assert report.minimum_constant_column_count == 1
        assert report.maximum_constant_column_count == 1

        assert report.has_complete_constant_evidence
        assert not report.has_complete_distinct_evidence

    def test_unknown_count_is_not_confirmed_constant(self):
        report = make_report(
            (0, 0),
            rows=6,
            affected_rows=0,
            distinct_counts=(None, None),
            duplicate=unavailable_duplicate(6, 2),
        )

        assert report.confirmed_constant_column_count == 0
        assert report.unknown_constant_column_count == 2
        assert report.minimum_constant_column_count == 0
        assert report.maximum_constant_column_count == 2

        assert not report.has_complete_constant_evidence
