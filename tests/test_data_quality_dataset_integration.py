"""Dataset-level quality service integration contracts."""

from contextlib import ExitStack
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

import app.services.data_quality_service as service

from app.schemas.data_quality import DataQualityReport


def verify_report(frame):
    original = frame.copy(deep=True)
    attrs = dict(frame.attrs)

    report = service.assess_data_quality(frame)

    assert type(report) is DataQualityReport
    assert report.structure.rows == len(frame)
    assert report.structure.columns == len(frame.columns)

    restored = DataQualityReport.model_validate_json(
        report.model_dump_json()
    )

    assert restored == report

    pd.testing.assert_frame_equal(frame, original)
    assert frame.attrs == attrs

    return report


class TestDatasetAssessment:

    def test_clean_dataset(self):
        frame = pd.DataFrame({
            "Sales": [100, 200, 300],
            "Region": ["A", "B", "C"],
        })

        report = verify_report(frame)

        assert report.has_full_assessment
        assert report.summary.missing_cell_count == 0
        assert report.summary.completeness_percentage == 100
        assert report.summary.constant_column_count == 0
        assert report.duplicates.has_duplicates is False

    def test_missing_value_aggregation(self):
        frame = pd.DataFrame({
            "A": [1, None, None, 4],
            "B": [None, 2, None, 4],
            "C": [1, 1, 1, 1],
        })

        report = verify_report(frame)
        summary = report.summary

        assert summary.total_cell_count == 12
        assert summary.missing_cell_count == 4
        assert summary.rows_with_missing_count == 3
        assert summary.columns_with_missing_count == 2
        assert summary.entirely_missing_column_count == 0
        assert summary.constant_column_count == 1

        assert summary.missing_percentage == pytest.approx(
            100 / 3
        )

    def test_entirely_missing_dataset(self):
        frame = pd.DataFrame({
            "A": [None, None],
            "B": [pd.NA, pd.NA],
        })

        report = verify_report(frame)

        assert report.summary.missing_cell_count == 4
        assert report.summary.rows_with_missing_count == 2
        assert report.summary.entirely_missing_column_count == 2
        assert report.summary.constant_column_count == 0
        assert report.summary.completeness_percentage == 0

    def test_single_row(self):
        report = verify_report(
            pd.DataFrame({"A": [1], "B": [None]})
        )

        assert report.summary.constant_column_count == 1
        assert report.summary.entirely_missing_column_count == 1

    def test_column_identity_and_order(self):
        frame = pd.DataFrame({
            " Sales ": [1, 2],
            "Revenue": [3, 4],
        })

        report = verify_report(frame)

        assert tuple(
            column.column for column in report.columns
        ) == (" Sales ", "Revenue")

    def test_normalization_collision_does_not_block_report(self):
        frame = pd.DataFrame({
            "Sales": [1, 2],
            "sales": [3, 4],
        })

        report = verify_report(frame)

        assert report.has_full_assessment
        assert report.normalization.has_collisions

    def test_duplicate_index_is_positional(self):
        frame = pd.DataFrame(
            {"A": [1, None, 3], "B": [None, 2, 3]},
            index=[5, 5, 1],
        )

        report = verify_report(frame)

        assert report.has_full_assessment
        assert report.structure.has_duplicate_index
        assert report.summary.rows_with_missing_count == 2

    def test_multiindex_rows(self):
        frame = pd.DataFrame(
            {"A": [1, None, 3]},
            index=pd.MultiIndex.from_tuples([
                ("A", 1),
                ("A", 1),
                ("B", 2),
            ]),
        )

        report = verify_report(frame)

        assert report.has_full_assessment
        assert report.structure.row_index_levels == 2

    def test_unknown_evidence_is_not_fabricated(self):
        frame = pd.DataFrame({
            "A": [[1], [2]],
            "B": [1, 1],
        })

        report = verify_report(frame)

        assert report.has_full_assessment
        assert report.unknown_distinct_columns == ("A",)
        assert report.summary.constant_column_count == 1
        assert report.unknown_constant_column_count == 1

        assert report.duplicates.status == "unavailable"
        assert report.duplicates.unavailable_reason == (
            "unsupported_comparison_values"
        )

    def test_infinity_is_not_missing(self):
        frame = pd.DataFrame({
            "A": [np.inf, -np.inf, np.nan],
        })

        report = verify_report(frame)

        assert report.summary.missing_cell_count == 1
        assert report.columns[0].infinity_evidence.infinity_count == 2

    def test_empty_strings_are_not_missing(self):
        frame = pd.DataFrame({
            "A": ["", " ", None, "text"],
        })

        report = verify_report(frame)

        assert report.summary.missing_cell_count == 1
        assert report.columns[0].text_evidence.empty_string_count == 1
        assert report.columns[0].text_evidence.whitespace_only_count == 1

    def test_nullable_and_extension_types(self):
        frame = pd.DataFrame({
            "A": pd.Series([1, pd.NA, 2], dtype="Int64"),
            "B": pd.Series(["a", pd.NA, "b"], dtype="string"),
            "C": pd.Categorical(["x", "x", None]),
        })

        report = verify_report(frame)

        assert report.summary.missing_cell_count == 3
        assert report.summary.rows_with_missing_count == 2
        assert report.summary.constant_column_count == 1

    def test_timezone_datetime(self):
        frame = pd.DataFrame({
            "A": pd.to_datetime(
                ["2026-01-01", None, "2026-01-01"],
                utc=True,
            ),
        })

        report = verify_report(frame)

        assert report.summary.missing_cell_count == 1
        assert report.summary.constant_column_count == 1


class TestStructuralOnlyAssessment:

    @pytest.mark.parametrize(
        "frame,reason",
        [
            (pd.DataFrame(), "empty_dataset"),
            (pd.DataFrame(columns=["A"]), "empty_dataset"),
            (
                pd.DataFrame(index=[0, 1]),
                "empty_dataset",
            ),
            (
                pd.DataFrame([[1, 2]], columns=["A", "A"]),
                "invalid_column_structure",
            ),
            (
                pd.DataFrame([[1]], columns=[""]),
                "invalid_column_structure",
            ),
            (
                pd.DataFrame([[1]], columns=["   "]),
                "invalid_column_structure",
            ),
            (
                pd.DataFrame([[1]], columns=[10]),
                "invalid_column_structure",
            ),
            (
                pd.DataFrame(
                    [[1]],
                    columns=pd.MultiIndex.from_tuples([
                        ("A", "B"),
                    ]),
                ),
                "invalid_column_structure",
            ),
            (
                pd.DataFrame(columns=[""]),
                "empty_dataset",
            ),
        ],
    )
    def test_structural_only_short_circuit(self, frame, reason):

        with ExitStack() as stack:
            mocks = [
                stack.enter_context(patch.object(service, name))
                for name in (
                    "collect_column_evidence",
                    "collect_dataset_summary",
                    "collect_duplicate_evidence",
                )
            ]

            report = verify_report(frame)

            for mock in mocks:
                mock.assert_not_called()

        assert report.assessment_scope == "structural_only"
        assert report.summary is None
        assert report.columns == ()
        assert report.duplicates.unavailable_reason == reason


class TestDuplicateIntegration:

    @pytest.mark.parametrize(
        "values,members,excess,groups,unique",
        [
            ([1], 0, 0, 0, 1),
            ([1, 2, 3], 0, 0, 0, 3),
            ([1, 1, 1], 3, 2, 1, 0),
            ([1, 1, 2], 2, 1, 1, 1),
            ([1, 1, 2, 2, 3], 4, 2, 2, 1),
            ([1, 1, 1, 2, 2], 5, 3, 2, 0),
        ],
    )
    def test_duplicate_group_counts(
        self, values, members, excess, groups, unique
    ):
        report = verify_report(
            pd.DataFrame({"A": values})
        )

        counts = report.duplicates.counts

        assert counts is not None
        assert counts.duplicate_member_rows == members
        assert counts.duplicate_excess_rows == excess
        assert counts.duplicate_groups == groups
        assert counts.unique_rows == unique

    def test_exact_comparison_uses_all_columns(self):
        frame = pd.DataFrame({
            "A": [1, 1, 1, 2],
            "B": ["x", "x", "y", "x"],
        })

        report = verify_report(frame)

        assert report.duplicates.comparison_columns == ("A", "B")
        assert report.duplicates.counts.duplicate_excess_rows == 1

    def test_index_not_used_for_comparison(self):
        frame = pd.DataFrame(
            {"A": [1, 1, 2]},
            index=[100, 200, 300],
        )

        report = verify_report(frame)

        assert report.duplicates.counts.duplicate_excess_rows == 1

    def test_missing_key_count(self):
        frame = pd.DataFrame({
            "A": [1, None, None],
            "B": [None, 2, 2],
        })

        report = verify_report(frame)

        assert report.duplicates.counts.rows_with_missing_keys == 3
        assert report.duplicates.counts.duplicate_excess_rows == 1

    @pytest.mark.parametrize(
        "value",
        [[1], {"x": 1}, {1, 2}],
    )
    def test_unsupported_values(self, value):
        frame = pd.DataFrame({
            "A": pd.Series([value, value], dtype=object),
        })

        with patch.object(pd.DataFrame, "duplicated") as engine:
            evidence = service.collect_duplicate_evidence(frame)
            engine.assert_not_called()

        assert evidence.status == "unavailable"
        assert evidence.unavailable_reason == (
            "unsupported_comparison_values"
        )
        assert evidence.counts is None

    def test_expected_comparison_failure(self):
        frame = pd.DataFrame({"A": [1, 2]})

        with patch.object(
            pd.DataFrame,
            "duplicated",
            side_effect=TypeError("unsupported"),
        ):
            evidence = service.collect_duplicate_evidence(frame)

        assert evidence.status == "unavailable"
        assert evidence.counts is None

    def test_unexpected_failure_propagates(self):
        frame = pd.DataFrame({"A": [1, 2]})
        sentinel = RuntimeError("unexpected failure")

        with patch.object(
            pd.DataFrame,
            "duplicated",
            side_effect=sentinel,
        ):
            with pytest.raises(RuntimeError) as captured:
                service.collect_duplicate_evidence(frame)

        assert captured.value is sentinel

    def test_corrupted_duplicate_masks(self):
        frame = pd.DataFrame({"A": [1, 2]})

        with patch.object(
            pd.DataFrame,
            "duplicated",
            return_value=pd.Series([1, 0]),
        ):
            evidence = service.collect_duplicate_evidence(frame)

        assert evidence.unavailable_reason == "verification_failed"


class TestDatasetContracts:

    @pytest.mark.parametrize(
        "source",
        [None, [], {}, pd.Series([1]), np.array([1])],
    )
    def test_invalid_source(self, source):
        with pytest.raises(service.DataQualityError):
            service.assess_data_quality(source)

    def test_summary_rejects_incomplete_evidence(self):
        frame = pd.DataFrame({"A": [1, 2]})

        with pytest.raises(service.DataQualityError):
            service.collect_dataset_summary(frame, columns=())

    def test_summary_rejects_wrong_identity(self):
        frame = pd.DataFrame({"A": [1, 2]})

        evidence = service.collect_column_evidence(
            frame["A"],
            column="B",
        )

        with pytest.raises(service.DataQualityError):
            service.collect_dataset_summary(
                frame,
                columns=(evidence,),
            )

    def test_summary_rejects_missing_count_mismatch(self):
        frame = pd.DataFrame({"A": [1.0, 2.0]})

        evidence = service.collect_column_evidence(
            pd.Series([1.0, None]),
            column="A",
        )

        with pytest.raises(service.DataQualityError):
            service.collect_dataset_summary(
                frame,
                columns=(evidence,),
            )

    def test_dependency_failure_identity(self):
        frame = pd.DataFrame({"A": [1, 2]})
        sentinel = RuntimeError("collector failure")

        with patch.object(
            service,
            "collect_column_evidence",
            side_effect=sentinel,
        ):
            with pytest.raises(RuntimeError) as captured:
                service.assess_data_quality(frame)

        assert captured.value is sentinel

    def test_determinism_and_source_preservation(self):
        frame = pd.DataFrame({
            "A": [1, 1, None],
            "B": [" x ", " x ", ""],
        })

        frame.attrs["source"] = "integration"

        first = verify_report(frame)
        second = verify_report(frame)

        assert first == second
        assert first.model_dump_json() == second.model_dump_json()

    def test_missing_union_matches_independent_oracle(self):
        import itertools

        # Every missing-value arrangement in a 3 x 2 dataset.
        for bits in itertools.product(
            [False, True],
            repeat=6,
        ):
            matrix = np.array(bits).reshape(3, 2)

            frame = pd.DataFrame(
                np.where(matrix, np.nan, 1.0),
                columns=["A", "B"],
                index=[5, 5, 1],
            )

            report = verify_report(frame)
            summary = report.summary

            assert summary.missing_cell_count == int(
                matrix.sum()
            )

            assert summary.rows_with_missing_count == int(
                matrix.any(axis=1).sum()
            )

            assert summary.columns_with_missing_count == int(
                matrix.any(axis=0).sum()
            )

            assert summary.entirely_missing_column_count == int(
                matrix.all(axis=0).sum()
            )
