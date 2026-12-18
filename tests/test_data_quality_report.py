"""Permanent cross-contract tests for consolidated quality reports."""

import json

from collections import Counter
from copy import deepcopy
from itertools import product

import pytest

from pydantic import ValidationError

from app.schemas.data_quality import (
    ColumnNormalizationEvidence,
    ColumnQualityEvidence,
    ColumnTypeEvidence,
    DataQualityReport,
    DatasetQualitySummary,
    DuplicateCountEvidence,
    DuplicateQualityEvidence,
    InfinityQualityEvidence,
    NormalizationQualityEvidence,
    StructuralQualityEvidence,
    TextQualityEvidence,
)


def validated_update(model, **changes):
    """Revalidate modifications rather than trusting model_copy."""
    payload = model.model_dump()
    payload.update(changes)

    return type(model).model_validate(
        payload,
        strict=True,
    )


def make_structure(rows, columns, **changes):
    payload = {
        "rows": rows,
        "columns": columns,
        "duplicate_index_member_rows": 0,
        "duplicate_index_excess_rows": 0,
        "column_index_levels": 1,
        "row_index_levels": 1,
    }

    payload.update(changes)

    return StructuralQualityEvidence(**payload)


def make_column(name, rows, missing, distinct):
    observed = rows - missing

    return ColumnQualityEvidence(
        column=name,
        dtype="Int64",
        row_count=rows,
        missing_count=missing,
        distinct_non_missing_count=distinct,
        type_evidence=ColumnTypeEvidence(
            row_count=rows,
            missing_count=missing,
            string_count=0,
            integer_count=observed,
            float_count=0,
            boolean_count=0,
            datetime_count=0,
            date_count=0,
            other_count=0,
        ),
        text_evidence=TextQualityEvidence(
            row_count=rows,
            missing_count=missing,
            string_count=0,
            outer_whitespace_count=0,
            empty_string_count=0,
            whitespace_only_count=0,
            repeated_internal_whitespace_count=0,
            affected_string_count=0,
        ),
        infinity_evidence=InfinityQualityEvidence(
            row_count=rows,
            missing_count=missing,
            positive_infinity_count=0,
            negative_infinity_count=0,
        ),
    )


def make_normalization(names):
    candidates = []

    for position, name in enumerate(names):
        if name is None:
            candidate = ColumnNormalizationEvidence(
                position=position,
                status="non_string",
            )

        elif not name.strip():
            candidate = ColumnNormalizationEvidence(
                position=position,
                original_name=name,
                status="blank",
            )

        else:
            normalized = name.strip().lower().replace(" ", "_")

            candidate = ColumnNormalizationEvidence(
                position=position,
                original_name=name,
                normalized_name=normalized,
                status=(
                    "unchanged"
                    if name == normalized
                    else "changed"
                ),
            )

        candidates.append(candidate)

    counts = Counter(
        candidate.normalized_name
        for candidate in candidates
        if candidate.normalized_name is not None
    )

    return NormalizationQualityEvidence(
        columns=len(names),
        candidates=tuple(candidates),
        collision_names=tuple(
            sorted(
                name
                for name, count in counts.items()
                if count > 1
            )
        ),
    )


def make_duplicate(
    rows,
    columns,
    names=(),
    *,
    mode="exact",
    missing_keys=0,
    reason=None,
):
    if reason is not None:
        return DuplicateQualityEvidence(
            total_rows=rows,
            total_columns=columns,
            comparison_mode=mode,
            comparison_columns=tuple(names),
            status="unavailable",
            unavailable_reason=reason,
        )

    return DuplicateQualityEvidence(
        total_rows=rows,
        total_columns=columns,
        comparison_mode=mode,
        comparison_columns=tuple(names),
        status="available",
        counts=DuplicateCountEvidence(
            total_rows=rows,
            duplicate_member_rows=0,
            duplicate_excess_rows=0,
            duplicate_groups=0,
            unique_rows=rows,
            rows_with_missing_keys=missing_keys,
        ),
    )


def make_report(
    missing_counts=(2, 2, 1),
    *,
    rows=6,
    affected_rows=4,
    distinct_counts=None,
    names=None,
    duplicate=None,
    constant_count=None,
):
    count = len(missing_counts)

    if names is None:
        names = tuple(
            f"column_{i}"
            for i in range(count)
        )

    if distinct_counts is None:
        distinct_counts = tuple(
            rows - missing
            for missing in missing_counts
        )

    columns = tuple(
        make_column(name, rows, missing, distinct)
        for name, missing, distinct in zip(
            names,
            missing_counts,
            distinct_counts,
            strict=True,
        )
    )

    if constant_count is None:
        constant_count = sum(
            column.is_constant is True
            for column in columns
        )

    if duplicate is None:
        duplicate = make_duplicate(
            rows,
            count,
            names,
            missing_keys=affected_rows,
        )

    return DataQualityReport(
        assessment_scope="full",
        structure=make_structure(rows, count),
        summary=DatasetQualitySummary(
            row_count=rows,
            column_count=count,
            missing_cell_count=sum(missing_counts),
            rows_with_missing_count=affected_rows,
            columns_with_missing_count=sum(
                missing > 0
                for missing in missing_counts
            ),
            entirely_missing_column_count=sum(
                missing == rows
                for missing in missing_counts
            ),
            constant_column_count=constant_count,
        ),
        columns=columns,
        normalization=make_normalization(names),
        duplicates=duplicate,
    )


def make_structural_report(rows, names, **changes):
    structure = make_structure(
        rows,
        len(names),
        **changes,
    )

    return DataQualityReport(
        assessment_scope="structural_only",
        structure=structure,
        summary=None,
        columns=(),
        normalization=make_normalization(names),
        duplicates=make_duplicate(
            rows,
            len(names),
            reason=(
                "empty_dataset"
                if structure.has_empty_dimensions
                else "invalid_column_structure"
            ),
        ),
    )


@pytest.fixture
def report():
    return make_report()


class TestReportSchema:

    @pytest.mark.parametrize(
        "key, expected",
        [
            ("strict", True),
            ("frozen", True),
            ("extra", "forbid"),
            ("allow_inf_nan", False),
            ("revalidate_instances", "always"),
        ],
    )
    def test_configuration(self, key, expected):
        assert DataQualityReport.model_config[key] == expected

    def test_exact_fields(self):
        assert set(DataQualityReport.model_fields) == {
            "schema_version",
            "assessment_scope",
            "structure",
            "summary",
            "columns",
            "normalization",
            "duplicates",
        }

    @pytest.mark.parametrize(
        "field",
        [
            "assessment_scope",
            "structure",
            "summary",
            "columns",
            "normalization",
            "duplicates",
        ],
    )
    def test_required_fields(self, report, field):
        payload = report.model_dump()
        del payload[field]

        with pytest.raises(ValidationError):
            DataQualityReport.model_validate(payload)

    @pytest.mark.parametrize(
        "field, value",
        [
            ("schema_version", "2.0"),
            ("schema_version", 1),
            ("assessment_scope", "partial"),
            ("assessment_scope", True),
            ("assessment_scope", None),
            ("structure", None),
            ("columns", None),
            ("columns", []),
            ("normalization", None),
            ("duplicates", None),
            ("unexpected", True),
        ],
    )
    def test_invalid_fields(self, report, field, value):
        with pytest.raises(ValidationError):
            validated_update(report, **{field: value})

    def test_frozen_report(self, report):
        with pytest.raises(ValidationError):
            report.assessment_scope = "structural_only"

    def test_frozen_nested_summary(self, report):
        with pytest.raises(ValidationError):
            report.summary.row_count = 100

    def test_json_schema(self):
        schema = DataQualityReport.model_json_schema()

        assert schema["additionalProperties"] is False
        assert set(schema["properties"]) == set(
            DataQualityReport.model_fields
        )

        assert "summary" in schema["required"]

        for definition in schema["$defs"].values():
            assert definition["additionalProperties"] is False


class TestFullAssessment:

    def test_default_report(self, report):
        assert report.schema_version == "1.0"
        assert report.has_full_assessment is True
        assert report.has_complete_distinct_evidence is True
        assert report.unknown_distinct_columns == ()
        assert report.summary.total_cell_count == 18
        assert report.summary.missing_cell_count == 5
        assert report.summary.non_missing_cell_count == 13

    @pytest.mark.parametrize("rows", [1, 2, 10, 100])
    @pytest.mark.parametrize("columns", [1, 2, 5])
    def test_clean_dataset(self, rows, columns):
        report = make_report(
            (0,) * columns,
            rows=rows,
            affected_rows=0,
        )

        assert report.summary.completeness_percentage == 100
        assert report.summary.constant_column_count == (
            columns if rows == 1 else 0
        )

    @pytest.mark.parametrize("rows", [1, 2, 6])
    @pytest.mark.parametrize("columns", [1, 3])
    def test_entirely_missing_dataset(self, rows, columns):
        report = make_report(
            (rows,) * columns,
            rows=rows,
            affected_rows=rows,
            duplicate=make_duplicate(
                rows,
                columns,
                reason="unsupported_comparison_values",
            ),
        )

        assert report.summary.missing_percentage == 100
        assert report.summary.entirely_missing_column_count == columns
        assert report.summary.constant_column_count == 0
        assert report.has_complete_distinct_evidence

    def test_known_constant_columns(self):
        report = make_report(
            (0, 1, 6),
            affected_rows=6,
            distinct_counts=(1, 1, 0),
        )

        assert report.summary.constant_column_count == 2
        assert report.summary.entirely_missing_column_count == 1

    @pytest.mark.parametrize(
        "distinct_counts, expected",
        [
            ((None, 4, 5), ("column_0",)),
            ((4, None, 5), ("column_1",)),
            ((None, 4, None), ("column_0", "column_2")),
            ((None, None, None), (
                "column_0", "column_1", "column_2"
            )),
        ],
    )
    def test_unknown_distinct_evidence(
        self, distinct_counts, expected
    ):
        report = make_report(
            distinct_counts=distinct_counts,
        )

        assert report.unknown_distinct_columns == expected
        assert report.has_full_assessment
        assert not report.has_complete_distinct_evidence

    def test_normalization_collision_does_not_block_assessment(self):
        report = make_report(
            names=("Sales Amount", "sales_amount", "profit"),
        )

        assert report.has_full_assessment
        assert report.normalization.has_collisions
        assert report.normalization.collision_names == (
            "sales_amount",
        )

    def test_duplicate_index_does_not_block_assessment(self, report):
        structure = validated_update(
            report.structure,
            duplicate_index_member_rows=3,
            duplicate_index_excess_rows=2,
        )

        result = validated_update(
            report,
            structure=structure,
        )

        assert result.has_full_assessment
        assert result.structure.has_duplicate_index

    def test_multi_level_row_index(self, report):
        result = validated_update(
            report,
            structure=validated_update(
                report.structure,
                row_index_levels=2,
            ),
        )

        assert result.has_full_assessment


class TestStructuralAssessment:

    @pytest.mark.parametrize(
        "rows, names",
        [
            (0, ()),
            (0, ("sales",)),
            (0, ("sales", "profit")),
            (1, ()),
            (10, ()),
        ],
    )
    def test_empty_dimensions(self, rows, names):
        report = make_structural_report(rows, names)

        assert report.summary is None
        assert report.columns == ()
        assert not report.has_full_assessment
        assert not report.has_complete_distinct_evidence
        assert report.unknown_distinct_columns == ()
        assert report.duplicates.unavailable_reason == "empty_dataset"
        assert report.duplicates.has_duplicates is None

    @pytest.mark.parametrize(
        "names, changes",
        [
            ((None, "sales"), {
                "non_string_column_positions": (0,),
            }),
            (("sales", ""), {
                "blank_column_positions": (1,),
            }),
            ((" ", "sales"), {
                "blank_column_positions": (0,),
            }),
            (("sales", "sales"), {
                "duplicate_column_positions": (0, 1),
            }),
            (("sales", "profit"), {
                "column_index_levels": 2,
            }),
        ],
    )
    def test_invalid_column_structure(self, names, changes):
        report = make_structural_report(
            6,
            names,
            **changes,
        )

        assert report.summary is None
        assert report.columns == ()
        assert not report.has_full_assessment
        assert report.duplicates.unavailable_reason == (
            "invalid_column_structure"
        )

    def test_empty_structure_takes_reason_precedence(self):
        report = make_structural_report(
            0,
            (None, ""),
            non_string_column_positions=(0,),
            blank_column_positions=(1,),
        )

        assert report.duplicates.unavailable_reason == "empty_dataset"

    def test_supported_structure_requires_full_assessment(self):
        with pytest.raises(
            ValidationError,
            match="requires full assessment",
        ):
            make_structural_report(6, ("sales",))

    def test_structural_only_rejects_summary(self, report):
        structural = make_structural_report(
            6,
            (None, "sales", "profit"),
            non_string_column_positions=(0,),
        )

        with pytest.raises(
            ValidationError,
            match="cannot contain",
        ):
            validated_update(
                structural,
                summary=report.summary,
            )

    def test_structural_only_rejects_columns(self, report):
        structural = make_structural_report(0, ("sales",))

        with pytest.raises(
            ValidationError,
            match="cannot contain",
        ):
            validated_update(
                structural,
                columns=report.columns,
            )

    def test_structural_only_rejects_available_duplicates(self):
        structural = make_structural_report(
            6,
            ("sales", "sales"),
            duplicate_column_positions=(0, 1),
        )

        duplicate = make_duplicate(
            6,
            2,
            ("sales", "other"),
        )

        with pytest.raises(
            ValidationError,
            match="available duplicate analysis",
        ):
            validated_update(
                structural,
                duplicates=duplicate,
            )

    def test_invalid_structure_requires_correct_reason(self):
        structural = make_structural_report(
            6,
            ("sales", ""),
            blank_column_positions=(1,),
        )

        duplicate = make_duplicate(
            6,
            2,
            reason="verification_failed",
        )

        with pytest.raises(
            ValidationError,
            match="contradicts structure",
        ):
            validated_update(
                structural,
                duplicates=duplicate,
            )

    def test_full_assessment_rejects_empty_structure(self):
        structural = make_structural_report(0, ("sales",))

        with pytest.raises(
            ValidationError,
            match="supported nonempty structure",
        ):
            validated_update(
                structural,
                assessment_scope="full",
            )


class TestReportConsistency:

    def test_normalization_dimension_mismatch(self, report):
        with pytest.raises(
            ValidationError,
            match="Normalization dimensions mismatch",
        ):
            validated_update(
                report,
                normalization=make_normalization(("sales",)),
            )

    @pytest.mark.parametrize(
        "rows, columns",
        [(5, 3), (6, 2), (7, 4)],
    )
    def test_duplicate_dimension_mismatch(
        self, report, rows, columns
    ):
        duplicate = make_duplicate(
            rows,
            columns,
            reason="verification_failed",
        )

        with pytest.raises(
            ValidationError,
            match="Duplicate evidence dimensions mismatch",
        ):
            validated_update(report, duplicates=duplicate)

    @pytest.mark.parametrize(
        "names, changes, message",
        [
            (
                (None, "sales"),
                {"non_string_column_positions": (1,)},
                "Non-string column positions mismatch",
            ),
            (
                ("sales", ""),
                {"blank_column_positions": (0,)},
                "Blank column positions mismatch",
            ),
        ],
    )
    def test_invalid_label_position_mismatch(
        self, names, changes, message
    ):
        with pytest.raises(ValidationError, match=message):
            make_structural_report(6, names, **changes)

    def test_missing_summary(self, report):
        with pytest.raises(
            ValidationError,
            match="requires a dataset summary",
        ):
            validated_update(report, summary=None)

    @pytest.mark.parametrize(
        "changes",
        [
            {"row_count": 7},
            {"column_count": 4},
        ],
    )
    def test_summary_dimensions(self, report, changes):
        summary = validated_update(
            report.summary,
            **changes,
        )

        with pytest.raises(
            ValidationError,
            match="Summary dimensions mismatch",
        ):
            validated_update(report, summary=summary)

    def test_column_evidence_count(self, report):
        with pytest.raises(
            ValidationError,
            match="Column evidence count mismatch",
        ):
            validated_update(
                report,
                columns=report.columns[:-1],
            )

    def test_duplicate_column_evidence_names(self, report):
        columns = (
            report.columns[0],
            report.columns[0],
            report.columns[2],
        )

        with pytest.raises(
            ValidationError,
            match="names must be unique",
        ):
            validated_update(report, columns=columns)

    def test_blank_column_evidence_name(self, report):
        columns = (
            validated_update(report.columns[0], column=" "),
            *report.columns[1:],
        )

        with pytest.raises(
            ValidationError,
            match="names must be non-blank",
        ):
            validated_update(report, columns=columns)

    def test_column_order(self, report):
        with pytest.raises(
            ValidationError,
            match="order or identity mismatch",
        ):
            validated_update(
                report,
                columns=tuple(reversed(report.columns)),
            )

    def test_column_identity(self, report):
        columns = (
            validated_update(
                report.columns[0],
                column="unrelated",
            ),
            *report.columns[1:],
        )

        with pytest.raises(
            ValidationError,
            match="order or identity mismatch",
        ):
            validated_update(report, columns=columns)

    def test_column_row_count(self, report):
        columns = (
            make_column("column_0", 7, 2, 5),
            *report.columns[1:],
        )

        with pytest.raises(
            ValidationError,
            match="row count mismatch",
        ):
            validated_update(report, columns=columns)

    @pytest.mark.parametrize("missing", [4, 6, 7])
    def test_aggregate_missing_count(self, report, missing):
        summary = validated_update(
            report.summary,
            missing_cell_count=missing,
        )

        with pytest.raises(
            ValidationError,
            match="Aggregate missing cell count mismatch",
        ):
            validated_update(report, summary=summary)

    def test_affected_column_count(self, report):
        summary = validated_update(
            report.summary,
            columns_with_missing_count=2,
        )

        with pytest.raises(
            ValidationError,
            match="Affected column count mismatch",
        ):
            validated_update(report, summary=summary)

    def test_entirely_missing_column_count(self):
        report = make_report(
            (6, 1, 1),
            affected_rows=6,
        )

        summary = validated_update(
            report.summary,
            entirely_missing_column_count=0,
        )

        with pytest.raises(
            ValidationError,
            match="Entirely missing column count mismatch",
        ):
            validated_update(report, summary=summary)

    def test_affected_row_lower_bound(self):
        report = make_report(
            (4, 1, 1),
            affected_rows=4,
        )

        summary = validated_update(
            report.summary,
            rows_with_missing_count=3,
        )

        with pytest.raises(
            ValidationError,
            match="Affected row count contradicts",
        ):
            validated_update(report, summary=summary)

    def test_constant_count_below_confirmed(self):
        report = make_report(
            distinct_counts=(1, 4, 5),
        )

        summary = validated_update(
            report.summary,
            constant_column_count=0,
        )

        with pytest.raises(
            ValidationError,
            match="Constant column count contradicts",
        ):
            validated_update(report, summary=summary)

    def test_constant_count_above_possible(self):
        report = make_report(
            distinct_counts=(1, None, 5),
        )

        summary = validated_update(
            report.summary,
            constant_column_count=3,
        )

        with pytest.raises(
            ValidationError,
            match="Constant column count contradicts",
        ):
            validated_update(report, summary=summary)

    @pytest.mark.parametrize("rows", [1, 2, 3])
    def test_exhaustive_missing_matrix_consistency(self, rows):
        width = 3
        observed = set()

        for bits in product((0, 1), repeat=rows * width):
            matrix = tuple(
                bits[i * width:(i + 1) * width]
                for i in range(rows)
            )

            counts = tuple(
                sum(row[c] for row in matrix)
                for c in range(width)
            )

            affected = sum(
                any(row)
                for row in matrix
            )

            observed.add((counts, affected))

        for counts in product(range(rows + 1), repeat=width):
            for affected in range(rows + 1):
                expected = (counts, affected) in observed

                if expected:
                    result = make_report(
                        counts,
                        rows=rows,
                        affected_rows=affected,
                        duplicate=make_duplicate(
                            rows,
                            width,
                            reason="unsupported_comparison_values",
                        ),
                    )

                    assert result.summary.missing_cell_count == sum(counts)

                else:
                    with pytest.raises(ValidationError):
                        make_report(
                            counts,
                            rows=rows,
                            affected_rows=affected,
                            duplicate=make_duplicate(
                                rows,
                                width,
                                reason="unsupported_comparison_values",
                            ),
                        )


class TestReportDuplicates:

    @pytest.mark.parametrize(
        "names",
        [
            ("column_0", "column_1", "column_2"),
            ("column_2", "column_0", "column_1"),
            ("column_1", "column_2", "column_0"),
        ],
    )
    def test_exact_scope_order_independent(self, report, names):
        duplicate = make_duplicate(
            6,
            3,
            names,
            missing_keys=4,
        )

        result = validated_update(report, duplicates=duplicate)

        assert result.duplicates.has_exact_comparison

    @pytest.mark.parametrize(
        "names, mode",
        [
            (("unknown", "column_1", "column_2"), "exact"),
            (("unknown",), "subset"),
        ],
    )
    def test_unknown_comparison_columns(self, report, names, mode):
        duplicate = make_duplicate(
            6,
            3,
            names,
            mode=mode,
            missing_keys=4,
        )

        with pytest.raises(
            ValidationError,
            match="unknown columns",
        ):
            validated_update(report, duplicates=duplicate)

    @pytest.mark.parametrize("missing_keys", [0, 1, 2, 3, 5, 6])
    def test_exact_missing_key_mismatch(self, report, missing_keys):
        duplicate = make_duplicate(
            6,
            3,
            ("column_0", "column_1", "column_2"),
            missing_keys=missing_keys,
        )

        with pytest.raises(
            ValidationError,
            match="Exact duplicate missing-key count mismatch",
        ):
            validated_update(report, duplicates=duplicate)

    @pytest.mark.parametrize(
        "names, missing_keys",
        [
            (("column_0",), 2),
            (("column_1",), 2),
            (("column_2",), 1),
            (("column_0", "column_1"), 3),
            (("column_0", "column_1"), 4),
            (("column_0", "column_2"), 2),
            (("column_0", "column_2"), 3),
        ],
    )
    def test_valid_subset_scope(self, report, names, missing_keys):
        duplicate = make_duplicate(
            6,
            3,
            names,
            mode="subset",
            missing_keys=missing_keys,
        )

        result = validated_update(report, duplicates=duplicate)

        assert result.duplicates.is_available
        assert not result.duplicates.has_exact_comparison

    @pytest.mark.parametrize(
        "names, missing_keys",
        [
            (("column_0",), 0),
            (("column_0",), 1),
            (("column_0",), 3),
            (("column_2",), 2),
            (("column_0", "column_1"), 1),
            (("column_0", "column_1"), 5),
            (("column_0", "column_2"), 4),
        ],
    )
    def test_invalid_subset_scope(self, report, names, missing_keys):
        duplicate = make_duplicate(
            6,
            3,
            names,
            mode="subset",
            missing_keys=missing_keys,
        )

        with pytest.raises(
            ValidationError,
            match="Subset duplicate missing-key count mismatch",
        ):
            validated_update(report, duplicates=duplicate)

    @pytest.mark.parametrize(
        "reason",
        [
            "invalid_comparison_columns",
            "unsupported_comparison_values",
            "verification_failed",
        ],
    )
    def test_unavailable_duplicate_evidence(self, report, reason):
        duplicate = make_duplicate(
            6,
            3,
            reason=reason,
        )

        result = validated_update(report, duplicates=duplicate)

        assert result.has_full_assessment
        assert result.duplicates.counts is None
        assert result.duplicates.has_duplicates is None

    def test_supported_structure_rejects_invalid_structure_reason(
        self, report
    ):
        duplicate = make_duplicate(
            6,
            3,
            reason="invalid_column_structure",
        )

        with pytest.raises(
            ValidationError,
            match="contradicts supported structure",
        ):
            validated_update(report, duplicates=duplicate)


class TestReportSerialization:

    @pytest.mark.parametrize(
        "kind",
        [
            "full",
            "unknown",
            "empty",
            "invalid_labels",
            "collision",
            "unavailable_duplicates",
        ],
    )
    def test_round_trip(self, kind):
        if kind == "full":
            report = make_report()

        elif kind == "unknown":
            report = make_report(
                distinct_counts=(None, 4, 5),
            )

        elif kind == "empty":
            report = make_structural_report(0, ())

        elif kind == "invalid_labels":
            report = make_structural_report(
                6,
                (None, "sales"),
                non_string_column_positions=(0,),
            )

        elif kind == "collision":
            report = make_report(
                names=("Sales Amount", "sales_amount", "profit"),
            )

        else:
            report = make_report(
                duplicate=make_duplicate(
                    6,
                    3,
                    reason="verification_failed",
                ),
            )

        restored_python = DataQualityReport.model_validate(
            report.model_dump(),
            strict=True,
        )

        restored_json = DataQualityReport.model_validate_json(
            report.model_dump_json(),
            strict=True,
        )

        assert restored_python == report
        assert restored_json == report

        assert restored_json.has_full_assessment == (
            report.has_full_assessment
        )

        assert restored_json.unknown_distinct_columns == (
            report.unknown_distinct_columns
        )

        assert restored_json.has_complete_distinct_evidence == (
            report.has_complete_distinct_evidence
        )

    def test_derived_properties_not_serialized(self, report):
        payload = json.loads(report.model_dump_json())

        assert set(payload) == set(DataQualityReport.model_fields)

        assert "has_full_assessment" not in payload
        assert "unknown_distinct_columns" not in payload
        assert "has_complete_distinct_evidence" not in payload

    def test_unknown_distinct_is_json_null(self):
        report = make_report(
            distinct_counts=(None, 4, 5),
        )

        payload = json.loads(report.model_dump_json())

        assert payload["columns"][0]["distinct_non_missing_count"] is None

    def test_structural_summary_is_json_null(self):
        report = make_structural_report(0, ())

        payload = json.loads(report.model_dump_json())

        assert payload["summary"] is None
        assert payload["columns"] == []
        assert payload["duplicates"]["counts"] is None

    @pytest.mark.parametrize(
        "field, value",
        [
            ("row_count", -1),
            ("missing_cell_count", 1000),
            ("constant_column_count", True),
        ],
    )
    def test_corrupted_nested_summary(self, report, field, value):
        corrupted = report.summary.model_copy(
            update={field: value},
        )

        payload = report.model_dump()
        payload["summary"] = corrupted

        with pytest.raises(ValidationError):
            DataQualityReport.model_validate(payload)

    def test_corrupted_report_instance(self, report):
        corrupted = report.model_copy(
            update={"summary": None},
        )

        with pytest.raises(ValidationError):
            DataQualityReport.model_validate(corrupted)

    def test_corrupted_nested_column(self, report):
        corrupted = report.columns[0].model_copy(
            update={"missing_count": -1},
        )

        payload = report.model_dump()

        payload["columns"] = (
            corrupted,
            *report.columns[1:],
        )

        with pytest.raises(ValidationError):
            DataQualityReport.model_validate(payload)

    def test_corrupted_nested_duplicate(self, report):
        corrupted = report.duplicates.model_copy(
            update={"counts": None},
        )

        payload = report.model_dump()
        payload["duplicates"] = corrupted

        with pytest.raises(ValidationError):
            DataQualityReport.model_validate(payload)

    def test_corrupted_nested_normalization(self, report):
        corrupted = report.normalization.model_copy(
            update={"candidates": ()},
        )

        payload = report.model_dump()
        payload["normalization"] = corrupted

        with pytest.raises(ValidationError):
            DataQualityReport.model_validate(payload)

    def test_validation_does_not_modify_payload(self, report):
        payload = report.model_dump()
        original = deepcopy(payload)

        DataQualityReport.model_validate(payload)

        assert payload == original

    def test_json_rejects_cross_contract_mismatch(self, report):
        payload = json.loads(report.model_dump_json())
        payload["summary"]["missing_cell_count"] = 6

        with pytest.raises(ValidationError):
            DataQualityReport.model_validate_json(
                json.dumps(payload),
            )
