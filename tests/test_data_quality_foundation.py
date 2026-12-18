"""Permanent tests for foundational data quality contracts."""

from itertools import product

import pytest

from pydantic import ValidationError

from app.schemas.data_quality import (
    DatasetQualitySummary,
    InfinityQualityEvidence,
    TextQualityEvidence,
)


def summary_payload():
    return {
        "row_count": 6,
        "column_count": 7,
        "missing_cell_count": 9,
        "rows_with_missing_count": 6,
        "columns_with_missing_count": 4,
        "entirely_missing_column_count": 1,
        "constant_column_count": 1,
    }


def text_payload():
    return {
        "row_count": 8,
        "missing_count": 1,
        "string_count": 7,
        "outer_whitespace_count": 2,
        "empty_string_count": 1,
        "whitespace_only_count": 1,
        "repeated_internal_whitespace_count": 1,
        "affected_string_count": 4,
    }


def infinity_payload():
    return {
        "row_count": 6,
        "missing_count": 1,
        "positive_infinity_count": 1,
        "negative_infinity_count": 1,
    }


FOUNDATIONS = (
    (DatasetQualitySummary, summary_payload),
    (TextQualityEvidence, text_payload),
    (InfinityQualityEvidence, infinity_payload),
)


class TestFoundationSchemaConfiguration:

    @pytest.mark.parametrize("model,factory", FOUNDATIONS)
    def test_strict_configuration(self, model, factory):
        config = model.model_config

        assert config["strict"] is True
        assert config["frozen"] is True
        assert config["extra"] == "forbid"
        assert config["allow_inf_nan"] is False
        assert config["revalidate_instances"] == "always"

    @pytest.mark.parametrize("model,factory", FOUNDATIONS)
    def test_json_round_trip(self, model, factory):
        original = model.model_validate(
            factory(),
            strict=True,
        )

        restored = model.model_validate_json(
            original.model_dump_json(),
            strict=True,
        )

        assert restored == original

    @pytest.mark.parametrize("model,factory", FOUNDATIONS)
    def test_extra_field_rejected(self, model, factory):
        payload = factory()
        payload["unexpected_field"] = True

        with pytest.raises(ValidationError):
            model.model_validate(payload, strict=True)

    @pytest.mark.parametrize("model,factory", FOUNDATIONS)
    def test_frozen_model(self, model, factory):
        instance = model.model_validate(factory())

        with pytest.raises(ValidationError):
            instance.row_count = 100

    @pytest.mark.parametrize("model,factory", FOUNDATIONS)
    def test_corrupted_model_copy_rejected(
        self,
        model,
        factory,
    ):
        instance = model.model_validate(factory())

        corrupted = instance.model_copy(
            update={"row_count": 0}
        )

        with pytest.raises(ValidationError):
            model.model_validate(corrupted, strict=True)

    @pytest.mark.parametrize("model,factory", FOUNDATIONS)
    @pytest.mark.parametrize(
        "invalid_value",
        [True, False, "6", 6.0, None, -1, 0],
    )
    def test_invalid_row_count(
        self,
        model,
        factory,
        invalid_value,
    ):
        payload = factory()
        payload["row_count"] = invalid_value

        with pytest.raises(ValidationError):
            model.model_validate(payload, strict=True)


class TestDatasetQualitySummary:

    def test_derived_properties(self):
        result = DatasetQualitySummary(
            **summary_payload()
        )

        assert result.total_cell_count == 42
        assert result.non_missing_cell_count == 33

        assert result.completeness_percentage == pytest.approx(
            33 / 42 * 100,
            abs=0.0051,
        )

        assert result.missing_percentage == pytest.approx(
            9 / 42 * 100,
            abs=0.0051,
        )

    @pytest.mark.parametrize(
        "updates",
        [
            {"column_count": 0},
            {"column_count": True},
            {"missing_cell_count": -1},
            {"missing_cell_count": 43},
            {"missing_cell_count": 8},
            {"missing_cell_count": 22},
            {"rows_with_missing_count": 7},
            {"rows_with_missing_count": 0},
            {"rows_with_missing_count": 5},
            {"columns_with_missing_count": 8},
            {"columns_with_missing_count": 0},
            {"entirely_missing_column_count": 5},
            {"entirely_missing_column_count": 2},
            {"constant_column_count": 7},
            {"constant_column_count": -1},
            {"missing_cell_count": 0},
            {"missing_cell_count": "9"},
            {"missing_cell_count": 9.0},
            {"missing_cell_count": True},
        ],
    )
    def test_invalid_summary(self, updates):
        payload = summary_payload()
        payload.update(updates)

        with pytest.raises(ValidationError):
            DatasetQualitySummary.model_validate(
                payload,
                strict=True,
            )

    @pytest.mark.parametrize("rows", [1, 2, 3])
    @pytest.mark.parametrize("columns", [1, 2, 3])
    def test_every_small_missing_matrix(
        self,
        rows,
        columns,
    ):
        verified = 0

        for bits in product(
            (0, 1),
            repeat=rows * columns,
        ):
            row_counts = [
                sum(bits[r * columns:(r + 1) * columns])
                for r in range(rows)
            ]

            column_counts = [
                sum(
                    bits[r * columns + c]
                    for r in range(rows)
                )
                for c in range(columns)
            ]

            # Assume every present value in a column
            # is identical. This makes the constant
            # column count mathematically well-defined.
            constant_columns = sum(
                count < rows
                for count in column_counts
            )

            result = DatasetQualitySummary(
                row_count=rows,
                column_count=columns,
                missing_cell_count=sum(bits),
                rows_with_missing_count=sum(
                    count > 0
                    for count in row_counts
                ),
                columns_with_missing_count=sum(
                    count > 0
                    for count in column_counts
                ),
                entirely_missing_column_count=sum(
                    count == rows
                    for count in column_counts
                ),
                constant_column_count=constant_columns,
            )

            assert result.total_cell_count == rows * columns

            assert result.non_missing_cell_count == (
                rows * columns - sum(bits)
            )

            assert (
                result.completeness_percentage
                + result.missing_percentage
            ) == pytest.approx(100.0, abs=0.011)

            verified += 1

        assert verified == 2 ** (rows * columns)


class TestTextQualityEvidence:

    def test_derived_properties(self):
        result = TextQualityEvidence(**text_payload())

        assert result.non_string_count == 0
        assert result.has_issues is True

    @pytest.mark.parametrize(
        "updates",
        [
            {"missing_count": 9},
            {"string_count": 8},
            {"outer_whitespace_count": 8},
            {"empty_string_count": 8},
            {"whitespace_only_count": 8},
            {"repeated_internal_whitespace_count": 8},
            {"affected_string_count": 8},
            {"affected_string_count": 0},
            {"affected_string_count": 2},
            {"affected_string_count": 5},
            {"outer_whitespace_count": 0},
            {"repeated_internal_whitespace_count": 6},
        ],
    )
    def test_invalid_text_evidence(self, updates):
        payload = text_payload()
        payload.update(updates)

        with pytest.raises(ValidationError):
            TextQualityEvidence.model_validate(
                payload,
                strict=True,
            )

    @pytest.mark.parametrize("length", [1, 2, 3, 4])
    def test_exhaustive_text_issue_combinations(
        self,
        length,
    ):
        # Each tuple represents one valid combination:
        # outer whitespace, empty string, whitespace-only,
        # repeated internal whitespace.
        states = (
            (0, 0, 0, 0),
            (1, 0, 0, 0),
            (0, 1, 0, 0),
            (1, 0, 1, 0),
            (0, 0, 0, 1),
            (1, 0, 0, 1),
        )

        verified = 0

        for values in product(states, repeat=length):
            outer, empty, whitespace, internal = (
                sum(value[index] for value in values)
                for index in range(4)
            )

            affected = sum(
                any(value)
                for value in values
            )

            result = TextQualityEvidence(
                row_count=length + 2,
                missing_count=1,
                string_count=length,
                outer_whitespace_count=outer,
                empty_string_count=empty,
                whitespace_only_count=whitespace,
                repeated_internal_whitespace_count=internal,
                affected_string_count=affected,
            )

            assert result.non_string_count == 1
            assert result.has_issues == (affected > 0)

            verified += 1

        assert verified == len(states) ** length


class TestInfinityQualityEvidence:

    def test_derived_properties(self):
        result = InfinityQualityEvidence(
            **infinity_payload()
        )

        assert result.infinity_count == 2
        assert result.has_issues is True

        assert result.infinity_percentage == pytest.approx(
            2 / 6 * 100,
            abs=0.0051,
        )

    @pytest.mark.parametrize(
        "updates",
        [
            {"missing_count": 7},
            {"missing_count": 6},
            {"positive_infinity_count": -1},
            {"negative_infinity_count": -1},
            {"positive_infinity_count": 6},
            {"negative_infinity_count": 6},
            {"positive_infinity_count": True},
            {"negative_infinity_count": "1"},
            {"positive_infinity_count": 1.0},
        ],
    )
    def test_invalid_infinity_evidence(self, updates):
        payload = infinity_payload()
        payload.update(updates)

        with pytest.raises(ValidationError):
            InfinityQualityEvidence.model_validate(
                payload,
                strict=True,
            )

    @pytest.mark.parametrize("rows", [1, 2, 3, 4, 5])
    def test_exhaustive_infinity_count_partitions(
        self,
        rows,
    ):
        for missing in range(rows + 1):
            for positive in range(rows - missing + 1):
                for negative in range(
                    rows - missing - positive + 1
                ):
                    result = InfinityQualityEvidence(
                        row_count=rows,
                        missing_count=missing,
                        positive_infinity_count=positive,
                        negative_infinity_count=negative,
                    )

                    assert result.infinity_count == (
                        positive + negative
                    )

                    assert result.has_issues == (
                        positive + negative > 0
                    )

                    assert result.infinity_percentage == (
                        pytest.approx(
                            (positive + negative)
                            / rows * 100,
                            abs=0.0051,
                        )
                    )
