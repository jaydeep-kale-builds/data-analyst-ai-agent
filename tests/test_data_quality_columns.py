"""Permanent tests for column-level quality evidence."""

from math import comb

import pytest

from pydantic import ValidationError

from app.schemas.data_quality import (
    ColumnQualityEvidence,
    ColumnTypeEvidence,
    InfinityQualityEvidence,
    TextQualityEvidence,
)


TYPE_FIELDS = (
    "string_count",
    "integer_count",
    "float_count",
    "boolean_count",
    "datetime_count",
    "date_count",
    "other_count",
)


def type_payload(
    rows=6,
    missing=1,
    counts=(2, 1, 1, 1, 0, 0, 0),
):
    return {
        "row_count": rows,
        "missing_count": missing,
        **dict(zip(TYPE_FIELDS, counts, strict=True)),
    }


def column_payload(
    rows=6,
    missing=1,
    counts=(2, 1, 1, 1, 0, 0, 0),
    distinct=5,
    positive=0,
    negative=0,
):
    return {
        "column": "Sales",
        "dtype": "object",
        "row_count": rows,
        "missing_count": missing,
        "distinct_non_missing_count": distinct,
        "type_evidence": type_payload(
            rows,
            missing,
            counts,
        ),
        "text_evidence": {
            "row_count": rows,
            "missing_count": missing,
            "string_count": counts[0],
            "outer_whitespace_count": 0,
            "empty_string_count": 0,
            "whitespace_only_count": 0,
            "repeated_internal_whitespace_count": 0,
            "affected_string_count": 0,
        },
        "infinity_evidence": {
            "row_count": rows,
            "missing_count": missing,
            "positive_infinity_count": positive,
            "negative_infinity_count": negative,
        },
    }


def partitions(total, categories):
    """Generate every nonnegative count partition exactly once."""

    if categories == 1:
        yield (total,)
        return

    for first in range(total + 1):
        for remaining in partitions(
            total - first,
            categories - 1,
        ):
            yield (first, *remaining)


MODELS = (
    (ColumnTypeEvidence, type_payload),
    (ColumnQualityEvidence, column_payload),
)


class TestColumnSchemaConfiguration:

    @pytest.mark.parametrize("model,factory", MODELS)
    def test_strict_configuration(self, model, factory):
        config = model.model_config

        assert config["strict"] is True
        assert config["frozen"] is True
        assert config["extra"] == "forbid"
        assert config["allow_inf_nan"] is False
        assert config["revalidate_instances"] == "always"

    @pytest.mark.parametrize("model,factory", MODELS)
    def test_strict_json_round_trip(self, model, factory):
        original = model.model_validate(
            factory(),
            strict=True,
        )

        restored = model.model_validate_json(
            original.model_dump_json(),
            strict=True,
        )

        assert restored == original

    @pytest.mark.parametrize("model,factory", MODELS)
    def test_frozen_model(self, model, factory):
        instance = model.model_validate(factory())

        with pytest.raises(ValidationError):
            instance.row_count = 100

    @pytest.mark.parametrize("model,factory", MODELS)
    def test_extra_field_rejected(self, model, factory):
        payload = factory()
        payload["unexpected"] = True

        with pytest.raises(ValidationError):
            model.model_validate(payload, strict=True)

    @pytest.mark.parametrize("model,factory", MODELS)
    def test_corrupted_instance_rejected(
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

    @pytest.mark.parametrize("model,factory", MODELS)
    @pytest.mark.parametrize(
        "invalid",
        [True, False, "6", 6.0, None, 0, -1],
    )
    def test_invalid_row_count(
        self,
        model,
        factory,
        invalid,
    ):
        payload = factory()
        payload["row_count"] = invalid

        with pytest.raises(ValidationError):
            model.model_validate(payload, strict=True)


class TestColumnTypeEvidence:

    def test_mixed_type_properties(self):
        result = ColumnTypeEvidence(**type_payload())

        assert result.type_counts == (
            2, 1, 1, 1, 0, 0, 0
        )

        assert result.non_missing_count == 5
        assert result.observed_type_count == 4
        assert result.has_mixed_types is True

    @pytest.mark.parametrize("position", range(7))
    def test_homogeneous_scalar_categories(
        self,
        position,
    ):
        counts = tuple(
            4 if index == position else 0
            for index in range(7)
        )

        result = ColumnTypeEvidence(
            **type_payload(5, 1, counts)
        )

        assert result.type_counts == counts
        assert result.non_missing_count == 4
        assert result.observed_type_count == 1
        assert result.has_mixed_types is False

    def test_entirely_missing_type_evidence(self):
        result = ColumnTypeEvidence(
            **type_payload(4, 4, (0,) * 7)
        )

        assert result.non_missing_count == 0
        assert result.observed_type_count == 0
        assert result.has_mixed_types is False

    @pytest.mark.parametrize("rows", range(1, 7))
    def test_exhaustive_type_partitions(self, rows):
        verified = 0

        for partition in partitions(rows, 8):
            missing, *counts = partition

            result = ColumnTypeEvidence(
                **type_payload(
                    rows,
                    missing,
                    tuple(counts),
                )
            )

            observed = sum(
                count > 0 for count in counts
            )

            assert result.non_missing_count == (
                rows - missing
            )

            assert result.type_counts == tuple(counts)

            assert result.observed_type_count == observed

            assert result.has_mixed_types == (
                observed > 1
            )

            verified += 1

        assert verified == comb(rows + 7, 7)

    @pytest.mark.parametrize("field", TYPE_FIELDS)
    @pytest.mark.parametrize(
        "invalid",
        [-1, True, False, "1", 1.0, None],
    )
    def test_invalid_scalar_count(
        self,
        field,
        invalid,
    ):
        payload = type_payload()
        payload[field] = invalid

        with pytest.raises(ValidationError):
            ColumnTypeEvidence.model_validate(
                payload,
                strict=True,
            )

    @pytest.mark.parametrize("field", TYPE_FIELDS)
    def test_partition_overcount(self, field):
        payload = type_payload()
        payload[field] += 1

        with pytest.raises(
            ValidationError,
            match="partition",
        ):
            ColumnTypeEvidence.model_validate(payload)

    @pytest.mark.parametrize(
        "field",
        TYPE_FIELDS[:4],
    )
    def test_partition_undercount(self, field):
        payload = type_payload()
        payload[field] -= 1

        with pytest.raises(
            ValidationError,
            match="partition",
        ):
            ColumnTypeEvidence.model_validate(payload)

    @pytest.mark.parametrize(
        "invalid",
        [-1, 7, True, "1", 1.0, None],
    )
    def test_invalid_missing_count(self, invalid):
        payload = type_payload()
        payload["missing_count"] = invalid

        with pytest.raises(ValidationError):
            ColumnTypeEvidence.model_validate(
                payload,
                strict=True,
            )

    @pytest.mark.parametrize(
        "field",
        ("row_count", "missing_count", *TYPE_FIELDS),
    )
    def test_required_type_fields(self, field):
        payload = type_payload()
        del payload[field]

        with pytest.raises(ValidationError):
            ColumnTypeEvidence.model_validate(payload)


class TestColumnQualityEvidence:

    def test_derived_properties(self):
        result = ColumnQualityEvidence(
            **column_payload()
        )

        assert result.non_missing_count == 5

        assert result.missing_percentage == (
            pytest.approx(100 / 6)
        )

        assert result.completeness_percentage == (
            pytest.approx(500 / 6)
        )

        assert result.is_entirely_missing is False
        assert result.is_constant is False
        assert result.distinct_percentage == 100.0

    @pytest.mark.parametrize(
        "distinct,constant,percentage",
        [
            (1, True, 20.0),
            (2, False, 40.0),
            (3, False, 60.0),
            (4, False, 80.0),
            (5, False, 100.0),
            (None, None, None),
        ],
    )
    def test_distinct_properties(
        self,
        distinct,
        constant,
        percentage,
    ):
        result = ColumnQualityEvidence(
            **column_payload(distinct=distinct)
        )

        assert result.is_constant is constant

        if percentage is None:
            assert result.distinct_percentage is None
        else:
            assert result.distinct_percentage == (
                pytest.approx(percentage)
            )

    def test_entirely_missing_column(self):
        result = ColumnQualityEvidence(
            **column_payload(
                rows=5,
                missing=5,
                counts=(0,) * 7,
                distinct=0,
            )
        )

        assert result.non_missing_count == 0
        assert result.is_entirely_missing is True
        assert result.is_constant is False
        assert result.distinct_percentage is None
        assert result.missing_percentage == 100.0
        assert result.completeness_percentage == 0.0

    @pytest.mark.parametrize(
        "distinct",
        [None, 1, 2, 5],
    )
    def test_entirely_missing_requires_zero_distinct(
        self,
        distinct,
    ):
        payload = column_payload(
            rows=5,
            missing=5,
            counts=(0,) * 7,
            distinct=distinct,
        )

        with pytest.raises(
            ValidationError,
            match="zero distinct",
        ):
            ColumnQualityEvidence.model_validate(payload)

    @pytest.mark.parametrize(
        "distinct",
        [-1, 0, 6, True, False, "5", 5.0],
    )
    def test_invalid_distinct_count(self, distinct):
        payload = column_payload(distinct=distinct)

        with pytest.raises(ValidationError):
            ColumnQualityEvidence.model_validate(
                payload,
                strict=True,
            )

    @pytest.mark.parametrize(
        "field,value",
        [
            ("column", ""),
            ("column", None),
            ("column", 100),
            ("dtype", ""),
            ("dtype", "   "),
            ("dtype", None),
            ("dtype", 100),
            ("missing_count", -1),
            ("missing_count", 7),
            ("missing_count", True),
            ("missing_count", "1"),
            ("missing_count", 1.0),
        ],
    )
    def test_invalid_column_fields(
        self,
        field,
        value,
    ):
        payload = column_payload()
        payload[field] = value

        with pytest.raises(ValidationError):
            ColumnQualityEvidence.model_validate(
                payload,
                strict=True,
            )

    @pytest.mark.parametrize(
        "field",
        (
            "column",
            "dtype",
            "row_count",
            "missing_count",
            "distinct_non_missing_count",
            "type_evidence",
            "text_evidence",
            "infinity_evidence",
        ),
    )
    def test_required_column_fields(self, field):
        payload = column_payload()
        del payload[field]

        with pytest.raises(ValidationError):
            ColumnQualityEvidence.model_validate(payload)


class TestNestedColumnConsistency:

    @pytest.mark.parametrize(
        "field",
        (
            "type_evidence",
            "text_evidence",
            "infinity_evidence",
        ),
    )
    def test_nested_row_count_mismatch(self, field):
        payload = column_payload()

        nested = payload[field]
        nested["row_count"] = 7

        if field == "type_evidence":
            nested["integer_count"] += 1

        with pytest.raises(
            ValidationError,
            match="Nested evidence row count mismatch",
        ):
            ColumnQualityEvidence.model_validate(payload)

    @pytest.mark.parametrize(
        "field",
        (
            "type_evidence",
            "text_evidence",
            "infinity_evidence",
        ),
    )
    def test_nested_missing_count_mismatch(self, field):
        payload = column_payload()

        nested = payload[field]
        nested["missing_count"] = 2

        if field == "type_evidence":
            nested["integer_count"] -= 1

        with pytest.raises(
            ValidationError,
            match="Nested evidence missing count mismatch",
        ):
            ColumnQualityEvidence.model_validate(payload)

    @pytest.mark.parametrize("string_count", [0, 1, 3, 4, 5])
    def test_nested_string_count_mismatch(
        self,
        string_count,
    ):
        payload = column_payload()

        payload["text_evidence"][
            "string_count"
        ] = string_count

        with pytest.raises(
            ValidationError,
            match="string counts disagree",
        ):
            ColumnQualityEvidence.model_validate(payload)

    @pytest.mark.parametrize(
        "positive,negative",
        [(2, 0), (0, 2), (1, 1), (2, 2)],
    )
    def test_infinity_exceeds_float_count(
        self,
        positive,
        negative,
    ):
        payload = column_payload(
            positive=positive,
            negative=negative,
        )

        with pytest.raises(
            ValidationError,
            match="Infinity count exceeds",
        ):
            ColumnQualityEvidence.model_validate(payload)

    @pytest.mark.parametrize(
        "field,model,update",
        [
            (
                "type_evidence",
                ColumnTypeEvidence,
                {"integer_count": 999},
            ),
            (
                "text_evidence",
                TextQualityEvidence,
                {"string_count": 999},
            ),
            (
                "infinity_evidence",
                InfinityQualityEvidence,
                {"positive_infinity_count": 999},
            ),
        ],
    )
    def test_corrupted_nested_instance(
        self,
        field,
        model,
        update,
    ):
        payload = column_payload()

        nested = model.model_validate(payload[field])

        payload[field] = nested.model_copy(
            update=update
        )

        with pytest.raises(ValidationError):
            ColumnQualityEvidence.model_validate(
                payload,
                strict=True,
            )

    def test_valid_nested_model_instances(self):
        payload = column_payload()

        payload["type_evidence"] = (
            ColumnTypeEvidence.model_validate(
                payload["type_evidence"]
            )
        )

        payload["text_evidence"] = (
            TextQualityEvidence.model_validate(
                payload["text_evidence"]
            )
        )

        payload["infinity_evidence"] = (
            InfinityQualityEvidence.model_validate(
                payload["infinity_evidence"]
            )
        )

        result = ColumnQualityEvidence.model_validate(
            payload,
            strict=True,
        )

        assert result.non_missing_count == 5

    def test_nested_evidence_is_frozen(self):
        result = ColumnQualityEvidence(
            **column_payload()
        )

        for evidence in (
            result.type_evidence,
            result.text_evidence,
            result.infinity_evidence,
        ):
            with pytest.raises(ValidationError):
                evidence.row_count = 100


class TestInfinityDistinctConsistency:

    @pytest.mark.parametrize(
        "positive,negative,finite,distinct",
        [
            (2, 0, 0, 1),
            (0, 2, 0, 1),
            (2, 2, 0, 2),
            (2, 0, 1, 2),
            (0, 2, 1, 2),
            (2, 2, 1, 3),
            (1, 1, 2, 4),
            (2, 2, 1, None),
        ],
    )
    def test_valid_infinity_distinct_evidence(
        self,
        positive,
        negative,
        finite,
        distinct,
    ):
        non_missing = positive + negative + finite

        result = ColumnQualityEvidence(
            **column_payload(
                rows=non_missing + 1,
                missing=1,
                counts=(
                    0, 0, non_missing, 0, 0, 0, 0
                ),
                distinct=distinct,
                positive=positive,
                negative=negative,
            )
        )

        assert result.infinity_evidence.infinity_count == (
            positive + negative
        )

        assert result.distinct_non_missing_count == distinct

    @pytest.mark.parametrize(
        "positive,negative,finite,distinct",
        [
            (1, 1, 0, 1),
            (2, 0, 1, 1),
            (0, 2, 1, 1),
            (2, 2, 1, 1),
            (2, 2, 1, 2),
        ],
    )
    def test_impossible_infinity_distinct_count(
        self,
        positive,
        negative,
        finite,
        distinct,
    ):
        non_missing = positive + negative + finite

        payload = column_payload(
            rows=non_missing + 1,
            missing=1,
            counts=(
                0, 0, non_missing, 0, 0, 0, 0
            ),
            distinct=distinct,
            positive=positive,
            negative=negative,
        )

        with pytest.raises(
            ValidationError,
            match="Distinct count contradicts infinity",
        ):
            ColumnQualityEvidence.model_validate(payload)

    @pytest.mark.parametrize("rows", range(1, 7))
    def test_exhaustive_valid_infinity_partitions(
        self,
        rows,
    ):
        verified = 0

        for partition in partitions(rows, 4):
            missing, positive, negative, finite = partition

            non_missing = rows - missing

            # All finite values are assumed identical.
            distinct = (
                int(positive > 0)
                + int(negative > 0)
                + int(finite > 0)
            )

            result = ColumnQualityEvidence(
                **column_payload(
                    rows=rows,
                    missing=missing,
                    counts=(
                        0, 0, non_missing, 0, 0, 0, 0
                    ),
                    distinct=distinct,
                    positive=positive,
                    negative=negative,
                )
            )

            assert result.non_missing_count == non_missing

            assert result.is_constant == (
                distinct == 1
            )

            assert result.is_entirely_missing == (
                missing == rows
            )

            verified += 1

        assert verified == comb(rows + 3, 3)
