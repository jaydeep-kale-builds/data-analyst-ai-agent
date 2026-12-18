"""Permanent tests for duplicate data-quality evidence contracts."""

from itertools import product

import pandas as pd
import pytest

from pandas.testing import assert_frame_equal
from pydantic import ValidationError

from app.schemas.cleaning import RemoveDuplicatesOperation

from app.schemas.data_quality import (
    DuplicateCountEvidence,
    DuplicateQualityEvidence,
)

from app.tools.cleaning import (
    build_duplicate_masks,
    collect_duplicate_evidence,
    validate_duplicate_evidence,
    validate_duplicate_operation,
)


COUNT_FIELDS = (
    "total_rows",
    "duplicate_member_rows",
    "duplicate_excess_rows",
    "duplicate_groups",
    "unique_rows",
    "rows_with_missing_keys",
)

QUALITY_FIELDS = (
    "total_rows",
    "total_columns",
    "comparison_mode",
    "comparison_columns",
    "status",
    "counts",
    "unavailable_reason",
)

UNAVAILABLE_REASONS = (
    "empty_dataset",
    "invalid_column_structure",
    "invalid_comparison_columns",
    "unsupported_comparison_values",
    "verification_failed",
)


def count_payload(**overrides):
    payload = {
        "total_rows": 7,
        "duplicate_member_rows": 5,
        "duplicate_excess_rows": 3,
        "duplicate_groups": 2,
        "unique_rows": 2,
        "rows_with_missing_keys": 2,
    }

    payload.update(overrides)

    return payload


def quality_payload(**overrides):
    payload = {
        "total_rows": 7,
        "total_columns": 3,
        "comparison_mode": "exact",
        "comparison_columns": (
            "order_id",
            "product",
            "sales",
        ),
        "status": "available",
        "counts": DuplicateCountEvidence(
            **count_payload()
        ),
        "unavailable_reason": None,
    }

    payload.update(overrides)

    return payload


def integer_partitions(total, minimum=1):
    """Generate nondecreasing partitions of an integer."""

    if total == 0:
        yield ()
        return

    for first in range(minimum, total + 1):
        for remaining in integer_partitions(
            total - first,
            first,
        ):
            yield (first,) + remaining


def counts_from_partition(partition):
    """Derive counts from actual equivalence group sizes."""

    repeated = tuple(
        size
        for size in partition
        if size > 1
    )

    return (
        sum(repeated),
        sum(size - 1 for size in repeated),
        len(repeated),
        partition.count(1),
    )


class TestDuplicateSchemaConfiguration:

    @pytest.mark.parametrize(
        "model",
        (
            DuplicateCountEvidence,
            DuplicateQualityEvidence,
        ),
    )
    @pytest.mark.parametrize(
        "key, expected",
        (
            ("strict", True),
            ("frozen", True),
            ("extra", "forbid"),
            ("allow_inf_nan", False),
            ("revalidate_instances", "always"),
        ),
    )
    def test_configuration(self, model, key, expected):
        assert model.model_config[key] == expected

    @pytest.mark.parametrize(
        "model, fields",
        (
            (DuplicateCountEvidence, COUNT_FIELDS),
            (DuplicateQualityEvidence, QUALITY_FIELDS),
        ),
    )
    def test_exact_field_contract(self, model, fields):
        assert tuple(model.model_fields) == fields

    @pytest.mark.parametrize(
        "model, factory",
        (
            (DuplicateCountEvidence, count_payload),
            (DuplicateQualityEvidence, quality_payload),
        ),
    )
    def test_extra_fields_rejected(self, model, factory):
        payload = factory()
        payload["unexpected_field"] = 1

        with pytest.raises(ValidationError):
            model.model_validate(payload, strict=True)

    @pytest.mark.parametrize("field", COUNT_FIELDS)
    def test_required_count_fields(self, field):
        payload = count_payload()
        del payload[field]

        with pytest.raises(ValidationError):
            DuplicateCountEvidence(**payload)

    @pytest.mark.parametrize(
        "field",
        QUALITY_FIELDS[:5],
    )
    def test_required_quality_fields(self, field):
        payload = quality_payload()
        del payload[field]

        with pytest.raises(ValidationError):
            DuplicateQualityEvidence(**payload)


class TestDuplicateCountEvidence:

    def test_representative_counts(self):
        result = DuplicateCountEvidence(
            **count_payload()
        )

        assert result.has_duplicates is True
        assert result.distinct_row_groups == 4

        assert result.projected_keep_first_removed == 3
        assert result.projected_keep_last_removed == 3
        assert result.projected_keep_none_removed == 5

        assert result.projected_keep_first_retained == 4
        assert result.projected_keep_last_retained == 4
        assert result.projected_keep_none_retained == 2

        assert result.duplicate_member_percentage == 71.43
        assert result.duplicate_excess_percentage == 42.86

    @pytest.mark.parametrize("field", COUNT_FIELDS)
    @pytest.mark.parametrize(
        "value",
        (
            -1,
            True,
            False,
            1.0,
            "1",
            None,
            float("inf"),
            float("nan"),
        ),
    )
    def test_invalid_count_values(self, field, value):
        with pytest.raises(ValidationError):
            DuplicateCountEvidence(
                **count_payload(**{field: value})
            )

    @pytest.mark.parametrize(
        "overrides",
        (
            {"total_rows": 4},
            {"rows_with_missing_keys": 8},
            {"unique_rows": 3},
            {"duplicate_excess_rows": 4},
            {"duplicate_groups": 3},
            {
                "duplicate_member_rows": 0,
                "duplicate_excess_rows": 0,
                "duplicate_groups": 1,
                "unique_rows": 7,
            },
            {
                "duplicate_groups": 0,
                "duplicate_excess_rows": 5,
            },
            {
                "duplicate_member_rows": 1,
                "duplicate_excess_rows": 0,
                "duplicate_groups": 1,
                "unique_rows": 6,
            },
            {
                "duplicate_member_rows": 5,
                "duplicate_excess_rows": 2,
                "duplicate_groups": 3,
            },
            {
                "total_rows": 0,
                "duplicate_member_rows": 0,
                "duplicate_excess_rows": 0,
                "duplicate_groups": 0,
                "unique_rows": 0,
                "rows_with_missing_keys": 1,
            },
        ),
    )
    def test_inconsistent_counts(self, overrides):
        with pytest.raises(ValidationError):
            DuplicateCountEvidence(
                **count_payload(**overrides)
            )

    @pytest.mark.parametrize(
        "partition",
        (
            (),
            (1,),
            (1, 1, 1),
            (2,),
            (3,),
            (2, 2),
            (2, 3, 1, 1),
            (4, 4, 4),
            (1000,),
        ),
    )
    def test_group_projections(self, partition):
        members, excess, groups, unique = (
            counts_from_partition(partition)
        )

        total = sum(partition)

        result = DuplicateCountEvidence(
            total_rows=total,
            duplicate_member_rows=members,
            duplicate_excess_rows=excess,
            duplicate_groups=groups,
            unique_rows=unique,
            rows_with_missing_keys=0,
        )

        assert result.has_duplicates is bool(groups)

        assert result.distinct_row_groups == len(partition)

        assert (
            result.projected_keep_first_retained
            == len(partition)
        )

        assert (
            result.projected_keep_last_retained
            == len(partition)
        )

        assert (
            result.projected_keep_none_retained
            == partition.count(1)
        )

        assert (
            result.projected_keep_first_removed
            == total - len(partition)
        )

        assert (
            result.projected_keep_last_removed
            == total - len(partition)
        )

        assert (
            result.projected_keep_none_removed
            == total - partition.count(1)
        )

        expected_members = (
            round(100.0 * (members / total), 2)
            if total else 0.0
        )

        expected_excess = (
            round(100.0 * (excess / total), 2)
            if total else 0.0
        )

        assert (
            result.duplicate_member_percentage
            == expected_members
        )

        assert (
            result.duplicate_excess_percentage
            == expected_excess
        )

    @pytest.mark.parametrize("missing", range(8))
    def test_missing_key_count_independence(self, missing):
        result = DuplicateCountEvidence(
            **count_payload(
                rows_with_missing_keys=missing
            )
        )

        assert result.rows_with_missing_keys == missing
        assert result.duplicate_member_rows == 5
        assert result.duplicate_groups == 2

    def test_zero_rows(self):
        result = DuplicateCountEvidence(
            **dict.fromkeys(COUNT_FIELDS, 0)
        )

        assert result.has_duplicates is False
        assert result.distinct_row_groups == 0
        assert result.duplicate_member_percentage == 0.0
        assert result.duplicate_excess_percentage == 0.0

    def test_large_integer_counts(self):
        total = 10**18

        result = DuplicateCountEvidence(
            total_rows=total,
            duplicate_member_rows=total,
            duplicate_excess_rows=total - 1,
            duplicate_groups=1,
            unique_rows=0,
            rows_with_missing_keys=0,
        )

        assert result.projected_keep_first_retained == 1
        assert result.projected_keep_last_retained == 1
        assert result.projected_keep_none_retained == 0
        assert result.duplicate_member_percentage == 100.0

        # Rounded percentages are presentation values.
        assert result.duplicate_excess_percentage == 100.0

        # Exact integer counts must remain authoritative.
        assert result.duplicate_excess_rows == total - 1


class TestExhaustiveDuplicateCounts:

    @pytest.mark.parametrize("total", range(8))
    def test_all_small_count_configurations(self, total):
        feasible = {
            counts_from_partition(partition)
            for partition in integer_partitions(total)
        }

        accepted = set()
        rejected = 0
        checked = 0

        for members, excess, groups, unique in product(
            range(total + 1),
            repeat=4,
        ):
            candidate = (
                members,
                excess,
                groups,
                unique,
            )

            payload = {
                "total_rows": total,
                "duplicate_member_rows": members,
                "duplicate_excess_rows": excess,
                "duplicate_groups": groups,
                "unique_rows": unique,
                "rows_with_missing_keys": 0,
            }

            checked += 1

            if candidate in feasible:
                result = DuplicateCountEvidence(**payload)

                assert result.model_dump() == payload

                accepted.add(candidate)

            else:
                with pytest.raises(ValidationError):
                    DuplicateCountEvidence(**payload)

                rejected += 1

        assert accepted == feasible

        assert checked == (total + 1)**4

        assert len(accepted) + rejected == checked

    @pytest.mark.parametrize("total", range(13))
    def test_all_realizable_group_partitions(self, total):
        partitions = tuple(integer_partitions(total))

        assert partitions

        for partition in partitions:
            assert sum(partition) == total

            members, excess, groups, unique = (
                counts_from_partition(partition)
            )

            for missing in range(total + 1):
                result = DuplicateCountEvidence(
                    total_rows=total,
                    duplicate_member_rows=members,
                    duplicate_excess_rows=excess,
                    duplicate_groups=groups,
                    unique_rows=unique,
                    rows_with_missing_keys=missing,
                )

                assert (
                    result.distinct_row_groups
                    == len(partition)
                )

                assert (
                    result.projected_keep_first_retained
                    == len(partition)
                )

                assert (
                    result.projected_keep_last_retained
                    == len(partition)
                )

                assert (
                    result.projected_keep_none_retained
                    == partition.count(1)
                )


class TestDuplicateQualityEvidence:

    @pytest.mark.parametrize(
        "mode, columns",
        (
            (
                "exact",
                ("order_id", "product", "sales"),
            ),
            (
                "exact",
                ("sales", "product", "order_id"),
            ),
            ("subset", ("order_id",)),
            ("subset", ("sales", "product")),
        ),
    )
    def test_available_comparisons(self, mode, columns):
        result = DuplicateQualityEvidence(
            **quality_payload(
                comparison_mode=mode,
                comparison_columns=columns,
            )
        )

        assert result.is_available is True
        assert result.has_duplicates is True

        assert result.has_exact_comparison is (
            mode == "exact"
        )

        assert result.comparison_columns == columns

    def test_available_without_duplicates(self):
        counts = DuplicateCountEvidence(
            total_rows=7,
            duplicate_member_rows=0,
            duplicate_excess_rows=0,
            duplicate_groups=0,
            unique_rows=7,
            rows_with_missing_keys=2,
        )

        result = DuplicateQualityEvidence(
            **quality_payload(counts=counts)
        )

        assert result.is_available is True
        assert result.has_duplicates is False
        assert result.has_exact_comparison is True

    @pytest.mark.parametrize(
        "mode",
        ("exact", "subset"),
    )
    @pytest.mark.parametrize(
        "reason",
        UNAVAILABLE_REASONS,
    )
    def test_unavailable_reasons(self, mode, reason):
        rows = 0 if reason == "empty_dataset" else 7

        result = DuplicateQualityEvidence(
            total_rows=rows,
            total_columns=3,
            comparison_mode=mode,
            comparison_columns=(),
            status="unavailable",
            unavailable_reason=reason,
        )

        assert result.counts is None
        assert result.is_available is False
        assert result.has_duplicates is None
        assert result.has_exact_comparison is False

    @pytest.mark.parametrize(
        "rows, columns",
        ((0, 0), (0, 3), (7, 0)),
    )
    def test_empty_dimensions(self, rows, columns):
        result = DuplicateQualityEvidence(
            total_rows=rows,
            total_columns=columns,
            comparison_mode="exact",
            comparison_columns=(),
            status="unavailable",
            unavailable_reason="empty_dataset",
        )

        assert result.has_duplicates is None

    @pytest.mark.parametrize(
        "overrides",
        (
            {"total_rows": -1},
            {"total_columns": -1},
            {"total_rows": True},
            {"total_columns": False},
            {"total_rows": 7.0},
            {"total_columns": "3"},
            {"total_rows": 0},
            {"total_columns": 0},
            {"total_rows": 8},
            {"comparison_mode": "partial"},
            {"comparison_mode": None},
            {"status": "unknown"},
            {"status": None},
            {"comparison_columns": ()},
            {"comparison_columns": ("order_id",)},
            {
                "comparison_columns": (
                    "order_id",
                    "product",
                    "sales",
                    "extra",
                ),
            },
            {
                "comparison_columns": (
                    "order_id",
                    "order_id",
                    "sales",
                ),
            },
            {
                "comparison_columns": (
                    "order_id",
                    "",
                    "sales",
                ),
            },
            {
                "comparison_columns": (
                    "order_id",
                    " \t\n",
                    "sales",
                ),
            },
            {
                "comparison_columns": (
                    "order_id",
                    123,
                    "sales",
                ),
            },
            {
                "comparison_columns": [
                    "order_id",
                    "product",
                    "sales",
                ],
            },
            {"comparison_columns": "order_id"},
            {"comparison_columns": None},
            {"comparison_mode": "subset"},
            {"counts": None},
            {"counts": 5},
            {"unavailable_reason": "verification_failed"},
            {"unavailable_reason": "unknown_reason"},
            {"status": "unavailable"},
        ),
    )
    def test_invalid_available_evidence(self, overrides):
        with pytest.raises(ValidationError):
            DuplicateQualityEvidence(
                **quality_payload(**overrides)
            )

    @pytest.mark.parametrize(
        "overrides",
        (
            {"unavailable_reason": None},
            {"unavailable_reason": "unknown"},
            {"unavailable_reason": "empty_dataset"},
            {"total_rows": 0},
            {"total_columns": 0},
            {"comparison_columns": ("",)},
            {"comparison_columns": ("a", "a")},
            {
                "comparison_columns": (
                    "a", "b", "c", "d",
                ),
            },
            {
                "counts": DuplicateCountEvidence(
                    **count_payload()
                ),
            },
        ),
    )
    def test_invalid_unavailable_evidence(self, overrides):
        payload = quality_payload(
            status="unavailable",
            counts=None,
            comparison_columns=(),
            unavailable_reason="verification_failed",
        )

        payload.update(overrides)

        with pytest.raises(ValidationError):
            DuplicateQualityEvidence(**payload)

    @pytest.mark.parametrize(
        "mode",
        ("exact", "subset"),
    )
    @pytest.mark.parametrize("total_columns", range(1, 6))
    def test_exhaustive_comparison_cardinality(
        self,
        mode,
        total_columns,
    ):
        for selected in range(total_columns + 2):
            columns = tuple(
                f"column_{i}"
                for i in range(selected)
            )

            payload = quality_payload(
                total_columns=total_columns,
                comparison_mode=mode,
                comparison_columns=columns,
            )

            valid = (
                selected == total_columns
                if mode == "exact"
                else 0 < selected < total_columns
            )

            if valid:
                result = DuplicateQualityEvidence(
                    **payload
                )

                assert result.is_available is True

            else:
                with pytest.raises(ValidationError):
                    DuplicateQualityEvidence(**payload)


class TestDuplicateSerialization:

    @pytest.mark.parametrize(
        "model, factory",
        (
            (DuplicateCountEvidence, count_payload),
            (DuplicateQualityEvidence, quality_payload),
        ),
    )
    def test_python_round_trip(self, model, factory):
        original = model(**factory())

        restored = model.model_validate(
            original.model_dump(),
            strict=True,
        )

        assert restored == original

    @pytest.mark.parametrize(
        "model, factory",
        (
            (DuplicateCountEvidence, count_payload),
            (DuplicateQualityEvidence, quality_payload),
        ),
    )
    def test_json_round_trip(self, model, factory):
        original = model(**factory())

        restored = model.model_validate_json(
            original.model_dump_json(),
            strict=True,
        )

        assert restored == original

    @pytest.mark.parametrize(
        "reason",
        UNAVAILABLE_REASONS,
    )
    def test_unavailable_json_round_trip(self, reason):
        original = DuplicateQualityEvidence(
            total_rows=(
                0 if reason == "empty_dataset" else 7
            ),
            total_columns=3,
            comparison_mode="exact",
            comparison_columns=(),
            status="unavailable",
            unavailable_reason=reason,
        )

        restored = (
            DuplicateQualityEvidence.model_validate_json(
                original.model_dump_json(),
                strict=True,
            )
        )

        assert restored == original
        assert restored.has_duplicates is None

    @pytest.mark.parametrize(
        "model, factory",
        (
            (DuplicateCountEvidence, count_payload),
            (DuplicateQualityEvidence, quality_payload),
        ),
    )
    def test_only_declared_fields_serialized(
        self,
        model,
        factory,
    ):
        result = model(**factory())

        assert set(result.model_dump()) == set(
            model.model_fields
        )

    @pytest.mark.parametrize(
        "model, factory",
        (
            (DuplicateCountEvidence, count_payload),
            (DuplicateQualityEvidence, quality_payload),
        ),
    )
    def test_frozen_models(self, model, factory):
        result = model(**factory())

        with pytest.raises(ValidationError):
            result.total_rows = 100

    def test_nested_counts_are_frozen(self):
        result = DuplicateQualityEvidence(
            **quality_payload()
        )

        with pytest.raises(ValidationError):
            result.counts.duplicate_groups = 99

    def test_corrupted_constructed_counts_rejected(self):
        corrupted = DuplicateCountEvidence.model_construct(
            **count_payload(duplicate_groups=99)
        )

        with pytest.raises(ValidationError):
            DuplicateCountEvidence.model_validate(
                corrupted,
                strict=True,
            )

    def test_corrupted_nested_counts_rejected(self):
        corrupted = DuplicateCountEvidence.model_construct(
            **count_payload(duplicate_groups=99)
        )

        with pytest.raises(ValidationError):
            DuplicateQualityEvidence(
                **quality_payload(counts=corrupted)
            )

    def test_unvalidated_count_copy_rejected(self):
        original = DuplicateCountEvidence(
            **count_payload()
        )

        corrupted = original.model_copy(
            update={"unique_rows": 100}
        )

        with pytest.raises(ValidationError):
            DuplicateCountEvidence.model_validate(
                corrupted,
                strict=True,
            )

    def test_unvalidated_quality_copy_rejected(self):
        original = DuplicateQualityEvidence(
            **quality_payload()
        )

        corrupted = original.model_copy(
            update={"total_rows": 100}
        )

        with pytest.raises(ValidationError):
            DuplicateQualityEvidence.model_validate(
                corrupted,
                strict=True,
            )

    def test_invalid_nested_dictionary_rejected(self):
        with pytest.raises(ValidationError):
            DuplicateQualityEvidence(
                **quality_payload(
                    counts=count_payload(
                        duplicate_groups=99
                    )
                )
            )


class TestDuplicateEngineCompatibility:

    @pytest.mark.parametrize(
        "keep",
        ("first", "last", "none"),
    )
    @pytest.mark.parametrize(
        "subset",
        (None, ("order_id",)),
    )
    def test_verified_engine_evidence(self, keep, subset):
        frame = pd.DataFrame({
            "order_id": pd.array(
                [101, 101, 101, 102, 102, 103, None],
                dtype="Int64",
            ),
            "product": [
                "Laptop",
                "Laptop",
                "Laptop",
                "Mouse",
                "Mouse",
                "Keyboard",
                "Monitor",
            ],
            "sales": [
                50000,
                50000,
                50000,
                800,
                800,
                1500,
                12000,
            ],
        })

        # Duplicate index labels must not be treated
        # as duplicate record evidence.
        frame.index = [0, 0, 1, 1, 2, 2, 3]

        original = frame.copy(deep=True)

        operation = RemoveDuplicatesOperation(
            operation="remove_duplicates",
            subset=subset,
            keep=keep,
        )

        columns, pandas_keep = (
            validate_duplicate_operation(
                frame,
                operation,
            )
        )

        excess, members, removal = (
            build_duplicate_masks(
                frame,
                columns,
                pandas_keep,
            )
        )

        evidence = collect_duplicate_evidence(
            frame,
            columns,
            keep,
            excess,
            members,
            removal,
        )

        validate_duplicate_evidence(
            frame,
            operation,
            evidence,
        )

        counts = DuplicateCountEvidence(
            total_rows=evidence["rows_before"],
            duplicate_member_rows=(
                evidence["duplicate_member_rows"]
            ),
            duplicate_excess_rows=(
                evidence["duplicate_excess_rows"]
            ),
            duplicate_groups=evidence["duplicate_groups"],
            unique_rows=evidence["unique_rows"],
            rows_with_missing_keys=(
                evidence["rows_with_missing_keys"]
            ),
        )

        result = DuplicateQualityEvidence(
            total_rows=len(frame),
            total_columns=len(frame.columns),
            comparison_mode=(
                "exact" if subset is None else "subset"
            ),
            comparison_columns=tuple(columns),
            status="available",
            counts=counts,
        )

        assert result.has_duplicates is True

        assert counts.duplicate_member_rows == 5
        assert counts.duplicate_excess_rows == 3
        assert counts.duplicate_groups == 2
        assert counts.unique_rows == 2
        assert counts.rows_with_missing_keys == 1

        projected_removed = getattr(
            counts,
            f"projected_keep_{keep}_removed",
        )

        projected_retained = getattr(
            counts,
            f"projected_keep_{keep}_retained",
        )

        assert projected_removed == evidence["rows_removed"]
        assert projected_retained == evidence["rows_after"]

        assert_frame_equal(
            frame,
            original,
            check_exact=True,
        )

    def test_subset_is_not_exact_duplicate_evidence(self):
        frame = pd.DataFrame({
            "customer_id": [101, 101, 102],
            "transaction_id": [1, 2, 3],
            "sales": [100, 200, 300],
        })

        original = frame.copy(deep=True)

        for subset, expected_members in (
            (None, 0),
            (("customer_id",), 2),
        ):
            operation = RemoveDuplicatesOperation(
                operation="remove_duplicates",
                subset=subset,
                keep="first",
            )

            columns, keep = validate_duplicate_operation(
                frame,
                operation,
            )

            masks = build_duplicate_masks(
                frame,
                columns,
                keep,
            )

            evidence = collect_duplicate_evidence(
                frame,
                columns,
                operation.keep,
                *masks,
            )

            validate_duplicate_evidence(
                frame,
                operation,
                evidence,
            )

            counts = DuplicateCountEvidence(
                total_rows=evidence["rows_before"],
                duplicate_member_rows=(
                    evidence["duplicate_member_rows"]
                ),
                duplicate_excess_rows=(
                    evidence["duplicate_excess_rows"]
                ),
                duplicate_groups=(
                    evidence["duplicate_groups"]
                ),
                unique_rows=evidence["unique_rows"],
                rows_with_missing_keys=(
                    evidence["rows_with_missing_keys"]
                ),
            )

            result = DuplicateQualityEvidence(
                total_rows=len(frame),
                total_columns=len(frame.columns),
                comparison_mode=(
                    "exact" if subset is None else "subset"
                ),
                comparison_columns=tuple(columns),
                status="available",
                counts=counts,
            )

            assert (
                result.counts.duplicate_member_rows
                == expected_members
            )

            assert result.has_exact_comparison is (
                subset is None
            )

        assert_frame_equal(
            frame,
            original,
            check_exact=True,
        )
