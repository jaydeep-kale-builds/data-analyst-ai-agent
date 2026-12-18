"""Permanent structural and normalization evidence tests."""

from itertools import combinations, product

import pytest

from pydantic import ValidationError

from app.schemas.data_quality import (
    ColumnNormalizationEvidence,
    NormalizationQualityEvidence,
    StructuralQualityEvidence,
)


POSITION_FIELDS = (
    "non_string_column_positions",
    "blank_column_positions",
    "duplicate_column_positions",
)

COUNT_FIELDS = (
    "rows",
    "columns",
    "duplicate_index_member_rows",
    "duplicate_index_excess_rows",
    "column_index_levels",
    "row_index_levels",
)

STATUSES = (
    "unchanged",
    "changed",
    "non_string",
    "blank",
    "unusable",
)


def structure_payload(**updates):
    return {
        "rows": 6,
        "columns": 4,
        "duplicate_index_member_rows": 0,
        "duplicate_index_excess_rows": 0,
        "column_index_levels": 1,
        "row_index_levels": 1,
        **updates,
    }


def candidate(
    position=0,
    original="Sales Amount",
    normalized="sales_amount",
    status="changed",
):
    return ColumnNormalizationEvidence(
        position=position,
        original_name=original,
        normalized_name=normalized,
        status=status,
    )


def candidate_for_status(position, status):
    if status == "unchanged":
        return candidate(
            position,
            f"column_{position}",
            f"column_{position}",
            status,
        )

    if status == "changed":
        return candidate(
            position,
            f"Column {position}",
            f"column_{position}",
            status,
        )

    if status == "non_string":
        return candidate(position, None, None, status)

    if status == "blank":
        return candidate(position, "   ", None, status)

    if status == "unusable":
        return candidate(position, "!!!", None, status)

    raise AssertionError("Unexpected test status.")


def aggregate_payload():
    return {
        "columns": 2,
        "candidates": (
            candidate(),
            candidate(1, "region", "region", "unchanged"),
        ),
    }


def candidate_payload():
    return {
        "position": 0,
        "original_name": "Sales Amount",
        "normalized_name": "sales_amount",
        "status": "changed",
    }


MODELS = (
    (StructuralQualityEvidence, structure_payload),
    (ColumnNormalizationEvidence, candidate_payload),
    (NormalizationQualityEvidence, aggregate_payload),
)


class TestStructuralSchemaConfiguration:

    @pytest.mark.parametrize("model,factory", MODELS)
    def test_strict_configuration(self, model, factory):
        config = model.model_config

        assert config["strict"] is True
        assert config["frozen"] is True
        assert config["extra"] == "forbid"
        assert config["allow_inf_nan"] is False
        assert config["revalidate_instances"] == "always"

    @pytest.mark.parametrize("model,factory", MODELS)
    def test_serialization_round_trip(self, model, factory):
        original = model.model_validate(
            factory(),
            strict=True,
        )

        assert model.model_validate(
            original.model_dump(),
            strict=True,
        ) == original

        assert model.model_validate_json(
            original.model_dump_json(),
            strict=True,
        ) == original

    @pytest.mark.parametrize("model,factory", MODELS)
    def test_extra_fields_rejected(self, model, factory):
        payload = factory()
        payload["unexpected"] = True

        with pytest.raises(ValidationError):
            model.model_validate(payload, strict=True)

    @pytest.mark.parametrize("model,factory", MODELS)
    def test_frozen_instances(self, model, factory):
        instance = model.model_validate(factory())
        field = next(iter(model.model_fields))

        with pytest.raises(ValidationError):
            setattr(instance, field, 999)

    @pytest.mark.parametrize("model,factory", MODELS)
    def test_corrupted_instance_revalidation(
        self,
        model,
        factory,
    ):
        instance = model.model_validate(factory())
        field = next(iter(model.model_fields))

        corrupted = instance.model_copy(
            update={field: -1}
        )

        with pytest.raises(ValidationError):
            model.model_validate(corrupted, strict=True)


class TestStructuralDimensions:

    @pytest.mark.parametrize(
        "rows,columns,empty,supported",
        [
            (0, 0, True, False),
            (0, 4, True, False),
            (6, 0, True, False),
            (1, 1, False, True),
            (6, 4, False, True),
        ],
    )
    def test_dimension_properties(
        self,
        rows,
        columns,
        empty,
        supported,
    ):
        result = StructuralQualityEvidence(
            **structure_payload(
                rows=rows,
                columns=columns,
            )
        )

        assert result.has_empty_dimensions is empty

        assert result.has_supported_column_structure is (
            supported
        )

        assert result.has_invalid_column_labels is False
        assert result.has_duplicate_index is False
        assert result.duplicate_index_groups == 0

    @pytest.mark.parametrize("field", COUNT_FIELDS)
    @pytest.mark.parametrize(
        "invalid",
        [-1, True, False, "1", 1.0, None],
    )
    def test_invalid_dimension_or_count(
        self,
        field,
        invalid,
    ):
        payload = structure_payload(
            **{field: invalid}
        )

        with pytest.raises(ValidationError):
            StructuralQualityEvidence.model_validate(
                payload,
                strict=True,
            )

    @pytest.mark.parametrize(
        "field",
        ["row_index_levels", "column_index_levels"],
    )
    def test_zero_index_levels_rejected(self, field):
        with pytest.raises(ValidationError):
            StructuralQualityEvidence(
                **structure_payload(**{field: 0})
            )

    @pytest.mark.parametrize("field", COUNT_FIELDS)
    def test_required_fields(self, field):
        payload = structure_payload()
        del payload[field]

        with pytest.raises(ValidationError):
            StructuralQualityEvidence.model_validate(
                payload
            )

    @pytest.mark.parametrize(
        "row_levels,column_levels,supported",
        [
            (1, 1, True),
            (2, 1, True),
            (3, 1, True),
            (1, 2, False),
            (2, 2, False),
            (3, 3, False),
        ],
    )
    def test_index_level_properties(
        self,
        row_levels,
        column_levels,
        supported,
    ):
        result = StructuralQualityEvidence(
            **structure_payload(
                row_index_levels=row_levels,
                column_index_levels=column_levels,
            )
        )

        assert result.has_invalid_column_labels == (
            column_levels != 1
        )

        assert result.has_supported_column_structure is (
            supported
        )


class TestStructuralColumnPositions:

    @pytest.mark.parametrize("field", POSITION_FIELDS)
    @pytest.mark.parametrize(
        "positions",
        [
            (-1, 0),
            (0, 4),
            (0, 0),
            (2, 1),
            (True, 2),
            (0.0, 2),
            ("0", 2),
            [0, 2],
            None,
        ],
    )
    def test_invalid_positions(
        self,
        field,
        positions,
    ):
        with pytest.raises(ValidationError):
            StructuralQualityEvidence(
                **structure_payload(
                    **{field: positions}
                )
            )

    @pytest.mark.parametrize("field", POSITION_FIELDS)
    def test_valid_position_evidence(self, field):
        result = StructuralQualityEvidence(
            **structure_payload(
                **{field: (0, 2)}
            )
        )

        assert getattr(result, field) == (0, 2)
        assert result.has_invalid_column_labels is True
        assert result.has_supported_column_structure is False

    def test_default_position_tuples(self):
        result = StructuralQualityEvidence(
            **structure_payload()
        )

        for field in POSITION_FIELDS:
            assert getattr(result, field) == ()

    def test_single_duplicate_position_rejected(self):
        with pytest.raises(
            ValidationError,
            match="requires multiple positions",
        ):
            StructuralQualityEvidence(
                **structure_payload(
                    duplicate_column_positions=(1,)
                )
            )

    def test_non_string_and_blank_overlap_rejected(self):
        with pytest.raises(
            ValidationError,
            match="must be disjoint",
        ):
            StructuralQualityEvidence(
                **structure_payload(
                    non_string_column_positions=(0, 1),
                    blank_column_positions=(1, 2),
                )
            )

    def test_duplicate_membership_can_overlap_label_issues(self):
        result = StructuralQualityEvidence(
            **structure_payload(
                non_string_column_positions=(0, 1),
                blank_column_positions=(2, 3),
                duplicate_column_positions=(0, 1, 2, 3),
            )
        )

        assert result.has_invalid_column_labels is True

    def test_zero_columns_cannot_have_positions(self):
        with pytest.raises(
            ValidationError,
            match="outside dataset dimensions",
        ):
            StructuralQualityEvidence(
                **structure_payload(
                    columns=0,
                    blank_column_positions=(0,),
                )
            )

    def test_exhaustive_position_combinations(self):
        subsets = tuple(
            subset
            for size in range(4)
            for subset in combinations(range(3), size)
        )

        verified = 0

        for non_string, blank, duplicate in product(
            subsets,
            repeat=3,
        ):
            payload = structure_payload(
                columns=3,
                non_string_column_positions=non_string,
                blank_column_positions=blank,
                duplicate_column_positions=duplicate,
            )

            valid = (
                set(non_string).isdisjoint(blank)
                and len(duplicate) != 1
            )

            if valid:
                result = StructuralQualityEvidence(
                    **payload
                )

                invalid_labels = bool(
                    non_string or blank or duplicate
                )

                assert result.has_invalid_column_labels == (
                    invalid_labels
                )

                assert result.has_supported_column_structure == (
                    not invalid_labels
                )

            else:
                with pytest.raises(ValidationError):
                    StructuralQualityEvidence(**payload)

            verified += 1

        assert verified == 512


class TestDuplicateIndexEvidence:

    @pytest.mark.parametrize(
        "rows,members,excess,groups",
        [
            (0, 0, 0, 0),
            (6, 0, 0, 0),
            (6, 2, 1, 1),
            (6, 3, 2, 1),
            (6, 4, 2, 2),
            (6, 5, 3, 2),
            (6, 6, 3, 3),
            (6, 6, 5, 1),
        ],
    )
    def test_valid_duplicate_index_counts(
        self,
        rows,
        members,
        excess,
        groups,
    ):
        result = StructuralQualityEvidence(
            **structure_payload(
                rows=rows,
                duplicate_index_member_rows=members,
                duplicate_index_excess_rows=excess,
            )
        )

        assert result.duplicate_index_groups == groups

        assert result.has_duplicate_index == (
            members > 0
        )

        assert result.has_supported_column_structure == (
            rows > 0
        )

    @pytest.mark.parametrize(
        "members,excess",
        [
            (0, 1),
            (1, 0),
            (1, 1),
            (2, 0),
            (2, 2),
            (2, 3),
            (3, 1),
            (6, 2),
            (7, 4),
        ],
    )
    def test_invalid_duplicate_index_counts(
        self,
        members,
        excess,
    ):
        with pytest.raises(ValidationError):
            StructuralQualityEvidence(
                **structure_payload(
                    duplicate_index_member_rows=members,
                    duplicate_index_excess_rows=excess,
                )
            )

    @pytest.mark.parametrize("rows", range(9))
    def test_exhaustive_duplicate_index_counts(self, rows):
        verified = 0

        # Independently enumerate feasible group sizes.
        feasible = {(0, 0)}

        for group_count in range(1, rows // 2 + 1):
            for sizes in combinations_with_replacement_local(
                range(2, rows + 1),
                group_count,
            ):
                members = sum(sizes)

                if members <= rows:
                    feasible.add(
                        (members, members - group_count)
                    )

        for members, excess in product(
            range(rows + 1),
            repeat=2,
        ):
            payload = structure_payload(
                rows=rows,
                duplicate_index_member_rows=members,
                duplicate_index_excess_rows=excess,
            )

            if (members, excess) in feasible:
                result = StructuralQualityEvidence(
                    **payload
                )

                assert result.duplicate_index_groups == (
                    members - excess
                )

                assert result.has_duplicate_index == (
                    members > 0
                )

            else:
                with pytest.raises(ValidationError):
                    StructuralQualityEvidence(**payload)

            verified += 1

        assert verified == (rows + 1) ** 2


def combinations_with_replacement_local(values, size):
    from itertools import combinations_with_replacement

    return combinations_with_replacement(values, size)


class TestColumnNormalizationEvidence:

    @pytest.mark.parametrize(
        "status,original,normalized",
        [
            ("unchanged", "sales", "sales"),
            ("changed", "Sales", "sales"),
            ("changed", "Order ID", "order_id"),
            ("non_string", None, None),
            ("blank", "", None),
            ("blank", "   ", None),
            ("blank", "\t\n", None),
            ("unusable", "!!!", None),
        ],
    )
    def test_valid_candidate_statuses(
        self,
        status,
        original,
        normalized,
    ):
        result = candidate(
            0,
            original,
            normalized,
            status,
        )

        assert result.position == 0
        assert result.original_name == original
        assert result.normalized_name == normalized
        assert result.status == status

    @pytest.mark.parametrize(
        "status,original,normalized",
        [
            ("non_string", "123", None),
            ("non_string", None, "123"),
            ("non_string", "123", "123"),
            ("blank", None, None),
            ("blank", "sales", None),
            ("blank", " ", "sales"),
            ("unusable", None, None),
            ("unusable", " ", None),
            ("unusable", "!!!", "sales"),
            ("changed", None, "sales"),
            ("changed", " ", "sales"),
            ("changed", "Sales", None),
            ("changed", "Sales", ""),
            ("changed", "Sales", " "),
            ("changed", "sales", "sales"),
            ("unchanged", "Sales", "sales"),
            ("unchanged", "sales", None),
            ("unchanged", "sales", ""),
            ("unknown", "sales", "sales"),
        ],
    )
    def test_invalid_candidate_statuses(
        self,
        status,
        original,
        normalized,
    ):
        with pytest.raises(ValidationError):
            candidate(
                0,
                original,
                normalized,
                status,
            )

    @pytest.mark.parametrize(
        "position",
        [-1, True, False, "0", 0.0, None],
    )
    def test_invalid_position(self, position):
        with pytest.raises(ValidationError):
            candidate(position=position)

    @pytest.mark.parametrize(
        "field,value",
        [
            ("original_name", 100),
            ("original_name", True),
            ("normalized_name", 100),
            ("normalized_name", False),
            ("status", None),
            ("status", 1),
        ],
    )
    def test_invalid_candidate_field_types(
        self,
        field,
        value,
    ):
        payload = candidate_payload()
        payload[field] = value

        with pytest.raises(ValidationError):
            ColumnNormalizationEvidence.model_validate(
                payload,
                strict=True,
            )

    @pytest.mark.parametrize(
        "field",
        ["position", "status"],
    )
    def test_required_candidate_fields(self, field):
        payload = candidate_payload()
        del payload[field]

        with pytest.raises(ValidationError):
            ColumnNormalizationEvidence.model_validate(
                payload
            )

    def test_non_string_defaults_hide_raw_label(self):
        result = ColumnNormalizationEvidence(
            position=0,
            status="non_string",
        )

        assert result.original_name is None
        assert result.normalized_name is None


class TestNormalizationAggregate:

    def test_empty_evidence(self):
        result = NormalizationQualityEvidence(
            columns=0,
            candidates=(),
        )

        assert result.changed_columns == 0
        assert result.unchanged_columns == 0
        assert result.invalid_columns == 0
        assert result.collision_member_columns == 0
        assert result.has_collisions is False
        assert result.has_valid_candidates is False
        assert result.has_normalization_changes is False

    def test_valid_unique_candidates(self):
        result = NormalizationQualityEvidence(
            **aggregate_payload()
        )

        assert result.changed_columns == 1
        assert result.unchanged_columns == 1
        assert result.invalid_columns == 0
        assert result.has_collisions is False
        assert result.collision_member_columns == 0
        assert result.has_valid_candidates is True
        assert result.has_normalization_changes is True

    def test_all_unchanged_candidates(self):
        result = NormalizationQualityEvidence(
            columns=1,
            candidates=(
                candidate(0, "sales", "sales", "unchanged"),
            ),
        )

        assert result.has_valid_candidates is True
        assert result.has_normalization_changes is False

    @pytest.mark.parametrize(
        "columns",
        [-1, True, False, "2", 2.0, None],
    )
    def test_invalid_column_count(self, columns):
        payload = aggregate_payload()
        payload["columns"] = columns

        with pytest.raises(ValidationError):
            NormalizationQualityEvidence.model_validate(
                payload,
                strict=True,
            )

    @pytest.mark.parametrize("field", ["columns", "candidates"])
    def test_required_aggregate_fields(self, field):
        payload = aggregate_payload()
        del payload[field]

        with pytest.raises(ValidationError):
            NormalizationQualityEvidence.model_validate(
                payload
            )

    @pytest.mark.parametrize("columns", [0, 1, 3, 4])
    def test_incomplete_candidate_coverage(self, columns):
        payload = aggregate_payload()
        payload["columns"] = columns

        with pytest.raises(
            ValidationError,
            match="cover every column",
        ):
            NormalizationQualityEvidence.model_validate(
                payload
            )

    @pytest.mark.parametrize(
        "positions",
        [(0, 0), (1, 0), (0, 2), (1, 2)],
    )
    def test_invalid_candidate_order(self, positions):
        candidates = tuple(
            candidate_for_status(position, "changed")
            for position in positions
        )

        with pytest.raises(
            ValidationError,
            match="cover columns in order",
        ):
            NormalizationQualityEvidence(
                columns=2,
                candidates=candidates,
            )

    def test_python_list_candidates_rejected(self):
        payload = aggregate_payload()
        payload["candidates"] = list(payload["candidates"])

        with pytest.raises(ValidationError):
            NormalizationQualityEvidence.model_validate(
                payload,
                strict=True,
            )

    def test_corrupted_nested_candidate_rejected(self):
        corrupted = candidate().model_copy(
            update={"normalized_name": None}
        )

        with pytest.raises(ValidationError):
            NormalizationQualityEvidence(
                columns=1,
                candidates=(corrupted,),
            )

    def test_nested_candidate_is_frozen(self):
        result = NormalizationQualityEvidence(
            **aggregate_payload()
        )

        with pytest.raises(ValidationError):
            result.candidates[0].position = 100

    @pytest.mark.parametrize("columns", range(5))
    def test_exhaustive_status_combinations(self, columns):
        verified = 0

        for statuses in product(
            STATUSES,
            repeat=columns,
        ):
            candidates = tuple(
                candidate_for_status(position, status)
                for position, status in enumerate(statuses)
            )

            result = NormalizationQualityEvidence(
                columns=columns,
                candidates=candidates,
            )

            changed = statuses.count("changed")
            unchanged = statuses.count("unchanged")
            invalid = columns - changed - unchanged

            assert result.changed_columns == changed
            assert result.unchanged_columns == unchanged
            assert result.invalid_columns == invalid

            assert result.has_valid_candidates == (
                columns > 0 and invalid == 0
            )

            assert result.has_normalization_changes == (
                changed > 0
            )

            assert result.has_collisions is False
            assert result.collision_member_columns == 0

            verified += 1

        assert verified == 5 ** columns


class TestNormalizationCollisions:

    @staticmethod
    def collision_candidates():
        return (
            candidate(0, "Order ID", "order_id"),
            candidate(1, "order_id", "order_id", "unchanged"),
            candidate(2, "Sales Amount", "sales_amount"),
            candidate(
                3,
                "sales_amount",
                "sales_amount",
                "unchanged",
            ),
            candidate(4, "Region", "region"),
        )

    def test_multiple_collision_groups(self):
        result = NormalizationQualityEvidence(
            columns=5,
            candidates=self.collision_candidates(),
            collision_names=("order_id", "sales_amount"),
        )

        assert result.has_collisions is True
        assert result.collision_member_columns == 4
        assert result.changed_columns == 3
        assert result.unchanged_columns == 2
        assert result.invalid_columns == 0
        assert result.has_valid_candidates is False

    @pytest.mark.parametrize(
        "collision_names",
        [
            (),
            ("order_id",),
            ("sales_amount",),
            ("sales_amount", "order_id"),
            ("order_id", "order_id", "sales_amount"),
            ("order_id", "region", "sales_amount"),
            ("unknown",),
        ],
    )
    def test_incorrect_collision_evidence(
        self,
        collision_names,
    ):
        with pytest.raises(
            ValidationError,
            match="collision evidence is inconsistent",
        ):
            NormalizationQualityEvidence(
                columns=5,
                candidates=self.collision_candidates(),
                collision_names=collision_names,
            )

    def test_collision_names_require_tuple(self):
        with pytest.raises(ValidationError):
            NormalizationQualityEvidence(
                columns=5,
                candidates=self.collision_candidates(),
                collision_names=["order_id", "sales_amount"],
            )

    def test_invalid_candidates_do_not_collide_on_none(self):
        result = NormalizationQualityEvidence(
            columns=3,
            candidates=(
                candidate(0, None, None, "non_string"),
                candidate(1, " ", None, "blank"),
                candidate(2, "!!!", None, "unusable"),
            ),
        )

        assert result.invalid_columns == 3
        assert result.has_collisions is False
        assert result.collision_member_columns == 0
        assert result.has_valid_candidates is False

    def test_collision_and_invalid_candidates_coexist(self):
        result = NormalizationQualityEvidence(
            columns=3,
            candidates=(
                candidate(0, "Sales", "sales"),
                candidate(1, "sales", "sales", "unchanged"),
                candidate(2, "!!!", None, "unusable"),
            ),
            collision_names=("sales",),
        )

        assert result.invalid_columns == 1
        assert result.collision_member_columns == 2
        assert result.has_collisions is True
        assert result.has_valid_candidates is False

    @pytest.mark.parametrize("columns", range(6))
    def test_exhaustive_normalized_name_combinations(
        self,
        columns,
    ):
        verified = 0

        for names in product(
            ("a", "b", "c"),
            repeat=columns,
        ):
            candidates = tuple(
                candidate(
                    position,
                    f"Original {position}",
                    name,
                )
                for position, name in enumerate(names)
            )

            collisions = tuple(
                name
                for name in ("a", "b", "c")
                if names.count(name) >= 2
            )

            expected_members = sum(
                names.count(name) >= 2
                for name in names
            )

            result = NormalizationQualityEvidence(
                columns=columns,
                candidates=candidates,
                collision_names=collisions,
            )

            assert result.collision_names == collisions

            assert result.collision_member_columns == (
                expected_members
            )

            assert result.has_collisions == bool(collisions)

            assert result.has_valid_candidates == (
                columns > 0 and not collisions
            )

            if collisions:
                with pytest.raises(ValidationError):
                    NormalizationQualityEvidence(
                        columns=columns,
                        candidates=candidates,
                        collision_names=(),
                    )

            verified += 1

        assert verified == 3 ** columns
