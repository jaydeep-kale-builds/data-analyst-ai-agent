"""Permanent regression tests for data quality collectors.

Expected evidence is derived independently from source fixtures.

These tests distinguish structural validity, normalization
candidate validity, and authorization to execute cleaning.
"""

from itertools import product

import pandas as pd
import pytest

from app.schemas.data_quality import (
    NormalizationQualityEvidence,
    StructuralQualityEvidence,
)
from app.services import data_quality_service as service
from app.services.data_quality_service import (
    DataQualityError,
    collect_normalization_evidence,
    collect_structural_evidence,
    validate_quality_source,
)
from app.tools.cleaning import (
    DataCleaningError,
    normalize_columns,
)


class CustomFrame(pd.DataFrame):
    """Unsupported DataFrame subclass."""


def make_frame(labels):
    """Construct labels without automatic tuple-to-MultiIndex conversion."""
    return pd.DataFrame(
        [[0] * len(labels)],
        columns=pd.Index(
            labels,
            dtype=object,
            tupleize_cols=False,
        ),
    )


def assert_source_preserved(frame, snapshot):
    pd.testing.assert_frame_equal(
        frame,
        snapshot,
        check_exact=True,
        check_dtype=True,
        check_index_type=True,
        check_column_type=True,
        check_names=True,
    )


def candidate(position, original, normalized, status):
    return {
        "position": position,
        "original_name": original,
        "normalized_name": normalized,
        "status": status,
    }


class TestQualitySourceValidation:

    @pytest.mark.parametrize(
        "frame",
        [
            pd.DataFrame({"sales": [1, 2]}),
            pd.DataFrame(),
            pd.DataFrame(columns=["sales"]),
            pd.DataFrame(index=[1, 2]),
            make_frame(["sales", "sales"]),
            make_frame([1, "", "!!!"]),
        ],
    )
    def test_accepts_exact_dataframe(self, frame):
        snapshot = frame.copy(deep=True)

        validate_quality_source(frame)

        assert_source_preserved(frame, snapshot)

    @pytest.mark.parametrize(
        "collector",
        [
            validate_quality_source,
            collect_structural_evidence,
            collect_normalization_evidence,
        ],
    )
    @pytest.mark.parametrize(
        "source",
        [
            None,
            [],
            {},
            (),
            1,
            True,
            1.5,
            "sales",
            pd.Series([1, 2]),
            pd.Index([1, 2]),
            CustomFrame({"sales": [1, 2]}),
        ],
    )
    def test_rejects_unsupported_sources(
        self,
        collector,
        source,
    ):
        with pytest.raises(
            DataQualityError,
            match=(
                r"^Data quality assessment requires "
                r"a pandas DataFrame\.$"
            ),
        ):
            collector(source)


class TestStructuralEvidenceCollector:

    @pytest.mark.parametrize(
        "rows,columns",
        [
            (0, 0),
            (0, 1),
            (1, 0),
            (0, 4),
            (4, 0),
            (1, 1),
            (2, 3),
            (5, 4),
        ],
    )
    def test_dimensions(self, rows, columns):
        frame = pd.DataFrame(
            index=range(rows),
            columns=[
                f"column_{i}"
                for i in range(columns)
            ],
        )

        evidence = collect_structural_evidence(frame)

        assert type(evidence) is StructuralQualityEvidence
        assert evidence.rows == rows
        assert evidence.columns == columns

        assert evidence.has_empty_dimensions is (
            rows == 0 or columns == 0
        )

        assert evidence.has_supported_column_structure is (
            rows > 0 and columns > 0
        )

    @pytest.mark.parametrize(
        "labels,non_string,blank,duplicates",
        [
            (["sales"], (), (), ()),
            (["sales", "profit"], (), (), ()),
            (["sales", "sales"], (), (), (0, 1)),
            (["sales", "profit", "sales"], (), (), (0, 2)),
            (["x", "x", "x"], (), (), (0, 1, 2)),
            (["x", "y", "x", "y"], (), (), (0, 1, 2, 3)),
            ([""], (), (0,), ()),
            (["   "], (), (0,), ()),
            (["\t\n"], (), (0,), ()),
            (["\u2003"], (), (0,), ()),
            (["", ""], (), (0, 1), (0, 1)),
            ([1], (0,), (), ()),
            ([None], (0,), (), ()),
            ([1, 1], (0, 1), (), (0, 1)),
            ([("sales", 2026)], (0,), (), ()),
            (
                ["sales", 1, "", "sales"],
                (1,),
                (2,),
                (0, 3),
            ),
            (["Sales", "sales"], (), (), ()),
            (["!!!"], (), (), ()),
        ],
    )
    def test_column_positions(
        self,
        labels,
        non_string,
        blank,
        duplicates,
    ):
        frame = make_frame(labels)
        snapshot = frame.copy(deep=True)

        evidence = collect_structural_evidence(frame)

        assert evidence.non_string_column_positions == non_string
        assert evidence.blank_column_positions == blank
        assert evidence.duplicate_column_positions == duplicates

        invalid = bool(
            non_string or blank or duplicates
        )

        assert evidence.has_invalid_column_labels is invalid

        assert evidence.has_supported_column_structure is (
            not invalid
        )

        assert_source_preserved(frame, snapshot)

    @pytest.mark.parametrize(
        "labels,members,excess,groups",
        [
            ([], 0, 0, 0),
            ([0], 0, 0, 0),
            ([0, 1, 2], 0, 0, 0),
            ([0, 0], 2, 1, 1),
            ([0, 0, 0], 3, 2, 1),
            ([0, 1, 0], 2, 1, 1),
            ([0, 0, 1, 1], 4, 2, 2),
            ([0, 0, 0, 1, 1], 5, 3, 2),
            ([0, 0, 1, 2, 2], 4, 2, 2),
            ([None, None, "x"], 2, 1, 1),
        ],
    )
    def test_duplicate_index_counts(
        self,
        labels,
        members,
        excess,
        groups,
    ):
        frame = pd.DataFrame(
            {"sales": list(range(len(labels)))},
            index=pd.Index(labels, dtype=object),
        )

        evidence = collect_structural_evidence(frame)

        assert evidence.duplicate_index_member_rows == members
        assert evidence.duplicate_index_excess_rows == excess
        assert evidence.duplicate_index_groups == groups
        assert evidence.has_duplicate_index is bool(members)

    def test_duplicate_index_does_not_block_structure(self):
        frame = pd.DataFrame(
            {"sales": [100, 200]},
            index=["same", "same"],
        )

        evidence = collect_structural_evidence(frame)

        assert evidence.has_duplicate_index
        assert evidence.has_supported_column_structure

    def test_duplicate_values_are_not_duplicate_index(self):
        frame = pd.DataFrame(
            {"sales": [100, 100]},
            index=[0, 1],
        )

        evidence = collect_structural_evidence(frame)

        assert not evidence.has_duplicate_index

    def test_multiindex_columns(self):
        frame = pd.DataFrame(
            [[1, 2]],
            columns=pd.MultiIndex.from_tuples(
                [
                    ("sales", 2025),
                    ("sales", 2026),
                ],
            ),
        )

        evidence = collect_structural_evidence(frame)

        assert evidence.column_index_levels == 2
        assert evidence.non_string_column_positions == (0, 1)
        assert evidence.has_invalid_column_labels
        assert not evidence.has_supported_column_structure

    def test_multiindex_rows(self):
        frame = pd.DataFrame(
            {"sales": [1, 2, 3]},
            index=pd.MultiIndex.from_tuples(
                [
                    ("Mumbai", 2026),
                    ("Mumbai", 2026),
                    ("Pune", 2026),
                ],
            ),
        )

        evidence = collect_structural_evidence(frame)

        assert evidence.row_index_levels == 2
        assert evidence.column_index_levels == 1
        assert evidence.duplicate_index_member_rows == 2
        assert evidence.duplicate_index_excess_rows == 1
        assert evidence.has_supported_column_structure

    @pytest.mark.parametrize("size", range(7))
    def test_exhaustive_index_partitions(self, size):
        for labels in product(range(3), repeat=size):
            frame = pd.DataFrame(
                {"sales": list(range(size))},
                index=list(labels),
            )

            # Independent pairwise membership oracle.
            members = sum(
                any(
                    left == right
                    for j, right in enumerate(labels)
                    if i != j
                )
                for i, left in enumerate(labels)
            )

            first_occurrences = [
                value
                for i, value in enumerate(labels)
                if value not in labels[:i]
            ]

            excess = size - len(first_occurrences)

            groups = sum(
                labels.count(value) > 1
                for value in first_occurrences
            )

            evidence = collect_structural_evidence(frame)

            assert evidence.duplicate_index_member_rows == members
            assert evidence.duplicate_index_excess_rows == excess
            assert evidence.duplicate_index_groups == groups

    @pytest.mark.parametrize("width", range(5))
    def test_exhaustive_column_labels(self, width):
        domain = ("sales", "profit", "", " ", 1)

        for labels in product(domain, repeat=width):
            frame = make_frame(labels)

            non_string = tuple(
                i
                for i, label in enumerate(labels)
                if not isinstance(label, str)
            )

            blank = tuple(
                i
                for i, label in enumerate(labels)
                if isinstance(label, str)
                and not label.strip()
            )

            duplicates = tuple(
                i
                for i, left in enumerate(labels)
                if any(
                    left == right
                    for j, right in enumerate(labels)
                    if i != j
                )
            )

            evidence = collect_structural_evidence(frame)

            assert evidence.non_string_column_positions == non_string
            assert evidence.blank_column_positions == blank
            assert evidence.duplicate_column_positions == duplicates


class TestNormalizationEvidenceCollector:

    @pytest.mark.parametrize(
        "label,original,normalized,status",
        [
            ("sales", "sales", "sales", "unchanged"),
            ("Order ID", "Order ID", "order_id", "changed"),
            ("SalesAmount", "SalesAmount", "sales_amount", "changed"),
            (
                "HTTPStatusCode",
                "HTTPStatusCode",
                "http_status_code",
                "changed",
            ),
            (
                "2026 Revenue",
                "2026 Revenue",
                "col_2026_revenue",
                "changed",
            ),
            (
                "Customer---Name",
                "Customer---Name",
                "customer_name",
                "changed",
            ),
            ("", "", None, "blank"),
            ("   ", "   ", None, "blank"),
            ("\t\n", "\t\n", None, "blank"),
            ("\u2003", "\u2003", None, "blank"),
            ("!!!", "!!!", None, "unusable"),
            (123, None, None, "non_string"),
            (None, None, None, "non_string"),
            (("sales", 2026), None, None, "non_string"),
        ],
    )
    def test_single_candidate(
        self,
        label,
        original,
        normalized,
        status,
    ):
        frame = make_frame([label])
        snapshot = frame.copy(deep=True)

        evidence = collect_normalization_evidence(frame)

        assert type(evidence) is NormalizationQualityEvidence

        assert evidence.model_dump() == {
            "columns": 1,
            "candidates": (
                candidate(
                    0,
                    original,
                    normalized,
                    status,
                ),
            ),
            "collision_names": (),
        }

        assert evidence.changed_columns == int(
            status == "changed"
        )

        assert evidence.unchanged_columns == int(
            status == "unchanged"
        )

        assert evidence.invalid_columns == int(
            status in (
                "blank",
                "non_string",
                "unusable",
            )
        )

        assert evidence.has_valid_candidates is (
            status in ("changed", "unchanged")
        )

        assert_source_preserved(frame, snapshot)

    @pytest.mark.parametrize(
        "labels,collisions,members",
        [
            (["sales"], (), 0),
            (["sales", "profit"], (), 0),
            (["sales", "sales"], ("sales",), 2),
            (["Order ID", "order_id"], ("order_id",), 2),
            (
                ["Order ID", "order_id", "OrderID"],
                ("order_id",),
                3,
            ),
            (
                [
                    "Sales Amount",
                    "SalesAmount",
                    "Order ID",
                    "order_id",
                ],
                ("order_id", "sales_amount"),
                4,
            ),
            (
                ["Sales", "sales", "", 1, "!!!"],
                ("sales",),
                2,
            ),
            (["", "", 1, 1], (), 0),
        ],
    )
    def test_collision_evidence(
        self,
        labels,
        collisions,
        members,
    ):
        frame = make_frame(labels)
        snapshot = frame.copy(deep=True)

        evidence = collect_normalization_evidence(frame)

        assert evidence.collision_names == collisions
        assert evidence.has_collisions is bool(collisions)
        assert evidence.collision_member_columns == members

        if collisions:
            assert not evidence.has_valid_candidates

        assert_source_preserved(frame, snapshot)

    @pytest.mark.parametrize(
        "frame",
        [
            pd.DataFrame(),
            pd.DataFrame(index=[1, 2]),
        ],
    )
    def test_empty_columns(self, frame):
        evidence = collect_normalization_evidence(frame)

        assert evidence.columns == 0
        assert evidence.candidates == ()
        assert evidence.collision_names == ()
        assert not evidence.has_valid_candidates
        assert not evidence.has_normalization_changes

    def test_empty_rows_can_have_valid_candidates(self):
        frame = pd.DataFrame(columns=["Order ID"])

        structure = collect_structural_evidence(frame)
        normalization = collect_normalization_evidence(frame)

        assert normalization.has_valid_candidates
        assert normalization.has_normalization_changes
        assert not structure.has_supported_column_structure

    def test_multiindex_labels_are_not_flattened(self):
        frame = pd.DataFrame(
            [[1, 2]],
            columns=pd.MultiIndex.from_tuples(
                [
                    ("sales", 2025),
                    ("sales", 2026),
                ],
            ),
        )

        evidence = collect_normalization_evidence(frame)

        assert evidence.invalid_columns == 2

        assert all(
            item.status == "non_string"
            and item.original_name is None
            and item.normalized_name is None
            for item in evidence.candidates
        )

    @pytest.mark.parametrize("width", range(5))
    def test_exhaustive_normalization_candidates(self, width):
        # Explicit oracle, independent of production engine.
        oracle = {
            "sales": ("sales", "unchanged"),
            "Sales": ("sales", "changed"),
            "Order ID": ("order_id", "changed"),
            "order_id": ("order_id", "unchanged"),
            "": (None, "blank"),
            "!!!": (None, "unusable"),
            1: (None, "non_string"),
        }

        for labels in product(oracle, repeat=width):
            frame = make_frame(labels)

            expected = tuple(
                candidate(
                    i,
                    label if isinstance(label, str) else None,
                    oracle[label][0],
                    oracle[label][1],
                )
                for i, label in enumerate(labels)
            )

            names = [
                item["normalized_name"]
                for item in expected
                if item["normalized_name"] is not None
            ]

            collisions = tuple(
                sorted({
                    left
                    for i, left in enumerate(names)
                    for right in names[i + 1:]
                    if left == right
                })
            )

            invalid = sum(
                item["status"] in (
                    "blank",
                    "non_string",
                    "unusable",
                )
                for item in expected
            )

            evidence = collect_normalization_evidence(frame)

            assert evidence.model_dump() == {
                "columns": width,
                "candidates": expected,
                "collision_names": collisions,
            }

            assert evidence.invalid_columns == invalid

            assert evidence.has_valid_candidates is (
                width > 0
                and invalid == 0
                and not collisions
            )

            assert evidence.collision_member_columns == sum(
                name in collisions
                for name in names
            )

            assert evidence.changed_columns == sum(
                item["status"] == "changed"
                for item in expected
            )

            assert evidence.unchanged_columns == sum(
                item["status"] == "unchanged"
                for item in expected
            )

            assert tuple(frame.columns) == labels


class TestQualityCollectorDependencies:

    def test_normalization_reuses_engine_by_position(
        self,
        monkeypatch,
    ):
        calls = []
        original = service.normalize_column_name

        def spy(label):
            calls.append(label)
            return original(label)

        monkeypatch.setattr(
            service,
            "normalize_column_name",
            spy,
        )

        frame = make_frame(
            ["Sales", "", 1, "sales", "!!!", "Sales"]
        )

        evidence = collect_normalization_evidence(frame)

        assert calls == [
            "Sales",
            "sales",
            "!!!",
            "Sales",
        ]

        assert evidence.collision_names == ("sales",)

    def test_invalid_labels_skip_normalization_engine(
        self,
        monkeypatch,
    ):
        def forbidden(*args, **kwargs):
            pytest.fail(
                "Normalization engine called for invalid label."
            )

        monkeypatch.setattr(
            service,
            "normalize_column_name",
            forbidden,
        )

        evidence = collect_normalization_evidence(
            make_frame(["", " ", 1, None])
        )

        assert evidence.invalid_columns == 4

    def test_expected_engine_rejection_becomes_unusable(
        self,
        monkeypatch,
    ):
        def reject(label):
            raise DataCleaningError(
                "Synthetic normalization rejection."
            )

        monkeypatch.setattr(
            service,
            "normalize_column_name",
            reject,
        )

        evidence = collect_normalization_evidence(
            make_frame(["sales"])
        )

        assert evidence.candidates[0].status == "unusable"
        assert evidence.candidates[0].normalized_name is None
        assert evidence.invalid_columns == 1

    @pytest.mark.parametrize(
        "error_type",
        [RuntimeError, TypeError, ValueError],
    )
    def test_unexpected_engine_failure_propagates(
        self,
        monkeypatch,
        error_type,
    ):
        frame = make_frame(["sales"])
        snapshot = frame.copy(deep=True)

        error = error_type(
            "Synthetic unexpected engine failure."
        )

        def fail(label):
            raise error

        monkeypatch.setattr(
            service,
            "normalize_column_name",
            fail,
        )

        with pytest.raises(error_type) as caught:
            collect_normalization_evidence(frame)

        assert caught.value is error

        assert_source_preserved(frame, snapshot)

    @pytest.mark.parametrize(
        "collector",
        [
            collect_structural_evidence,
            collect_normalization_evidence,
        ],
    )
    def test_source_validation_failure_propagates(
        self,
        monkeypatch,
        collector,
    ):
        error = DataQualityError(
            "Synthetic source validation failure."
        )

        def fail(source):
            raise error

        monkeypatch.setattr(
            service,
            "validate_quality_source",
            fail,
        )

        with pytest.raises(DataQualityError) as caught:
            collector(make_frame(["sales"]))

        assert caught.value is error

    def test_structural_collector_does_not_normalize(
        self,
        monkeypatch,
    ):
        def forbidden(*args, **kwargs):
            pytest.fail(
                "Structural collector invoked normalization."
            )

        monkeypatch.setattr(
            service,
            "normalize_column_name",
            forbidden,
        )

        evidence = collect_structural_evidence(
            make_frame(["Order ID"])
        )

        assert evidence.has_supported_column_structure

    @pytest.mark.parametrize(
        "labels",
        [
            ["Order ID", "Sales Amount", "Profit"],
            ["sales", "profit", "region"],
            ["2026 Revenue", "HTTPStatusCode"],
            ["Customer---Name", "OrderDate"],
        ],
    )
    def test_normalization_engine_compatibility(self, labels):
        frame = make_frame(labels)
        snapshot = frame.copy(deep=True)

        evidence = collect_normalization_evidence(frame)

        assert evidence.has_valid_candidates

        result = normalize_columns(frame)

        # Existing cleaning engine returns dataframe and metadata.
        assert type(result) is tuple
        assert len(result) == 2

        normalized_frame, metadata = result

        assert type(normalized_frame) is pd.DataFrame
        assert type(metadata) is dict

        assert tuple(normalized_frame.columns) == tuple(
            item.normalized_name
            for item in evidence.candidates
        )

        assert_source_preserved(frame, snapshot)


class TestQualityCollectorPreservation:

    @pytest.mark.parametrize(
        "collector,model",
        [
            (
                collect_structural_evidence,
                StructuralQualityEvidence,
            ),
            (
                collect_normalization_evidence,
                NormalizationQualityEvidence,
            ),
        ],
    )
    @pytest.mark.parametrize(
        "frame",
        [
            pd.DataFrame(),
            pd.DataFrame(columns=["Order ID"]),
            pd.DataFrame(index=[0, 0]),
            make_frame(["sales", "sales", "", 1]),
            make_frame(["Order ID", "order_id"]),
            pd.DataFrame({
                "Order ID": pd.Series(
                    [1, 2, None],
                    dtype="Int64",
                ),
                "Sales": pd.Series(
                    [100.0, None, float("inf")],
                    dtype="Float64",
                ),
                "Region": pd.Series(
                    [" Mumbai ", None, "Pune"],
                    dtype="string",
                ),
            }),
        ],
    )
    def test_determinism_serialization_and_preservation(
        self,
        collector,
        model,
        frame,
    ):
        snapshot = frame.copy(deep=True)

        first = collector(frame)
        second = collector(frame)

        assert first == second
        assert first is not second

        restored = model.model_validate_json(
            first.model_dump_json()
        )

        assert restored == first

        assert_source_preserved(frame, snapshot)

    @pytest.mark.parametrize(
        "collector",
        [
            collect_structural_evidence,
            collect_normalization_evidence,
        ],
    )
    def test_evidence_independent_of_cell_values(
        self,
        collector,
    ):
        first = pd.DataFrame(
            {
                "Order ID": [1, 2, 3],
                "Sales": [100, 200, 300],
            },
            index=[0, 0, 1],
        )

        second = pd.DataFrame(
            {
                "Order ID": ["a", None, "c"],
                "Sales": [float("inf"), None, -10],
            },
            index=[0, 0, 1],
        )

        assert collector(first) == collector(second)

    def test_collectors_reconcile_label_positions(self):
        frame = make_frame(
            ["Order ID", 1, "", "order_id", "   "]
        )

        structure = collect_structural_evidence(frame)
        normalization = collect_normalization_evidence(frame)

        assert structure.columns == normalization.columns

        assert structure.non_string_column_positions == tuple(
            item.position
            for item in normalization.candidates
            if item.status == "non_string"
        )

        assert structure.blank_column_positions == tuple(
            item.position
            for item in normalization.candidates
            if item.status == "blank"
        )

        assert normalization.collision_names == ("order_id",)
        assert not structure.has_supported_column_structure
        assert not normalization.has_valid_candidates
