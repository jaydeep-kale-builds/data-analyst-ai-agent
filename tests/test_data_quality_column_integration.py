"""Integration contracts for consolidated column quality evidence."""

import itertools

from contextlib import ExitStack
from decimal import Decimal
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from pydantic import ValidationError

import app.services.data_quality_service as service

from app.schemas.data_quality import (
    ColumnQualityEvidence,
)


COLLECTORS = (
    "collect_type_evidence",
    "collect_text_evidence",
    "collect_infinity_evidence",
    "collect_distinct_count",
)


class SeriesSubclass(pd.Series):
    pass


class StringSubclass(str):
    pass


def verify_evidence(source, missing, distinct, column="measurement"):
    original = source.copy(deep=True)
    original_attrs = dict(source.attrs)

    evidence = service.collect_column_evidence(
        source,
        column=column,
    )

    assert type(evidence) is ColumnQualityEvidence
    assert evidence.column == column
    assert evidence.dtype == str(source.dtype)
    assert evidence.row_count == len(source)
    assert evidence.missing_count == missing
    assert evidence.non_missing_count == len(source) - missing
    assert evidence.distinct_non_missing_count == distinct

    assert evidence.is_entirely_missing == (
        missing == len(source)
    )

    assert evidence.missing_percentage == pytest.approx(
        missing / len(source) * 100
    )

    assert evidence.completeness_percentage == pytest.approx(
        (len(source) - missing) / len(source) * 100
    )

    if distinct is not None:
        assert evidence.is_constant == (distinct == 1)

    if distinct is None or missing == len(source):
        assert evidence.distinct_percentage is None
    else:
        assert evidence.distinct_percentage == pytest.approx(
            distinct / (len(source) - missing) * 100
        )

    for nested in (
        evidence.type_evidence,
        evidence.text_evidence,
        evidence.infinity_evidence,
    ):
        assert nested.row_count == len(source)
        assert nested.missing_count == missing

    assert (
        evidence.type_evidence.string_count
        == evidence.text_evidence.string_count
    )

    assert (
        evidence.infinity_evidence.infinity_count
        <= evidence.type_evidence.float_count
    )

    restored = ColumnQualityEvidence.model_validate_json(
        evidence.model_dump_json()
    )

    assert restored == evidence

    pd.testing.assert_series_equal(source, original)
    assert source.attrs == original_attrs

    return evidence


CASES = [
    ("integer", pd.Series([1, 2, 1]), 0, 2),
    (
        "nullable_integer",
        pd.Series([1, pd.NA, 1], dtype="Int64"),
        1, 1,
    ),
    (
        "floating_point",
        pd.Series([1.5, np.nan, 2.5]),
        1, 2,
    ),
    (
        "nullable_float",
        pd.Series([1.5, pd.NA, 1.5], dtype="Float64"),
        1, 1,
    ),
    (
        "boolean",
        pd.Series([True, False, True]),
        0, 2,
    ),
    (
        "nullable_boolean",
        pd.Series([True, pd.NA, True], dtype="boolean"),
        1, 1,
    ),
    (
        "text",
        pd.Series(["A", "a", "", None], dtype=object),
        1, 3,
    ),
    (
        "nullable_text",
        pd.Series(["A", pd.NA, "A"], dtype="string"),
        1, 1,
    ),
    (
        "whitespace",
        pd.Series(["A", " A", "A ", ""], dtype=object),
        0, 4,
    ),
    (
        "all_missing",
        pd.Series([None, pd.NA, np.nan, pd.NaT], dtype=object),
        4, 0,
    ),
    ("constant", pd.Series([100, 100, 100]), 0, 1),
    ("constant_missing", pd.Series([100, None, 100]), 1, 1),
    (
        "positive_infinity",
        pd.Series([np.inf, np.inf, 1.0]),
        0, 2,
    ),
    (
        "opposite_infinities",
        pd.Series([np.inf, -np.inf, np.nan]),
        1, 2,
    ),
    (
        "numeric_equivalence",
        pd.Series([1, True, 1.0], dtype=object),
        0, 1,
    ),
    (
        "mixed_text_numeric",
        pd.Series([1, "1", True, None], dtype=object),
        1, 2,
    ),
    (
        "decimal_infinity",
        pd.Series(
            [Decimal("Infinity"), np.inf, None],
            dtype=object,
        ),
        1, 1,
    ),
    (
        "categorical",
        pd.Series(
            pd.Categorical(
                ["A", "A", None],
                categories=["A", "B"],
            )
        ),
        1, 1,
    ),
    (
        "datetime",
        pd.Series(pd.to_datetime(["2026-01-01", None])),
        1, 1,
    ),
    (
        "timezone_datetime",
        pd.Series(
            pd.to_datetime(["2026-01-01", None], utc=True)
        ),
        1, 1,
    ),
    (
        "timedelta",
        pd.Series(pd.to_timedelta([1, None, 1], unit="D")),
        1, 1,
    ),
    (
        "unsupported_list",
        pd.Series([[1], None, [1]], dtype=object),
        1, None,
    ),
    (
        "unsupported_dictionary",
        pd.Series([{"x": 1}, None], dtype=object),
        1, None,
    ),
    (
        "duplicate_index",
        pd.Series([1, None, 2], index=[5, 5, 1]),
        1, 2,
    ),
    (
        "multiindex",
        pd.Series(
            [1, None, 1],
            index=pd.MultiIndex.from_tuples(
                [("A", 1), ("A", 1), ("B", 2)]
            ),
        ),
        1, 1,
    ),
]


class TestColumnIntegration:

    @pytest.mark.parametrize("reverse", [False, True])
    @pytest.mark.parametrize(
        "name,source,missing,distinct",
        CASES,
        ids=[case[0] for case in CASES],
    )
    def test_explicit_configurations(
        self, name, source, missing, distinct, reverse
    ):
        source = source.copy(deep=True)
        source.name = "original_source"
        source.attrs["preservation"] = "required"

        if reverse:
            source = source.iloc[::-1]

        verify_evidence(source, missing, distinct, name)

    @pytest.mark.parametrize(
        "column",
        ["Sales", "   ", "Revenue", " A ", "Revenue_2026"],
    )
    def test_valid_column_labels(self, column):
        source = pd.Series([1, 2], name="different_name")
        evidence = verify_evidence(source, 0, 2, column)

        assert evidence.column == column
        assert source.name == "different_name"

    def test_unicode_label(self):
        column = "Revenue \u20b9"
        verify_evidence(pd.Series([1, 2]), 0, 2, column)

    @pytest.mark.parametrize(
        "column",
        ["", None, 10, True, ("A", "B"), StringSubclass("A")],
    )
    def test_invalid_labels_fail_before_collectors(self, column):
        with ExitStack() as stack:
            mocks = [
                stack.enter_context(patch.object(service, name))
                for name in COLLECTORS
            ]

            with pytest.raises(service.DataQualityError):
                service.collect_column_evidence(
                    pd.Series([1, 2]),
                    column=column,
                )

            for mock in mocks:
                mock.assert_not_called()

    @pytest.mark.parametrize(
        "source",
        [
            None,
            [1, 2],
            {"a": 1},
            np.array([1, 2]),
            pd.DataFrame({"a": [1, 2]}),
            pd.Series([], dtype=object),
            "invalid",
            SeriesSubclass([1, 2]),
        ],
    )
    def test_invalid_sources_fail_before_collectors(self, source):
        with ExitStack() as stack:
            mocks = [
                stack.enter_context(patch.object(service, name))
                for name in COLLECTORS
            ]

            with pytest.raises(service.DataQualityError):
                service.collect_column_evidence(
                    source,
                    column="measurement",
                )

            for mock in mocks:
                mock.assert_not_called()

    def test_column_is_required_and_keyword_only(self):
        source = pd.Series([1, 2])

        with pytest.raises(TypeError):
            service.collect_column_evidence(source)

        with pytest.raises(TypeError):
            service.collect_column_evidence(source, "measurement")


class TestColumnDependencyContracts:

    def test_collectors_called_once_in_order(self):
        source = pd.Series(
            [1, None, "1", np.inf, 1],
            dtype=object,
        )

        order = []

        def wrapper(name, function):
            def wrapped(series):
                assert series is source
                order.append(name)
                return function(series)

            return wrapped

        with ExitStack() as stack:
            mocks = []

            for name in COLLECTORS:
                function = getattr(service, name)

                mocks.append(
                    stack.enter_context(
                        patch.object(
                            service,
                            name,
                            side_effect=wrapper(name, function),
                        )
                    )
                )

            evidence = service.collect_column_evidence(
                source,
                column="measurement",
            )

            assert evidence.distinct_non_missing_count == 3

            for mock in mocks:
                mock.assert_called_once_with(source)

        assert order == list(COLLECTORS)

    @pytest.mark.parametrize("failing_index", range(4))
    @pytest.mark.parametrize(
        "error_type",
        [RuntimeError, service.DataQualityError],
    )
    def test_dependency_failure_propagates(
        self, failing_index, error_type
    ):
        source = pd.Series([1, 2])
        sentinel = error_type("dependency failure")

        with ExitStack() as stack:
            mocks = [
                stack.enter_context(
                    patch.object(
                        service,
                        name,
                        wraps=getattr(service, name),
                    )
                )
                for name in COLLECTORS
            ]

            mocks[failing_index].side_effect = sentinel

            with pytest.raises(error_type) as captured:
                service.collect_column_evidence(
                    source,
                    column="measurement",
                )

            assert captured.value is sentinel

            for index, mock in enumerate(mocks):
                if index <= failing_index:
                    mock.assert_called_once()
                else:
                    mock.assert_not_called()


class TestColumnReconciliation:

    @pytest.mark.parametrize(
        "invalid_distinct",
        [-1, 0, 4],
    )
    def test_inconsistent_distinct_evidence(self, invalid_distinct):
        source = pd.Series([1, 2, 3])

        with patch.object(
            service,
            "collect_distinct_count",
            return_value=invalid_distinct,
        ):
            with pytest.raises(ValidationError):
                service.collect_column_evidence(
                    source,
                    column="measurement",
                )

    def test_inconsistent_nested_row_count(self):
        source = pd.Series([1, 2, 3])

        unrelated = service.collect_text_evidence(
            pd.Series([1, 2])
        )

        with patch.object(
            service,
            "collect_text_evidence",
            return_value=unrelated,
        ):
            with pytest.raises(ValidationError):
                service.collect_column_evidence(
                    source,
                    column="measurement",
                )

    def test_inconsistent_nested_missing_count(self):
        source = pd.Series([1, 2, 3])

        unrelated = service.collect_infinity_evidence(
            pd.Series([1, None, 3])
        )

        with patch.object(
            service,
            "collect_infinity_evidence",
            return_value=unrelated,
        ):
            with pytest.raises(ValidationError):
                service.collect_column_evidence(
                    source,
                    column="measurement",
                )

    def test_inconsistent_string_count(self):
        source = pd.Series([1, 2, 3])

        unrelated = service.collect_text_evidence(
            pd.Series(["a", "b", "c"])
        )

        with patch.object(
            service,
            "collect_text_evidence",
            return_value=unrelated,
        ):
            with pytest.raises(ValidationError):
                service.collect_column_evidence(
                    source,
                    column="measurement",
                )

    def test_inconsistent_infinity_count(self):
        source = pd.Series([1, 2, 3])

        unrelated = service.collect_infinity_evidence(
            pd.Series([np.inf, np.inf, -np.inf])
        )

        with patch.object(
            service,
            "collect_infinity_evidence",
            return_value=unrelated,
        ):
            with pytest.raises(ValidationError):
                service.collect_column_evidence(
                    source,
                    column="measurement",
                )

    def test_unknown_distinct_is_preserved(self):
        source = pd.Series([[1], [2]], dtype=object)

        evidence = verify_evidence(source, 0, None)

        assert evidence.distinct_non_missing_count is None
        assert evidence.is_constant is None

    def test_all_missing_requires_zero_distinct(self):
        source = pd.Series([None, pd.NA], dtype=object)

        with patch.object(
            service,
            "collect_distinct_count",
            return_value=None,
        ):
            with pytest.raises(ValidationError):
                service.collect_column_evidence(
                    source,
                    column="measurement",
                )

    def test_infinity_bounds_are_enforced(self):
        source = pd.Series([np.inf, -np.inf, 1.0])

        with patch.object(
            service,
            "collect_distinct_count",
            return_value=1,
        ):
            with pytest.raises(ValidationError):
                service.collect_column_evidence(
                    source,
                    column="measurement",
                )


class TestExhaustiveColumnIntegration:

    @pytest.mark.parametrize(
        "size,expected_configurations",
        [(1, 13), (2, 91), (3, 455), (4, 1820)],
    )
    def test_exhaustive_reconciliation(
        self, size, expected_configurations
    ):
        domain = [
            (None, None),
            (np.nan, None),
            (0, "zero"),
            (False, "zero"),
            (-0.0, "zero"),
            (1, "one"),
            (True, "one"),
            (1.0, "one"),
            ("1", "text_one"),
            (np.inf, "positive_infinity"),
            (Decimal("Infinity"), "positive_infinity"),
            (complex(np.inf, 0), "positive_infinity"),
            (-np.inf, "negative_infinity"),
        ]

        configurations = 0

        for indices in itertools.combinations_with_replacement(
            range(len(domain)),
            size,
        ):
            values = [domain[index][0] for index in indices]
            labels = [domain[index][1] for index in indices]

            missing = sum(label is None for label in labels)

            distinct = len({
                label
                for label in labels
                if label is not None
            })

            for observations in (values, values[::-1]):
                source = pd.Series(
                    observations,
                    dtype=object,
                )

                verify_evidence(source, missing, distinct)

            configurations += 1

        assert configurations == expected_configurations
