"""Regression protection for floating-point infinity evidence."""

from datetime import date, datetime
from decimal import Decimal
from itertools import combinations_with_replacement
from math import comb
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

import app.services.data_quality_service as service

from app.schemas.data_quality import InfinityQualityEvidence


class CustomFloat(float):
    pass


class CustomInteger(int):
    pass


class CustomString(str):
    pass


class CustomSeries(pd.Series):
    pass


def evidence_counts(evidence):

    return (
        evidence.missing_count,
        evidence.positive_infinity_count,
        evidence.negative_infinity_count,
    )


def assert_evidence(series, expected):

    result = service.collect_infinity_evidence(series)

    assert type(result) is InfinityQualityEvidence
    assert result.row_count == len(series)
    assert evidence_counts(result) == expected

    missing, positive, negative = expected

    assert result.infinity_count == positive + negative

    assert result.has_issues is (
        positive + negative > 0
    )

    assert result.infinity_percentage == pytest.approx(
        (positive + negative) / len(series) * 100.0
    )

    assert all(
        type(value) is int
        for value in result.model_dump().values()
    )

    physical = service.collect_type_evidence(series)

    assert result.missing_count == physical.missing_count

    assert (
        0
        <= result.infinity_count
        <= physical.float_count
        <= len(series) - missing
    )

    return result


SCALAR_CASES = [
    ("positive_float", float("inf"), (0, 1, 0)),
    ("negative_float", float("-inf"), (0, 0, 1)),
    ("positive_float16", np.float16("inf"), (0, 1, 0)),
    ("negative_float16", np.float16("-inf"), (0, 0, 1)),
    ("positive_float32", np.float32("inf"), (0, 1, 0)),
    ("negative_float32", np.float32("-inf"), (0, 0, 1)),
    ("positive_float64", np.float64("inf"), (0, 1, 0)),
    ("negative_float64", np.float64("-inf"), (0, 0, 1)),
    ("positive_longdouble", np.longdouble("inf"), (0, 1, 0)),
    ("negative_longdouble", np.longdouble("-inf"), (0, 0, 1)),
    ("finite_float", 1.5, (0, 0, 0)),
    ("positive_zero", 0.0, (0, 0, 0)),
    ("negative_zero", -0.0, (0, 0, 0)),
    ("maximum_float64", np.finfo(np.float64).max, (0, 0, 0)),
    ("minimum_float64", -np.finfo(np.float64).max, (0, 0, 0)),
    ("maximum_longdouble", np.longdouble(np.finfo(np.longdouble).max), (0, 0, 0)),
    ("minimum_longdouble", -np.longdouble(np.finfo(np.longdouble).max), (0, 0, 0)),
    ("tiny_float", np.finfo(np.float64).tiny, (0, 0, 0)),
    ("integer", 100, (0, 0, 0)),
    ("huge_integer", 10**400, (0, 0, 0)),
    ("negative_huge_integer", -(10**400), (0, 0, 0)),
    ("numpy_integer", np.int64(100), (0, 0, 0)),
    ("unsigned_integer", np.uint64(2**64 - 1), (0, 0, 0)),
    ("boolean", True, (0, 0, 0)),
    ("numpy_boolean", np.bool_(False), (0, 0, 0)),
    ("text_inf", "inf", (0, 0, 0)),
    ("text_negative_inf", "-inf", (0, 0, 0)),
    ("text_infinity", "Infinity", (0, 0, 0)),
    ("unicode_infinity", "\u221e", (0, 0, 0)),
    ("numpy_string", np.str_("inf"), (0, 0, 0)),
    ("decimal_positive", Decimal("Infinity"), (0, 0, 0)),
    ("decimal_negative", Decimal("-Infinity"), (0, 0, 0)),
    ("complex_positive", complex(np.inf, 0), (0, 0, 0)),
    ("complex_negative", complex(-np.inf, 0), (0, 0, 0)),
    ("complex_imaginary", complex(0, np.inf), (0, 0, 0)),
    ("numpy_complex", np.complex128(complex(np.inf, 0)), (0, 0, 0)),
    ("custom_float", CustomFloat("inf"), (0, 0, 0)),
    ("custom_integer", CustomInteger(100), (0, 0, 0)),
    ("custom_string", CustomString("inf"), (0, 0, 0)),
    ("bytes", b"inf", (0, 0, 0)),
    ("nested_list", [np.inf], (0, 0, 0)),
    ("nested_dict", {"value": np.inf}, (0, 0, 0)),
    ("nested_tuple", (np.inf,), (0, 0, 0)),
    ("none", None, (1, 0, 0)),
    ("pandas_na", pd.NA, (1, 0, 0)),
    ("pandas_nat", pd.NaT, (1, 0, 0)),
    ("python_nan", float("nan"), (1, 0, 0)),
    ("numpy_nan", np.float64("nan"), (1, 0, 0)),
    ("decimal_nan", Decimal("NaN"), (1, 0, 0)),
    ("datetime_nat", np.datetime64("NaT"), (1, 0, 0)),
    ("timedelta_nat", np.timedelta64("NaT"), (1, 0, 0)),
    ("date", date(2026, 1, 1), (0, 0, 0)),
    ("datetime", datetime(2026, 1, 1), (0, 0, 0)),
    ("timestamp", pd.Timestamp("2026-01-01"), (0, 0, 0)),
    ("timedelta", np.timedelta64(10, "s"), (0, 0, 0)),
]


STORAGE_CASES = [
    ("float16", [1, np.inf, -np.inf, np.nan], "float16", (1, 1, 1)),
    ("float32", [1, np.inf, -np.inf, np.nan], "float32", (1, 1, 1)),
    ("float64", [1, np.inf, -np.inf, np.nan], "float64", (1, 1, 1)),
    ("nullable_float32", [1, np.inf, -np.inf, None], "Float32", (1, 1, 1)),
    ("nullable_float64", [1, np.inf, -np.inf, None], "Float64", (1, 1, 1)),
    ("mixed_object", [100, "inf", np.inf, -np.inf, None], object, (1, 1, 1)),
    ("integer", [1, 2, 3], "int64", (0, 0, 0)),
    ("nullable_integer", [1, None, 3], "Int64", (1, 0, 0)),
    ("nullable_boolean", [True, False, None], "boolean", (1, 0, 0)),
    ("string", ["inf", "-inf", "Infinity", None], "string", (1, 0, 0)),
    ("category", [1, np.inf, -np.inf, None], "category", (1, 1, 1)),
    ("complex", [complex(np.inf, 0), 1 + 2j], "complex128", (0, 0, 0)),
    ("decimal", [Decimal("Infinity"), Decimal("-Infinity"), None], object, (1, 0, 0)),
    ("all_missing", [None, pd.NA, pd.NaT, np.nan], object, (4, 0, 0)),
    ("sparse_float", [0, np.inf, -np.inf, np.nan], pd.SparseDtype("float64", 0.0), (1, 1, 1)),
    ("datetime", [pd.Timestamp("2026-01-01"), pd.NaT], "datetime64[ns]", (1, 0, 0)),
    ("unsigned_integer", [0, 2**64 - 1], "uint64", (0, 0, 0)),
    ("all_positive", [np.inf, np.inf, np.inf], "float64", (0, 3, 0)),
    ("all_negative", [-np.inf, -np.inf, -np.inf], "float64", (0, 0, 3)),
    ("both_signs", [np.inf, -np.inf, np.inf, -np.inf], "float64", (0, 2, 2)),
]


class TestInfinityScalarEvidence:

    @pytest.mark.parametrize(
        "value,expected",
        [
            pytest.param(value, expected, id=name)
            for name, value, expected in SCALAR_CASES
        ],
    )
    def test_scalar_evidence(self, value, expected):

        series = pd.Series([value], dtype=object)

        snapshot = series.copy(deep=True)

        assert_evidence(series, expected)

        pd.testing.assert_series_equal(
            series,
            snapshot,
            check_exact=True,
        )


class TestInfinityStorageEvidence:

    @pytest.mark.parametrize(
        "values,dtype,expected",
        [
            pytest.param(values, dtype, expected, id=name)
            for name, values, dtype, expected in STORAGE_CASES
        ],
    )
    def test_storage_evidence(self, values, dtype, expected):

        series = pd.Series(values, dtype=dtype)

        snapshot = series.copy(deep=True)

        assert_evidence(series, expected)

        pd.testing.assert_series_equal(
            series,
            snapshot,
            check_exact=True,
            check_dtype=True,
        )


class TestInfinityAggregateEvidence:

    @pytest.mark.parametrize("size", range(1, 6))
    def test_exhaustive_aggregate_evidence(self, size):

        domain = (
            (None, (1, 0, 0)),
            (np.nan, (1, 0, 0)),
            (np.inf, (0, 1, 0)),
            (-np.inf, (0, 0, 1)),
            (1.5, (0, 0, 0)),
            (100, (0, 0, 0)),
            (True, (0, 0, 0)),
            ("inf", (0, 0, 0)),
            (Decimal("Infinity"), (0, 0, 0)),
            (complex(np.inf, 0), (0, 0, 0)),
        )

        configurations = 0

        for positions in combinations_with_replacement(
            range(len(domain)),
            size,
        ):

            values = [
                domain[position][0]
                for position in positions
            ]

            expected = tuple(
                sum(
                    domain[position][1][category]
                    for position in positions
                )
                for category in range(3)
            )

            forward = pd.Series(
                values,
                dtype=object,
            )

            reverse = pd.Series(
                list(reversed(values)),
                dtype=object,
            )

            first = assert_evidence(
                forward,
                expected,
            )

            second = assert_evidence(
                reverse,
                expected,
            )

            assert first == second

            configurations += 1

        assert configurations == comb(
            len(domain) + size - 1,
            size,
        )

    @pytest.mark.parametrize(
        "values,expected",
        [
            pytest.param(
                [np.inf, None, -np.inf, "inf", 10**400],
                (1, 1, 1),
                id="mixed_observations",
            ),
            pytest.param(
                [None, pd.NA, np.nan],
                (3, 0, 0),
                id="all_missing",
            ),
            pytest.param(
                [np.inf, np.inf, -np.inf],
                (0, 2, 1),
                id="repeated_infinities",
            ),
            pytest.param(
                [np.inf, Decimal("Infinity"), complex(np.inf, 0)],
                (0, 1, 0),
                id="equal_cross_type_infinities",
            ),
            pytest.param(
                [-np.inf, Decimal("-Infinity"), complex(-np.inf, 0)],
                (0, 0, 1),
                id="equal_negative_cross_type_infinities",
            ),
        ],
    )
    def test_explicit_aggregate_evidence(
        self,
        values,
        expected,
    ):

        assert_evidence(
            pd.Series(values, dtype=object),
            expected,
        )


class TestInfinityDependencyContracts:

    @pytest.mark.parametrize(
        "factory",
        [
            pytest.param(lambda: None, id="none"),
            pytest.param(lambda: 100, id="integer"),
            pytest.param(lambda: "invalid", id="string"),
            pytest.param(lambda: [], id="list"),
            pytest.param(lambda: np.array([1.0]), id="array"),
            pytest.param(lambda: pd.DataFrame({"x": [1.0]}), id="dataframe"),
            pytest.param(lambda: CustomSeries([1.0]), id="series_subclass"),
            pytest.param(lambda: pd.Series([], dtype=object), id="empty_series"),
        ],
    )
    def test_invalid_sources_fail_before_dependencies(
        self,
        factory,
    ):

        with (
            patch.object(
                service,
                "collect_missing_mask",
                side_effect=AssertionError(
                    "Invalid source reached missing detector."
                ),
            ),
            patch.object(
                service,
                "classify_physical_scalar",
                side_effect=AssertionError(
                    "Invalid source reached classifier."
                ),
            ),
        ):

            with pytest.raises(service.DataQualityError):

                service.collect_infinity_evidence(
                    factory()
                )

    @pytest.mark.parametrize(
        "category",
        [
            None,
            True,
            1,
            [],
            {},
            "",
            "unknown",
            "missing",
            np.str_("float"),
        ],
        ids=[
            "none",
            "boolean",
            "integer",
            "list",
            "dict",
            "empty",
            "unknown",
            "missing",
            "numpy_string",
        ],
    )
    def test_invalid_classifier_categories(self, category):

        with patch.object(
            service,
            "classify_physical_scalar",
            return_value=category,
        ):

            with pytest.raises(
                service.DataQualityError,
                match="invalid category",
            ):

                service.collect_infinity_evidence(
                    pd.Series([1.5])
                )

    @pytest.mark.parametrize(
        "positive,negative",
        [
            pytest.param(np.array([True]), False, id="positive_array"),
            pytest.param(1, False, id="positive_integer"),
            pytest.param(None, False, id="positive_none"),
            pytest.param(True, True, id="overlapping_signs"),
            pytest.param(False, np.array([False]), id="negative_array"),
            pytest.param(False, 0, id="negative_integer"),
            pytest.param(False, None, id="negative_none"),
        ],
    )
    def test_invalid_predicate_results(
        self,
        positive,
        negative,
    ):

        with (
            patch.object(
                np,
                "isposinf",
                return_value=positive,
            ),
            patch.object(
                np,
                "isneginf",
                return_value=negative,
            ),
        ):

            with pytest.raises(service.DataQualityError):

                service.collect_infinity_evidence(
                    pd.Series([1.5])
                )

    @pytest.mark.parametrize(
        "owner,name,error_type",
        [
            pytest.param(
                service,
                "collect_missing_mask",
                service.DataQualityError,
                id="missing_detector",
            ),
            pytest.param(
                service,
                "classify_physical_scalar",
                RuntimeError,
                id="physical_classifier",
            ),
            pytest.param(
                np,
                "isposinf",
                RuntimeError,
                id="positive_predicate",
            ),
            pytest.param(
                np,
                "isneginf",
                RuntimeError,
                id="negative_predicate",
            ),
            pytest.param(
                InfinityQualityEvidence,
                "__init__",
                RuntimeError,
                id="schema_construction",
            ),
        ],
    )
    def test_dependency_failure_propagation(
        self,
        owner,
        name,
        error_type,
    ):

        expected_error = error_type(
            "injected dependency failure"
        )

        with patch.object(
            owner,
            name,
            side_effect=expected_error,
        ):

            with pytest.raises(error_type) as captured:

                service.collect_infinity_evidence(
                    pd.Series([1.5])
                )

        assert captured.value is expected_error

    def test_required_and_forbidden_dependencies(self):

        source = pd.Series(
            [
                None,
                np.inf,
                "inf",
                -np.inf,
                10**400,
                1.5,
                True,
            ],
            dtype=object,
        )

        with (
            patch.object(
                service,
                "collect_missing_mask",
                wraps=service.collect_missing_mask,
            ) as missing_spy,
            patch.object(
                service,
                "classify_physical_scalar",
                wraps=service.classify_physical_scalar,
            ) as classifier_spy,
            patch.object(
                service,
                "collect_type_evidence",
                side_effect=AssertionError(
                    "Physical aggregation must not run."
                ),
            ),
            patch.object(
                service,
                "collect_text_evidence",
                side_effect=AssertionError(
                    "Text aggregation must not run."
                ),
            ),
            patch.object(
                np,
                "isposinf",
                wraps=np.isposinf,
            ) as positive_spy,
            patch.object(
                np,
                "isneginf",
                wraps=np.isneginf,
            ) as negative_spy,
        ):

            result = service.collect_infinity_evidence(
                source
            )

            assert evidence_counts(result) == (1, 1, 1)

            assert missing_spy.call_count == 1
            assert missing_spy.call_args.args[0] is source

            assert classifier_spy.call_count == 6
            assert positive_spy.call_count == 3
            assert negative_spy.call_count == 3

            classified = [
                call.args[0]
                for call in classifier_spy.call_args_list
            ]

            assert classified == [
                np.inf,
                "inf",
                -np.inf,
                10**400,
                1.5,
                True,
            ]

            assert all(
                type(call.args[0]) is float
                for call in positive_spy.call_args_list
            )

            assert all(
                type(call.args[0]) is float
                for call in negative_spy.call_args_list
            )

    def test_all_missing_skips_classification(self):

        source = pd.Series(
            [None, pd.NA, np.nan, pd.NaT],
            dtype=object,
        )

        with (
            patch.object(
                service,
                "classify_physical_scalar",
                side_effect=AssertionError(
                    "Missing observation classified."
                ),
            ),
            patch.object(
                np,
                "isposinf",
                side_effect=AssertionError(
                    "Missing observation inspected."
                ),
            ),
            patch.object(
                np,
                "isneginf",
                side_effect=AssertionError(
                    "Missing observation inspected."
                ),
            ),
        ):

            result = service.collect_infinity_evidence(
                source
            )

        assert evidence_counts(result) == (4, 0, 0)

    def test_non_float_observations_skip_predicates(self):

        source = pd.Series(
            [
                10**400,
                True,
                "inf",
                Decimal("Infinity"),
                complex(np.inf, 0),
                CustomFloat("inf"),
            ],
            dtype=object,
        )

        with (
            patch.object(
                np,
                "isposinf",
                side_effect=AssertionError(
                    "Non-float reached positive predicate."
                ),
            ),
            patch.object(
                np,
                "isneginf",
                side_effect=AssertionError(
                    "Non-float reached negative predicate."
                ),
            ),
        ):

            result = service.collect_infinity_evidence(
                source
            )

        assert evidence_counts(result) == (0, 0, 0)

    def test_unsupported_missing_detection(self):

        source = pd.Series(
            [Decimal("sNaN")],
            dtype=object,
        )

        with pytest.raises(
            service.DataQualityError,
            match="Missing-value detection is unsupported",
        ):

            service.collect_infinity_evidence(source)

    @pytest.mark.parametrize(
        "positive,negative,expected",
        [
            pytest.param(True, False, (0, 1, 0), id="python_positive"),
            pytest.param(False, True, (0, 0, 1), id="python_negative"),
            pytest.param(np.bool_(True), np.bool_(False), (0, 1, 0), id="numpy_positive"),
            pytest.param(np.bool_(False), np.bool_(True), (0, 0, 1), id="numpy_negative"),
        ],
    )
    def test_supported_boolean_predicate_results(
        self,
        positive,
        negative,
        expected,
    ):

        with (
            patch.object(
                np,
                "isposinf",
                return_value=positive,
            ),
            patch.object(
                np,
                "isneginf",
                return_value=negative,
            ),
        ):

            result = service.collect_infinity_evidence(
                pd.Series([1.5])
            )

        assert evidence_counts(result) == expected


class TestInfinitySourcePreservation:

    @pytest.mark.parametrize(
        "index_kind",
        [
            "default",
            "duplicate",
            "multiindex",
            "timezone",
            "reversed",
            "nullable",
        ],
    )
    def test_source_preservation(self, index_kind):

        series = pd.Series(
            [np.inf, None, -np.inf, 1.5],
            dtype=object,
            name="measurement",
        )

        if index_kind == "duplicate":

            series.index = [7, 7, 3, 1]

        elif index_kind == "multiindex":

            series.index = pd.MultiIndex.from_tuples(
                [
                    ("a", 1),
                    ("a", 1),
                    ("b", 2),
                    ("b", 3),
                ]
            )

        elif index_kind == "timezone":

            series.index = pd.date_range(
                "2026-01-01",
                periods=4,
                tz="UTC",
            )

        elif index_kind == "reversed":

            series = series.iloc[::-1]

        elif index_kind == "nullable":

            series = series.astype("Float64")

        series.attrs["source"] = {
            "origin": "infinity-regression",
            "labels": ["measurement"],
        }

        snapshot = series.copy(deep=True)

        first = assert_evidence(
            series,
            (1, 1, 1),
        )

        second = service.collect_infinity_evidence(
            series
        )

        assert first == second

        pd.testing.assert_series_equal(
            series,
            snapshot,
            check_exact=True,
            check_dtype=True,
        )

        assert series.index.identical(snapshot.index)
        assert series.name == snapshot.name
        assert series.attrs == snapshot.attrs

    @pytest.mark.parametrize(
        "values,expected",
        [
            pytest.param(
                [None, np.nan],
                (2, 0, 0),
                id="all_missing",
            ),
            pytest.param(
                [np.inf, -np.inf, None, 1.5],
                (1, 1, 1),
                id="mixed_infinities",
            ),
            pytest.param(
                [np.inf, np.inf],
                (0, 2, 0),
                id="all_positive",
            ),
            pytest.param(
                [-np.inf, -np.inf],
                (0, 0, 2),
                id="all_negative",
            ),
            pytest.param(
                [1, 2, "inf"],
                (0, 0, 0),
                id="no_infinity",
            ),
        ],
    )
    def test_serialization_round_trip(
        self,
        values,
        expected,
    ):

        result = assert_evidence(
            pd.Series(values, dtype=object),
            expected,
        )

        payload = result.model_dump()

        assert set(payload) == {
            "row_count",
            "missing_count",
            "positive_infinity_count",
            "negative_infinity_count",
        }

        assert InfinityQualityEvidence.model_validate(
            payload
        ) == result

        assert InfinityQualityEvidence.model_validate_json(
            result.model_dump_json()
        ) == result

    def test_failure_preserves_source(self):

        source = pd.Series(
            [np.inf, None, -np.inf, 1.5],
            index=[7, 7, 3, 1],
            dtype=object,
            name="measurement",
        )

        source.attrs["origin"] = "failure-regression"

        snapshot = source.copy(deep=True)

        with patch.object(
            np,
            "isneginf",
            side_effect=RuntimeError(
                "injected predicate failure"
            ),
        ):

            with pytest.raises(
                RuntimeError,
                match="injected predicate failure",
            ):

                service.collect_infinity_evidence(
                    source
                )

        pd.testing.assert_series_equal(
            source,
            snapshot,
            check_exact=True,
        )

        assert source.attrs == snapshot.attrs
