"""Permanent regression tests for distinct-count evidence."""

import inspect
import itertools

from datetime import date, datetime
from decimal import Decimal
from fractions import Fraction
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

import app.services.data_quality_service as service

from app.schemas.data_quality import ColumnQualityEvidence


def object_series(values):
    return pd.Series(values, dtype=object)


class CustomInteger(int):
    pass


class CustomFloat(float):
    pass


class CustomString(str):
    pass


class CustomDecimal(Decimal):
    pass


class CustomObject:
    def __hash__(self):
        return 1

    def __eq__(self, other):
        raise AssertionError("Custom equality must not execute.")


class SeriesSubclass(pd.Series):
    pass


def deep_tuple():
    value = 1

    for _ in range(34):
        value = (value,)

    return value


EQUALITY_CASES = [
    ("all_missing", [None, pd.NA, np.nan, pd.NaT], 0),
    ("single_integer", [1], 1),
    ("repeated_integer", [1, 1, 1], 1),
    ("different_integers", [1, 2, 3], 3),
    ("numeric_equivalence", [1, 1.0, True], 1),
    ("zero_equivalence", [0, -0.0, False], 1),
    ("numeric_and_text", [1, "1"], 2),
    ("case_sensitive", ["Sales", "sales"], 2),
    ("whitespace_sensitive", ["x", " x", "x "], 3),
    ("empty_string", ["", None], 1),
    ("positive_infinity", [np.inf, np.inf], 1),
    ("negative_infinity", [-np.inf, -np.inf], 1),
    ("opposite_infinities", [np.inf, -np.inf], 2),
    ("decimal_infinity", [np.inf, Decimal("Infinity")], 1),
    ("complex_infinity", [np.inf, complex(np.inf, 0)], 1),
    ("integer_precision", [2**53, 2**53 + 1], 2),
    ("huge_integers", [10**400, 10**400 + 1], 2),
    ("numpy_integer", [np.int64(1), 1], 1),
    ("decimal_integer", [Decimal("1"), 1], 1),
    ("fraction_float", [Fraction(1, 2), 0.5], 1),
    ("complex_integer", [complex(1, 0), 1], 1),
    ("equal_tuples", [(1, 2), (1, 2)], 1),
    ("different_tuples", [(1, 2), (2, 1)], 2),
    ("decimal_nan", [Decimal("NaN"), 1], 1),
    ("bytes_and_text", [b"x", "x"], 2),
    ("nested_none", [(None,), (None,)], 1),
    ("date_datetime", [date(2026, 1, 1), datetime(2026, 1, 1)], 2),
    ("timestamp_datetime", [pd.Timestamp("2026-01-01"), datetime(2026, 1, 1)], 1),
    ("numpy_datetime", [np.datetime64("2026-01-01"), pd.Timestamp("2026-01-01")], 1),
    ("numpy_timedelta", [np.timedelta64(1, "D"), pd.Timedelta(days=1)], 1),
    ("missing_and_zero", [None, np.nan, 0, False], 1),
    ("negative_cross_type_infinity", [-np.inf, Decimal("-Infinity"), complex(-np.inf, 0)], 1),
]


class TestDistinctProductionContract:

    def test_public_signature(self):
        signature = inspect.signature(service.collect_distinct_count)

        assert list(signature.parameters) == ["series"]

    def test_exact_native_integer_result(self):
        result = service.collect_distinct_count(
            object_series([1, 2, None])
        )

        assert type(result) is int
        assert result == 2

    def test_unknown_is_not_zero(self):
        assert service.collect_distinct_count(
            object_series([[1]])
        ) is None

        assert service.collect_distinct_count(
            object_series([None])
        ) == 0


class TestDistinctEqualitySemantics:

    @pytest.mark.parametrize(
        "name,values,expected",
        EQUALITY_CASES,
        ids=[case[0] for case in EQUALITY_CASES],
    )
    @pytest.mark.parametrize("reverse", [False, True])
    def test_explicit_equality(self, name, values, expected, reverse):
        observations = list(reversed(values)) if reverse else values

        result = service.collect_distinct_count(
            object_series(observations)
        )

        assert type(result) is int
        assert result == expected


UNSUPPORTED_CASES = [
    ("list", [[1]]),
    ("dict", [{"a": 1}]),
    ("array", [np.array([1, 2])]),
    ("set", [{1, 2}]),
    ("frozenset", [frozenset({1, 2})]),
    ("nested_list", [([1],)]),
    ("custom_object", [CustomObject()]),
    ("custom_integer", [CustomInteger(1)]),
    ("custom_float", [CustomFloat(1.0)]),
    ("custom_string", [CustomString("x")]),
    ("custom_decimal", [CustomDecimal("1")]),
    ("nested_custom", [(CustomObject(),)]),
    ("mixed_unsupported", [1, [2], None]),
    ("nested_pd_na", [(pd.NA,)]),
    ("nested_nat", [(pd.NaT,)]),
    ("nested_nan", [(float("nan"),)]),
    ("nested_decimal_nan", [(Decimal("NaN"),)]),
    ("deep_tuple", [deep_tuple()]),
    ("nested_dict", [({"a": 1},)]),
    ("nested_array", [(np.array([1]),)]),
]


class TestDistinctUnsupportedEvidence:

    @pytest.mark.parametrize(
        "name,values",
        UNSUPPORTED_CASES,
        ids=[case[0] for case in UNSUPPORTED_CASES],
    )
    def test_unsupported_values(self, name, values):
        series = object_series(values)

        with patch.object(
            pd.Series,
            "nunique",
            side_effect=AssertionError(
                "Unsupported observations must not reach nunique."
            ),
        ) as distinct:

            assert service.collect_distinct_count(series) is None

            distinct.assert_not_called()


STORAGE_CASES = [
    ("int64", lambda: pd.Series([1, 1, 2], dtype="int64"), 2),
    ("uint64", lambda: pd.Series([1, 1, 2], dtype="uint64"), 2),
    ("nullable_integer", lambda: pd.Series([1, None, 2], dtype="Int64"), 2),
    ("float16", lambda: pd.Series([1, 1, np.nan, 2], dtype="float16"), 2),
    ("float32", lambda: pd.Series([1, 1, np.nan, 2], dtype="float32"), 2),
    ("float64", lambda: pd.Series([1, 1, np.nan, 2], dtype="float64"), 2),
    ("nullable_float32", lambda: pd.Series([1, None, 2], dtype="Float32"), 2),
    ("nullable_float64", lambda: pd.Series([1, None, 2], dtype="Float64"), 2),
    ("boolean", lambda: pd.Series([True, False, True]), 2),
    ("nullable_boolean", lambda: pd.Series([True, None, False], dtype="boolean"), 2),
    ("string", lambda: pd.Series(["a", None, "b"], dtype="string"), 2),
    ("category", lambda: pd.Series(pd.Categorical(["a", None, "a"], categories=["a", "b"])), 1),
    ("datetime", lambda: pd.Series(pd.to_datetime(["2026-01-01", None, "2026-01-02"])), 2),
    ("timezone", lambda: pd.Series(pd.to_datetime(["2026-01-01", None, "2026-01-02"], utc=True)), 2),
    ("timedelta", lambda: pd.Series(pd.to_timedelta([1, None, 2], unit="D")), 2),
    ("sparse", lambda: pd.Series(pd.arrays.SparseArray([0.0, 1.0, np.nan, 0.0])), 2),
    ("complex", lambda: pd.Series([1+0j, 1+0j, 2+0j]), 2),
    ("all_missing", lambda: pd.Series([None, None], dtype="Float64"), 0),
    ("mixed_object", lambda: object_series([1, True, "1", None]), 2),
    ("infinity", lambda: pd.Series([np.inf, -np.inf, np.nan, np.inf]), 2),
]


class TestDistinctStorageEvidence:

    @pytest.mark.parametrize(
        "name,factory,expected",
        STORAGE_CASES,
        ids=[case[0] for case in STORAGE_CASES],
    )
    def test_storage(self, name, factory, expected):
        result = service.collect_distinct_count(factory())

        assert type(result) is int
        assert result == expected


# Independent semantic labels form the expected-value oracle.
# The oracle does not call pandas.unique, pandas.nunique,
# or any production distinct-count helper.

ORACLE_DOMAIN = [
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

EXPECTED_CONFIGURATION_COUNTS = {
    1: 13,
    2: 91,
    3: 455,
    4: 1820,
}


class TestDistinctExhaustiveReconciliation:

    @pytest.mark.parametrize("size", [1, 2, 3, 4])
    def test_exhaustive_configurations(self, size):
        configurations = 0
        evaluations = 0

        for indices in itertools.combinations_with_replacement(
            range(len(ORACLE_DOMAIN)),
            size,
        ):
            observations = [
                ORACLE_DOMAIN[index][0]
                for index in indices
            ]

            labels = [
                ORACLE_DOMAIN[index][1]
                for index in indices
            ]

            expected = len({
                label for label in labels
                if label is not None
            })

            for values in (
                observations,
                list(reversed(observations)),
            ):
                series = object_series(values)

                result = service.collect_distinct_count(series)

                assert type(result) is int
                assert result == expected, (
                    indices,
                    values,
                    expected,
                    result,
                )

                physical = service.collect_type_evidence(series)
                text = service.collect_text_evidence(series)
                infinity = service.collect_infinity_evidence(series)

                evidence = ColumnQualityEvidence(
                    column="measurement",
                    dtype=str(series.dtype),
                    row_count=len(series),
                    missing_count=physical.missing_count,
                    distinct_non_missing_count=result,
                    type_evidence=physical,
                    text_evidence=text,
                    infinity_evidence=infinity,
                )

                assert evidence.is_constant == (expected == 1)
                assert evidence.is_entirely_missing == (expected == 0)

                evaluations += 1

            configurations += 1

        assert configurations == EXPECTED_CONFIGURATION_COUNTS[size]
        assert evaluations == configurations * 2


class TestDistinctDependencyContracts:

    @pytest.mark.parametrize(
        "factory",
        [
            lambda: None,
            lambda: [1, 2],
            lambda: {"a": 1},
            lambda: np.array([1, 2]),
            lambda: pd.DataFrame({"a": [1]}),
            lambda: pd.Series([], dtype=object),
            lambda: SeriesSubclass([1]),
            lambda: "invalid",
        ],
        ids=[
            "none", "list", "dict", "array",
            "dataframe", "empty_series",
            "series_subclass", "string",
        ],
    )
    def test_invalid_sources(self, factory):
        with patch.object(service, "collect_missing_mask") as missing:
            with pytest.raises(service.DataQualityError):
                service.collect_distinct_count(factory())

            missing.assert_not_called()

    @pytest.mark.parametrize(
        "mask",
        [
            None,
            [False, True, False],
            np.array([0, 1, 0]),
            np.array([False, True]),
            np.array([False, True, False, False]),
            np.array([[False, True, False]]),
        ],
        ids=[
            "none", "list", "integer_array",
            "short", "long", "two_dimensional",
        ],
    )
    def test_invalid_missing_masks(self, mask):
        with patch.object(
            service,
            "collect_missing_mask",
            return_value=mask,
        ):
            with pytest.raises(service.DataQualityError):
                service.collect_distinct_count(
                    object_series([1, None, 2])
                )

    @pytest.mark.parametrize(
        "result",
        [
            None, True, np.bool_(True), 1.0, "1",
            -1, 0, 3, np.timedelta64(1, "D"),
            np.array(2),
        ],
        ids=[
            "none", "boolean", "numpy_boolean",
            "float", "string", "negative",
            "zero", "too_large", "timedelta", "array",
        ],
    )
    def test_invalid_distinct_results(self, result):
        with patch.object(pd.Series, "nunique", return_value=result):
            with pytest.raises(service.DataQualityError):
                service.collect_distinct_count(
                    object_series([1, None, 2])
                )

    @pytest.mark.parametrize(
        "result",
        [2, np.int32(2), np.int64(2), np.uint64(2)],
        ids=["python", "int32", "int64", "uint64"],
    )
    def test_integer_normalization(self, result):
        with patch.object(pd.Series, "nunique", return_value=result):
            observed = service.collect_distinct_count(
                object_series([1, None, 2])
            )

        assert type(observed) is int
        assert observed == 2

    @pytest.mark.parametrize(
        "result",
        [None, 1, "supported", np.bool_(True)],
        ids=["none", "integer", "string", "numpy_boolean"],
    )
    def test_invalid_eligibility(self, result):
        with patch.object(
            service,
            "_is_supported_distinct_scalar",
            return_value=result,
        ):
            with pytest.raises(service.DataQualityError):
                service.collect_distinct_count(object_series([1]))

    def test_all_missing_short_circuit(self):
        series = object_series([None, pd.NA, np.nan, pd.NaT])

        with patch.object(
            service,
            "collect_missing_mask",
            wraps=service.collect_missing_mask,
        ) as missing:

            with patch.object(pd.Series, "nunique") as distinct:
                assert service.collect_distinct_count(series) == 0

                missing.assert_called_once()
                distinct.assert_not_called()

    def test_missing_mask_called_once(self):
        series = object_series([1, None, 2])

        with patch.object(
            service,
            "collect_missing_mask",
            wraps=service.collect_missing_mask,
        ) as missing:

            assert service.collect_distinct_count(series) == 2

            missing.assert_called_once()


class TestDistinctExceptionContracts:

    @pytest.mark.parametrize(
        "exception_type",
        [TypeError, ValueError, NotImplementedError],
    )
    def test_unsupported_comparison(self, exception_type):
        with patch.object(
            pd.Series,
            "nunique",
            side_effect=exception_type("unsupported"),
        ):
            assert service.collect_distinct_count(
                object_series([1, 2])
            ) is None

    @pytest.mark.parametrize(
        "dependency",
        [
            "collect_missing_mask",
            "_is_supported_distinct_scalar",
            "nunique",
        ],
    )
    def test_unexpected_failure_propagation(self, dependency):
        error = RuntimeError("unexpected dependency failure")

        owner = pd.Series if dependency == "nunique" else service

        with patch.object(owner, dependency, side_effect=error):
            with pytest.raises(RuntimeError) as captured:
                service.collect_distinct_count(
                    object_series([1, None, 2])
                )

        assert captured.value is error

    def test_signaling_decimal_nan(self):
        with pytest.raises(service.DataQualityError):
            service.collect_distinct_count(
                object_series([Decimal("sNaN")])
            )


class TestDistinctSourcePreservation:

    @pytest.mark.parametrize(
        "index_factory",
        [
            lambda: pd.RangeIndex(3),
            lambda: pd.Index(["a", "a", "b"]),
            lambda: pd.MultiIndex.from_tuples(
                [("a", 1), ("a", 2), ("b", 1)]
            ),
            lambda: pd.date_range(
                "2026-01-01",
                periods=3,
                tz="UTC",
            ),
            lambda: pd.Index([2, 1, 0]),
        ],
        ids=[
            "default", "duplicate", "multiindex",
            "timezone", "reverse",
        ],
    )
    def test_source_preservation(self, index_factory):
        series = pd.Series(
            [1, None, 2],
            index=index_factory(),
            dtype=object,
            name="measurement",
        )

        series.attrs["source"] = {"dataset": "validation"}

        original = series.copy(deep=True)

        assert service.collect_distinct_count(series) == 2

        pd.testing.assert_series_equal(series, original)

        assert series.attrs == original.attrs

    def test_unsupported_source_preservation(self):
        series = object_series([[1, 2], None])

        assert service.collect_distinct_count(series) is None
        assert series.iloc[0] == [1, 2]
        assert series.iloc[1] is None

    def test_failure_preserves_source(self):
        series = object_series([1, None, 2])
        original = series.copy(deep=True)

        with patch.object(
            pd.Series,
            "nunique",
            side_effect=RuntimeError("unexpected"),
        ):
            with pytest.raises(RuntimeError):
                service.collect_distinct_count(series)

        pd.testing.assert_series_equal(series, original)


class TestDistinctSchemaReconciliation:

    @pytest.mark.parametrize(
        "values,expected,constant,entirely_missing",
        [
            ([None, np.nan], 0, False, True),
            ([1, None, True], 1, True, False),
            ([1, 2, None], 2, False, False),
            ([np.inf, np.inf], 1, True, False),
            ([np.inf, -np.inf], 2, False, False),
        ],
    )
    def test_schema_reconciliation(
        self,
        values,
        expected,
        constant,
        entirely_missing,
    ):
        series = object_series(values)

        distinct = service.collect_distinct_count(series)
        physical = service.collect_type_evidence(series)

        evidence = ColumnQualityEvidence(
            column="measurement",
            dtype=str(series.dtype),
            row_count=len(series),
            missing_count=physical.missing_count,
            distinct_non_missing_count=distinct,
            type_evidence=physical,
            text_evidence=service.collect_text_evidence(series),
            infinity_evidence=service.collect_infinity_evidence(series),
        )

        assert distinct == expected
        assert evidence.is_constant == constant
        assert evidence.is_entirely_missing == entirely_missing

        restored = ColumnQualityEvidence.model_validate_json(
            evidence.model_dump_json()
        )

        assert restored == evidence
