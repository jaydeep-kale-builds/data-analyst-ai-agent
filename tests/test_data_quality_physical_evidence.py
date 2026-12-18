"""Regression tests for missing and physical-type evidence."""

from datetime import date, datetime, timedelta
from decimal import Decimal
from itertools import combinations_with_replacement
from math import comb
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

import app.services.data_quality_service as service

from app.schemas.data_quality import ColumnTypeEvidence

from app.services.data_quality_service import (
    DataQualityError,
    classify_physical_scalar,
    collect_missing_mask,
    collect_type_evidence,
)


COUNT_FIELDS = (
    "missing_count",
    "string_count",
    "integer_count",
    "float_count",
    "boolean_count",
    "datetime_count",
    "date_count",
    "other_count",
)


class CustomInteger(int):
    pass


class CustomFloat(float):
    pass


class CustomString(str):
    pass


class CustomSeries(pd.Series):
    pass


def assert_type_counts(result, expected):

    assert type(result) is ColumnTypeEvidence

    actual = tuple(
        getattr(result, field)
        for field in COUNT_FIELDS
    )

    assert actual == expected

    assert all(
        type(count) is int
        for count in actual
    )

    assert result.row_count == sum(expected)

    assert result.non_missing_count == sum(expected[1:])

    observed = sum(
        count > 0
        for count in expected[1:]
    )

    assert result.observed_type_count == observed

    assert result.has_mixed_types is (observed > 1)


class TestMissingMask:

    @pytest.mark.parametrize(
        "values,dtype,expected",
        [
            ([None, 1, None], object, [True, False, True]),
            ([np.nan, 1.5], "float64", [True, False]),
            ([1, pd.NA], "Int64", [False, True]),
            ([1.5, pd.NA], "Float64", [False, True]),
            ([True, None], "boolean", [False, True]),
            (["", None, " "], "string", [False, True, False]),
            (["x", None], "category", [False, True]),
            ([pd.NaT, pd.Timestamp("2026-01-01")],
             object, [True, False]),
            ([float("inf"), float("-inf"), np.nan],
             object, [False, False, True]),
            ([Decimal("NaN"), Decimal("Infinity")],
             object, [True, False]),
            ([[1], {}, (), None],
             object, [False, False, False, True]),
            ([np.array([]), np.array([np.nan]), None],
             object, [False, False, True]),
            ([0, False, "", "NaN", "None"],
             object, [False, False, False, False, False]),
            ([10**400, None], object, [False, True]),
            ([complex(1, 2), complex(float("nan"), 0)],
             object, [False, True]),
        ],
    )
    def test_missing_observations(
        self, values, dtype, expected
    ):

        series = pd.Series(values, dtype=dtype)

        result = collect_missing_mask(series)

        assert type(result) is np.ndarray
        assert result.dtype == np.dtype(bool)
        assert result.shape == (len(series),)
        assert result.tolist() == expected

    @pytest.mark.parametrize(
        "source",
        [
            None,
            [1, 2],
            np.array([1, 2]),
            pd.DataFrame({"x": [1]}),
            CustomSeries([1]),
        ],
    )
    def test_invalid_source(self, source):

        with pytest.raises(DataQualityError):
            collect_missing_mask(source)

    def test_duplicate_index_is_positional(self):

        series = pd.Series(
            [None, 1, None, 2],
            dtype=object,
            index=[7, 7, 3, 7],
        )

        result = collect_missing_mask(series)

        assert result.tolist() == [
            True, False, True, False
        ]

    def test_returned_mask_is_independent(self):

        series = pd.Series(
            [1, None, 3],
            dtype="Int64",
        )

        snapshot = series.copy(deep=True)

        first = collect_missing_mask(series)
        second = collect_missing_mask(series)

        first[:] = False

        assert second.tolist() == [
            False, True, False
        ]

        assert collect_missing_mask(series).tolist() == [
            False, True, False
        ]

        pd.testing.assert_series_equal(
            series,
            snapshot,
            check_exact=True,
        )

    def test_unsupported_missing_detection(self):

        series = pd.Series(
            [Decimal("sNaN")],
            dtype=object,
        )

        with pytest.raises(DataQualityError) as captured:
            collect_missing_mask(series)

        assert captured.value.__cause__ is not None


class TestPhysicalScalarClassification:

    @pytest.mark.parametrize(
        "value,expected",
        [
            ("", "string"),
            (" ", "string"),
            ("100", "string"),
            ("2026-01-01", "string"),
            ("NaN", "string"),
            (np.str_("x"), "string"),

            (0, "integer"),
            (-1, "integer"),
            (10**400, "integer"),
            (np.int8(-128), "integer"),
            (np.int16(32767), "integer"),
            (np.int32(1), "integer"),
            (np.int64(1), "integer"),
            (np.uint8(255), "integer"),
            (np.uint16(1), "integer"),
            (np.uint32(1), "integer"),
            (np.uint64(2**64 - 1), "integer"),

            (0.0, "float"),
            (-0.0, "float"),
            (1.5, "float"),
            (float("inf"), "float"),
            (float("-inf"), "float"),
            (np.float16(1), "float"),
            (np.float32(1), "float"),
            (np.float64(1), "float"),
            (np.longdouble(1), "float"),

            (True, "boolean"),
            (False, "boolean"),
            (np.bool_(True), "boolean"),
            (np.bool_(False), "boolean"),

            (datetime(2026, 1, 1), "datetime"),
            (pd.Timestamp("2026-01-01"), "datetime"),
            (pd.Timestamp("2026-01-01", tz="UTC"), "datetime"),
            (np.datetime64("2026-01-01"), "datetime"),

            (date(2026, 1, 1), "date"),

            (timedelta(days=1), "other"),
            (pd.Timedelta(days=1), "other"),
            (np.timedelta64(1, "D"), "other"),
            (Decimal("1"), "other"),
            (Decimal("Infinity"), "other"),
            (complex(1, 2), "other"),
            (complex(float("inf"), 0), "other"),
            (np.complex64(1), "other"),
            (b"text", "other"),
            ([], "other"),
            ({}, "other"),
            ((), "other"),
            (np.array([1, 2]), "other"),
            (CustomInteger(1), "other"),
            (CustomFloat(1), "other"),
            (CustomString("x"), "other"),
        ],
    )
    def test_scalar_category(self, value, expected):

        result = classify_physical_scalar(value)

        assert type(result) is str
        assert result == expected


class TestPhysicalTypeAggregation:

    @pytest.mark.parametrize(
        "values,dtype,expected",
        [
            ([1, 2, 3], "int64",
             (0, 0, 3, 0, 0, 0, 0, 0)),

            ([1.5, np.nan, 3.5], "float64",
             (1, 0, 0, 2, 0, 0, 0, 0)),

            ([1, None, 3], "Int64",
             (1, 0, 2, 0, 0, 0, 0, 0)),

            ([1.5, None, 3.5], "Float64",
             (1, 0, 0, 2, 0, 0, 0, 0)),

            ([True, None, False], "boolean",
             (1, 0, 0, 0, 2, 0, 0, 0)),

            (["x", None, ""], "string",
             (1, 2, 0, 0, 0, 0, 0, 0)),

            (["", " ", "100", None], object,
             (1, 3, 0, 0, 0, 0, 0, 0)),

            ([1, 1.0, True], object,
             (0, 0, 1, 1, 1, 0, 0, 0)),

            ([float("inf"), float("-inf"), np.nan],
             "float64", (1, 0, 0, 2, 0, 0, 0, 0)),

            ([None, pd.NA, pd.NaT, np.nan], object,
             (4, 0, 0, 0, 0, 0, 0, 0)),

            ([pd.Timestamp("2026-01-01"), pd.NaT],
             None, (1, 0, 0, 0, 0, 1, 0, 0)),

            ([pd.Timestamp("2026-01-01", tz="UTC"), pd.NaT],
             None, (1, 0, 0, 0, 0, 1, 0, 0)),

            ([date(2026, 1, 1), None], object,
             (1, 0, 0, 0, 0, 0, 1, 0)),

            ([datetime(2026, 1, 1), date(2026, 1, 1)],
             object, (0, 0, 0, 0, 0, 1, 1, 0)),

            ([pd.Timedelta(days=1), pd.NaT],
             None, (1, 0, 0, 0, 0, 0, 0, 1)),

            ([np.timedelta64(1, "D"), 1], object,
             (0, 0, 1, 0, 0, 0, 0, 1)),

            ([Decimal("1"), Decimal("Infinity"), Decimal("NaN")],
             object, (1, 0, 0, 0, 0, 0, 0, 2)),

            ([complex(1, 2), complex(3, 4)], object,
             (0, 0, 0, 0, 0, 0, 0, 2)),

            ([[1], {"a": 1}, (1,), None], object,
             (1, 0, 0, 0, 0, 0, 0, 3)),

            ([np.array([1, 2]), np.array([]), None],
             object, (1, 0, 0, 0, 0, 0, 0, 2)),

            (["x", None, "y"], "category",
             (1, 2, 0, 0, 0, 0, 0, 0)),

            ([1, 2, 1], "category",
             (0, 0, 3, 0, 0, 0, 0, 0)),

            ([10**400, None], object,
             (1, 0, 1, 0, 0, 0, 0, 0)),

            ([np.uint64(2**64 - 1)], object,
             (0, 0, 1, 0, 0, 0, 0, 0)),

            ([np.longdouble(1)], object,
             (0, 0, 0, 1, 0, 0, 0, 0)),

            ([CustomInteger(1), CustomFloat(1), CustomString("x")],
             object, (0, 0, 0, 0, 0, 0, 0, 3)),

            (
                [
                    100,
                    "200",
                    True,
                    45.5,
                    None,
                    float("inf"),
                    Decimal("100"),
                    pd.Timestamp("2026-01-01"),
                    date(2026, 1, 2),
                    "",
                ],
                object,
                (1, 2, 1, 2, 1, 1, 1, 1),
            ),
        ],
    )
    def test_aggregation(self, values, dtype, expected):

        series = pd.Series(values, dtype=dtype)

        result = collect_type_evidence(series)

        assert_type_counts(result, expected)

        restored = ColumnTypeEvidence.model_validate_json(
            result.model_dump_json()
        )

        assert restored == result

    @pytest.mark.parametrize(
        "source",
        [
            None,
            [1, 2],
            np.array([1, 2]),
            pd.DataFrame({"x": [1]}),
            100,
            "text",
            CustomSeries([1]),
            pd.Series([], dtype=object),
        ],
    )
    def test_invalid_source(self, source):

        with pytest.raises(DataQualityError):
            collect_type_evidence(source)

    def test_duplicate_index(self):

        series = pd.Series(
            [1, None, "x"],
            dtype=object,
            index=[7, 7, 7],
        )

        assert_type_counts(
            collect_type_evidence(series),
            (1, 1, 1, 0, 0, 0, 0, 0),
        )

    def test_physical_types_are_not_distinct_values(self):

        series = pd.Series(
            [1, 1.0, True],
            dtype=object,
        )

        assert series.nunique(dropna=True) == 1

        result = collect_type_evidence(series)

        assert result.observed_type_count == 3
        assert result.has_mixed_types is True

    def test_storage_coercion_is_respected(self):

        series = pd.Series(
            [1, 2.5, None],
            dtype="float64",
        )

        assert_type_counts(
            collect_type_evidence(series),
            (1, 0, 0, 2, 0, 0, 0, 0),
        )


class TestExhaustivePhysicalEvidence:

    @pytest.mark.parametrize("size", range(1, 6))
    def test_independent_count_reconciliation(self, size):

        domain = (
            None,
            "x",
            1,
            1.5,
            True,
            datetime(2026, 1, 1),
            date(2026, 1, 1),
            Decimal("1"),
        )

        configurations = 0

        for positions in combinations_with_replacement(
            range(len(domain)),
            size,
        ):

            series = pd.Series(
                [domain[position] for position in positions],
                dtype=object,
            )

            expected = tuple(
                positions.count(position)
                for position in range(len(domain))
            )

            result = collect_type_evidence(series)

            assert_type_counts(result, expected)

            reversed_result = collect_type_evidence(
                series.iloc[::-1]
            )

            assert reversed_result == result

            configurations += 1

        assert configurations == comb(
            len(domain) + size - 1,
            size,
        )


class TestPhysicalEvidenceDependencies:

    def test_mask_called_once_and_missing_excluded(self):

        series = pd.Series(
            [None, 1, "x", pd.NA],
            dtype=object,
        )

        with patch.object(
            service,
            "collect_missing_mask",
            wraps=collect_missing_mask,
        ) as mask_spy:

            with patch.object(
                service,
                "classify_physical_scalar",
                wraps=classify_physical_scalar,
            ) as classifier_spy:

                result = collect_type_evidence(series)

        mask_spy.assert_called_once()

        assert mask_spy.call_args.args[0] is series

        assert classifier_spy.call_count == 2

        assert [
            call.args[0]
            for call in classifier_spy.call_args_list
        ] == [1, "x"]

        assert result.missing_count == 2

    def test_all_missing_skips_classifier(self):

        series = pd.Series(
            [None, pd.NA, pd.NaT, np.nan],
            dtype=object,
        )

        with patch.object(
            service,
            "classify_physical_scalar",
        ) as classifier_spy:

            result = collect_type_evidence(series)

        classifier_spy.assert_not_called()

        assert_type_counts(
            result,
            (4, 0, 0, 0, 0, 0, 0, 0),
        )

    @pytest.mark.parametrize(
        "failure_type",
        [DataQualityError, RuntimeError],
    )
    def test_mask_failure_propagation(self, failure_type):

        failure = failure_type("Missing dependency failure.")

        with patch.object(
            service,
            "collect_missing_mask",
            side_effect=failure,
        ):

            with patch.object(
                service,
                "classify_physical_scalar",
            ) as classifier_spy:

                with pytest.raises(failure_type) as captured:
                    collect_type_evidence(
                        pd.Series([1])
                    )

        assert captured.value is failure

        classifier_spy.assert_not_called()

    @pytest.mark.parametrize(
        "failure_type",
        [DataQualityError, RuntimeError],
    )
    def test_classifier_failure_propagation(
        self, failure_type
    ):

        failure = failure_type("Classifier failure.")

        with patch.object(
            service,
            "classify_physical_scalar",
            side_effect=failure,
        ):

            with pytest.raises(failure_type) as captured:
                collect_type_evidence(
                    pd.Series([1])
                )

        assert captured.value is failure

    @pytest.mark.parametrize(
        "category",
        [
            None,
            1,
            True,
            [],
            {},
            "",
            "missing",
            "unknown",
            "STRING",
            CustomString("integer"),
        ],
    )
    def test_invalid_classifier_output(self, category):

        with patch.object(
            service,
            "classify_physical_scalar",
            return_value=category,
        ):

            with pytest.raises(DataQualityError):
                collect_type_evidence(
                    pd.Series([1])
                )

    def test_unsupported_missing_detection_propagates(self):

        series = pd.Series(
            [Decimal("sNaN")],
            dtype=object,
        )

        with pytest.raises(DataQualityError) as captured:
            collect_type_evidence(series)

        assert captured.value.__cause__ is not None

    def test_invalid_source_skips_dependencies(self):

        with patch.object(
            service,
            "collect_missing_mask",
        ) as mask_spy:

            with patch.object(
                service,
                "classify_physical_scalar",
            ) as classifier_spy:

                with pytest.raises(DataQualityError):
                    collect_type_evidence([1, 2])

        mask_spy.assert_not_called()
        classifier_spy.assert_not_called()

    @pytest.mark.parametrize(
        "mask",
        [
            np.array([False], dtype=bool),
            np.array([False, False, False], dtype=bool),
        ],
    )
    def test_mask_length_mismatch_fails(self, mask):

        with patch.object(
            service,
            "collect_missing_mask",
            return_value=mask,
        ):

            with pytest.raises(ValueError):
                collect_type_evidence(
                    pd.Series([1, 2])
                )


class TestPhysicalEvidencePreservation:

    @pytest.mark.parametrize(
        "values,dtype",
        [
            ([1, None, 3], "Int64"),
            (["x", None, ""], "string"),
            ([True, None, False], "boolean"),
            ([1.5, np.nan, float("inf")], "float64"),
            ([pd.Timestamp("2026-01-01", tz="UTC"), pd.NaT], None),
            ([1, "x", True, Decimal("1"), None], object),
            ([1, 2, 1], "category"),
            ([date(2026, 1, 1), None], object),
        ],
    )
    def test_source_preservation(self, values, dtype):

        series = pd.Series(
            values,
            dtype=dtype,
            index=[7] * len(values),
            name="source_column",
        )

        snapshot = series.copy(deep=True)

        first = collect_type_evidence(series)
        second = collect_type_evidence(series)

        assert first == second

        pd.testing.assert_series_equal(
            series,
            snapshot,
            check_exact=True,
        )

    def test_nested_object_contents_preserved(self):

        nested_list = [1, 2]
        nested_dict = {"key": [3, 4]}
        nested_array = np.array([5, 6])

        series = pd.Series(
            [nested_list, nested_dict, nested_array],
            dtype=object,
        )

        result = collect_type_evidence(series)

        assert result.other_count == 3

        assert series.iloc[0] is nested_list
        assert series.iloc[1] is nested_dict
        assert series.iloc[2] is nested_array

        assert nested_list == [1, 2]
        assert nested_dict == {"key": [3, 4]}

        np.testing.assert_array_equal(
            nested_array,
            np.array([5, 6]),
        )

    def test_failure_preserves_source(self):

        series = pd.Series(
            [1, None, "x"],
            dtype=object,
        )

        snapshot = series.copy(deep=True)

        with patch.object(
            service,
            "classify_physical_scalar",
            side_effect=RuntimeError("Classifier failed."),
        ):

            with pytest.raises(RuntimeError):
                collect_type_evidence(series)

        pd.testing.assert_series_equal(
            series,
            snapshot,
            check_exact=True,
        )
