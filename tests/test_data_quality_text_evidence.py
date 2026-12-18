"""Permanent regression protection for text quality evidence."""

import itertools

from decimal import Decimal
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

import app.services.data_quality_service as service

from app.schemas.data_quality import TextQualityEvidence


class CustomString(str):

    def strip(self, *args, **kwargs):
        raise AssertionError(
            "Unsupported custom strings must not be inspected."
        )


class SeriesSubclass(pd.Series):
    pass


def independent_flags(value):
    """Independent character-based oracle without strip or regex."""

    empty = len(value) == 0

    whitespace_only = (
        len(value) > 0
        and all(character.isspace() for character in value)
    )

    outer = bool(value) and (
        value[0].isspace()
        or value[-1].isspace()
    )

    start = 0
    end = len(value)

    while start < end and value[start].isspace():
        start += 1

    while end > start and value[end - 1].isspace():
        end -= 1

    repeated = any(
        value[position].isspace()
        and value[position + 1].isspace()
        for position in range(start, end - 1)
    )

    return (
        int(empty),
        int(whitespace_only),
        int(outer),
        int(repeated),
        int(empty or whitespace_only or outer or repeated),
    )


def observed_flags(evidence):

    return (
        evidence.empty_string_count,
        evidence.whitespace_only_count,
        evidence.outer_whitespace_count,
        evidence.repeated_internal_whitespace_count,
        evidence.affected_string_count,
    )


def independent_evidence(series):

    missing_mask = series.isna().to_numpy()

    strings = [
        value
        for value, missing in zip(
            series,
            missing_mask,
            strict=True,
        )
        if not missing
        and type(value) in (str, np.str_)
    ]

    flags = [
        independent_flags(value)
        for value in strings
    ]

    counts = [
        sum(flag[position] for flag in flags)
        for position in range(5)
    ]

    return {
        "row_count": len(series),
        "missing_count": int(missing_mask.sum()),
        "string_count": len(strings),
        "empty_string_count": counts[0],
        "whitespace_only_count": counts[1],
        "outer_whitespace_count": counts[2],
        "repeated_internal_whitespace_count": counts[3],
        "affected_string_count": counts[4],
    }


def assert_evidence(series):

    result = service.collect_text_evidence(series)

    assert type(result) is TextQualityEvidence
    assert result.model_dump() == independent_evidence(series)

    assert result.non_string_count == (
        len(series)
        - result.missing_count
        - result.string_count
    )

    assert result.has_issues is (
        result.affected_string_count > 0
    )

    return result


DIRECT_CASES = [
    ("Mumbai", (0, 0, 0, 0, 0)),
    ("", (1, 0, 0, 0, 1)),
    (" ", (0, 1, 1, 0, 1)),
    ("   ", (0, 1, 1, 0, 1)),
    (" Mumbai", (0, 0, 1, 0, 1)),
    ("Mumbai ", (0, 0, 1, 0, 1)),
    (" Mumbai ", (0, 0, 1, 0, 1)),
    ("New Delhi", (0, 0, 0, 0, 0)),
    ("New  Delhi", (0, 0, 0, 1, 1)),
    (" New  Delhi ", (0, 0, 1, 1, 1)),
    ("New\tDelhi", (0, 0, 0, 0, 0)),
    ("New\t\tDelhi", (0, 0, 0, 1, 1)),
    ("New\nDelhi", (0, 0, 0, 0, 0)),
    ("New\n\nDelhi", (0, 0, 0, 1, 1)),
    ("New\r\nDelhi", (0, 0, 0, 1, 1)),
    ("New \tDelhi", (0, 0, 0, 1, 1)),
    ("\t", (0, 1, 1, 0, 1)),
    ("\n", (0, 1, 1, 0, 1)),
    ("\u00a0", (0, 1, 1, 0, 1)),
    ("\u00a0Mumbai\u00a0", (0, 0, 1, 0, 1)),
    ("New\u00a0Delhi", (0, 0, 0, 0, 0)),
    ("New\u00a0\u00a0Delhi", (0, 0, 0, 1, 1)),
    ("\u2003", (0, 1, 1, 0, 1)),
    ("\u2003Mumbai", (0, 0, 1, 0, 1)),
    ("\u3000", (0, 1, 1, 0, 1)),
    ("\u200b", (0, 0, 0, 0, 0)),
    ("\u200bMumbai", (0, 0, 0, 0, 0)),
    ("\ufeff", (0, 0, 0, 0, 0)),
    ("\u202f", (0, 1, 1, 0, 1)),
    ("\v", (0, 1, 1, 0, 1)),
    ("\f", (0, 1, 1, 0, 1)),
    ("\u2028", (0, 1, 1, 0, 1)),
    ("\u2029", (0, 1, 1, 0, 1)),
    ("100", (0, 0, 0, 0, 0)),
    ("NaN", (0, 0, 0, 0, 0)),
    ("None", (0, 0, 0, 0, 0)),
]


STORAGE_CASES = [
    ("object", ["x", "", None, 100], object),
    ("string", ["x", "", None], "string"),
    ("category", ["x", "", None], "category"),
    ("numpy_string", [np.str_("x"), np.str_(" ")], object),
    ("custom_string", [CustomString(" x ")], object),
    ("numeric", [1, 2, 3], "int64"),
    ("nullable_numeric", [1, None], "Int64"),
    ("nested", [["x"], {"key": "x"}, ("x",)], object),
    ("bytes", [b"x", b" "], object),
    ("all_missing", [None, pd.NA, pd.NaT], object),
    ("boolean", [True, False, None], "boolean"),
    ("float", [1.5, float("inf"), np.nan], "float64"),
    ("datetime", [pd.Timestamp("2026-01-01"), pd.NaT], object),
    ("decimal", [Decimal("1.5"), Decimal("NaN")], object),
    ("literal_missing_text", ["NaN", "None", "null"], object),
]


AGGREGATE_CASES = [
    [""],
    [" "],
    ["x"],
    [None],
    [100],
    ["", "", ""],
    [" ", " ", " "],
    [" x ", "x  y", " x  y "],
    ["x", "", None, 100],
    ["x", "y", "z"],
    [None, pd.NA, pd.NaT],
    [True, False, 1, 1.0],
    ["NaN", "None", "null"],
    [b" ", CustomString(" x "), ""],
    ["\u200b", "\u2003", "\ufeff"],
    ["x\t y", "x\ty", " x "],
    ["", " ", " x ", "x  y", " x  y "],
    ["x", None, "x", "", None, ""],
    [np.str_(" "), np.str_("x"), None],
    ["x", "", "   ", " y ", "x  y", " x  y ", None, 100],
]


class TestTextObservationEvidence:

    @pytest.mark.parametrize(
        "value,expected",
        DIRECT_CASES,
        ids=[f"observation-{i}" for i in range(36)],
    )
    def test_explicit_observation_semantics(
        self,
        value,
        expected,
    ):

        series = pd.Series([value], dtype=object)

        result = assert_evidence(series)

        assert observed_flags(result) == expected
        assert independent_flags(value) == expected

        assert result.row_count == 1
        assert result.string_count == 1
        assert result.missing_count == 0

    @pytest.mark.parametrize("size", range(6))
    def test_exhaustive_string_oracle(self, size):

        alphabet = (
            "a",
            " ",
            "\t",
            "\n",
            "\u00a0",
            "\u2003",
            "\u200b",
        )

        checked = 0

        for characters in itertools.product(
            alphabet,
            repeat=size,
        ):

            value = "".join(characters)

            result = service.collect_text_evidence(
                pd.Series([value], dtype=object)
            )

            assert observed_flags(result) == (
                independent_flags(value)
            ), ascii(value)

            assert result.row_count == 1
            assert result.string_count == 1
            assert result.missing_count == 0

            checked += 1

        assert checked == len(alphabet) ** size


class TestTextAggregateEvidence:

    @pytest.mark.parametrize(
        "values",
        AGGREGATE_CASES,
        ids=[f"aggregate-{i}" for i in range(20)],
    )
    def test_aggregate_reconciliation(self, values):

        series = pd.Series(values, dtype=object)

        result = assert_evidence(series)

        physical = service.collect_type_evidence(series)

        assert result.string_count == physical.string_count
        assert result.missing_count == physical.missing_count

    @pytest.mark.parametrize("size", range(1, 6))
    def test_exhaustive_aggregate_oracle(self, size):

        from math import comb

        domain = (
            None,
            100,
            "",
            " ",
            "Mumbai",
            " Mumbai ",
            "New  Delhi",
            " New  Delhi ",
            "New\tDelhi",
        )

        checked = 0

        for positions in itertools.combinations_with_replacement(
            range(len(domain)),
            size,
        ):

            values = [
                domain[position]
                for position in positions
            ]

            forward = assert_evidence(
                pd.Series(values, dtype=object)
            )

            reverse = assert_evidence(
                pd.Series(
                    list(reversed(values)),
                    dtype=object,
                )
            )

            assert forward == reverse

            checked += 1

        assert checked == comb(
            len(domain) + size - 1,
            size,
        )

    def test_overlapping_issue_union(self):

        series = pd.Series(
            [
                "Mumbai",
                "",
                "   ",
                " Pune ",
                "New  Delhi",
                " New  Delhi ",
                None,
                100,
            ],
            dtype=object,
        )

        result = assert_evidence(series)

        assert result.model_dump() == {
            "row_count": 8,
            "missing_count": 1,
            "string_count": 6,
            "outer_whitespace_count": 3,
            "empty_string_count": 1,
            "whitespace_only_count": 1,
            "repeated_internal_whitespace_count": 2,
            "affected_string_count": 5,
        }

        issue_total = (
            result.outer_whitespace_count
            + result.empty_string_count
            + result.whitespace_only_count
            + result.repeated_internal_whitespace_count
        )

        assert issue_total == 7
        assert result.affected_string_count == 5

    def test_repeated_values_count_as_observations(self):

        result = assert_evidence(
            pd.Series([" x "] * 10, dtype=object)
        )

        assert result.string_count == 10
        assert result.outer_whitespace_count == 10
        assert result.affected_string_count == 10

    def test_long_string_boundaries(self):

        values = [
            "a" * 10000,
            " " * 10000,
            "a" * 5000 + "  " + "b" * 5000,
            " " + "a" * 10000 + " ",
        ]

        result = assert_evidence(
            pd.Series(values, dtype=object)
        )

        assert result.string_count == 4
        assert result.affected_string_count == 3
        assert result.whitespace_only_count == 1
        assert result.outer_whitespace_count == 2
        assert result.repeated_internal_whitespace_count == 1


class TestTextStorageEvidence:

    @pytest.mark.parametrize(
        "name,values,dtype",
        STORAGE_CASES,
        ids=[case[0] for case in STORAGE_CASES],
    )
    def test_supported_storage(
        self,
        name,
        values,
        dtype,
    ):

        series = pd.Series(
            values,
            dtype=dtype,
            name=name,
        )

        result = assert_evidence(series)

        physical = service.collect_type_evidence(series)

        assert result.string_count == physical.string_count
        assert result.missing_count == physical.missing_count

    @pytest.mark.parametrize(
        "dtype",
        ["object", "string", "category"],
    )
    def test_equivalent_string_storage(self, dtype):

        values = [" x ", "", "x  y", None, "clean"]

        expected = assert_evidence(
            pd.Series(values, dtype=object)
        )

        actual = assert_evidence(
            pd.Series(values, dtype=dtype)
        )

        assert actual == expected


class TestTextDependencyContract:

    @pytest.mark.parametrize(
        "source",
        [
            None,
            [],
            {},
            np.array(["x"]),
            pd.DataFrame({"x": ["x"]}),
            SeriesSubclass(["x"]),
        ],
        ids=[
            "none",
            "list",
            "dict",
            "array",
            "dataframe",
            "series-subclass",
        ],
    )
    def test_invalid_sources(self, source):

        with (
            patch.object(
                service,
                "collect_missing_mask",
                side_effect=AssertionError(
                    "Invalid sources must fail before dependencies."
                ),
            ),
            pytest.raises(
                service.DataQualityError,
                match="requires a pandas Series",
            ),
        ):

            service.collect_text_evidence(source)

    def test_empty_series(self):

        with (
            patch.object(
                service,
                "collect_missing_mask",
                side_effect=AssertionError(
                    "Empty sources must fail before dependencies."
                ),
            ),
            pytest.raises(
                service.DataQualityError,
                match="requires a non-empty column",
            ),
        ):

            service.collect_text_evidence(
                pd.Series([], dtype=object)
            )

    def test_unsupported_missing_detection(self):

        series = pd.Series(
            [Decimal("sNaN")],
            dtype=object,
        )

        with pytest.raises(
            service.DataQualityError,
            match="Missing-value detection is unsupported",
        ):

            service.collect_text_evidence(series)

    @pytest.mark.parametrize(
        "invalid_category",
        [None, True, 1, [], "missing", "unknown"],
    )
    def test_invalid_classifier_output(
        self,
        invalid_category,
    ):

        with (
            patch.object(
                service,
                "classify_physical_scalar",
                return_value=invalid_category,
            ),
            pytest.raises(
                service.DataQualityError,
                match="invalid category",
            ),
        ):

            service.collect_text_evidence(
                pd.Series(["x"], dtype=object)
            )

    @pytest.mark.parametrize(
        "dependency",
        [
            "collect_missing_mask",
            "classify_physical_scalar",
        ],
    )
    @pytest.mark.parametrize(
        "error_type",
        [service.DataQualityError, RuntimeError],
    )
    def test_dependency_failure_propagation(
        self,
        dependency,
        error_type,
    ):

        failure = error_type("Injected dependency failure")

        with (
            patch.object(
                service,
                dependency,
                side_effect=failure,
            ),
            pytest.raises(error_type) as captured,
        ):

            service.collect_text_evidence(
                pd.Series(["x"], dtype=object)
            )

        assert captured.value is failure

    def test_required_dependency_invocation(self):

        series = pd.Series(
            [" x ", None, 100, ""],
            dtype=object,
        )

        with (
            patch.object(
                service,
                "collect_missing_mask",
                wraps=service.collect_missing_mask,
            ) as missing_dependency,

            patch.object(
                service,
                "classify_physical_scalar",
                wraps=service.classify_physical_scalar,
            ) as classifier_dependency,
        ):

            result = service.collect_text_evidence(series)

        assert missing_dependency.call_count == 1
        assert missing_dependency.call_args.args[0] is series

        assert classifier_dependency.call_count == 3

        assert [
            call.args[0]
            for call in classifier_dependency.call_args_list
        ] == [" x ", 100, ""]

        assert result.affected_string_count == 2

    def test_forbidden_full_type_aggregation(self):

        with patch.object(
            service,
            "collect_type_evidence",
            side_effect=AssertionError(
                "Unnecessary full-column aggregation."
            ),
        ):

            result = service.collect_text_evidence(
                pd.Series([" x ", None], dtype=object)
            )

        assert result.affected_string_count == 1

    def test_all_missing_skips_classifier(self):

        with patch.object(
            service,
            "classify_physical_scalar",
            side_effect=AssertionError(
                "Missing observations must not be classified."
            ),
        ):

            result = service.collect_text_evidence(
                pd.Series(
                    [None, pd.NA, pd.NaT],
                    dtype=object,
                )
            )

        assert result.missing_count == 3
        assert result.string_count == 0
        assert result.affected_string_count == 0

    def test_missing_dependency_failure_stops_classification(self):

        failure = service.DataQualityError(
            "Injected missing detection failure"
        )

        with (
            patch.object(
                service,
                "collect_missing_mask",
                side_effect=failure,
            ),
            patch.object(
                service,
                "classify_physical_scalar",
                side_effect=AssertionError(
                    "Classification must not proceed."
                ),
            ),
            pytest.raises(
                service.DataQualityError
            ) as captured,
        ):

            service.collect_text_evidence(
                pd.Series(["x"], dtype=object)
            )

        assert captured.value is failure


class TestTextSourcePreservation:

    @pytest.mark.parametrize(
        "dtype",
        ["object", "string", "category"],
    )
    def test_source_preservation(self, dtype):

        series = pd.Series(
            [" x ", "", "x  y", None],
            dtype=dtype,
            name="customer",
            index=pd.Index(
                [9, 9, 2, 1],
                name="source_index",
            ),
        )

        snapshot = series.copy(deep=True)

        assert_evidence(series)

        pd.testing.assert_series_equal(
            series,
            snapshot,
            check_exact=True,
            check_dtype=True,
        )

    @pytest.mark.parametrize(
        "dtype",
        ["object", "string", "category"],
    )
    def test_serialization_round_trip(self, dtype):

        result = assert_evidence(
            pd.Series(
                [" x ", "", "x  y", None],
                dtype=dtype,
            )
        )

        restored = TextQualityEvidence.model_validate_json(
            result.model_dump_json()
        )

        assert restored == result

    def test_deterministic_repeated_assessment(self):

        series = pd.Series(
            [" x ", "", None, 100, "x  y"],
            dtype=object,
        )

        first = assert_evidence(series)

        for _ in range(5):

            subsequent = assert_evidence(series)

            assert subsequent == first
            assert subsequent.model_dump_json() == (
                first.model_dump_json()
            )

    def test_index_labels_do_not_change_evidence(self):

        values = [" x ", None, "", "x  y"]

        default = assert_evidence(
            pd.Series(values, dtype=object)
        )

        duplicate_index = assert_evidence(
            pd.Series(
                values,
                dtype=object,
                index=[7, 7, 7, 7],
            )
        )

        multi_index = assert_evidence(
            pd.Series(
                values,
                dtype=object,
                index=pd.MultiIndex.from_tuples(
                    [
                        ("A", 1),
                        ("A", 1),
                        ("B", 2),
                        ("B", 3),
                    ]
                ),
            )
        )

        assert default == duplicate_index == multi_index

    def test_nested_objects_are_not_modified(self):

        nested_list = [" x "]
        nested_dict = {"name": " x "}

        series = pd.Series(
            [nested_list, nested_dict, " x "],
            dtype=object,
        )

        result = assert_evidence(series)

        assert nested_list == [" x "]
        assert nested_dict == {"name": " x "}

        assert series.iloc[0] is nested_list
        assert series.iloc[1] is nested_dict

        assert result.string_count == 1
        assert result.affected_string_count == 1

    def test_failure_preserves_source(self):

        series = pd.Series(
            [" x ", None, "y"],
            dtype=object,
        )

        snapshot = series.copy(deep=True)

        with (
            patch.object(
                service,
                "classify_physical_scalar",
                side_effect=RuntimeError(
                    "Injected classifier failure"
                ),
            ),
            pytest.raises(RuntimeError),
        ):

            service.collect_text_evidence(series)

        pd.testing.assert_series_equal(
            series,
            snapshot,
            check_exact=True,
        )
