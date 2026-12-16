"""Permanent datetime source contract validation tests."""

from dataclasses import replace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from app.tools import datetime_conversion as dc


# ==========================================================
# REUSABLE FIXTURES
# ==========================================================


@pytest.fixture
def evidence_factory():
    """Construct fresh, structurally valid datetime evidence."""

    def build(
        values,
        *,
        column="event_time",
        date_format=None,
        errors="raise",
        utc=False,
        index=None,
        dtype=object,
    ):
        series = pd.Series(
            values,
            index=index,
            dtype=dtype,
            name=column,
        )

        df = series.to_frame()

        analysis = dc.analyze_datetime_column(
            df,
            column,
            date_format=date_format,
            errors=errors,
            utc=utc,
        )

        plan = dc.build_datetime_storage_plan(
            analysis
        )

        dc.validate_datetime_plan_structure(
            analysis,
            plan,
        )

        return df, analysis, plan

    return build


@pytest.fixture
def strict_evidence(evidence_factory):
    """Valid dates and datetimes under strict conversion."""

    return evidence_factory([
        "1969-12-31",
        "1970-01-01",
        "1970-01-02T12:30:00",
        None,
        "2026-01-01",
    ])


@pytest.fixture
def coercion_evidence(evidence_factory):
    """Valid, originally missing and coerced observations."""

    return evidence_factory(
        [
            "1970-01-01",
            None,
            "invalid-date",
            "1970-01-02T12:30:00",
            "bad-date",
            "1969-12-31",
        ],
        errors="coerce",
    )


@pytest.fixture
def explicit_format_evidence(evidence_factory):
    """Dates parsed using an explicit calendar format."""

    return evidence_factory(
        [
            "31/12/1969",
            "01/01/1970",
            None,
            "16/12/2026",
        ],
        date_format="%d/%m/%Y",
    )


@pytest.fixture
def timezone_evidence(evidence_factory):
    """Timezone-aware observations sharing a fixed offset."""

    return evidence_factory([
        "2026-01-01T12:30:00+05:30",
        None,
        "2026-01-02T15:45:00+05:30",
    ])


@pytest.fixture
def utc_evidence(evidence_factory):
    """Timezone-aware observations with differing offsets."""

    return evidence_factory(
        [
            "2026-01-01T12:30:00+05:30",
            "2026-01-01T12:30:00-05:00",
            None,
            "2026-01-01T12:30:00Z",
        ],
        utc=True,
    )


# ==========================================================
# FIXTURE BASELINE VERIFICATION
# ==========================================================


class TestSourceContractFixtures:

    @pytest.mark.parametrize(
        (
            "fixture_name, expected_total, expected_valid, "
            "expected_missing, expected_invalid, "
            "expected_offset, expected_utc"
        ),
        [
            (
                "strict_evidence",
                5, 4, 1, 0, None, False,
            ),
            (
                "coercion_evidence",
                6, 3, 1, 2, None, False,
            ),
            (
                "explicit_format_evidence",
                4, 3, 1, 0, None, False,
            ),
            (
                "timezone_evidence",
                3, 2, 1, 0, 330, False,
            ),
            (
                "utc_evidence",
                4, 3, 1, 0, 0, True,
            ),
        ],
    )
    def test_fixture_baseline(
        self,
        request,
        fixture_name,
        expected_total,
        expected_valid,
        expected_missing,
        expected_invalid,
        expected_offset,
        expected_utc,
    ):
        df, analysis, plan = request.getfixturevalue(
            fixture_name
        )

        assert len(df) == expected_total
        assert analysis.column == "event_time"
        assert plan.column == "event_time"

        assert analysis.source_dtype == "object"

        assert analysis.total_count == expected_total
        assert plan.total_count == expected_total

        assert analysis.valid_count == expected_valid
        assert plan.valid_count == expected_valid

        assert (
            analysis.original_missing_count
            == expected_missing
        )

        assert (
            plan.original_missing_count
            == expected_missing
        )

        assert analysis.invalid_count == expected_invalid
        assert plan.invalid_count == expected_invalid

        assert (
            plan.timezone_offset_minutes
            == expected_offset
        )

        assert analysis.utc is expected_utc
        assert plan.utc is expected_utc

        assert len(plan.storage_ticks) == expected_total

        assert len(plan.missing_positions) == (
            expected_missing + expected_invalid
        )

        assert len(plan.coerced_positions) == (
            expected_invalid
        )

        assert dc.validate_datetime_plan_structure(
            analysis,
            plan,
        ) is None

    def test_coercion_fixture_positions(
        self,
        coercion_evidence,
    ):
        df, analysis, plan = coercion_evidence

        assert analysis.coerced_positions == (2, 4)
        assert plan.coerced_positions == (2, 4)
        assert plan.missing_positions == (1, 2, 4)

        assert df.iloc[1, 0] is None
        assert df.iloc[2, 0] == "invalid-date"
        assert df.iloc[4, 0] == "bad-date"

    def test_explicit_format_fixture(
        self,
        explicit_format_evidence,
    ):
        _, analysis, _ = explicit_format_evidence

        assert analysis.date_format == "%d/%m/%Y"
        assert analysis.errors == "raise"
        assert analysis.date_count == 3
        assert analysis.datetime_count == 0

    def test_timezone_fixture(
        self,
        timezone_evidence,
    ):
        _, analysis, plan = timezone_evidence

        assert analysis.timezone_offsets == (330,)
        assert analysis.aware_count == 2
        assert analysis.naive_count == 0
        assert plan.timezone_offset_minutes == 330

    def test_utc_fixture(
        self,
        utc_evidence,
    ):
        _, analysis, plan = utc_evidence

        assert analysis.timezone_offsets == (
            -300,
            0,
            330,
        )

        assert analysis.aware_count == 3
        assert analysis.naive_count == 0
        assert plan.timezone_offset_minutes == 0

    def test_factory_returns_fresh_evidence(
        self,
        evidence_factory,
    ):
        values = ["1970-01-01", None]

        first_df, first_analysis, first_plan = (
            evidence_factory(values)
        )

        second_df, second_analysis, second_plan = (
            evidence_factory(values)
        )

        assert first_df is not second_df
        assert first_analysis is not second_analysis
        assert first_plan is not second_plan

        pd.testing.assert_frame_equal(
            first_df,
            second_df,
            check_exact=True,
        )

        first_df.iloc[0, 0] = "2026-01-01"

        assert second_df.iloc[0, 0] == "1970-01-01"

        assert second_analysis.parsed_values[0].value == (
            pd.Timestamp("1970-01-01")
        )


# ==========================================================
# VALID SOURCE CONTRACT ACCEPTANCE TESTS
# ==========================================================


class TestValidSourceContract:

    @pytest.mark.parametrize(
        "fixture_name, date_format, errors, utc",
        [
            (
                "strict_evidence",
                None,
                "raise",
                False,
            ),
            (
                "coercion_evidence",
                None,
                "coerce",
                False,
            ),
            (
                "explicit_format_evidence",
                "%d/%m/%Y",
                "raise",
                False,
            ),
            (
                "timezone_evidence",
                None,
                "raise",
                False,
            ),
            (
                "utc_evidence",
                None,
                "raise",
                True,
            ),
        ],
    )
    def test_supported_conversion_configurations(
        self,
        request,
        fixture_name,
        date_format,
        errors,
        utc,
    ):
        df, analysis, plan = request.getfixturevalue(
            fixture_name
        )

        snapshot = df.copy(deep=True)

        result = dc.validate_datetime_source_contract(
            df,
            analysis,
            plan,
            column="event_time",
            date_format=date_format,
            errors=errors,
            utc=utc,
        )

        assert isinstance(result, pd.Series)

        pd.testing.assert_series_equal(
            result,
            snapshot["event_time"],
            check_exact=True,
        )

        pd.testing.assert_frame_equal(
            df,
            snapshot,
            check_exact=True,
        )

    def test_default_configuration(
        self,
        strict_evidence,
    ):
        df, analysis, plan = strict_evidence

        result = dc.validate_datetime_source_contract(
            df,
            analysis,
            plan,
            column="event_time",
        )

        pd.testing.assert_series_equal(
            result,
            df["event_time"],
            check_exact=True,
        )

    @pytest.mark.parametrize(
        "value",
        [
            "1969-12-31",
            "1970-01-01",
            "2026-12-16",
            "2026-01-01T12:30:00",
            "2026-01-01T00:00:00.000000001",
        ],
    )
    def test_single_observation(
        self,
        evidence_factory,
        value,
    ):
        df, analysis, plan = evidence_factory(
            [value]
        )

        result = dc.validate_datetime_source_contract(
            df,
            analysis,
            plan,
            column="event_time",
        )

        assert len(result) == 1
        assert result.iloc[0] == value

        pd.testing.assert_series_equal(
            result,
            df["event_time"],
            check_exact=True,
        )

    @pytest.mark.parametrize(
        "index",
        [
            pd.Index([10, 10, 20]),
            pd.Index([100, 500, 900]),
            pd.Index([30, 10, 20]),
            pd.Index(
                ["row_c", "row_a", "row_b"]
            ),
            pd.Index(
                [10, 20, 30],
                name="record_id",
            ),
            pd.Index(
                ["same", "same", "other"],
                name="source_id",
            ),
        ],
    )
    def test_source_index_preservation(
        self,
        evidence_factory,
        index,
    ):
        df, analysis, plan = evidence_factory(
            [
                "1970-01-01",
                None,
                "2026-01-01",
            ],
            index=index,
        )

        result = dc.validate_datetime_source_contract(
            df,
            analysis,
            plan,
            column="event_time",
        )

        pd.testing.assert_index_equal(
            result.index,
            index,
            exact=True,
        )

        pd.testing.assert_series_equal(
            result,
            df["event_time"],
            check_exact=True,
        )

    @pytest.mark.parametrize(
        "dtype",
        [
            object,
            pd.StringDtype(storage="python"),
            "datetime64[s]",
            "datetime64[ms]",
            "datetime64[us]",
            "datetime64[ns]",
        ],
    )
    def test_supported_source_dtypes(
        self,
        evidence_factory,
        dtype,
    ):
        df, analysis, plan = evidence_factory(
            [
                "1970-01-01",
                None,
                "2026-01-01",
            ],
            dtype=dtype,
        )

        result = dc.validate_datetime_source_contract(
            df,
            analysis,
            plan,
            column="event_time",
        )

        assert result.dtype == df["event_time"].dtype

        assert str(result.dtype) == (
            analysis.source_dtype
        )

        pd.testing.assert_series_equal(
            result,
            df["event_time"],
            check_exact=True,
        )

    @pytest.mark.parametrize(
        "column",
        [
            "Order Date",
            "created_at",
            "EventTimestamp",
            "transaction-date",
            "date_of_purchase",
        ],
    )
    def test_custom_column_names(
        self,
        evidence_factory,
        column,
    ):
        df, analysis, plan = evidence_factory(
            [
                "1970-01-01",
                "2026-01-01",
            ],
            column=column,
        )

        result = dc.validate_datetime_source_contract(
            df,
            analysis,
            plan,
            column=column,
        )

        assert result.name == column

        pd.testing.assert_series_equal(
            result,
            df[column],
            check_exact=True,
        )

    def test_additional_columns_are_preserved(
        self,
        strict_evidence,
    ):
        df, analysis, plan = strict_evidence

        df.insert(
            0,
            "order_id",
            [1001, 1002, 1003, 1004, 1005],
        )

        df["sales"] = [
            100.0,
            200.0,
            300.0,
            400.0,
            500.0,
        ]

        df["region"] = [
            "West",
            "East",
            "North",
            "South",
            "West",
        ]

        snapshot = df.copy(deep=True)

        result = dc.validate_datetime_source_contract(
            df,
            analysis,
            plan,
            column="event_time",
        )

        pd.testing.assert_series_equal(
            result,
            snapshot["event_time"],
            check_exact=True,
        )

        pd.testing.assert_frame_equal(
            df,
            snapshot,
            check_exact=True,
        )

    def test_coercion_preserves_original_source_text(
        self,
        coercion_evidence,
    ):
        df, analysis, plan = coercion_evidence

        result = dc.validate_datetime_source_contract(
            df,
            analysis,
            plan,
            column="event_time",
            errors="coerce",
        )

        assert result.iloc[1] is None
        assert result.iloc[2] == "invalid-date"
        assert result.iloc[4] == "bad-date"

        assert analysis.coerced_positions == (2, 4)
        assert plan.missing_positions == (1, 2, 4)

        pd.testing.assert_series_equal(
            result,
            df["event_time"],
            check_exact=True,
        )

    def test_utc_contract_preserves_original_offsets(
        self,
        utc_evidence,
    ):
        df, analysis, plan = utc_evidence

        snapshot = df.copy(deep=True)

        result = dc.validate_datetime_source_contract(
            df,
            analysis,
            plan,
            column="event_time",
            utc=True,
        )

        assert result.iloc[0] == (
            "2026-01-01T12:30:00+05:30"
        )

        assert result.iloc[1] == (
            "2026-01-01T12:30:00-05:00"
        )

        assert result.iloc[3] == (
            "2026-01-01T12:30:00Z"
        )

        assert plan.timezone_offset_minutes == 0

        pd.testing.assert_series_equal(
            result,
            snapshot["event_time"],
            check_exact=True,
        )

        pd.testing.assert_frame_equal(
            df,
            snapshot,
            check_exact=True,
        )


# ==========================================================
# SOURCE-SPECIFIC CONTRACT REJECTION TESTS
# ==========================================================


class TestSourceContractRejections:

    @staticmethod
    def assert_source_rejected(
        df,
        analysis,
        plan,
        *,
        column="event_time",
        date_format=None,
        errors="raise",
        utc=False,
    ):
        """Reject source mismatches after structural validation."""

        snapshot = df.copy(deep=True)

        # Ensure that the rejection originates from the
        # source contract rather than structural corruption.

        assert dc.validate_datetime_plan_structure(
            analysis,
            plan,
        ) is None

        with pytest.raises(dc.DatetimeSafetyError) as exc_info:

            dc.validate_datetime_source_contract(
                df,
                analysis,
                plan,
                column=column,
                date_format=date_format,
                errors=errors,
                utc=utc,
            )

        assert str(exc_info.value).strip()

        pd.testing.assert_frame_equal(
            df,
            snapshot,
            check_exact=True,
        )

        return str(exc_info.value)

    def test_coordinated_column_mismatch(
        self,
        strict_evidence,
    ):
        df, analysis, plan = strict_evidence

        df["other_date"] = df["event_time"].copy()

        corrupted_analysis = replace(
            analysis,
            column="other_date",
        )

        corrupted_plan = replace(
            plan,
            column="other_date",
        )

        assert corrupted_analysis.column == (
            corrupted_plan.column
        )

        assert corrupted_analysis.column != "event_time"

        self.assert_source_rejected(
            df,
            corrupted_analysis,
            corrupted_plan,
            column="event_time",
        )

    def test_date_format_mismatch(
        self,
        strict_evidence,
    ):
        df, analysis, plan = strict_evidence

        assert analysis.date_format is None

        self.assert_source_rejected(
            df,
            analysis,
            plan,
            date_format="%Y-%m-%d",
        )

    def test_error_policy_mismatch(
        self,
        strict_evidence,
    ):
        df, analysis, plan = strict_evidence

        assert analysis.errors == "raise"

        self.assert_source_rejected(
            df,
            analysis,
            plan,
            errors="coerce",
        )

    def test_utc_policy_mismatch(
        self,
        timezone_evidence,
    ):
        df, analysis, plan = timezone_evidence

        assert analysis.utc is False
        assert plan.utc is False

        self.assert_source_rejected(
            df,
            analysis,
            plan,
            utc=True,
        )

    def test_source_dtype_mismatch(
        self,
        strict_evidence,
    ):
        df, analysis, plan = strict_evidence

        modified_df = df.copy(deep=True)

        modified_df["event_time"] = (
            modified_df["event_time"].astype(
                pd.StringDtype(storage="python")
            )
        )

        assert str(
            modified_df["event_time"].dtype
        ) != analysis.source_dtype

        assert len(modified_df) == analysis.total_count

        self.assert_source_rejected(
            modified_df,
            analysis,
            plan,
        )

    def test_source_row_count_increased(
        self,
        strict_evidence,
    ):
        df, analysis, plan = strict_evidence

        modified_df = pd.concat(
            [df, df.iloc[[0]]],
            ignore_index=True,
        )

        assert len(modified_df) == (
            analysis.total_count + 1
        )

        assert str(
            modified_df["event_time"].dtype
        ) == analysis.source_dtype

        self.assert_source_rejected(
            modified_df,
            analysis,
            plan,
        )

    def test_source_row_count_decreased(
        self,
        strict_evidence,
    ):
        df, analysis, plan = strict_evidence

        modified_df = df.iloc[:-1].copy(deep=True)

        assert len(modified_df) == (
            analysis.total_count - 1
        )

        assert str(
            modified_df["event_time"].dtype
        ) == analysis.source_dtype

        self.assert_source_rejected(
            modified_df,
            analysis,
            plan,
        )

    def test_coordinated_observation_count_mismatch(
        self,
        strict_evidence,
        evidence_factory,
    ):
        df, _, _ = strict_evidence

        # Generate internally valid evidence for a
        # different source with fewer observations.

        _, wrong_analysis, wrong_plan = (
            evidence_factory([
                "1969-12-31",
                "1970-01-01",
            ])
        )

        assert wrong_analysis.total_count == 2
        assert wrong_plan.total_count == 2
        assert len(df) == 5

        assert wrong_analysis.column == "event_time"

        assert wrong_analysis.source_dtype == (
            str(df["event_time"].dtype)
        )

        self.assert_source_rejected(
            df,
            wrong_analysis,
            wrong_plan,
        )


# ==========================================================
# F.3.G.2.D.2.B - INVALID SOURCE CONTRACT INPUTS
# ==========================================================

class TestDatetimeSourceContractInvalidInputs:
    """Verify rejection of malformed source contract inputs."""

    import pytest

    @pytest.fixture
    def invalid_input_baseline(self):
        """Create fresh valid evidence for each rejection test."""

        import pandas as pd

        from app.tools import datetime_conversion as dc

        df = pd.DataFrame({
            "event_time": pd.Series(
                [
                    "1969-12-31",
                    "1970-01-01",
                    None,
                    "2026-01-01T12:30:00",
                    "2026-12-16",
                ],
                dtype=object,
            )
        })

        analysis = dc.analyze_datetime_column(
            df,
            column="event_time",
        )

        plan = dc.build_datetime_storage_plan(
            analysis
        )

        source = dc.validate_datetime_source_contract(
            df,
            analysis,
            plan,
            column="event_time",
        )

        pd.testing.assert_series_equal(
            source,
            df["event_time"],
            check_exact=True,
        )

        return df, analysis, plan

    @staticmethod
    def assert_safety_rejection(
        source,
        analysis,
        plan,
        expected_message,
        **overrides,
    ):
        """Verify the rejection reason and source preservation."""

        import re

        import pandas as pd
        import pytest

        from app.tools import datetime_conversion as dc

        configuration = {
            "column": "event_time",
            "date_format": None,
            "errors": "raise",
            "utc": False,
        }

        configuration.update(overrides)

        snapshot = (
            source.copy(deep=True)
            if isinstance(
                source,
                (pd.DataFrame, pd.Series),
            )
            else None
        )

        try:
            with pytest.raises(
                dc.DatetimeSafetyError,
                match=(
                    "^"
                    + re.escape(expected_message)
                    + "$"
                ),
            ) as captured:

                dc.validate_datetime_source_contract(
                    source,
                    analysis,
                    plan,
                    **configuration,
                )

            assert (
                type(captured.value)
                is dc.DatetimeSafetyError
            )

        finally:
            if isinstance(source, pd.DataFrame):
                pd.testing.assert_frame_equal(
                    source,
                    snapshot,
                    check_exact=True,
                )

            elif isinstance(source, pd.Series):
                pd.testing.assert_series_equal(
                    source,
                    snapshot,
                    check_exact=True,
                )

    # ======================================================
    # CATEGORY 1 - INVALID DATAFRAME INPUTS
    # ======================================================

    @pytest.mark.parametrize(
        "source_kind, expected_message",
        [
            pytest.param(
                "none",
                "Datetime conversion requires a pandas DataFrame.",
                id="none-source",
            ),
            pytest.param(
                "list",
                "Datetime conversion requires a pandas DataFrame.",
                id="list-source",
            ),
            pytest.param(
                "series",
                "Datetime conversion requires a pandas DataFrame.",
                id="series-source",
            ),
            pytest.param(
                "empty",
                "Datetime conversion requires a non-empty DataFrame.",
                id="empty-dataframe",
            ),
            pytest.param(
                "duplicate-columns",
                "Duplicate DataFrame column names are unsupported.",
                id="duplicate-columns",
            ),
            pytest.param(
                "multiindex",
                "MultiIndex columns are unsupported.",
                id="multiindex-columns",
            ),
        ],
    )
    def test_rejects_invalid_dataframe(
        self,
        invalid_input_baseline,
        source_kind,
        expected_message,
    ):
        import pandas as pd

        df, analysis, plan = invalid_input_baseline

        original = df.copy(deep=True)

        if source_kind == "none":
            candidate = None

        elif source_kind == "list":
            candidate = []

        elif source_kind == "series":
            candidate = df["event_time"]

        elif source_kind == "empty":
            candidate = df.iloc[:0].copy()

        elif source_kind == "duplicate-columns":
            candidate = pd.concat(
                [df, df],
                axis=1,
            )

        elif source_kind == "multiindex":
            candidate = df.copy(deep=True)

            candidate.columns = (
                pd.MultiIndex.from_tuples(
                    [("event", "time")]
                )
            )

        else:
            raise AssertionError(
                f"Unknown test source kind: {source_kind}"
            )

        self.assert_safety_rejection(
            candidate,
            analysis,
            plan,
            expected_message,
        )

        pd.testing.assert_frame_equal(
            df,
            original,
            check_exact=True,
        )

        if source_kind == "list":
            assert candidate == []

    # ======================================================
    # CATEGORY 2 - INVALID COLUMN ARGUMENTS
    # ======================================================

    @pytest.mark.parametrize(
        "column, expected_message",
        [
            pytest.param(
                None,
                "Target column name must be a string.",
                id="none-column",
            ),
            pytest.param(
                123,
                "Target column name must be a string.",
                id="integer-column",
            ),
            pytest.param(
                "",
                "Target column name cannot be blank.",
                id="empty-column",
            ),
            pytest.param(
                "   ",
                "Target column name cannot be blank.",
                id="whitespace-column",
            ),
            pytest.param(
                "unknown_date",
                "Target column does not exist: 'unknown_date'.",
                id="unknown-column",
            ),
        ],
    )
    def test_rejects_invalid_column(
        self,
        invalid_input_baseline,
        column,
        expected_message,
    ):
        df, analysis, plan = invalid_input_baseline

        self.assert_safety_rejection(
            df,
            analysis,
            plan,
            expected_message,
            column=column,
        )

    # ======================================================
    # CATEGORY 3 - INVALID CONVERSION CONFIGURATIONS
    # ======================================================

    @pytest.mark.parametrize(
        "argument, value, expected_message",
        [
            pytest.param(
                "errors",
                "ignore",
                "Datetime error policy must be raise or coerce.",
                id="unsupported-error-policy",
            ),
            pytest.param(
                "errors",
                None,
                "Datetime error policy must be a string.",
                id="none-error-policy",
            ),
            pytest.param(
                "errors",
                True,
                "Datetime error policy must be a string.",
                id="boolean-error-policy",
            ),
            pytest.param(
                "utc",
                1,
                "UTC configuration must be a Boolean.",
                id="integer-utc",
            ),
            pytest.param(
                "utc",
                "true",
                "UTC configuration must be a Boolean.",
                id="string-utc",
            ),
            pytest.param(
                "utc",
                "numpy-bool",
                "UTC configuration must be a Boolean.",
                id="numpy-boolean-utc",
            ),
            pytest.param(
                "date_format",
                123,
                "Datetime format must be a string or None.",
                id="integer-format",
            ),
            pytest.param(
                "date_format",
                "",
                "Datetime format cannot be blank.",
                id="empty-format",
            ),
            pytest.param(
                "date_format",
                "%y-%m-%d",
                "Unsupported datetime directive: %y",
                id="unsupported-directive",
            ),
        ],
    )
    def test_rejects_invalid_configuration(
        self,
        invalid_input_baseline,
        argument,
        value,
        expected_message,
    ):
        import numpy as np

        df, analysis, plan = invalid_input_baseline

        if (
            argument == "utc"
            and value == "numpy-bool"
        ):
            value = np.bool_(True)

        self.assert_safety_rejection(
            df,
            analysis,
            plan,
            expected_message,
            **{argument: value},
        )

    # ======================================================
    # CATEGORY 4 - INVALID EVIDENCE OBJECT TYPES
    # ======================================================

    @pytest.mark.parametrize(
        "evidence_kind, value_kind, expected_message",
        [
            pytest.param(
                "analysis",
                "none",
                "Expected a DatetimeColumnAnalysis instance.",
                id="none-analysis",
            ),
            pytest.param(
                "analysis",
                "dictionary",
                "Expected a DatetimeColumnAnalysis instance.",
                id="dictionary-analysis",
            ),
            pytest.param(
                "analysis",
                "string",
                "Expected a DatetimeColumnAnalysis instance.",
                id="string-analysis",
            ),
            pytest.param(
                "plan",
                "none",
                "Expected a DatetimeStoragePlan instance.",
                id="none-plan",
            ),
            pytest.param(
                "plan",
                "dictionary",
                "Expected a DatetimeStoragePlan instance.",
                id="dictionary-plan",
            ),
            pytest.param(
                "plan",
                "string",
                "Expected a DatetimeStoragePlan instance.",
                id="string-plan",
            ),
        ],
    )
    def test_rejects_invalid_evidence_type(
        self,
        invalid_input_baseline,
        evidence_kind,
        value_kind,
        expected_message,
    ):
        df, analysis, plan = invalid_input_baseline

        invalid_values = {
            "none": None,
            "dictionary": {},
            "string": "invalid",
        }

        value = invalid_values[value_kind]

        candidate_analysis = (
            value
            if evidence_kind == "analysis"
            else analysis
        )

        candidate_plan = (
            value
            if evidence_kind == "plan"
            else plan
        )

        self.assert_safety_rejection(
            df,
            candidate_analysis,
            candidate_plan,
            expected_message,
        )

        if value_kind == "dictionary":
            assert value == {}


# ==========================================================
# F.3.G.2.D.2.C - STRUCTURAL CORRUPTION TESTS
# ==========================================================


class TestDatetimeSourceContractStructuralCorruption:
    """Reject corrupted evidence at the source contract boundary."""

    @staticmethod
    def assert_structural_rejection(
        df,
        analysis,
        plan,
        expected_message,
    ):
        """Verify both validation layers reject corrupted evidence."""

        import re

        source_snapshot = df.copy(deep=True)

        expected_pattern = (
            "^" + re.escape(expected_message) + "$"
        )

        try:
            # Layer 1: Direct structural validation.

            with pytest.raises(
                dc.DatetimeSafetyError,
                match=expected_pattern,
            ) as structural_error:

                dc.validate_datetime_plan_structure(
                    analysis,
                    plan,
                )

            assert (
                type(structural_error.value)
                is dc.DatetimeSafetyError
            )

            # Layer 2: Source contract integration.

            with pytest.raises(
                dc.DatetimeSafetyError,
                match=expected_pattern,
            ) as contract_error:

                dc.validate_datetime_source_contract(
                    df,
                    analysis,
                    plan,
                    column="event_time",
                )

            assert (
                type(contract_error.value)
                is dc.DatetimeSafetyError
            )

            assert str(structural_error.value) == (
                str(contract_error.value)
            )

        finally:
            pd.testing.assert_frame_equal(
                df,
                source_snapshot,
                check_exact=True,
            )

    @staticmethod
    def assert_valid_baseline(
        df,
        analysis,
        plan,
    ):
        """Ensure valid evidence remains usable."""

        assert dc.validate_datetime_plan_structure(
            analysis,
            plan,
        ) is None

        source = dc.validate_datetime_source_contract(
            df,
            analysis,
            plan,
            column="event_time",
        )

        pd.testing.assert_series_equal(
            source,
            df["event_time"],
            check_exact=True,
        )

    # ======================================================
    # CATEGORY 1 - ANALYSIS CORRUPTION
    # ======================================================

    @pytest.mark.parametrize(
        "field, value_factory, expected_message",
        [
            pytest.param(
                "column",
                lambda analysis: "other_date",
                "Datetime plan column mismatch.",
                id="analysis-column-mismatch",
            ),
            pytest.param(
                "total_count",
                lambda analysis: 999,
                "Datetime analysis observation conservation mismatch.",
                id="analysis-total-count",
            ),
            pytest.param(
                "valid_count",
                lambda analysis: True,
                "Analysis valid_count must be a native Python integer.",
                id="analysis-boolean-count",
            ),
            pytest.param(
                "original_missing_count",
                lambda analysis: -1,
                "Analysis original_missing_count must not be negative.",
                id="analysis-negative-missing-count",
            ),
            pytest.param(
                "date_count",
                lambda analysis: 999,
                "Datetime semantic count mismatch.",
                id="analysis-semantic-count",
            ),
            pytest.param(
                "parsed_values",
                lambda analysis: analysis.parsed_values[:-1],
                "Parsed datetime observation length mismatch.",
                id="analysis-truncated-observations",
            ),
            pytest.param(
                "parsed_values",
                lambda analysis: list(analysis.parsed_values),
                "Parsed datetime observations must be a tuple.",
                id="analysis-invalid-observation-container",
            ),
        ],
    )
    def test_rejects_corrupted_analysis(
        self,
        strict_evidence,
        field,
        value_factory,
        expected_message,
    ):
        from copy import deepcopy

        df, analysis, plan = strict_evidence

        original_analysis = deepcopy(analysis)
        original_plan = deepcopy(plan)
        original_source = df.copy(deep=True)

        self.assert_valid_baseline(
            df,
            analysis,
            plan,
        )

        corrupted_analysis = replace(
            analysis,
            **{field: value_factory(analysis)},
        )

        assert type(corrupted_analysis) is (
            dc.DatetimeColumnAnalysis
        )

        assert corrupted_analysis is not analysis

        self.assert_structural_rejection(
            df,
            corrupted_analysis,
            plan,
            expected_message,
        )

        # Original evidence must remain unchanged.

        assert analysis == original_analysis
        assert plan == original_plan

        pd.testing.assert_frame_equal(
            df,
            original_source,
            check_exact=True,
        )

        # Rejection must not invalidate the original evidence.

        self.assert_valid_baseline(
            df,
            analysis,
            plan,
        )

    # ======================================================
    # CATEGORY 2 - STORAGE PLAN CORRUPTION
    # ======================================================

    @pytest.mark.parametrize(
        "field, value_factory, expected_message",
        [
            pytest.param(
                "column",
                lambda plan: "other_date",
                "Datetime plan column mismatch.",
                id="plan-column-mismatch",
            ),
            pytest.param(
                "target_unit",
                lambda plan: "minutes",
                "Unsupported datetime storage unit: 'minutes'.",
                id="plan-unsupported-storage-unit",
            ),
            pytest.param(
                "total_count",
                lambda plan: 999,
                "Datetime plan observation conservation mismatch.",
                id="plan-total-count",
            ),
            pytest.param(
                "valid_count",
                lambda plan: True,
                "Plan valid_count must be a native Python integer.",
                id="plan-boolean-count",
            ),
            pytest.param(
                "missing_positions",
                lambda plan: (),
                "Plan missing positions count mismatch.",
                id="plan-missing-position-count",
            ),
            pytest.param(
                "storage_ticks",
                lambda plan: plan.storage_ticks[:-1],
                "Datetime storage tick length mismatch.",
                id="plan-truncated-storage-ticks",
            ),
            pytest.param(
                "storage_ticks",
                lambda plan: list(plan.storage_ticks),
                "Datetime storage ticks must be a tuple.",
                id="plan-invalid-tick-container",
            ),
        ],
    )
    def test_rejects_corrupted_storage_plan(
        self,
        strict_evidence,
        field,
        value_factory,
        expected_message,
    ):
        from copy import deepcopy

        df, analysis, plan = strict_evidence

        original_analysis = deepcopy(analysis)
        original_plan = deepcopy(plan)
        original_source = df.copy(deep=True)

        self.assert_valid_baseline(
            df,
            analysis,
            plan,
        )

        corrupted_plan = replace(
            plan,
            **{field: value_factory(plan)},
        )

        assert type(corrupted_plan) is (
            dc.DatetimeStoragePlan
        )

        assert corrupted_plan is not plan

        self.assert_structural_rejection(
            df,
            analysis,
            corrupted_plan,
            expected_message,
        )

        assert analysis == original_analysis
        assert plan == original_plan

        pd.testing.assert_frame_equal(
            df,
            original_source,
            check_exact=True,
        )

        self.assert_valid_baseline(
            df,
            analysis,
            plan,
        )


# ============================================================
# SOURCE CONTRACT PRESERVATION HELPERS
# ============================================================


def capture_source_contract_snapshot(
    df,
    analysis,
    plan,
):
    """Capture values and references before validation."""

    from copy import deepcopy
    from dataclasses import fields

    return {
        "source": df.copy(deep=True),
        "analysis_values": {
            field.name: deepcopy(
                getattr(analysis, field.name)
            )
            for field in fields(analysis)
        },
        "plan_values": {
            field.name: deepcopy(
                getattr(plan, field.name)
            )
            for field in fields(plan)
        },
        "analysis_references": {
            field.name: getattr(
                analysis,
                field.name,
            )
            for field in fields(analysis)
        },
        "plan_references": {
            field.name: getattr(
                plan,
                field.name,
            )
            for field in fields(plan)
        },
        "observation_references": tuple(
            analysis.parsed_values
        ),
        "timestamp_references": tuple(
            observation.value
            for observation in analysis.parsed_values
        ),
    }


def assert_source_contract_preserved(
    df,
    analysis,
    plan,
    snapshot,
):
    """Verify source values and evidence references."""

    from dataclasses import fields

    pd.testing.assert_frame_equal(
        df,
        snapshot["source"],
        check_exact=True,
        check_dtype=True,
        check_index_type=True,
        check_column_type=True,
        check_names=True,
    )

    for field in fields(analysis):

        name = field.name
        current = getattr(analysis, name)

        assert current == (
            snapshot["analysis_values"][name]
        ), f"Analysis value changed: {name}"

        assert current is (
            snapshot["analysis_references"][name]
        ), f"Analysis reference changed: {name}"

    for field in fields(plan):

        name = field.name
        current = getattr(plan, name)

        assert current == (
            snapshot["plan_values"][name]
        ), f"Plan value changed: {name}"

        assert current is (
            snapshot["plan_references"][name]
        ), f"Plan reference changed: {name}"

    assert len(analysis.parsed_values) == len(
        snapshot["observation_references"]
    )

    for position, observation in enumerate(
        analysis.parsed_values
    ):

        assert observation is (
            snapshot["observation_references"][position]
        ), f"Observation replaced at position {position}"

        assert observation.value is (
            snapshot["timestamp_references"][position]
        ), f"Timestamp replaced at position {position}"


class TestSourceContractPreservationHelpers:
    """Verify the preservation test infrastructure."""

    @pytest.mark.parametrize(
        "fixture_name",
        [
            "strict_evidence",
            "coercion_evidence",
            "explicit_format_evidence",
            "timezone_evidence",
            "utc_evidence",
        ],
    )
    def test_snapshot_accepts_unchanged_evidence(
        self,
        request,
        fixture_name,
    ):
        df, analysis, plan = (
            request.getfixturevalue(fixture_name)
        )

        snapshot = capture_source_contract_snapshot(
            df,
            analysis,
            plan,
        )

        assert_source_contract_preserved(
            df,
            analysis,
            plan,
            snapshot,
        )

    def test_snapshot_detects_source_value_change(
        self,
        strict_evidence,
    ):
        df, analysis, plan = strict_evidence

        snapshot = capture_source_contract_snapshot(
            df,
            analysis,
            plan,
        )

        changed = df.copy(deep=True)
        changed.iloc[0, 0] = "2000-01-01"

        with pytest.raises(AssertionError):

            assert_source_contract_preserved(
                changed,
                analysis,
                plan,
                snapshot,
            )

    def test_snapshot_detects_analysis_value_change(
        self,
        strict_evidence,
    ):
        df, analysis, plan = strict_evidence

        snapshot = capture_source_contract_snapshot(
            df,
            analysis,
            plan,
        )

        changed = replace(
            analysis,
            total_count=analysis.total_count + 1,
        )

        with pytest.raises(
            AssertionError,
            match="Analysis value changed: total_count",
        ):
            assert_source_contract_preserved(
                df,
                changed,
                plan,
                snapshot,
            )

    def test_snapshot_detects_plan_value_change(
        self,
        strict_evidence,
    ):
        df, analysis, plan = strict_evidence

        snapshot = capture_source_contract_snapshot(
            df,
            analysis,
            plan,
        )

        changed = replace(
            plan,
            total_count=plan.total_count + 1,
        )

        with pytest.raises(
            AssertionError,
            match="Plan value changed: total_count",
        ):
            assert_source_contract_preserved(
                df,
                analysis,
                changed,
                snapshot,
            )

    def test_snapshot_detects_replaced_analysis_container(
        self,
        strict_evidence,
    ):
        df, analysis, plan = strict_evidence

        snapshot = capture_source_contract_snapshot(
            df,
            analysis,
            plan,
        )

        replacement = tuple(
            list(analysis.parsed_values)
        )

        assert replacement == analysis.parsed_values
        assert replacement is not analysis.parsed_values

        changed = replace(
            analysis,
            parsed_values=replacement,
        )

        with pytest.raises(
            AssertionError,
            match="Analysis reference changed: parsed_values",
        ):
            assert_source_contract_preserved(
                df,
                changed,
                plan,
                snapshot,
            )

    def test_snapshot_detects_replaced_plan_container(
        self,
        strict_evidence,
    ):
        df, analysis, plan = strict_evidence

        snapshot = capture_source_contract_snapshot(
            df,
            analysis,
            plan,
        )

        replacement = tuple(
            list(plan.storage_ticks)
        )

        assert replacement == plan.storage_ticks
        assert replacement is not plan.storage_ticks

        changed = replace(
            plan,
            storage_ticks=replacement,
        )

        with pytest.raises(
            AssertionError,
            match="Plan reference changed: storage_ticks",
        ):
            assert_source_contract_preserved(
                df,
                analysis,
                changed,
                snapshot,
            )


# ============================================================
# F.3.G.2.E.2.B - SUCCESSFUL VALIDATION PRESERVATION
# ============================================================


class TestDatetimeSourceContractSuccessPreservation:
    """Verify preservation during successful validation."""

    @pytest.mark.parametrize(
        "fixture_name",
        [
            pytest.param(
                "strict_evidence",
                id="strict-conversion",
            ),
            pytest.param(
                "coercion_evidence",
                id="coercion-policy",
            ),
            pytest.param(
                "explicit_format_evidence",
                id="explicit-date-format",
            ),
            pytest.param(
                "timezone_evidence",
                id="fixed-timezone-offset",
            ),
            pytest.param(
                "utc_evidence",
                id="utc-normalization-policy",
            ),
        ],
    )
    def test_successful_validation_preserves_evidence(
        self,
        request,
        fixture_name,
    ):
        df, analysis, plan = (
            request.getfixturevalue(fixture_name)
        )

        snapshot = capture_source_contract_snapshot(
            df,
            analysis,
            plan,
        )

        expected_source = snapshot["source"][
            analysis.column
        ]

        try:

            result = dc.validate_datetime_source_contract(
                df,
                analysis,
                plan,
                column=analysis.column,
                date_format=analysis.date_format,
                errors=analysis.errors,
                utc=analysis.utc,
            )

            assert isinstance(result, pd.Series)

            pd.testing.assert_series_equal(
                result,
                expected_source,
                check_exact=True,
                check_dtype=True,
                check_index_type=True,
                check_names=True,
            )

        finally:

            assert_source_contract_preserved(
                df,
                analysis,
                plan,
                snapshot,
            )


# ============================================================
# F.3.G.2.E.2.C - REJECTED VALIDATION PRESERVATION
# ============================================================


class TestDatetimeSourceContractRejectionPreservation:
    """Verify input preservation during rejected validation."""

    @pytest.mark.parametrize(
        "scenario",
        [
            "incorrect-column",
            "incorrect-date-format",
            "incorrect-error-policy",
            "incorrect-utc-policy",
            "missing-source-column",
            "changed-source-dtype",
            "changed-source-row-count",
            "corrupted-analysis-count",
            "corrupted-plan-count",
            "corrupted-storage-tick",
        ],
    )
    def test_rejected_validation_preserves_evidence(
        self,
        strict_evidence,
        scenario,
    ):
        df, analysis, plan = strict_evidence

        baseline_snapshot = (
            capture_source_contract_snapshot(
                df,
                analysis,
                plan,
            )
        )

        rejected_df = df.copy(deep=True)
        rejected_analysis = analysis
        rejected_plan = plan

        configuration = {
            "column": analysis.column,
            "date_format": analysis.date_format,
            "errors": analysis.errors,
            "utc": analysis.utc,
        }

        if scenario == "incorrect-column":

            configuration["column"] = (
                analysis.column + "_invalid"
            )

        elif scenario == "incorrect-date-format":

            configuration["date_format"] = (
                "%d/%m/%Y"
                if analysis.date_format != "%d/%m/%Y"
                else "%Y-%m-%d"
            )

        elif scenario == "incorrect-error-policy":

            configuration["errors"] = (
                "coerce"
                if analysis.errors == "raise"
                else "raise"
            )

        elif scenario == "incorrect-utc-policy":

            configuration["utc"] = not analysis.utc

        elif scenario == "missing-source-column":

            rejected_df = rejected_df.drop(
                columns=[analysis.column]
            )

        elif scenario == "changed-source-dtype":

            target_dtype = (
                "string"
                if analysis.source_dtype != "string"
                else "object"
            )

            rejected_df[analysis.column] = (
                rejected_df[analysis.column].astype(
                    target_dtype
                )
            )

            assert str(
                rejected_df[analysis.column].dtype
            ) != analysis.source_dtype

        elif scenario == "changed-source-row-count":

            rejected_df = pd.concat(
                [
                    rejected_df,
                    rejected_df.iloc[[0]],
                ],
                axis=0,
            )

            assert len(rejected_df) == len(df) + 1

        elif scenario == "corrupted-analysis-count":

            rejected_analysis = replace(
                analysis,
                total_count=analysis.total_count + 1,
            )

        elif scenario == "corrupted-plan-count":

            rejected_plan = replace(
                plan,
                total_count=plan.total_count + 1,
            )

        elif scenario == "corrupted-storage-tick":

            position = next(
                index
                for index in range(plan.total_count)
                if index not in plan.missing_positions
            )

            ticks = list(plan.storage_ticks)

            ticks[position] = 2 ** 63

            rejected_plan = replace(
                plan,
                storage_ticks=tuple(ticks),
            )

        else:

            pytest.fail(
                f"Unknown rejection scenario: {scenario}"
            )

        rejected_snapshot = (
            capture_source_contract_snapshot(
                rejected_df,
                rejected_analysis,
                rejected_plan,
            )
        )

        configuration_snapshot = configuration.copy()

        try:

            with pytest.raises(
                dc.DatetimeConversionError
            ):

                dc.validate_datetime_source_contract(
                    rejected_df,
                    rejected_analysis,
                    rejected_plan,
                    **configuration,
                )

        finally:

            assert_source_contract_preserved(
                rejected_df,
                rejected_analysis,
                rejected_plan,
                rejected_snapshot,
            )

            assert_source_contract_preserved(
                df,
                analysis,
                plan,
                baseline_snapshot,
            )

            assert configuration == (
                configuration_snapshot
            )


# ============================================================
# F.3.G.2.E.2.D - POSITIONAL AND OBSERVATION IDENTITY
# ============================================================


@pytest.fixture
def positional_identity_evidence():
    """Evidence with duplicate labels and positional complexity."""

    df = pd.DataFrame(
        {
            "Order_Date": [
                "1970-01-01",
                None,
                "1970-01-01",
                "invalid-date",
                "1970-01-02",
                "1969-12-31",
            ],
            "Quantity": [
                10, 20, 30, 40, 50, 60,
            ],
        },
        index=pd.Index(
            [100, 100, 42, 7, 42, 900],
            name="record_id",
        ),
    )

    analysis = dc.analyze_datetime_column(
        df,
        "Order_Date",
        errors="coerce",
    )

    plan = dc.build_datetime_storage_plan(
        analysis
    )

    return df, analysis, plan


class TestDatetimeSourceContractPositionalIdentity:
    """Verify positional and observation identity preservation."""

    @staticmethod
    def validate_and_verify(evidence):
        df, analysis, plan = evidence

        snapshot = capture_source_contract_snapshot(
            df,
            analysis,
            plan,
        )

        try:

            result = dc.validate_datetime_source_contract(
                df,
                analysis,
                plan,
                column="Order_Date",
                errors="coerce",
            )

            pd.testing.assert_series_equal(
                result,
                snapshot["source"]["Order_Date"],
                check_exact=True,
                check_dtype=True,
                check_index_type=True,
                check_names=True,
            )

            return result

        finally:

            assert_source_contract_preserved(
                df,
                analysis,
                plan,
                snapshot,
            )

    def test_duplicate_index_labels_preserved(
        self,
        positional_identity_evidence,
    ):
        df, analysis, plan = (
            positional_identity_evidence
        )

        assert df.index.has_duplicates

        result = self.validate_and_verify(
            positional_identity_evidence
        )

        assert result.index.has_duplicates

        assert result.index.tolist() == [
            100, 100, 42, 7, 42, 900,
        ]

        assert len(result) == 6

        assert result.iloc[0] == "1970-01-01"
        assert pd.isna(df["Order_Date"].iloc[1])
        assert pd.isna(result.iloc[1])
        assert type(result.iloc[1]) is type(
            df["Order_Date"].iloc[1]
        )

    def test_nonconsecutive_index_labels_preserved(
        self,
        positional_identity_evidence,
    ):
        result = self.validate_and_verify(
            positional_identity_evidence
        )

        assert result.index.tolist() == [
            100, 100, 42, 7, 42, 900,
        ]

        assert not isinstance(
            result.index,
            pd.RangeIndex,
        )

    def test_nonmonotonic_index_order_preserved(
        self,
        positional_identity_evidence,
    ):
        df, analysis, plan = (
            positional_identity_evidence
        )

        assert not df.index.is_monotonic_increasing
        assert not df.index.is_monotonic_decreasing

        result = self.validate_and_verify(
            positional_identity_evidence
        )

        assert not result.index.is_monotonic_increasing
        assert not result.index.is_monotonic_decreasing

        assert result.index.tolist() == [
            100, 100, 42, 7, 42, 900,
        ]

        assert result.iloc[5] == "1969-12-31"

    def test_named_index_preserved(
        self,
        positional_identity_evidence,
    ):
        result = self.validate_and_verify(
            positional_identity_evidence
        )

        assert result.index.name == "record_id"
        assert result.name == "Order_Date"

    def test_repeated_datetime_observations_preserved(
        self,
        positional_identity_evidence,
    ):
        df, analysis, plan = (
            positional_identity_evidence
        )

        first = analysis.parsed_values[0]
        repeated = analysis.parsed_values[2]

        result = self.validate_and_verify(
            positional_identity_evidence
        )

        assert result.iloc[0] == "1970-01-01"
        assert result.iloc[2] == "1970-01-01"

        assert first.kind == "date"
        assert repeated.kind == "date"

        assert first.value == pd.Timestamp(
            "1970-01-01"
        )

        assert repeated.value == first.value

        assert analysis.parsed_values[0] is first
        assert analysis.parsed_values[2] is repeated

        assert plan.storage_ticks[0] == 0
        assert plan.storage_ticks[2] == 0

        assert analysis.valid_count == 4
        assert len(analysis.parsed_values) == 6

    def test_original_missing_positions_preserved(
        self,
        positional_identity_evidence,
    ):
        df, analysis, plan = (
            positional_identity_evidence
        )

        result = self.validate_and_verify(
            positional_identity_evidence
        )

        missing_positions = tuple(
            position
            for position, value in enumerate(result)
            if pd.isna(value)
        )

        assert missing_positions == (1,)

        assert analysis.original_missing_count == 1

        assert analysis.parsed_values[1].kind == (
            "missing"
        )

        assert analysis.parsed_values[1].value is None

        assert plan.missing_positions == (1, 3)

        assert plan.storage_ticks[1] == -(2 ** 63)

        assert 1 not in analysis.coerced_positions

    def test_coerced_positions_preserved(
        self,
        positional_identity_evidence,
    ):
        df, analysis, plan = (
            positional_identity_evidence
        )

        result = self.validate_and_verify(
            positional_identity_evidence
        )

        assert result.iloc[3] == "invalid-date"

        assert not pd.isna(result.iloc[3])

        assert analysis.invalid_count == 1

        assert analysis.coerced_positions == (3,)
        assert plan.coerced_positions == (3,)

        assert analysis.parsed_values[3].kind == (
            "missing"
        )

        assert analysis.parsed_values[3].value is None

        assert plan.storage_ticks[3] == -(2 ** 63)

        assert plan.missing_positions == (1, 3)

    def test_parsed_observation_references_preserved(
        self,
        positional_identity_evidence,
    ):
        df, analysis, plan = (
            positional_identity_evidence
        )

        parsed_container = analysis.parsed_values

        observations = tuple(
            analysis.parsed_values
        )

        timestamps = tuple(
            observation.value
            for observation in observations
        )

        self.validate_and_verify(
            positional_identity_evidence
        )

        assert analysis.parsed_values is (
            parsed_container
        )

        assert len(observations) == 6

        for position in range(6):

            current = analysis.parsed_values[
                position
            ]

            assert current is observations[position]

            assert current.value is timestamps[position]

    def test_storage_tick_container_identity_preserved(
        self,
        positional_identity_evidence,
    ):
        df, analysis, plan = (
            positional_identity_evidence
        )

        ticks = plan.storage_ticks
        missing = plan.missing_positions
        coerced = plan.coerced_positions

        self.validate_and_verify(
            positional_identity_evidence
        )

        assert plan.storage_ticks is ticks
        assert plan.missing_positions is missing
        assert plan.coerced_positions is coerced

        assert plan.target_unit == "s"

        assert plan.timezone_offset_minutes is None

        assert plan.storage_ticks == (
            0,
            -(2 ** 63),
            0,
            -(2 ** 63),
            86400,
            -86400,
        )

        assert plan.total_count == 6
        assert plan.valid_count == 4
        assert plan.original_missing_count == 1
        assert plan.invalid_count == 1

    def test_repeated_validation_preserves_positional_evidence(
        self,
        positional_identity_evidence,
    ):
        df, analysis, plan = (
            positional_identity_evidence
        )

        snapshot = capture_source_contract_snapshot(
            df,
            analysis,
            plan,
        )

        try:

            for _ in range(25):

                result = self.validate_and_verify(
                    positional_identity_evidence
                )

                assert result.index.tolist() == [
                    100, 100, 42, 7, 42, 900,
                ]

                assert analysis.coerced_positions == (
                    3,
                )

                assert plan.missing_positions == (
                    1, 3,
                )

                assert plan.storage_ticks == (
                    0,
                    -(2 ** 63),
                    0,
                    -(2 ** 63),
                    86400,
                    -86400,
                )

        finally:

            assert_source_contract_preserved(
                df,
                analysis,
                plan,
                snapshot,
            )

class TestDatetimeSourceContractRequiredDependencies:
    """Verify required dependency interactions at runtime."""

    @pytest.mark.parametrize(
        "values,date_format,errors,utc",
        [
            pytest.param(
                ["2026-01-01", "2026-01-02"],
                None,
                "raise",
                False,
                id="default-policy",
            ),
            pytest.param(
                ["31/01/2026", "28/02/2026"],
                "%d/%m/%Y",
                "raise",
                False,
                id="explicit-date-format",
            ),
            pytest.param(
                ["2026-01-01", "invalid-date"],
                "%Y-%m-%d",
                "coerce",
                False,
                id="coercion-policy",
            ),
            pytest.param(
                [
                    "2026-01-01T10:00:00+00:00",
                    "2026-01-02T10:00:00+00:00",
                ],
                None,
                "raise",
                True,
                id="utc-policy",
            ),
        ],
    )
    def test_required_dependency_interactions(
        self,
        evidence_factory,
        monkeypatch,
        values,
        date_format,
        errors,
        utc,
    ):
        """Verify dependency calls, order and preservation."""

        column = "event_time"

        # Arrange: construct evidence before installing spies.
        df, analysis, plan = evidence_factory(
            values,
            column=column,
            date_format=date_format,
            errors=errors,
            utc=utc,
        )

        snapshot = capture_source_contract_snapshot(
            df,
            analysis,
            plan,
        )

        original_structure_validator = (
            dc.validate_datetime_plan_structure
        )

        original_column_validator = (
            dc.validate_datetime_column
        )

        execution_order = []
        returned_sources = []

        def track_structure(*args, **kwargs):
            execution_order.append("structure")

            return original_structure_validator(
                *args,
                **kwargs,
            )

        def track_column(*args, **kwargs):
            execution_order.append("column")

            source = original_column_validator(
                *args,
                **kwargs,
            )

            returned_sources.append(source)

            return source

        structure_spy = Mock(
            side_effect=track_structure
        )

        column_spy = Mock(
            side_effect=track_column
        )

        monkeypatch.setattr(
            dc,
            "validate_datetime_plan_structure",
            structure_spy,
        )

        monkeypatch.setattr(
            dc,
            "validate_datetime_column",
            column_spy,
        )

        # Act: execute the actual source contract validator.
        result = dc.validate_datetime_source_contract(
            df,
            analysis,
            plan,
            column=column,
            date_format=date_format,
            errors=errors,
            utc=utc,
        )

        # Assert: exact invocation counts.
        assert structure_spy.call_count == 1
        assert column_spy.call_count == 1

        # Assert: dependency execution order.
        assert execution_order == [
            "structure",
            "column",
        ]

        # Assert: structure dependency arguments.
        structure_args, structure_kwargs = (
            structure_spy.call_args
        )

        assert len(structure_args) == 2
        assert structure_args[0] is analysis
        assert structure_args[1] is plan
        assert structure_kwargs == {}

        # Assert: column dependency arguments.
        column_args, column_kwargs = (
            column_spy.call_args
        )

        assert len(column_args) == 2
        assert column_args[0] is df
        assert column_args[1] == column

        assert column_kwargs == {
            "date_format": date_format,
            "errors": errors,
            "utc": utc,
        }

        # Assert: exact dependency-returned Series.
        assert len(returned_sources) == 1
        assert isinstance(result, pd.Series)
        assert result is returned_sources[0]

        pd.testing.assert_series_equal(
            result,
            df[column],
            check_exact=True,
            check_dtype=True,
            check_names=True,
        )

        # Assert: original inputs remain unchanged.
        assert_source_contract_preserved(
            df,
            analysis,
            plan,
            snapshot,
        )

class TestDatetimeSourceContractForbiddenDependencies:
    """Verify forbidden dependency isolation at runtime."""

    FORBIDDEN_DEPENDENCIES = (
        "analyze_datetime_column",
        "build_datetime_storage_plan",
        "extract_independent_datetime_source_evidence",
        "parse_datetime_scalar",
        "parse_datetime_text",
    )

    def install_forbidden_dependency_guards(
        self,
        monkeypatch,
    ):
        """Install fail-fast guards for forbidden dependencies."""

        guards = {}

        for name in self.FORBIDDEN_DEPENDENCIES:

            guard = Mock(
                name=name,
                side_effect=AssertionError(
                    f"Forbidden dependency invoked: {name}"
                ),
            )

            monkeypatch.setattr(
                dc,
                name,
                guard,
            )

            guards[name] = guard

        return guards

    def assert_forbidden_dependencies_not_called(
        self,
        guards,
    ):
        """Verify every forbidden dependency remained unused."""

        for name, guard in guards.items():

            assert guard.call_count == 0, (
                f"Forbidden dependency invoked: {name}; "
                f"call count: {guard.call_count}"
            )

    @pytest.mark.parametrize(
        "values,date_format,errors,utc",
        [
            pytest.param(
                ["2026-01-01", "2026-01-02"],
                None,
                "raise",
                False,
                id="default-policy",
            ),
            pytest.param(
                ["31/01/2026", "28/02/2026"],
                "%d/%m/%Y",
                "raise",
                False,
                id="explicit-date-format",
            ),
            pytest.param(
                ["2026-01-01", "invalid-date"],
                "%Y-%m-%d",
                "coerce",
                False,
                id="coercion-policy",
            ),
            pytest.param(
                [
                    "2026-01-01T10:00:00+00:00",
                    "2026-01-02T10:00:00+00:00",
                ],
                None,
                "raise",
                True,
                id="utc-policy",
            ),
        ],
    )
    def test_success_does_not_invoke_forbidden_dependencies(
        self,
        evidence_factory,
        monkeypatch,
        values,
        date_format,
        errors,
        utc,
    ):
        """Successful validation must not regenerate evidence."""

        column = "event_time"

        # Arrange: construct evidence using real dependencies.
        df, analysis, plan = evidence_factory(
            values,
            column=column,
            date_format=date_format,
            errors=errors,
            utc=utc,
        )

        snapshot = capture_source_contract_snapshot(
            df,
            analysis,
            plan,
        )

        # Install guards only after evidence construction.
        guards = self.install_forbidden_dependency_guards(
            monkeypatch
        )

        # Act.
        result = dc.validate_datetime_source_contract(
            df,
            analysis,
            plan,
            column=column,
            date_format=date_format,
            errors=errors,
            utc=utc,
        )

        # Assert: forbidden dependencies remained unused.
        self.assert_forbidden_dependencies_not_called(
            guards
        )

        # Assert: correct source returned.
        assert isinstance(result, pd.Series)

        pd.testing.assert_series_equal(
            result,
            df[column],
            check_exact=True,
            check_dtype=True,
            check_names=True,
        )

        # Assert: original inputs preserved.
        assert_source_contract_preserved(
            df,
            analysis,
            plan,
            snapshot,
        )

    @pytest.mark.parametrize(
        "overrides,expected_message",
        [
            pytest.param(
                {"date_format": "%Y-%m-%d"},
                "requested date format",
                id="date-format-mismatch",
            ),
            pytest.param(
                {"errors": "coerce"},
                "requested error policy",
                id="error-policy-mismatch",
            ),
            pytest.param(
                {"utc": True},
                "requested UTC policy",
                id="utc-policy-mismatch",
            ),
        ],
    )
    def test_rejection_does_not_invoke_forbidden_dependencies(
        self,
        evidence_factory,
        monkeypatch,
        overrides,
        expected_message,
    ):
        """Rejected contracts must not trigger evidence regeneration."""

        column = "event_time"

        # Arrange: create valid evidence with default policies.
        df, analysis, plan = evidence_factory(
            ["2026-01-01", "2026-01-02"],
            column=column,
            date_format=None,
            errors="raise",
            utc=False,
        )

        snapshot = capture_source_contract_snapshot(
            df,
            analysis,
            plan,
        )

        requested_policy = {
            "date_format": None,
            "errors": "raise",
            "utc": False,
        }

        requested_policy.update(overrides)

        guards = self.install_forbidden_dependency_guards(
            monkeypatch
        )

        # Act and assert: reject inconsistent policies.
        with pytest.raises(
            dc.DatetimeSafetyError,
            match=expected_message,
        ):
            dc.validate_datetime_source_contract(
                df,
                analysis,
                plan,
                column=column,
                **requested_policy,
            )

        # Assert: no forbidden recovery or regeneration.
        self.assert_forbidden_dependencies_not_called(
            guards
        )

        # Assert: original inputs preserved after rejection.
        assert_source_contract_preserved(
            df,
            analysis,
            plan,
            snapshot,
        )

class TestDatetimeSourceContractDependencyFailures:
    """Verify dependency failures and short-circuit behaviour."""

    @pytest.mark.parametrize(
        "exception_type",
        [
            pytest.param(
                dc.DatetimeSafetyError,
                id="datetime-safety-error",
            ),
            pytest.param(
                RuntimeError,
                id="unexpected-runtime-error",
            ),
        ],
    )
    @pytest.mark.parametrize(
        "failing_dependency",
        [
            pytest.param(
                "structure",
                id="structure-failure",
            ),
            pytest.param(
                "column",
                id="column-failure",
            ),
        ],
    )
    def test_dependency_failure_propagation(
        self,
        evidence_factory,
        monkeypatch,
        exception_type,
        failing_dependency,
    ):
        """Dependency failures must propagate without recovery."""

        column = "event_time"

        # Arrange: construct fresh, valid evidence.
        df, analysis, plan = evidence_factory(
            ["2026-01-01", "2026-01-02"],
            column=column,
            date_format=None,
            errors="raise",
            utc=False,
        )

        snapshot = capture_source_contract_snapshot(
            df,
            analysis,
            plan,
        )

        original_structure_validator = (
            dc.validate_datetime_plan_structure
        )

        original_column_validator = (
            dc.validate_datetime_column
        )

        execution_order = []

        # Create one specific exception instance.
        expected_error = exception_type(
            f"Injected {failing_dependency} dependency failure"
        )

        def track_structure(*args, **kwargs):

            execution_order.append("structure")

            if failing_dependency == "structure":
                raise expected_error

            return original_structure_validator(
                *args,
                **kwargs,
            )

        def track_column(*args, **kwargs):

            execution_order.append("column")

            if failing_dependency == "column":
                raise expected_error

            return original_column_validator(
                *args,
                **kwargs,
            )

        structure_spy = Mock(
            side_effect=track_structure
        )

        column_spy = Mock(
            side_effect=track_column
        )

        monkeypatch.setattr(
            dc,
            "validate_datetime_plan_structure",
            structure_spy,
        )

        monkeypatch.setattr(
            dc,
            "validate_datetime_column",
            column_spy,
        )

        # Install guards against forbidden recovery operations.
        forbidden_dependencies = (
            "analyze_datetime_column",
            "build_datetime_storage_plan",
            "extract_independent_datetime_source_evidence",
            "parse_datetime_scalar",
            "parse_datetime_text",
        )

        forbidden_guards = {}

        for name in forbidden_dependencies:

            guard = Mock(
                name=name,
                side_effect=AssertionError(
                    f"Forbidden recovery dependency: {name}"
                ),
            )

            monkeypatch.setattr(
                dc,
                name,
                guard,
            )

            forbidden_guards[name] = guard

        # Act: execute the target validator.
        with pytest.raises(exception_type) as exc_info:

            dc.validate_datetime_source_contract(
                df,
                analysis,
                plan,
                column=column,
                date_format=None,
                errors="raise",
                utc=False,
            )

        # Assert: exact exception instance propagated.
        assert exc_info.value is expected_error

        # Assert: structure dependency called exactly once.
        assert structure_spy.call_count == 1

        structure_args, structure_kwargs = (
            structure_spy.call_args
        )

        assert len(structure_args) == 2
        assert structure_args[0] is analysis
        assert structure_args[1] is plan
        assert structure_kwargs == {}

        if failing_dependency == "structure":

            # Structure failure must prevent column validation.
            column_spy.assert_not_called()

            assert execution_order == [
                "structure",
            ]

        else:

            # Column failure occurs after structure validation.
            assert column_spy.call_count == 1

            assert execution_order == [
                "structure",
                "column",
            ]

            column_args, column_kwargs = (
                column_spy.call_args
            )

            assert len(column_args) == 2
            assert column_args[0] is df
            assert column_args[1] == column

            assert column_kwargs == {
                "date_format": None,
                "errors": "raise",
                "utc": False,
            }

        # Assert: no forbidden recovery operations.
        for name, guard in forbidden_guards.items():

            assert guard.call_count == 0, (
                f"Forbidden recovery dependency invoked: "
                f"{name}"
            )

        # Assert: source and evidence remain unchanged.
        assert_source_contract_preserved(
            df,
            analysis,
            plan,
            snapshot,
        )
