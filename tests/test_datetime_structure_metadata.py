"""Permanent datetime metadata and count validation tests."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from app.tools import datetime_conversion as dc


@pytest.fixture
def evidence():
    """Construct valid datetime evidence."""

    df = pd.DataFrame({
        "event_time": [
            "1970-01-01",
            None,
            "1970-01-02",
            "invalid-date",
            "1969-12-31",
        ],
    })

    analysis = dc.analyze_datetime_column(
        df,
        "event_time",
        errors="coerce",
    )

    plan = dc.build_datetime_storage_plan(
        analysis
    )

    return analysis, plan


class TestValidMetadata:

    def test_valid_metadata(self, evidence):

        analysis, plan = evidence

        assert dc.validate_datetime_plan_metadata(
            analysis,
            plan,
        ) is None

    def test_valid_counts(self, evidence):

        analysis, plan = evidence

        assert dc.validate_datetime_plan_counts(
            analysis,
            plan,
        ) is None

    @pytest.mark.parametrize(
        "unit",
        ["s", "ms", "us", "ns"],
    )
    def test_supported_storage_units(
        self,
        evidence,
        unit,
    ):

        analysis, plan = evidence

        modified = replace(
            plan,
            target_unit=unit,
        )

        # Metadata validation checks supported units,
        # not mathematical storage correctness.

        assert dc.validate_datetime_plan_metadata(
            analysis,
            modified,
        ) is None


class TestInvalidMetadata:

    @pytest.mark.parametrize(
        "target, field, value, message",
        [
            (
                "analysis", "column", "",
                "Invalid datetime analysis column",
            ),
            (
                "analysis", "column", "   ",
                "Invalid datetime analysis column",
            ),
            (
                "analysis", "column", None,
                "Invalid datetime analysis column",
            ),
            (
                "analysis", "column", 123,
                "Invalid datetime analysis column",
            ),
            (
                "plan", "column", "",
                "Invalid datetime storage plan column",
            ),
            (
                "plan", "column", None,
                "Invalid datetime storage plan column",
            ),
            (
                "plan", "column", "other",
                "Datetime plan column mismatch",
            ),
            (
                "analysis", "source_dtype", "",
                "Invalid datetime analysis source dtype",
            ),
            (
                "analysis", "source_dtype", "   ",
                "Invalid datetime analysis source dtype",
            ),
            (
                "analysis", "source_dtype", None,
                "Invalid datetime analysis source dtype",
            ),
            (
                "analysis", "source_dtype", 123,
                "Invalid datetime analysis source dtype",
            ),
            (
                "analysis", "errors", "ignore",
                "Invalid datetime analysis error policy",
            ),
            (
                "analysis", "errors", None,
                "Invalid datetime analysis error policy",
            ),
            (
                "analysis", "errors", True,
                "Invalid datetime analysis error policy",
            ),
            (
                "analysis", "utc", 1,
                "Datetime analysis UTC flag",
            ),
            (
                "analysis", "utc", None,
                "Datetime analysis UTC flag",
            ),
            (
                "analysis", "utc", np.bool_(False),
                "Datetime analysis UTC flag",
            ),
            (
                "plan", "utc", 0,
                "Datetime plan UTC flag",
            ),
            (
                "plan", "utc", None,
                "Datetime plan UTC flag",
            ),
            (
                "plan", "utc", np.bool_(False),
                "Datetime plan UTC flag",
            ),
            (
                "plan", "utc", True,
                "Datetime plan UTC configuration mismatch",
            ),
        ],
    )
    def test_invalid_metadata(
        self,
        evidence,
        target,
        field,
        value,
        message,
    ):

        analysis, plan = evidence

        if target == "analysis":

            analysis = replace(
                analysis,
                **{field: value},
            )

        else:

            plan = replace(
                plan,
                **{field: value},
            )

        with pytest.raises(
            dc.DatetimeSafetyError,
            match=message,
        ):

            dc.validate_datetime_plan_metadata(
                analysis,
                plan,
            )

    @pytest.mark.parametrize(
        "unit",
        [
            None,
            True,
            1,
            "",
            "minutes",
            "D",
            "NS",
            np.str_("s"),
        ],
    )
    def test_invalid_storage_unit(
        self,
        evidence,
        unit,
    ):

        analysis, plan = evidence

        with pytest.raises(
            dc.DatetimeSafetyError
        ):

            dc.validate_datetime_plan_metadata(
                analysis,
                replace(
                    plan,
                    target_unit=unit,
                ),
            )

    @pytest.mark.parametrize(
        "offset",
        [
            True,
            False,
            0.0,
            "0",
            np.int64(0),
            -1440,
            1440,
        ],
    )
    def test_invalid_timezone_offset(
        self,
        evidence,
        offset,
    ):

        analysis, plan = evidence

        with pytest.raises(
            dc.DatetimeSafetyError
        ):

            dc.validate_datetime_plan_metadata(
                analysis,
                replace(
                    plan,
                    timezone_offset_minutes=offset,
                ),
            )

    @pytest.mark.parametrize(
        "date_format",
        [
            "",
            "%Y",
            "%H:%M",
            "%y-%m-%d",
            "mixed",
            "ISO8601",
        ],
    )
    def test_invalid_date_format(
        self,
        evidence,
        date_format,
    ):

        analysis, plan = evidence

        with pytest.raises(
            dc.DatetimeSafetyError
        ):

            dc.validate_datetime_plan_metadata(
                replace(
                    analysis,
                    date_format=date_format,
                ),
                plan,
            )


class TestMetadataUTCConsistency:

    @pytest.mark.parametrize(
        "offset",
        [None, -330, 60, 330],
    )
    def test_utc_requires_zero_offset(
        self,
        offset,
    ):

        df = pd.DataFrame({
            "event_time": [
                "2026-01-01T12:00:00+05:30",
            ],
        })

        analysis = dc.analyze_datetime_column(
            df,
            "event_time",
            utc=True,
        )

        plan = dc.build_datetime_storage_plan(
            analysis
        )

        with pytest.raises(
            dc.DatetimeSafetyError,
            match="UTC normalization requires",
        ):

            dc.validate_datetime_plan_metadata(
                analysis,
                replace(
                    plan,
                    timezone_offset_minutes=offset,
                ),
            )

    def test_valid_utc_metadata(self):

        df = pd.DataFrame({
            "event_time": [
                "2026-01-01T12:00:00+05:30",
            ],
        })

        analysis = dc.analyze_datetime_column(
            df,
            "event_time",
            utc=True,
        )

        plan = dc.build_datetime_storage_plan(
            analysis
        )

        assert plan.timezone_offset_minutes == 0

        assert dc.validate_datetime_plan_metadata(
            analysis,
            plan,
        ) is None


class TestInvalidObservationCountTypes:

    @pytest.mark.parametrize(
        "target, field",
        [
            ("analysis", "total_count"),
            ("analysis", "valid_count"),
            ("analysis", "original_missing_count"),
            ("analysis", "invalid_count"),
            ("analysis", "date_count"),
            ("analysis", "datetime_count"),
            ("analysis", "naive_count"),
            ("analysis", "aware_count"),
            ("plan", "total_count"),
            ("plan", "valid_count"),
            ("plan", "original_missing_count"),
            ("plan", "invalid_count"),
        ],
    )
    @pytest.mark.parametrize(
        "value",
        [
            True,
            False,
            -1,
            1.0,
            "1",
            None,
            np.int64(1),
        ],
    )
    def test_invalid_count(
        self,
        evidence,
        target,
        field,
        value,
    ):

        analysis, plan = evidence

        if target == "analysis":

            analysis = replace(
                analysis,
                **{field: value},
            )

        else:

            plan = replace(
                plan,
                **{field: value},
            )

        with pytest.raises(
            dc.DatetimeSafetyError
        ):

            dc.validate_datetime_plan_counts(
                analysis,
                plan,
            )

    @pytest.mark.parametrize(
        "target, field",
        [
            ("analysis", "total_count"),
            ("analysis", "valid_count"),
            ("plan", "total_count"),
            ("plan", "valid_count"),
        ],
    )
    def test_positive_counts_required(
        self,
        evidence,
        target,
        field,
    ):

        analysis, plan = evidence

        if target == "analysis":

            analysis = replace(
                analysis,
                **{field: 0},
            )

        else:

            plan = replace(
                plan,
                **{field: 0},
            )

        with pytest.raises(
            dc.DatetimeSafetyError
        ):

            dc.validate_datetime_plan_counts(
                analysis,
                plan,
            )


class TestObservationConservation:

    def test_analysis_conservation(
        self,
        evidence,
    ):

        analysis, plan = evidence

        with pytest.raises(
            dc.DatetimeSafetyError,
            match="analysis observation conservation",
        ):

            dc.validate_datetime_plan_counts(
                replace(
                    analysis,
                    total_count=6,
                ),
                plan,
            )

    def test_plan_conservation(
        self,
        evidence,
    ):

        analysis, plan = evidence

        with pytest.raises(
            dc.DatetimeSafetyError,
            match="plan observation conservation",
        ):

            dc.validate_datetime_plan_counts(
                analysis,
                replace(
                    plan,
                    total_count=6,
                ),
            )

    def test_semantic_count_conservation(
        self,
        evidence,
    ):

        analysis, plan = evidence

        with pytest.raises(
            dc.DatetimeSafetyError,
            match="semantic count mismatch",
        ):

            dc.validate_datetime_plan_counts(
                replace(
                    analysis,
                    date_count=2,
                ),
                plan,
            )

    def test_timezone_count_conservation(
        self,
        evidence,
    ):

        analysis, plan = evidence

        with pytest.raises(
            dc.DatetimeSafetyError,
            match="timezone count mismatch",
        ):

            dc.validate_datetime_plan_counts(
                replace(
                    analysis,
                    naive_count=2,
                ),
                plan,
            )

    def test_raise_policy_prohibits_invalid(
        self,
        evidence,
    ):

        analysis, plan = evidence

        with pytest.raises(
            dc.DatetimeSafetyError,
            match="Raise policy prohibits invalid",
        ):

            dc.validate_datetime_plan_counts(
                replace(
                    analysis,
                    errors="raise",
                ),
                plan,
            )

    @pytest.mark.parametrize(
        "changes, field",
        [
            (
                {
                    "total_count": 6,
                    "original_missing_count": 2,
                },
                "total_count",
            ),
            (
                {
                    "valid_count": 4,
                    "original_missing_count": 0,
                },
                "valid_count",
            ),
            (
                {
                    "original_missing_count": 0,
                    "invalid_count": 2,
                },
                "original_missing_count",
            ),
        ],
    )
    def test_conserved_but_inconsistent_counts(
        self,
        evidence,
        changes,
        field,
    ):

        analysis, plan = evidence

        with pytest.raises(
            dc.DatetimeSafetyError,
            match=f"plan count mismatch: {field}",
        ):

            dc.validate_datetime_plan_counts(
                analysis,
                replace(plan, **changes),
            )
