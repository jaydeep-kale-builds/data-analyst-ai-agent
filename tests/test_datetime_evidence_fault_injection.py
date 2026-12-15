from dataclasses import replace
from datetime import date
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

import app.tools.datetime_conversion as dc


SECOND_NS = 1_000_000_000
DAY_NS = 86_400 * SECOND_NS

EPOCH_ORDINAL = date(1970, 1, 1).toordinal()

MIN_CALENDAR_NS = (
    date.min.toordinal() - EPOCH_ORDINAL
) * DAY_NS

MAX_CALENDAR_NS = (
    date.max.toordinal() - EPOCH_ORDINAL + 1
) * DAY_NS - 1


def make_analysis(values, *, utc=False):
    df = pd.DataFrame(
        {"event_time": values}
    )

    return dc.analyze_datetime_column(
        df,
        column="event_time",
        date_format=None,
        errors="raise",
        utc=utc,
    )


class TestInvalidParsedKind:

    @pytest.mark.parametrize(
        "invalid_kind",
        [
            None,
            True,
            1,
            1.0,
            b"datetime",
            np.str_("datetime"),
        ],
    )
    def test_rejects_non_native_string_kind(
        self,
        invalid_kind,
    ):
        analysis = make_analysis(
            ["2026-01-01T10:00:00"]
        )

        corrupted_value = replace(
            analysis.parsed_values[0],
            kind=invalid_kind,
        )

        corrupted_analysis = replace(
            analysis,
            parsed_values=(corrupted_value,),
        )

        with pytest.raises(
            dc.DatetimeSafetyError,
            match="Invalid datetime kind at position 0",
        ):
            dc.extract_datetime_storage_evidence(
                corrupted_analysis
            )


class TestTimezoneEvidenceIntegrity:

    @pytest.mark.parametrize(
        "incorrect_offset",
        [
            0,
            60,
            -330,
            1439,
        ],
    )
    def test_rejects_inconsistent_timezone_metadata(
        self,
        incorrect_offset,
    ):
        analysis = make_analysis(
            ["2026-01-01T10:00:00+05:30"]
        )

        assert analysis.timezone_offsets == (330,)

        corrupted_analysis = replace(
            analysis,
            timezone_offsets=(incorrect_offset,),
        )

        with pytest.raises(
            dc.DatetimeSafetyError,
            match="Datetime timezone offset evidence mismatch",
        ):
            dc.extract_datetime_storage_evidence(
                corrupted_analysis
            )

        assert analysis.timezone_offsets == (330,)


class TestWallClockDefensiveValidation:

    @pytest.mark.parametrize(
        "invalid_value",
        [
            None,
            True,
            0.0,
            "0",
            np.int64(0),
            [],
        ],
    )
    def test_rejects_invalid_wall_clock_types(
        self,
        invalid_value,
    ):
        with pytest.raises(
            dc.DatetimeSafetyError,
            match="Wall-clock nanoseconds must be a native integer",
        ):
            dc.derive_datetime_wall_components(
                invalid_value
            )

    @pytest.mark.parametrize(
        "invalid_epoch",
        [
            MIN_CALENDAR_NS - 1,
            MAX_CALENDAR_NS + 1,
            -(10 ** 100),
            10 ** 100,
        ],
    )
    def test_rejects_calendar_overflow(
        self,
        invalid_epoch,
    ):
        with pytest.raises(
            dc.DatetimeSafetyError,
            match="Wall-clock datetime exceeds supported calendar boundaries",
        ):
            dc.derive_datetime_wall_components(
                invalid_epoch
            )


class TestReconstructionDependencyIntegrity:

    def test_rejects_unexpected_nat(
        self,
        monkeypatch,
    ):
        constructor = Mock(
            return_value=pd.NaT
        )

        monkeypatch.setattr(
            dc.pd,
            "Timestamp",
            constructor,
        )

        with pytest.raises(
            dc.DatetimeSafetyError,
            match="Non-missing storage tick reconstructed as NaT",
        ):
            dc.reconstruct_datetime_timestamp(
                0,
                unit="s",
                timezone_offset_minutes=None,
            )

        constructor.assert_called_once_with(
            0,
            unit="s",
            tz=None,
        )

    @pytest.mark.parametrize(
        "invalid_result",
        [
            None,
            "1970-01-01",
            0,
        ],
    )
    def test_rejects_invalid_constructor_result(
        self,
        monkeypatch,
        invalid_result,
    ):
        constructor = Mock(
            return_value=invalid_result
        )

        monkeypatch.setattr(
            dc.pd,
            "Timestamp",
            constructor,
        )

        with pytest.raises(
            dc.DatetimeSafetyError,
            match="Unexpected reconstructed timestamp type",
        ):
            dc.reconstruct_datetime_timestamp(
                0,
                unit="s",
                timezone_offset_minutes=None,
            )

        constructor.assert_called_once()


class TestRoundTripExpectedEvidence:

    def test_rejects_missing_expected_epoch(
        self,
        monkeypatch,
    ):
        timestamp = pd.Timestamp(
            "1970-01-01T00:00:00"
        )

        validator = Mock(
            return_value=(None, 0)
        )

        monkeypatch.setattr(
            dc,
            "validate_datetime_storage_tick",
            validator,
        )

        with pytest.raises(
            dc.DatetimeSafetyError,
            match="Missing expected datetime evidence",
        ):
            dc.validate_datetime_round_trip(
                timestamp,
                tick=0,
                unit="s",
                timezone_offset_minutes=None,
            )

        validator.assert_called_once()
