"""Defensive and fault-injection tests for datetime storage."""

from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from app.tools import datetime_conversion as dc


NAT = -(2 ** 63)


class TestDatetimeReconstructionDefensive:

    @pytest.mark.parametrize(
        "error_type",
        [
            ValueError,
            TypeError,
            OverflowError,
            RuntimeWarning,
        ],
    )
    def test_constructor_failure(self, error_type):

        failure = error_type("Injected constructor failure")

        with patch.object(
            dc.pd,
            "Timestamp",
            side_effect=failure,
        ):
            with pytest.raises(dc.DatetimeSafetyError) as exc:
                dc.reconstruct_datetime_timestamp(
                    1,
                    unit="ns",
                    timezone_offset_minutes=None,
                )

        assert exc.value.__cause__ is failure

    @pytest.mark.parametrize("is_missing", [False, True])
    def test_round_trip_validation_is_mandatory(
        self, is_missing
    ):

        tick = NAT if is_missing else 1

        with patch.object(
            dc,
            "validate_datetime_round_trip",
            wraps=dc.validate_datetime_round_trip,
        ) as validator:

            result = dc.reconstruct_datetime_timestamp(
                tick,
                unit="ns",
                timezone_offset_minutes=None,
                is_missing=is_missing,
            )

        validator.assert_called_once_with(
            result,
            tick=tick,
            unit="ns",
            timezone_offset_minutes=None,
            is_missing=is_missing,
        )

    @pytest.mark.parametrize("is_missing", [False, True])
    def test_validation_failure_propagates(self, is_missing):

        failure = dc.DatetimeSafetyError(
            "Injected round-trip failure"
        )

        tick = NAT if is_missing else 1

        with patch.object(
            dc,
            "validate_datetime_round_trip",
            side_effect=failure,
        ):
            with pytest.raises(dc.DatetimeSafetyError) as exc:
                dc.reconstruct_datetime_timestamp(
                    tick,
                    unit="ns",
                    timezone_offset_minutes=None,
                    is_missing=is_missing,
                )

        assert exc.value is failure

    @pytest.mark.parametrize(
        "tick, is_missing",
        [
            (NAT, False),
            (0, True),
            (2 ** 63, False),
            (True, False),
        ],
    )
    def test_invalid_input_never_reaches_round_trip(
        self, tick, is_missing
    ):

        with patch.object(
            dc,
            "validate_datetime_round_trip",
        ) as validator:

            with pytest.raises(dc.DatetimeSafetyError):
                dc.reconstruct_datetime_timestamp(
                    tick,
                    unit="ns",
                    timezone_offset_minutes=None,
                    is_missing=is_missing,
                )

        validator.assert_not_called()


class TestDatetimeRoundTripDefensive:

    @pytest.mark.parametrize(
        "epoch",
        [
            True,
            1.0,
            np.int64(1),
            "1",
            None,
            0,
            2,
        ],
    )
    def test_corrupted_epoch_evidence(self, epoch):

        timestamp = pd.Timestamp(1, unit="ns")

        with patch.object(
            dc,
            "native_datetime_epoch_nanoseconds",
            return_value=(epoch, None),
        ):
            with pytest.raises(dc.DatetimeSafetyError):
                dc.validate_datetime_round_trip(
                    timestamp,
                    tick=1,
                    unit="ns",
                    timezone_offset_minutes=None,
                )

    @pytest.mark.parametrize(
        "offset",
        [
            True,
            False,
            0.0,
            np.int64(0),
            "0",
            None,
            1,
            -1,
        ],
    )
    def test_corrupted_timezone_evidence(self, offset):

        timestamp = pd.Timestamp(
            1,
            unit="ns",
            tz="UTC",
        )

        with patch.object(
            dc,
            "native_datetime_epoch_nanoseconds",
            return_value=(1, offset),
        ):
            with pytest.raises(dc.DatetimeSafetyError):
                dc.validate_datetime_round_trip(
                    timestamp,
                    tick=1,
                    unit="ns",
                    timezone_offset_minutes=0,
                )

    @pytest.mark.parametrize(
        "components",
        [
            (1971, 1, 1, 0, 0, 0, 0, 1),
            (1970, 2, 1, 0, 0, 0, 0, 1),
            (1970, 1, 2, 0, 0, 0, 0, 1),
            (1970, 1, 1, 1, 0, 0, 0, 1),
            (1970, 1, 1, 0, 1, 0, 0, 1),
            (1970, 1, 1, 0, 0, 1, 0, 1),
            (1970, 1, 1, 0, 0, 0, 1, 1),
            (1970, 1, 1, 0, 0, 0, 0, 0),
        ],
    )
    def test_corrupted_wall_clock_evidence(self, components):

        timestamp = pd.Timestamp(1, unit="ns")

        with patch.object(
            dc,
            "derive_datetime_wall_components",
            return_value=components,
        ):
            with pytest.raises(dc.DatetimeSafetyError):
                dc.validate_datetime_round_trip(
                    timestamp,
                    tick=1,
                    unit="ns",
                    timezone_offset_minutes=None,
                )

    @pytest.mark.parametrize(
        "dependency",
        [
            "native_datetime_epoch_nanoseconds",
            "derive_datetime_wall_components",
        ],
    )
    @pytest.mark.parametrize(
        "error_type",
        [
            ValueError,
            TypeError,
            OverflowError,
            RuntimeWarning,
        ],
    )
    def test_evidence_extraction_failure(
        self, dependency, error_type
    ):

        timestamp = pd.Timestamp(1, unit="ns")

        failure = error_type("Injected evidence failure")

        with patch.object(
            dc,
            dependency,
            side_effect=failure,
        ):
            with pytest.raises(dc.DatetimeSafetyError) as exc:
                dc.validate_datetime_round_trip(
                    timestamp,
                    tick=1,
                    unit="ns",
                    timezone_offset_minutes=None,
                )

        assert exc.value.__cause__ is failure

    @pytest.mark.parametrize(
        "dependency",
        [
            "native_datetime_epoch_nanoseconds",
            "derive_datetime_wall_components",
        ],
    )
    def test_existing_safety_error_preserved(self, dependency):

        timestamp = pd.Timestamp(1, unit="ns")

        failure = dc.DatetimeSafetyError(
            "Injected safety failure"
        )

        with patch.object(
            dc,
            dependency,
            side_effect=failure,
        ):
            with pytest.raises(dc.DatetimeSafetyError) as exc:
                dc.validate_datetime_round_trip(
                    timestamp,
                    tick=1,
                    unit="ns",
                    timezone_offset_minutes=None,
                )

        assert exc.value is failure


@pytest.fixture
def valid_analysis():

    df = pd.DataFrame({
        "event_date": pd.Series(
            [
                "1970-01-01T00:00:01",
                None,
                "invalid",
                "1970-01-01T00:00:02",
            ],
            dtype=object,
        ),
    })

    return dc.analyze_datetime_column(
        df,
        column="event_date",
        errors="coerce",
        utc=False,
        date_format=None,
    )


class TestDatetimeStorageEvidenceDefensive:

    @pytest.mark.parametrize(
        "field, value",
        [
            ("column", ""),
            ("column", None),
            ("source_dtype", ""),
            ("source_dtype", None),
            ("errors", "ignore"),
            ("errors", "raise"),
            ("utc", 1),
            ("total_count", True),
            ("total_count", -1),
            ("total_count", 0),
            ("total_count", 5),
            ("valid_count", 0),
            ("valid_count", 3),
            ("original_missing_count", 2),
            ("invalid_count", 2),
            ("date_count", 1),
            ("datetime_count", 1),
            ("naive_count", 1),
            ("aware_count", 1),
            ("timezone_offsets", (0,)),
            ("timezone_offsets", [0]),
            ("coerced_positions", ()),
            ("coerced_positions", (2, 2)),
            ("coerced_positions", (4,)),
            ("coerced_positions", (-1,)),
            ("coerced_positions", (True,)),
            ("coerced_positions", (0,)),
            ("coerced_positions", [2]),
            ("parsed_values", ()),
            ("parsed_values", []),
        ],
    )
    def test_malformed_analysis_rejected(
        self, valid_analysis, field, value
    ):

        corrupted = replace(
            valid_analysis,
            **{field: value},
        )

        with pytest.raises(dc.DatetimeSafetyError):
            dc.build_datetime_storage_plan(corrupted)

    @pytest.mark.parametrize(
        "invalid_value",
        [
            None,
            1,
            True,
            "invalid",
            {},
            [],
        ],
    )
    def test_invalid_analysis_type(self, invalid_value):

        with pytest.raises(dc.DatetimeSafetyError):
            dc.build_datetime_storage_plan(invalid_value)

    @pytest.mark.parametrize(
        "replacement",
        [
            None,
            "invalid",
            dc.ParsedDatetimeValue("unknown", None),
            dc.ParsedDatetimeValue("missing", 1),
            dc.ParsedDatetimeValue("datetime", None),
            dc.ParsedDatetimeValue("datetime", pd.NaT),
            dc.ParsedDatetimeValue("datetime", "1970-01-01"),
            dc.ParsedDatetimeValue(
                "date",
                pd.Timestamp("1970-01-01T12:00:00"),
            ),
        ],
    )
    def test_corrupted_parsed_observation(
        self, valid_analysis, replacement
    ):

        values = list(valid_analysis.parsed_values)
        values[0] = replacement

        corrupted = replace(
            valid_analysis,
            parsed_values=tuple(values),
        )

        with pytest.raises(dc.DatetimeSafetyError):
            dc.build_datetime_storage_plan(corrupted)

    def test_failed_planning_preserves_analysis(
        self, valid_analysis
    ):

        original_plan = dc.build_datetime_storage_plan(
            valid_analysis
        )

        failure = dc.DatetimeSafetyError(
            "Injected storage selection failure"
        )

        with patch.object(
            dc,
            "select_common_datetime_unit",
            side_effect=failure,
        ):
            with pytest.raises(dc.DatetimeSafetyError):
                dc.build_datetime_storage_plan(valid_analysis)

        recovered_plan = dc.build_datetime_storage_plan(
            valid_analysis
        )

        assert recovered_plan == original_plan
