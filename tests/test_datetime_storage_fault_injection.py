from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

import app.tools.datetime_conversion as dc


NAT = -(2 ** 63)
MIN_TICK = NAT + 1
MAX_TICK = 2 ** 63 - 1
SECOND_NS = 1_000_000_000


@pytest.fixture
def valid_analysis():
    df = pd.DataFrame(
        {
            "event_time": [
                "1970-01-01T00:00:00",
                None,
                "1970-01-01T00:00:01",
            ]
        }
    )

    return dc.analyze_datetime_column(
        df,
        column="event_time",
        date_format=None,
        errors="raise",
        utc=False,
    )


class TestCorruptedStorageEvidence:

    @pytest.mark.parametrize(
        "evidence, message",
        [
            (
                ([0, None, SECOND_NS], (1,), None),
                "epoch evidence must be a tuple",
            ),
            (
                ((0, None), (1,), None),
                "epoch evidence length mismatch",
            ),
            (
                ((0, None, SECOND_NS, 0), (1,), None),
                "epoch evidence length mismatch",
            ),
            (
                ((0, None, SECOND_NS), [1], None),
                "positions must be a tuple",
            ),
            (
                ((0, None, SECOND_NS), (True,), None),
                "Invalid missing datetime position",
            ),
            (
                ((0, None, SECOND_NS), (-1,), None),
                "Invalid missing datetime position",
            ),
            (
                ((0, None, SECOND_NS), (3,), None),
                "Invalid missing datetime position",
            ),
            (
                ((0, None, SECOND_NS), (np.int64(1),), None),
                "Invalid missing datetime position",
            ),
            (
                ((0, None, SECOND_NS), (), None),
                "missing-position evidence mismatch",
            ),
            (
                ((0, None, SECOND_NS), (1, 1), None),
                "missing-position evidence mismatch",
            ),
            (
                ((0, SECOND_NS, SECOND_NS), (), None),
                "valid epoch count mismatch",
            ),
            (
                ((None, None, SECOND_NS), (0, 1), None),
                "valid epoch count mismatch",
            ),
        ],
    )
    def test_rejects_corrupted_extraction(
        self,
        monkeypatch,
        valid_analysis,
        evidence,
        message,
    ):
        extractor = Mock(return_value=evidence)

        monkeypatch.setattr(
            dc,
            "extract_datetime_storage_evidence",
            extractor,
        )

        with pytest.raises(
            dc.DatetimeSafetyError,
            match=message,
        ):
            dc.build_datetime_storage_plan(
                valid_analysis
            )

        extractor.assert_called_once_with(
            valid_analysis
        )


class TestCorruptedCalculatedTicks:

    @pytest.mark.parametrize(
        "invalid_tick",
        [
            None,
            True,
            0.0,
            np.int64(0),
            NAT,
            MIN_TICK - 1,
            MAX_TICK + 1,
            1,
        ],
    )
    def test_rejects_invalid_calculated_ticks(
        self,
        monkeypatch,
        valid_analysis,
        invalid_tick,
    ):
        # Isolate tick calculation from resolution selection.
        monkeypatch.setattr(
            dc,
            "select_common_datetime_unit",
            Mock(return_value="s"),
        )

        calculator = Mock(
            return_value=invalid_tick
        )

        monkeypatch.setattr(
            dc,
            "calculate_exact_storage_ticks",
            calculator,
        )

        with pytest.raises(
            dc.DatetimeSafetyError,
            match="Unsafe datetime storage ticks at position 0",
        ):
            dc.build_datetime_storage_plan(
                valid_analysis
            )

        calculator.assert_called_once_with(
            0,
            "s",
        )


class TestCorruptedVerificationEvidence:

    @pytest.mark.parametrize(
        "verified_evidence, message",
        [
            (
                (None, 0),
                "Invalid verified datetime evidence",
            ),
            (
                (0, None),
                "Invalid verified datetime evidence",
            ),
            (
                (False, 0),
                "Invalid verified datetime evidence",
            ),
            (
                (0, False),
                "Invalid verified datetime evidence",
            ),
            (
                (np.int64(0), 0),
                "Invalid verified datetime evidence",
            ),
            (
                (1, 0),
                "Datetime storage epoch mismatch",
            ),
            (
                (0, 1),
                "Datetime storage wall-clock mismatch",
            ),
            (
                (0, -1),
                "Datetime storage wall-clock mismatch",
            ),
        ],
    )
    def test_rejects_corrupted_nonmissing_evidence(
        self,
        monkeypatch,
        valid_analysis,
        verified_evidence,
        message,
    ):
        verifier = Mock(
            return_value=verified_evidence
        )

        monkeypatch.setattr(
            dc,
            "validate_datetime_storage_tick",
            verifier,
        )

        with pytest.raises(
            dc.DatetimeSafetyError,
            match=message,
        ):
            dc.build_datetime_storage_plan(
                valid_analysis
            )

        verifier.assert_called_once_with(
            0,
            unit="s",
            timezone_offset_minutes=None,
            is_missing=False,
        )

    @pytest.mark.parametrize(
        "verified_evidence",
        [
            (0, None),
            (None, 0),
            (0, 0),
        ],
    )
    def test_rejects_corrupted_missing_evidence(
        self,
        monkeypatch,
        valid_analysis,
        verified_evidence,
    ):
        original_verifier = (
            dc.validate_datetime_storage_tick
        )

        def corrupted_verifier(
            tick,
            *,
            unit,
            timezone_offset_minutes,
            is_missing=False,
        ):
            if is_missing:
                return verified_evidence

            return original_verifier(
                tick,
                unit=unit,
                timezone_offset_minutes=timezone_offset_minutes,
                is_missing=is_missing,
            )

        verifier = Mock(
            side_effect=corrupted_verifier
        )

        monkeypatch.setattr(
            dc,
            "validate_datetime_storage_tick",
            verifier,
        )

        with pytest.raises(
            dc.DatetimeSafetyError,
            match="Invalid missing storage evidence at position 1",
        ):
            dc.build_datetime_storage_plan(
                valid_analysis
            )

        assert verifier.call_count == 2


class TestStorageDependencyFailure:

    def test_preserves_original_failure_cause(
        self,
        monkeypatch,
        valid_analysis,
    ):
        original_error = dc.DatetimeSafetyError(
            "Simulated storage validation failure."
        )

        verifier = Mock(
            side_effect=original_error
        )

        monkeypatch.setattr(
            dc,
            "validate_datetime_storage_tick",
            verifier,
        )

        with pytest.raises(
            dc.DatetimeSafetyError,
            match="Unsafe datetime storage at position 0",
        ) as captured:
            dc.build_datetime_storage_plan(
                valid_analysis
            )

        assert (
            captured.value.__cause__
            is original_error
        )

        assert (
            "Simulated storage validation failure"
            in str(captured.value)
        )

        verifier.assert_called_once()
