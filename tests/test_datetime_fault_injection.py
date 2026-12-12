"""Fault injection tests for datetime conversion integrity."""

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

import app.tools.datetime_conversion as engine

from app.tools.datetime_conversion import (
    DatetimeSafetyError,
)


# ============================================================
# 1. Text timestamp construction integrity
# ============================================================


@pytest.mark.parametrize(
    "value,replacement,message",
    [
        (
            "1970-01-01T00:00:00.000000001",
            pd.Timestamp(2, unit="ns"),
            "Timestamp construction changed the epoch",
        ),
        (
            "2026-01-15T12:30:45",
            pd.NaT,
            "Timestamp construction produced a missing value",
        ),
        (
            "2026-01-15T12:30:45",
            pd.Timestamp("2026-01-15T12:30:46"),
            "Timestamp construction changed temporal components",
        ),
        (
            "2026-01-15T12:30:45+05:30",
            pd.Timestamp(
                datetime(
                    2026, 1, 15, 12, 30, 45,
                    tzinfo=timezone(
                        timedelta(hours=4)
                    ),
                )
            ),
            "Timestamp construction changed the UTC offset",
        ),
    ],
)
def test_text_construction_integrity(
    monkeypatch,
    value,
    replacement,
    message,
):
    calls = []

    def corrupted_constructor(*args, **kwargs):
        calls.append((args, kwargs))
        return replacement

    with monkeypatch.context() as patch:
        patch.setattr(
            pd,
            "Timestamp",
            corrupted_constructor,
        )

        with pytest.raises(
            DatetimeSafetyError,
            match=message,
        ):
            engine.parse_datetime_text(value)

    assert len(calls) == 1


# ============================================================
# 2. Incorrect storage selection
# ============================================================


@pytest.mark.parametrize(
    "parser,value,message",
    [
        (
            engine.parse_numpy_datetime,
            np.datetime64("2026-01-15T12:30:45", "s"),
            "Datetime construction changed the exact epoch",
        ),
        (
            engine.parse_native_datetime,
            datetime(2026, 1, 15, 12, 30, 45),
            "Native datetime construction changed the exact epoch",
        ),
    ],
)
def test_incorrect_storage_epoch(
    monkeypatch,
    parser,
    value,
    message,
):
    original_selector = engine.select_exact_datetime_unit
    calls = []

    def corrupted_selector(epoch_nanoseconds):
        calls.append(epoch_nanoseconds)

        unit, ticks = original_selector(
            epoch_nanoseconds
        )

        return unit, ticks + 1

    with monkeypatch.context() as patch:
        patch.setattr(
            engine,
            "select_exact_datetime_unit",
            corrupted_selector,
        )

        with pytest.raises(
            DatetimeSafetyError,
            match=message,
        ):
            parser(value)

    assert len(calls) == 1


# ============================================================
# 3. Dependency exception handling
# ============================================================


@pytest.mark.parametrize(
    "error_type",
    [
        TypeError,
        ValueError,
        OverflowError,
        RuntimeWarning,
    ],
)
@pytest.mark.parametrize(
    "parser,value,message",
    [
        (
            engine.parse_numpy_datetime,
            np.datetime64("2026-01-15T12:30:45", "s"),
            "NumPy datetime cannot be represented safely",
        ),
        (
            engine.parse_native_datetime,
            datetime(2026, 1, 15, 12, 30, 45),
            "Native datetime cannot be represented safely",
        ),
    ],
)
def test_timestamp_dependency_exception(
    monkeypatch,
    parser,
    value,
    message,
    error_type,
):
    failure = error_type(
        "Simulated timestamp construction failure"
    )

    calls = []

    def failing_constructor(*args, **kwargs):
        calls.append((args, kwargs))
        raise failure

    with monkeypatch.context() as patch:
        patch.setattr(
            pd,
            "Timestamp",
            failing_constructor,
        )

        with pytest.raises(
            DatetimeSafetyError,
            match=message,
        ) as captured:
            parser(value)

    assert len(calls) == 1

    assert captured.value.__cause__ is failure


# ============================================================
# 4. Incorrect native offset evidence
# ============================================================


def test_native_offset_integrity(monkeypatch):
    value = datetime(
        2026, 1, 15, 12, 30, 45,
        tzinfo=timezone(
            timedelta(hours=5, minutes=30)
        ),
    )

    original_extractor = (
        engine.native_datetime_epoch_nanoseconds
    )

    calls = []

    def corrupted_extractor(source):
        epoch, offset = original_extractor(source)

        calls.append((epoch, offset))

        if len(calls) == 2:
            assert offset is not None
            return epoch, offset + 1

        return epoch, offset

    with monkeypatch.context() as patch:
        patch.setattr(
            engine,
            "native_datetime_epoch_nanoseconds",
            corrupted_extractor,
        )

        with pytest.raises(
            DatetimeSafetyError,
            match=(
                "Native datetime construction changed "
                "the UTC offset"
            ),
        ):
            engine.parse_native_datetime(value)

    assert len(calls) == 2


# ============================================================
# 5. Stored epoch inconsistency
# ============================================================


def test_native_stored_epoch_integrity(monkeypatch):
    value = pd.Timestamp(
        "2026-01-15T12:30:45.123456789"
    )

    original_extractor = (
        engine.numpy_datetime_epoch_nanoseconds
    )

    calls = []

    def corrupted_extractor(source):
        epoch = original_extractor(source)

        calls.append(epoch)

        assert epoch is not None

        return epoch + 1

    with monkeypatch.context() as patch:
        patch.setattr(
            engine,
            "numpy_datetime_epoch_nanoseconds",
            corrupted_extractor,
        )

        with pytest.raises(
            DatetimeSafetyError,
            match=(
                "Native Timestamp components disagree "
                "with its stored epoch value"
            ),
        ):
            engine.native_datetime_epoch_nanoseconds(
                value
            )

    assert len(calls) == 1
