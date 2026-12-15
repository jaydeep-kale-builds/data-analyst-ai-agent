"""Integration tests for datetime structural validation."""

from dataclasses import replace
from unittest.mock import Mock

import pandas as pd
import pytest

from app.tools import datetime_conversion as dc


@pytest.fixture
def evidence():
    """Create valid analysis and storage evidence."""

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

    return df, analysis, plan


class TestValidStructuralEvidence:

    @pytest.mark.parametrize(
        "values, errors, utc",
        [
            (
                ["1970-01-01"],
                "raise",
                False,
            ),
            (
                ["1969-12-31", "1970-01-02"],
                "raise",
                False,
            ),
            (
                [None, "2026-01-01"],
                "raise",
                False,
            ),
            (
                ["2026-01-01", None],
                "raise",
                False,
            ),
            (
                ["invalid-date", "2026-01-01"],
                "coerce",
                False,
            ),
            (
                ["2026-01-01", None, "invalid-date"],
                "coerce",
                False,
            ),
            (
                ["2026-01-01T00:00:00.000000001"],
                "raise",
                False,
            ),
            (
                ["2026-01-01T12:30:00+05:30"],
                "raise",
                False,
            ),
            (
                [
                    "2026-01-01T12:30:00+05:30",
                    "2026-01-01T12:30:00-05:00",
                ],
                "raise",
                True,
            ),
        ],
    )
    def test_valid_evidence(
        self,
        values,
        errors,
        utc,
    ):
        df = pd.DataFrame({
            "event_time": values,
        })

        analysis = dc.analyze_datetime_column(
            df,
            "event_time",
            errors=errors,
            utc=utc,
        )

        plan = dc.build_datetime_storage_plan(
            analysis
        )

        result = dc.validate_datetime_plan_structure(
            analysis,
            plan,
        )

        assert result is None


class TestInvalidStructuralEvidence:

    @pytest.mark.parametrize(
        "target, field, value",
        [
            ("analysis", "column", ""),
            ("plan", "column", "wrong_column"),
            ("analysis", "errors", "ignore"),
            ("plan", "target_unit", "minutes"),
            ("analysis", "total_count", 6),
            ("plan", "valid_count", 4),
            ("analysis", "invalid_count", -1),
            ("plan", "original_missing_count", 0),
            ("analysis", "coerced_positions", (1,)),
            ("plan", "missing_positions", (0, 3)),
            ("plan", "coerced_positions", (1,)),
            ("analysis", "parsed_values", ()),
            ("plan", "storage_ticks", ()),
            ("plan", "storage_ticks", None),
        ],
    )
    def test_corrupted_field(
        self,
        evidence,
        target,
        field,
        value,
    ):
        _, analysis, plan = evidence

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
            dc.validate_datetime_plan_structure(
                analysis,
                plan,
            )

    @pytest.mark.parametrize(
        "position, tick",
        [
            (0, True),
            (0, 0.0),
            (0, dc.DATETIME_NAT_TICK),
            (1, 0),
            (2, dc.DATETIME_MAX_VALID_TICK + 1),
            (3, 1),
            (4, dc.DATETIME_NAT_TICK - 1),
        ],
    )
    def test_corrupted_storage_tick(
        self,
        evidence,
        position,
        tick,
    ):
        _, analysis, plan = evidence

        ticks = list(plan.storage_ticks)
        ticks[position] = tick

        corrupted = replace(
            plan,
            storage_ticks=tuple(ticks),
        )

        with pytest.raises(
            dc.DatetimeSafetyError,
            match=f"position {position}",
        ) as exc_info:

            dc.validate_datetime_plan_structure(
                analysis,
                corrupted,
            )

        assert isinstance(
            exc_info.value.__cause__,
            dc.DatetimeSafetyError,
        )

    @pytest.mark.parametrize(
        "target",
        ["analysis", "plan"],
    )
    def test_invalid_object(
        self,
        evidence,
        target,
    ):
        _, analysis, plan = evidence

        if target == "analysis":
            analysis = None
        else:
            plan = None

        with pytest.raises(
            dc.DatetimeSafetyError
        ):
            dc.validate_datetime_plan_structure(
                analysis,
                plan,
            )


class TestStructuralDependencyContract:

    def test_direct_dependency_called_once(
        self,
        evidence,
        monkeypatch,
    ):
        _, analysis, plan = evidence

        dependency = Mock(
            wraps=dc.validate_datetime_plan_ticks
        )

        monkeypatch.setattr(
            dc,
            "validate_datetime_plan_ticks",
            dependency,
        )

        result = dc.validate_datetime_plan_structure(
            analysis,
            plan,
        )

        assert result is None

        dependency.assert_called_once_with(
            analysis,
            plan,
        )

    def test_nested_dependencies_called_once(
        self,
        evidence,
        monkeypatch,
    ):
        _, analysis, plan = evidence

        names = (
            "validate_datetime_plan_ticks",
            "validate_datetime_plan_positions",
            "validate_datetime_plan_counts",
        )

        dependencies = {}

        for name in names:

            dependency = Mock(
                wraps=getattr(dc, name)
            )

            monkeypatch.setattr(
                dc,
                name,
                dependency,
            )

            dependencies[name] = dependency

        dc.validate_datetime_plan_structure(
            analysis,
            plan,
        )

        for dependency in dependencies.values():

            dependency.assert_called_once_with(
                analysis,
                plan,
            )

    def test_dependency_failure_propagates(
        self,
        evidence,
        monkeypatch,
    ):
        _, analysis, plan = evidence

        failure = dc.DatetimeSafetyError(
            "Simulated structural validation failure."
        )

        dependency = Mock(
            side_effect=failure
        )

        monkeypatch.setattr(
            dc,
            "validate_datetime_plan_ticks",
            dependency,
        )

        with pytest.raises(
            dc.DatetimeSafetyError
        ) as exc_info:

            dc.validate_datetime_plan_structure(
                analysis,
                plan,
            )

        assert exc_info.value is failure

        dependency.assert_called_once_with(
            analysis,
            plan,
        )


class TestStructuralInputPreservation:

    def test_input_evidence_unchanged(
        self,
        evidence,
    ):
        df, analysis, plan = evidence

        source_snapshot = df.copy(deep=True)

        analysis_snapshot = replace(analysis)
        plan_snapshot = replace(plan)

        parsed_values = analysis.parsed_values
        storage_ticks = plan.storage_ticks

        dc.validate_datetime_plan_structure(
            analysis,
            plan,
        )

        pd.testing.assert_frame_equal(
            df,
            source_snapshot,
            check_exact=True,
        )

        assert analysis == analysis_snapshot
        assert plan == plan_snapshot

        assert analysis.parsed_values is parsed_values
        assert plan.storage_ticks is storage_ticks


class TestStructuralValidationScope:

    @pytest.mark.parametrize(
        "tick",
        [
            1,
            dc.DATETIME_MIN_VALID_TICK,
            dc.DATETIME_MAX_VALID_TICK,
        ],
    )
    def test_structurally_valid_incorrect_epoch(
        self,
        evidence,
        tick,
    ):
        _, analysis, plan = evidence

        ticks = (
            (tick,)
            + plan.storage_ticks[1:]
        )

        corrupted = replace(
            plan,
            storage_ticks=ticks,
        )

        # Epoch correctness belongs to the subsequent
        # independent mathematical verification layer.

        assert (
            dc.validate_datetime_plan_structure(
                analysis,
                corrupted,
            )
            is None
        )
