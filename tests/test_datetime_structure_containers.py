"""Permanent datetime container integrity validation tests."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from app.tools import datetime_conversion as dc


class TupleSubclass(tuple):
    """Tuple subclass used to verify exact-type enforcement."""


CONTAINER_FIELDS = (
    ("analysis", "parsed_values"),
    ("analysis", "coerced_positions"),
    ("plan", "missing_positions"),
    ("plan", "coerced_positions"),
    ("plan", "storage_ticks"),
)


@pytest.fixture
def evidence():
    """Construct valid datetime analysis and storage evidence."""

    df = pd.DataFrame({
        "event_time": [
            "1970-01-01",
            None,
            "1970-01-02",
            "invalid-date",
            "1969-12-31",
        ],
        "sales": [100, 200, 300, 400, 500],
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


def replace_container(
    analysis,
    plan,
    target,
    field,
    value,
):
    """Replace exactly one container in the evidence."""

    if target == "analysis":

        analysis = replace(
            analysis,
            **{field: value},
        )

    elif target == "plan":

        plan = replace(
            plan,
            **{field: value},
        )

    else:

        raise AssertionError(
            f"Unexpected test target: {target}"
        )

    return analysis, plan


def get_container(
    analysis,
    plan,
    target,
    field,
):
    """Retrieve the selected evidence container."""

    owner = (
        analysis
        if target == "analysis"
        else plan
    )

    return getattr(owner, field)


class TestValidContainers:

    def test_exact_tuple_types(self, evidence):

        _, analysis, plan = evidence

        for target, field in CONTAINER_FIELDS:

            container = get_container(
                analysis,
                plan,
                target,
                field,
            )

            assert type(container) is tuple

        assert dc.validate_datetime_plan_structure(
            analysis,
            plan,
        ) is None

    def test_exact_container_lengths(self, evidence):

        _, analysis, plan = evidence

        assert len(analysis.parsed_values) == 5
        assert len(analysis.coerced_positions) == 1

        assert len(plan.storage_ticks) == 5
        assert len(plan.missing_positions) == 2
        assert len(plan.coerced_positions) == 1

        assert dc.validate_datetime_plan_structure(
            analysis,
            plan,
        ) is None


class TestInvalidContainerTypes:

    @pytest.mark.parametrize(
        "target, field",
        CONTAINER_FIELDS,
    )
    @pytest.mark.parametrize(
        "container_factory",
        [
            pytest.param(
                lambda value: list(value),
                id="list",
            ),
            pytest.param(
                lambda value: set(range(len(value))),
                id="set",
            ),
            pytest.param(
                lambda value: {
                    i: item
                    for i, item in enumerate(value)
                },
                id="dictionary",
            ),
            pytest.param(
                lambda value: np.array(
                    value,
                    dtype=object,
                ),
                id="numpy-array",
            ),
            pytest.param(
                lambda value: pd.Series(
                    value,
                    dtype=object,
                ),
                id="pandas-series",
            ),
            pytest.param(
                lambda value: None,
                id="none",
            ),
            pytest.param(
                lambda value: "invalid-container",
                id="string",
            ),
            pytest.param(
                lambda value: iter(value),
                id="iterator",
            ),
            pytest.param(
                lambda value: TupleSubclass(value),
                id="tuple-subclass",
            ),
        ],
    )
    def test_reject_invalid_container_type(
        self,
        evidence,
        target,
        field,
        container_factory,
    ):

        _, analysis, plan = evidence

        original = get_container(
            analysis,
            plan,
            target,
            field,
        )

        corrupted = container_factory(
            original
        )

        assert type(corrupted) is not tuple

        modified_analysis, modified_plan = (
            replace_container(
                analysis,
                plan,
                target,
                field,
                corrupted,
            )
        )

        with pytest.raises(
            dc.DatetimeSafetyError
        ):

            dc.validate_datetime_plan_structure(
                modified_analysis,
                modified_plan,
            )


class TestInvalidContainerLengths:

    @pytest.mark.parametrize(
        "target, field",
        CONTAINER_FIELDS,
    )
    @pytest.mark.parametrize(
        "length_mode",
        [
            "empty",
            "shorter",
            "longer",
        ],
    )
    def test_reject_invalid_container_length(
        self,
        evidence,
        target,
        field,
        length_mode,
    ):

        _, analysis, plan = evidence

        original = get_container(
            analysis,
            plan,
            target,
            field,
        )

        assert original

        if length_mode == "empty":

            corrupted = ()

        elif length_mode == "shorter":

            corrupted = original[:-1]

        else:

            corrupted = original + (
                original[-1],
            )

        assert type(corrupted) is tuple

        assert len(corrupted) != len(
            original
        )

        modified_analysis, modified_plan = (
            replace_container(
                analysis,
                plan,
                target,
                field,
                corrupted,
            )
        )

        with pytest.raises(
            dc.DatetimeSafetyError
        ):

            dc.validate_datetime_plan_structure(
                modified_analysis,
                modified_plan,
            )


class TestEmptyPositionContainers:

    def test_valid_empty_positions(self):

        df = pd.DataFrame({
            "event_time": [
                "1970-01-01",
                "1970-01-02",
            ],
        })

        analysis = dc.analyze_datetime_column(
            df,
            "event_time",
        )

        plan = dc.build_datetime_storage_plan(
            analysis
        )

        assert analysis.coerced_positions == ()
        assert plan.coerced_positions == ()
        assert plan.missing_positions == ()

        assert plan.storage_ticks == (
            0,
            86400,
        )

        assert dc.validate_datetime_plan_structure(
            analysis,
            plan,
        ) is None


class TestContainerSourcePreservation:

    def test_source_preserved_after_validation(
        self,
        evidence,
    ):

        df, analysis, plan = evidence

        before = df.copy(deep=True)

        assert dc.validate_datetime_plan_structure(
            analysis,
            plan,
        ) is None

        corrupted = replace(
            plan,
            storage_ticks=list(
                plan.storage_ticks
            ),
        )

        with pytest.raises(
            dc.DatetimeSafetyError
        ):

            dc.validate_datetime_plan_structure(
                analysis,
                corrupted,
            )

        pd.testing.assert_frame_equal(
            df,
            before,
            check_exact=True,
        )

        assert type(plan.storage_ticks) is tuple

        assert plan.storage_ticks == (
            0,
            -(2 ** 63),
            86400,
            -(2 ** 63),
            -86400,
        )

        assert dc.validate_datetime_plan_structure(
            analysis,
            plan,
        ) is None
