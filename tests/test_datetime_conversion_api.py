"""Public datetime conversion API integration tests."""

from dataclasses import replace
from unittest.mock import Mock

import pandas as pd
import pytest

from app.tools import datetime_conversion as dc
from app.schemas.cleaning import ConvertDatetimeOperation


NAT = -(2 ** 63)


@pytest.fixture
def frame_factory():
    def build(values):
        df = pd.DataFrame(
            {
                "event_time": pd.Series(
                    values,
                    dtype=object,
                ),
                "amount": pd.Series(
                    range(len(values)),
                    dtype="Int64",
                ),
                "category": pd.Categorical(
                    ["retail"] * len(values)
                ),
            }
        )

        df.index = pd.Index(
            [7] * len(df),
            name="transaction_id",
        )

        return df

    return build


class TestDatetimeConversionAPI:

    @pytest.mark.parametrize(
        "values, options, dtype, ticks",
        [
            (
                ["1970-01-01T00:00:01", None],
                {},
                "datetime64[s]",
                (1, NAT),
            ),
            (
                ["1970-01-01T00:00:00.001", None],
                {},
                "datetime64[ms]",
                (1, NAT),
            ),
            (
                ["1970-01-01T00:00:00.000001", None],
                {},
                "datetime64[us]",
                (1, NAT),
            ),
            (
                ["1969-12-31T23:59:59.999999999", None],
                {},
                "datetime64[ns]",
                (-1, NAT),
            ),
            (
                ["1970-01-01T05:30:01+05:30", None],
                {},
                "datetime64[s, UTC+05:30]",
                (1, NAT),
            ),
            (
                ["1969-12-31T19:00:01-05:00", None],
                {},
                "datetime64[s, UTC-05:00]",
                (1, NAT),
            ),
            (
                [
                    "1970-01-01T05:30:01+05:30",
                    "1969-12-31T19:00:02-05:00",
                ],
                {"utc": True},
                "datetime64[s, UTC]",
                (1, 2),
            ),
            (
                ["0001-01-01", "9999-12-31"],
                {},
                "datetime64[s]",
                (-62135596800, 253402214400),
            ),
            (
                ["1970-01-01", "invalid-date", None],
                {"errors": "coerce"},
                "datetime64[s]",
                (0, NAT, NAT),
            ),
            (
                ["01/02/1970", None],
                {"date_format": "%d/%m/%Y"},
                "datetime64[s]",
                (2678400, NAT),
            ),
        ],
    )
    def test_successful_conversion(
        self,
        frame_factory,
        values,
        options,
        dtype,
        ticks,
    ):
        df = frame_factory(values)
        snapshot = df.copy(deep=True)

        operation = ConvertDatetimeOperation(
            column="event_time",
            **options,
        )

        converted, analysis, plan = (
            dc.convert_datetime_column(
                df,
                operation,
            )
        )

        assert type(converted) is pd.DataFrame

        assert (
            type(analysis)
            is dc.DatetimeColumnAnalysis
        )

        assert (
            type(plan)
            is dc.DatetimeStoragePlan
        )

        assert converted is not df

        assert str(
            converted["event_time"].dtype
        ) == dtype

        assert tuple(
            int(tick)
            for tick in converted[
                "event_time"
            ].array.asi8
        ) == ticks

        assert plan.storage_ticks == ticks

        assert plan.total_count == len(df)

        pd.testing.assert_index_equal(
            converted.index,
            df.index,
            exact=True,
        )

        pd.testing.assert_index_equal(
            converted.columns,
            df.columns,
            exact=True,
        )

        pd.testing.assert_frame_equal(
            converted[["amount", "category"]],
            snapshot[["amount", "category"]],
            check_exact=True,
        )

        pd.testing.assert_frame_equal(
            df,
            snapshot,
            check_exact=True,
        )

    @pytest.mark.parametrize(
        "values, options, expected_exception",
        [
            (
                ["invalid-date", "1970-01-01"],
                {},
                dc.DatetimeParsingError,
            ),
            (
                [None, None],
                {},
                dc.DatetimeSafetyError,
            ),
            (
                ["invalid-date", None],
                {"errors": "coerce"},
                dc.DatetimeSafetyError,
            ),
            (
                ["1970-01-01T00:00:01"],
                {"utc": True},
                dc.DatetimeSafetyError,
            ),
            (
                [
                    "1970-01-01T00:00:01",
                    "1970-01-01T00:00:02Z",
                ],
                {},
                dc.DatetimeSafetyError,
            ),
            (
                [
                    "1970-01-01T05:30:01+05:30",
                    "1969-12-31T19:00:02-05:00",
                ],
                {},
                dc.DatetimeSafetyError,
            ),
        ],
        ids=[
            "invalid-text-raise",
            "all-missing",
            "all-invalid-or-missing",
            "naive-utc-normalization",
            "mixed-naive-aware",
            "mixed-offsets-without-utc",
        ],
    )
    def test_reject_unsafe_conversion(
        self,
        frame_factory,
        values,
        options,
        expected_exception,
    ):
        df = frame_factory(values)
        snapshot = df.copy(deep=True)

        operation = ConvertDatetimeOperation(
            column="event_time",
            **options,
        )

        try:
            with pytest.raises(
                expected_exception
            ) as caught:
                dc.convert_datetime_column(
                    df,
                    operation,
                )

            assert type(caught.value) is expected_exception

            if expected_exception is dc.DatetimeParsingError:
                assert "event_time" in str(caught.value)
                assert "row position 0" in str(caught.value)
                assert isinstance(
                    caught.value.__cause__,
                    dc.DatetimeParsingError,
                )

        finally:
            pd.testing.assert_frame_equal(
                df,
                snapshot,
                check_dtype=True,
                check_exact=True,
                check_index_type=True,
                check_column_type=True,
                check_names=True,
            )

    @pytest.mark.parametrize(
        "operation",
        [
            None,
            True,
            "event_time",
            {"column": "event_time"},
            object(),
        ],
    )
    def test_reject_invalid_operation(
        self,
        frame_factory,
        operation,
    ):
        df = frame_factory(["1970-01-01"])
        snapshot = df.copy(deep=True)

        with pytest.raises(dc.DatetimeSafetyError):
            dc.convert_datetime_column(
                df,
                operation,
            )

        pd.testing.assert_frame_equal(
            df,
            snapshot,
            check_exact=True,
        )

    def test_reject_missing_column(
        self,
        frame_factory,
    ):
        df = frame_factory(["1970-01-01"])

        operation = ConvertDatetimeOperation(
            column="unknown_column",
        )

        with pytest.raises(dc.DatetimeSafetyError):
            dc.convert_datetime_column(
                df,
                operation,
            )

    def test_reject_duplicate_target_column(
        self,
        frame_factory,
    ):
        df = frame_factory(["1970-01-01"])

        df = pd.concat(
            [df, df[["event_time"]]],
            axis=1,
        )

        snapshot = df.copy(deep=True)

        operation = ConvertDatetimeOperation(
            column="event_time",
        )

        with pytest.raises(dc.DatetimeSafetyError):
            dc.convert_datetime_column(
                df,
                operation,
            )

        pd.testing.assert_frame_equal(
            df,
            snapshot,
            check_exact=True,
        )

    def test_coercion_origin_metadata(
        self,
        frame_factory,
    ):
        df = frame_factory(
            ["1970-01-01", "invalid-date", None]
        )

        operation = ConvertDatetimeOperation(
            column="event_time",
            errors="coerce",
        )

        converted, analysis, plan = (
            dc.convert_datetime_column(
                df,
                operation,
            )
        )

        assert plan.total_count == 3
        assert plan.valid_count == 1
        assert plan.original_missing_count == 1
        assert plan.invalid_count == 1

        assert plan.coerced_positions == (1,)
        assert plan.missing_positions == (1, 2)

        assert converted[
            "event_time"
        ].isna().tolist() == [
            False, True, True
        ]

    def test_result_is_independently_mutable(
        self,
        frame_factory,
    ):
        df = frame_factory(
            ["1970-01-01", "1970-01-02"]
        )

        snapshot = df.copy(deep=True)

        operation = ConvertDatetimeOperation(
            column="event_time",
        )

        converted, _, _ = (
            dc.convert_datetime_column(
                df,
                operation,
            )
        )

        converted.iloc[0, 1] = 999

        converted.iloc[0, 0] = pd.Timestamp(
            "2000-01-01"
        )

        pd.testing.assert_frame_equal(
            df,
            snapshot,
            check_exact=True,
        )


class TestDatetimeDataFrameIntegrity:

    @pytest.mark.parametrize(
        "corruption",
        [
            "wrong-shape",
            "wrong-index",
            "wrong-column-order",
            "wrong-column-name",
            "unaffected-value",
            "unaffected-dtype",
            "wrong-target-tick",
            "wrong-target-dtype",
            "wrong-target-missing",
        ],
    )
    def test_reject_corrupted_dataframe(
        self,
        frame_factory,
        corruption,
    ):
        df = frame_factory(
            [
                "1970-01-01T00:00:01",
                "1970-01-01T00:00:02",
            ]
        )

        snapshot = df.copy(deep=True)

        operation = ConvertDatetimeOperation(
            column="event_time",
        )

        converted, analysis, plan = (
            dc.convert_datetime_column(
                df,
                operation,
            )
        )

        corrupted = converted.copy(deep=True)

        if corruption == "wrong-shape":
            corrupted = corrupted.iloc[:1].copy()

        elif corruption == "wrong-index":
            corrupted.index = pd.Index(
                [8, 9],
                name=df.index.name,
            )

        elif corruption == "wrong-column-order":
            corrupted = corrupted[
                ["amount", "event_time", "category"]
            ]

        elif corruption == "wrong-column-name":
            corrupted = corrupted.rename(
                columns={"amount": "revenue"}
            )

        elif corruption == "unaffected-value":
            corrupted.iloc[0, 1] = 999

        elif corruption == "unaffected-dtype":
            corrupted["amount"] = (
                corrupted["amount"].astype("float64")
            )

        elif corruption == "wrong-target-tick":
            corrupted.iloc[0, 0] = pd.Timestamp(
                "1970-01-01T00:00:03"
            )

        elif corruption == "wrong-target-dtype":
            corrupted["event_time"] = (
                corrupted["event_time"].astype(
                    "datetime64[ms]"
                )
            )

        elif corruption == "wrong-target-missing":
            corrupted.iloc[0, 0] = pd.NaT

        with pytest.raises(dc.DatetimeSafetyError):
            dc.validate_datetime_dataframe_integrity(
                df,
                corrupted,
                "event_time",
                analysis,
                plan,
            )

        pd.testing.assert_frame_equal(
            df,
            snapshot,
            check_exact=True,
        )


class TestDatetimeAPIOrchestration:

    @pytest.mark.parametrize(
        "dependency",
        [
            "validate_datetime_operation",
            "build_verified_datetime_plan",
            "materialize_datetime_series",
            "validate_datetime_dataframe_integrity",
        ],
    )
    def test_dependency_exception_propagation(
        self,
        frame_factory,
        monkeypatch,
        dependency,
    ):
        df = frame_factory(["1970-01-01"])
        snapshot = df.copy(deep=True)

        operation = ConvertDatetimeOperation(
            column="event_time",
        )

        injected = RuntimeError(
            f"Injected failure: {dependency}"
        )

        guard = Mock(side_effect=injected)

        monkeypatch.setattr(
            dc,
            dependency,
            guard,
        )

        with pytest.raises(RuntimeError) as caught:
            dc.convert_datetime_column(
                df,
                operation,
            )

        assert caught.value is injected

        guard.assert_called_once()

        pd.testing.assert_frame_equal(
            df,
            snapshot,
            check_exact=True,
        )

    @pytest.mark.parametrize(
        "corruption",
        [
            "wrong-ticks",
            "nonoptimal-resolution",
            "wrong-timezone",
        ],
    )
    def test_reject_corrupted_plan_before_materialization(
        self,
        frame_factory,
        monkeypatch,
        corruption,
    ):
        df = frame_factory(
            [
                "1970-01-01T00:00:01",
                "1970-01-01T00:00:02",
            ]
        )

        snapshot = df.copy(deep=True)

        operation = ConvertDatetimeOperation(
            column="event_time",
        )

        _, plan = dc.build_verified_datetime_plan(
            df,
            "event_time",
        )

        if corruption == "wrong-ticks":
            corrupted = replace(
                plan,
                storage_ticks=(3, 2),
            )

        elif corruption == "nonoptimal-resolution":
            corrupted = replace(
                plan,
                target_unit="ms",
                storage_ticks=(1000, 2000),
            )

        else:
            corrupted = replace(
                plan,
                timezone_offset_minutes=330,
            )

        monkeypatch.setattr(
            dc,
            "build_datetime_storage_plan",
            Mock(return_value=corrupted),
        )

        materialization_guard = Mock(
            side_effect=AssertionError(
                "Unsafe plan reached materialization."
            )
        )

        monkeypatch.setattr(
            dc,
            "materialize_datetime_series",
            materialization_guard,
        )

        with pytest.raises(dc.DatetimeSafetyError):
            dc.convert_datetime_column(
                df,
                operation,
            )

        materialization_guard.assert_not_called()

        pd.testing.assert_frame_equal(
            df,
            snapshot,
            check_exact=True,
        )

    def test_reject_corrupted_materialization(
        self,
        frame_factory,
        monkeypatch,
    ):
        df = frame_factory(
            [
                "1970-01-01T00:00:01",
                "1970-01-01T00:00:02",
            ]
        )

        snapshot = df.copy(deep=True)

        operation = ConvertDatetimeOperation(
            column="event_time",
        )

        original = dc.materialize_datetime_series

        def corrupted_materializer(*args, **kwargs):
            result = original(*args, **kwargs)

            result.iloc[0] = pd.Timestamp(
                "1970-01-01T00:00:03"
            )

            return result

        monkeypatch.setattr(
            dc,
            "materialize_datetime_series",
            corrupted_materializer,
        )

        with pytest.raises(dc.DatetimeSafetyError):
            dc.convert_datetime_column(
                df,
                operation,
            )

        pd.testing.assert_frame_equal(
            df,
            snapshot,
            check_exact=True,
        )


class TestDatetimeOperationFieldBoundary:
    """Reject malformed operation fields before planning."""

    @pytest.mark.parametrize(
        "update",
        [
            {"operation": None},
            {"operation": True},
            {"operation": 123},
            {"operation": "convert_numeric"},
            {"column": None},
            {"column": True},
            {"column": 123},
            {"column": ""},
            {"column": "unknown"},
            {"date_format": True},
            {"date_format": 123},
            {"date_format": []},
            {"date_format": ""},
            {"errors": None},
            {"errors": True},
            {"errors": "ignore"},
            {"utc": None},
            {"utc": 1},
            {"utc": "false"},
            {"utc": []},
        ],
    )
    def test_reject_unvalidated_operation_fields(
        self,
        update,
        monkeypatch,
    ):
        self.assert_rejected(update, monkeypatch)

    @pytest.mark.parametrize(
        "kind",
        [
            "numpy-string",
            "string-subclass",
            "custom-equality",
            "numpy-array",
            "list",
            "bytes",
        ],
    )
    def test_reject_non_native_discriminator(
        self,
        kind,
        monkeypatch,
    ):
        import numpy as np

        class StringSubclass(str):
            pass

        class EqualityImpostor:
            def __eq__(self, other):
                return True

            def __ne__(self, other):
                return False

        values = {
            "numpy-string": np.str_("convert_datetime"),
            "string-subclass": StringSubclass(
                "convert_datetime"
            ),
            "custom-equality": EqualityImpostor(),
            "numpy-array": np.array(
                ["convert_datetime", "convert_datetime"]
            ),
            "list": ["convert_datetime"],
            "bytes": b"convert_datetime",
        }

        self.assert_rejected(
            {"operation": values[kind]},
            monkeypatch,
        )

    @staticmethod
    def assert_rejected(update, monkeypatch):
        from unittest.mock import Mock

        df = pd.DataFrame({
            "event_time": pd.Series(
                ["1970-01-01", "1970-01-02"],
                dtype=object,
            ),
            "amount": [100, 200],
        })

        snapshot = df.copy(deep=True)

        valid = ConvertDatetimeOperation(
            column="event_time",
        )

        malformed = valid.model_copy(
            update=update,
        )

        planning_guard = Mock(
            side_effect=AssertionError(
                "Malformed operation reached planning."
            )
        )

        monkeypatch.setattr(
            dc,
            "build_verified_datetime_plan",
            planning_guard,
        )

        try:
            with pytest.raises(
                dc.DatetimeSafetyError
            ) as caught:
                dc.convert_datetime_column(
                    df,
                    malformed,
                )

            assert type(
                caught.value
            ) is dc.DatetimeSafetyError

            planning_guard.assert_not_called()

        finally:
            pd.testing.assert_frame_equal(
                df,
                snapshot,
                check_dtype=True,
                check_exact=True,
                check_index_type=True,
                check_column_type=True,
                check_names=True,
            )
