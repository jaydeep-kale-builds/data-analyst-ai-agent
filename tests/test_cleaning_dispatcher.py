"""Integration regression tests for the cleaning dispatcher."""

from unittest.mock import Mock, patch

import pandas as pd
import pytest

from app.schemas.cleaning import (
    NormalizeColumnsOperation,
    RemoveDuplicatesOperation,
    FillMissingOperation,
    DropMissingOperation,
    ConvertNumericOperation,
    ConvertDatetimeOperation,
    DropColumnsOperation,
    CleanTextOperation,
    ReplaceValuesOperation,
    HandleInfinityOperation,
)

from app.services import cleaning_service as service


class UnsupportedDropColumnsOperation(DropColumnsOperation):
    """Operation subclass outside the exact-type allowlist."""

    pass


class UnsupportedCleanTextOperation(CleanTextOperation):
    """Operation subclass outside the exact-type allowlist."""

    pass


class UnsupportedReplaceValuesOperation(ReplaceValuesOperation):
    """Operation subclass outside the exact-type allowlist."""

    pass


class UnsupportedHandleInfinityOperation(HandleInfinityOperation):
    """Operation subclass outside the exact-type allowlist."""

    pass


def make_frame():
    """Create a representative dataset with duplicate index labels."""

    return pd.DataFrame(
        {
            "Sales Amount": pd.array(
                [100, 100, None, 200],
                dtype="Int64",
            ),
            "Region": [
                "Mumbai",
                "Mumbai",
                "Pune",
                "Delhi",
            ],
        },
        index=pd.Index(
            [7, 7, 8, 9],
            name="transaction_id",
        ),
    )


def assert_frame_preserved(actual, expected):
    pd.testing.assert_frame_equal(
        actual,
        expected,
        check_dtype=True,
        check_exact=True,
        check_index_type=True,
        check_column_type=True,
        check_names=True,
        check_like=False,
    )


def expected_normalized(df):
    return df.rename(
        columns={
            "Sales Amount": "sales_amount",
            "Region": "region",
        }
    )


def expected_filled(df):
    result = df.copy(deep=True)

    result["Sales Amount"] = (
        result["Sales Amount"].fillna(150)
    )

    return result


class TestDispatcherRouting:

    @pytest.mark.parametrize(
        "operation,engine_name,expected_factory",
        [
            pytest.param(
                NormalizeColumnsOperation(),
                "normalize_columns",
                expected_normalized,
                id="normalize-columns",
            ),
            pytest.param(
                RemoveDuplicatesOperation(),
                "remove_duplicate_rows",
                lambda df: df.iloc[[0, 2, 3]].copy(),
                id="remove-duplicates",
            ),
            pytest.param(
                FillMissingOperation(
                    column="Sales Amount",
                    strategy="constant",
                    value=150,
                ),
                "fill_missing_values",
                expected_filled,
                id="fill-missing",
            ),
            pytest.param(
                DropMissingOperation(
                    subset=("Sales Amount",),
                ),
                "drop_missing_rows",
                lambda df: df.iloc[[0, 1, 3]].copy(),
                id="drop-missing",
            ),
        ],
    )
    def test_successful_routing(
        self,
        operation,
        engine_name,
        expected_factory,
    ):
        df = make_frame()
        snapshot = df.copy(deep=True)
        expected = expected_factory(snapshot)

        original = getattr(
            service.cleaning_engines,
            engine_name,
        )

        with patch.object(
            service.cleaning_engines,
            engine_name,
            wraps=original,
        ) as engine:

            result = service.execute_cleaning_operation(
                df,
                operation,
            )

            engine.assert_called_once()

            arguments = engine.call_args.args

            assert arguments[0] is not df

            if engine_name == "normalize_columns":
                assert len(arguments) == 1

            else:
                assert len(arguments) == 2
                assert arguments[1] == operation
                assert arguments[1] is not operation

        assert type(result) is service.CleaningExecutionResult

        assert result.dataframe is not df

        assert_frame_preserved(
            result.dataframe,
            expected,
        )

        assert result.audit.operation_count == 1

        audit = result.audit.operations[0]

        assert audit.operation_index == 0
        assert audit.operation == operation.operation
        assert audit.rows_before == len(df)
        assert audit.rows_after == len(expected)
        assert audit.columns_before == df.shape[1]
        assert audit.columns_after == expected.shape[1]

        assert audit.execution_duration_ms >= 0

        assert_frame_preserved(df, snapshot)


class TestDispatcherOperationBoundary:

    @pytest.mark.parametrize(
        "operation",
        [
            UnsupportedDropColumnsOperation(columns=("Region",)),
            UnsupportedCleanTextOperation(column="Region"),
            UnsupportedReplaceValuesOperation(
                column="Region",
                old_value="Mumbai",
                new_value="Pune",
            ),
            UnsupportedHandleInfinityOperation(column="Sales Amount"),
        ],
        ids=[
            "drop-columns",
            "clean-text",
            "replace-values",
            "handle-infinity",
        ],
    )
    def test_unsupported_operation(self, operation):
        df = make_frame()
        snapshot = df.copy(deep=True)

        with patch.object(
            service,
            "_dispatch_cleaning_engine",
        ) as guard:

            with pytest.raises(
                service.CleaningExecutionError,
                match="Unsupported cleaning operation",
            ):
                service.execute_cleaning_operation(
                    df,
                    operation,
                )

            guard.assert_not_called()

        assert_frame_preserved(df, snapshot)

    @pytest.mark.parametrize(
        "operation",
        [
            None,
            True,
            "normalize_columns",
            {"operation": "normalize_columns"},
            NormalizeColumnsOperation().model_copy(
                update={"operation": "fill_missing"},
            ),
            RemoveDuplicatesOperation().model_copy(
                update={"keep": "invalid"},
            ),
            DropMissingOperation(
                subset=("Region",),
            ).model_copy(
                update={"subset": ["Region"]},
            ),
            FillMissingOperation(
                column="Sales Amount",
                strategy="constant",
                value=150,
            ).model_copy(
                update={"value": None},
            ),
            NormalizeColumnsOperation.model_construct(
                operation=None,
            ),
        ],
        ids=[
            "none",
            "boolean",
            "string",
            "dictionary",
            "wrong-discriminator",
            "invalid-keep",
            "invalid-subset-type",
            "missing-constant",
            "constructed-invalid-model",
        ],
    )
    def test_invalid_operation(self, operation):
        df = make_frame()
        snapshot = df.copy(deep=True)

        with patch.object(
            service,
            "_dispatch_cleaning_engine",
        ) as guard:

            with pytest.raises(
                service.CleaningExecutionError,
            ):
                service.execute_cleaning_operation(
                    df,
                    operation,
                )

            guard.assert_not_called()

        assert_frame_preserved(df, snapshot)


class TestDispatcherSourceBoundary:

    @pytest.mark.parametrize(
        "source",
        [
            None,
            [],
            pd.Series([100, 200]),
            pd.DataFrame(columns=["sales"]),
            pd.DataFrame(index=[0, 1]),
        ],
        ids=[
            "none",
            "list",
            "series",
            "zero-rows",
            "zero-columns",
        ],
    )
    def test_invalid_source(self, source):

        with patch.object(
            service,
            "_dispatch_cleaning_engine",
        ) as guard:

            with pytest.raises(
                service.CleaningExecutionError,
            ):
                service.execute_cleaning_operation(
                    source,
                    NormalizeColumnsOperation(),
                )

            guard.assert_not_called()


class TestDispatcherOutputBoundary:

    @pytest.mark.parametrize(
        "factory",
        [
            lambda df: None,
            lambda df: (df.copy(), {}, None),
            lambda df: ([], {}),
            lambda df: (df.copy(), []),
            lambda df: (df, {}),
            lambda df: (df.iloc[:1].copy(), {}),
            lambda df: (df.iloc[:, :1].copy(), {}),
            lambda df: (df.iloc[:0].copy(), {}),
        ],
        ids=[
            "non-tuple",
            "wrong-tuple-length",
            "invalid-dataframe",
            "invalid-metadata",
            "input-alias",
            "unexpected-row-removal",
            "unexpected-column-removal",
            "empty-result",
        ],
    )
    def test_malformed_engine_output(self, factory):
        df = make_frame()
        snapshot = df.copy(deep=True)

        with patch.object(
            service.cleaning_engines,
            "normalize_columns",
            side_effect=factory,
        ) as engine:

            with pytest.raises(
                service.CleaningExecutionError,
            ) as caught:

                service.execute_cleaning_operation(
                    df,
                    NormalizeColumnsOperation(),
                )

            engine.assert_called_once()

        error = caught.value

        assert error.operation_index == 0
        assert error.operation == "normalize_columns"
        assert error.__cause__ is not None

        assert_frame_preserved(df, snapshot)

    def test_engine_source_mutation(self):
        df = make_frame()
        snapshot = df.copy(deep=True)

        def corrupt(working):
            working.iloc[0, 0] = 999
            return working.copy(deep=True), {}

        with patch.object(
            service.cleaning_engines,
            "normalize_columns",
            side_effect=corrupt,
        ):

            with pytest.raises(
                service.CleaningExecutionError,
            ) as caught:

                service.execute_cleaning_operation(
                    df,
                    NormalizeColumnsOperation(),
                )

        assert isinstance(
            caught.value.__cause__,
            AssertionError,
        )

        assert_frame_preserved(df, snapshot)


class TestDispatcherExceptionPropagation:

    @pytest.mark.parametrize(
        "operation,engine_name",
        [
            (
                NormalizeColumnsOperation(),
                "normalize_columns",
            ),
            (
                RemoveDuplicatesOperation(),
                "remove_duplicate_rows",
            ),
            (
                FillMissingOperation(
                    column="Sales Amount",
                    strategy="constant",
                    value=150,
                ),
                "fill_missing_values",
            ),
            (
                DropMissingOperation(
                    subset=("Sales Amount",),
                ),
                "drop_missing_rows",
            ),
        ],
    )
    def test_preserve_original_exception(
        self,
        operation,
        engine_name,
    ):
        df = make_frame()
        snapshot = df.copy(deep=True)

        original = RuntimeError(
            "Injected engine failure."
        )

        with patch.object(
            service.cleaning_engines,
            engine_name,
            side_effect=original,
        ) as engine:

            with pytest.raises(
                service.CleaningExecutionError,
            ) as caught:

                service.execute_cleaning_operation(
                    df,
                    operation,
                )

            engine.assert_called_once()

        error = caught.value

        assert error.__cause__ is original
        assert error.operation_index == 0
        assert error.operation == operation.operation

        assert_frame_preserved(df, snapshot)


class TestDispatcherNoChange:

    @pytest.mark.parametrize(
        "operation",
        [
            NormalizeColumnsOperation(),
            RemoveDuplicatesOperation(),
            FillMissingOperation(
                column="sales",
                strategy="constant",
                value=150,
            ),
            DropMissingOperation(
                subset=("sales",),
            ),
        ],
    )
    def test_no_change_operation(self, operation):
        df = pd.DataFrame(
            {
                "sales": pd.array(
                    [100, 200, 300],
                    dtype="Int64",
                ),
                "region": ["Mumbai", "Pune", "Delhi"],
            },
            index=pd.Index(
                [5, 5, 6],
                name="transaction_id",
            ),
        )

        snapshot = df.copy(deep=True)

        result = service.execute_cleaning_operation(
            df,
            operation,
        )

        assert result.dataframe is not df

        assert_frame_preserved(
            result.dataframe,
            snapshot,
        )

        audit = result.audit.operations[0]

        assert audit.rows_before == audit.rows_after
        assert audit.columns_before == audit.columns_after

        assert_frame_preserved(df, snapshot)


class TestDispatcherEngineRejection:

    @pytest.mark.parametrize(
        "factory,operation",
        [
            pytest.param(
                lambda: pd.DataFrame(
                    [[100, 200]],
                    columns=["Sales Amount", "sales_amount"],
                ),
                NormalizeColumnsOperation(),
                id="normalization-collision",
            ),
            pytest.param(
                make_frame,
                RemoveDuplicatesOperation(
                    subset=("unknown",),
                ),
                id="unknown-duplicate-column",
            ),
            pytest.param(
                make_frame,
                FillMissingOperation(
                    column="unknown",
                    strategy="constant",
                    value=150,
                ),
                id="unknown-fill-column",
            ),
            pytest.param(
                make_frame,
                DropMissingOperation(
                    subset=("unknown",),
                ),
                id="unknown-drop-column",
            ),
            pytest.param(
                lambda: pd.DataFrame(
                    {
                        "sales": pd.array(
                            [None, None],
                            dtype="Int64",
                        ),
                    }
                ),
                DropMissingOperation(
                    subset=("sales",),
                ),
                id="remove-all-rows",
            ),
        ],
    )
    def test_engine_rejection(
        self,
        factory,
        operation,
    ):
        df = factory()
        snapshot = df.copy(deep=True)

        with pytest.raises(
            service.CleaningExecutionError,
        ) as caught:

            service.execute_cleaning_operation(
                df,
                operation,
            )

        assert caught.value.operation_index == 0

        assert (
            caught.value.operation
            == operation.operation
        )

        assert isinstance(
            caught.value.__cause__,
            service.cleaning_engines.DataCleaningError,
        )

        assert_frame_preserved(df, snapshot)


class TestDispatcherResultIndependence:

    def test_result_mutation_preserves_source(self):
        df = make_frame()
        snapshot = df.copy(deep=True)

        result = service.execute_cleaning_operation(
            df,
            NormalizeColumnsOperation(),
        )

        result.dataframe.iloc[0, 0] = 999

        assert_frame_preserved(df, snapshot)

        assert result.dataframe.iloc[0, 0] == 999
        assert df.iloc[0, 0] == 100

class TestConversionDispatcherRegistration:

    @pytest.mark.parametrize(
        "operation, values, expected_dtype",
        [
            (
                ConvertNumericOperation(column="value"),
                ["100", "200", None],
                "Int64",
            ),
            (
                ConvertDatetimeOperation(column="value"),
                ["2026-01-01", "2026-01-02", None],
                "datetime64[s]",
            ),
        ],
        ids=["numeric-conversion", "datetime-conversion"],
    )
    def test_public_conversion_execution(
        self,
        operation,
        values,
        expected_dtype,
    ):
        df = pd.DataFrame(
            {
                "value": values,
                "region": ["Mumbai", "Pune", "Delhi"],
            },
            index=pd.Index(
                [7, 7, 9],
                name="transaction_id",
            ),
        )

        snapshot = df.copy(deep=True)

        result = service.execute_cleaning_operation(
            df,
            operation,
        )

        assert type(result) is service.CleaningExecutionResult
        assert result.dataframe is not df
        assert result.dataframe.shape == df.shape

        assert str(
            result.dataframe["value"].dtype
        ) == expected_dtype

        if type(operation) is ConvertNumericOperation:
            assert result.dataframe["value"].iloc[0] == 100
            assert result.dataframe["value"].iloc[1] == 200

        else:
            assert result.dataframe["value"].iloc[0] == (
                pd.Timestamp("2026-01-01")
            )
            assert result.dataframe["value"].iloc[1] == (
                pd.Timestamp("2026-01-02")
            )

        assert pd.isna(
            result.dataframe["value"].iloc[2]
        )

        pd.testing.assert_index_equal(
            result.dataframe.index,
            snapshot.index,
            exact=True,
        )

        pd.testing.assert_index_equal(
            result.dataframe.columns,
            snapshot.columns,
            exact=True,
        )

        pd.testing.assert_series_equal(
            result.dataframe["region"],
            snapshot["region"],
            check_exact=True,
        )

        assert result.audit.status == "completed"
        assert result.audit.operation_count == 1
        assert result.audit.rows_before == 3
        assert result.audit.rows_after == 3
        assert result.audit.columns_before == 2
        assert result.audit.columns_after == 2
        assert result.audit.rows_removed == 0
        assert result.audit.columns_removed == 0

        operation_audit = result.audit.operations[0]

        assert operation_audit.operation_index == 0
        assert operation_audit.operation == operation.operation
        assert operation_audit.execution_duration_ms >= 0

        assert_frame_preserved(df, snapshot)


class TestConversionDispatcherIntegration:

    @pytest.mark.parametrize(
        "operation, values, expected_dtype, expected",
        [
            (
                ConvertNumericOperation(
                    column="value",
                    errors="coerce",
                ),
                ["100", "invalid", "200", None],
                "Int64",
                [100, None, 200, None],
            ),
            (
                ConvertDatetimeOperation(
                    column="value",
                    errors="coerce",
                ),
                ["2026-01-01", "invalid", "2026-01-02", None],
                "datetime64[s]",
                [
                    pd.Timestamp("2026-01-01"),
                    None,
                    pd.Timestamp("2026-01-02"),
                    None,
                ],
            ),
            (
                ConvertDatetimeOperation(
                    column="value",
                    date_format="%d/%m/%Y",
                ),
                ["01/02/2026", "15/03/2026"],
                "datetime64[s]",
                [
                    pd.Timestamp("2026-02-01"),
                    pd.Timestamp("2026-03-15"),
                ],
            ),
            (
                ConvertDatetimeOperation(
                    column="value",
                    utc=True,
                ),
                [
                    "2026-01-01T10:00:00+05:30",
                    "2026-01-01T04:30:00+00:00",
                ],
                "datetime64[s, UTC]",
                [
                    pd.Timestamp("2026-01-01T04:30:00Z"),
                    pd.Timestamp("2026-01-01T04:30:00Z"),
                ],
            ),
            (
                ConvertDatetimeOperation(
                    column="value",
                ),
                [
                    "2026-01-01T10:00:00+05:30",
                    "2026-01-02T10:00:00+05:30",
                ],
                "datetime64[s, UTC+05:30]",
                [
                    pd.Timestamp(
                        "2026-01-01T10:00:00+05:30"
                    ),
                    pd.Timestamp(
                        "2026-01-02T10:00:00+05:30"
                    ),
                ],
            ),
        ],
        ids=[
            "numeric-coercion",
            "datetime-coercion",
            "explicit-date-format",
            "mixed-offsets-utc",
            "fixed-offset-preservation",
        ],
    )
    def test_conversion_semantics(
        self,
        operation,
        values,
        expected_dtype,
        expected,
    ):
        df = pd.DataFrame(
            {
                "value": values,
                "reference": list(range(len(values))),
            },
            index=pd.Index(
                [10] * len(values),
                name="source_id",
            ),
        )

        snapshot = df.copy(deep=True)

        result = service.execute_cleaning_operation(
            df,
            operation,
        )

        actual = result.dataframe["value"]

        assert str(actual.dtype) == expected_dtype

        expected_series = pd.Series(
            expected,
            dtype=expected_dtype,
            index=snapshot.index,
            name="value",
        )

        pd.testing.assert_series_equal(
            actual,
            expected_series,
            check_dtype=True,
            check_exact=True,
        )

        pd.testing.assert_series_equal(
            result.dataframe["reference"],
            snapshot["reference"],
            check_exact=True,
        )

        pd.testing.assert_index_equal(
            result.dataframe.columns,
            snapshot.columns,
            exact=True,
        )

        assert result.audit.operation_count == 1
        assert result.audit.status == "completed"
        assert result.audit.rows_removed == 0
        assert result.audit.columns_removed == 0
        assert result.audit.rows_before == len(values)
        assert result.audit.rows_after == len(values)
        assert result.audit.columns_before == 2
        assert result.audit.columns_after == 2

        assert (
            result.audit.operations[0].operation
            == operation.operation
        )

        assert_frame_preserved(df, snapshot)

    @pytest.mark.parametrize(
        "operation, values",
        [
            (
                ConvertNumericOperation(column="value"),
                ["100", "invalid"],
            ),
            (
                ConvertDatetimeOperation(column="value"),
                ["2026-01-01", "invalid"],
            ),
            (
                ConvertNumericOperation(column="value"),
                [None, None],
            ),
            (
                ConvertDatetimeOperation(column="value"),
                [None, None],
            ),
        ],
        ids=[
            "numeric-invalid-raise",
            "datetime-invalid-raise",
            "numeric-all-missing",
            "datetime-all-missing",
        ],
    )
    def test_conversion_failure(
        self,
        operation,
        values,
    ):
        df = pd.DataFrame({"value": values})
        snapshot = df.copy(deep=True)

        with pytest.raises(
            service.CleaningExecutionError,
            match="Cleaning operation execution failed",
        ) as captured:
            service.execute_cleaning_operation(
                df,
                operation,
            )

        error = captured.value

        assert error.operation_index == 0
        assert error.operation == operation.operation
        assert error.__cause__ is not None

        assert_frame_preserved(df, snapshot)

    @pytest.mark.parametrize(
        "operation",
        [
            ConvertNumericOperation(column="value"),
            ConvertDatetimeOperation(column="value"),
        ],
        ids=["numeric", "datetime"],
    )
    @pytest.mark.parametrize(
        "columns",
        [
            ["other"],
            ["value", "value"],
        ],
        ids=["missing-column", "duplicate-column"],
    )
    def test_invalid_conversion_target(
        self,
        operation,
        columns,
    ):
        df = pd.DataFrame(
            [["100"] * len(columns)],
            columns=columns,
        )

        snapshot = df.copy(deep=True)

        with pytest.raises(
            service.CleaningExecutionError,
        ) as captured:
            service.execute_cleaning_operation(
                df,
                operation,
            )

        assert captured.value.operation_index == 0
        assert captured.value.operation == operation.operation
        assert captured.value.__cause__ is not None

        assert_frame_preserved(df, snapshot)

    @pytest.mark.parametrize(
        "operation",
        [
            ConvertNumericOperation(
                column="value",
            ).model_copy(
                update={"errors": "ignore"},
            ),
            ConvertDatetimeOperation(
                column="value",
            ).model_copy(
                update={"utc": 1},
            ),
            ConvertDatetimeOperation(
                column="value",
            ).model_copy(
                update={"date_format": "   "},
            ),
            ConvertNumericOperation(
                column="value",
            ).model_copy(
                update={"operation": "convert_datetime"},
            ),
        ],
        ids=[
            "invalid-numeric-errors",
            "invalid-datetime-utc",
            "blank-date-format",
            "wrong-discriminator",
        ],
    )
    def test_corrupted_conversion_request(
        self,
        operation,
    ):
        df = pd.DataFrame({"value": ["100", "200"]})
        snapshot = df.copy(deep=True)

        with patch.object(
            service,
            "_dispatch_cleaning_engine",
        ) as guard:
            with pytest.raises(
                service.CleaningExecutionError,
            ):
                service.execute_cleaning_operation(
                    df,
                    operation,
                )

            guard.assert_not_called()

        assert_frame_preserved(df, snapshot)

    @pytest.mark.parametrize(
        "operation, adapter_name",
        [
            (
                ConvertNumericOperation(column="value"),
                "_adapt_numeric_conversion",
            ),
            (
                ConvertDatetimeOperation(column="value"),
                "_adapt_datetime_conversion",
            ),
        ],
        ids=["numeric", "datetime"],
    )
    def test_conversion_exception_chaining(
        self,
        operation,
        adapter_name,
    ):
        df = pd.DataFrame({"value": ["100", "200"]})
        snapshot = df.copy(deep=True)

        original_error = RuntimeError(
            "Simulated conversion engine failure."
        )

        with patch.object(
            service,
            adapter_name,
            side_effect=original_error,
        ) as adapter:
            with pytest.raises(
                service.CleaningExecutionError,
            ) as captured:
                service.execute_cleaning_operation(
                    df,
                    operation,
                )

            adapter.assert_called_once()

        assert captured.value.__cause__ is original_error
        assert captured.value.operation_index == 0
        assert captured.value.operation == operation.operation

        assert_frame_preserved(df, snapshot)

    @pytest.mark.parametrize(
        "operation, values",
        [
            (
                ConvertNumericOperation(column="value"),
                ["100", "200"],
            ),
            (
                ConvertDatetimeOperation(column="value"),
                ["2026-01-01", "2026-01-02"],
            ),
        ],
        ids=["numeric", "datetime"],
    )
    def test_conversion_result_independence(
        self,
        operation,
        values,
    ):
        df = pd.DataFrame(
            {
                "value": values,
                "quantity": [10, 20],
            }
        )

        snapshot = df.copy(deep=True)

        result = service.execute_cleaning_operation(
            df,
            operation,
        )

        result.dataframe.loc[0, "quantity"] = 999

        assert result.dataframe.loc[0, "quantity"] == 999
        assert df.loc[0, "quantity"] == 10

        assert_frame_preserved(df, snapshot)
