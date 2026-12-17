"""File-based integration tests for the extended cleaning pipeline."""

import hashlib
import json

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.schemas.cleaning import (
    CleaningPlan,
    NormalizeColumnsOperation,
    DropColumnsOperation,
    CleanTextOperation,
    ReplaceValuesOperation,
    RemoveDuplicatesOperation,
    ConvertNumericOperation,
    HandleInfinityOperation,
    FillMissingOperation,
    ConvertDatetimeOperation,
    DropMissingOperation,
)

from app.schemas.cleaning_execution import (
    CleaningExecutionAudit,
)

from app.services.cleaning_service import (
    execute_cleaning_plan,
)

from app.tools.ingestion import load_dataset


OPERATION_NAMES = (
    "normalize_columns",
    "drop_columns",
    "clean_text",
    "replace_values",
    "remove_duplicates",
    "convert_numeric",
    "handle_infinity",
    "fill_missing",
    "convert_datetime",
    "drop_missing",
)


EXPECTED_DIMENSIONS = (
    (8, 6, 8, 6),
    (8, 6, 8, 5),
    (8, 5, 8, 5),
    (8, 5, 8, 5),
    (8, 5, 7, 5),
    (7, 5, 7, 5),
    (7, 5, 7, 5),
    (7, 5, 7, 5),
    (7, 5, 7, 5),
    (7, 5, 6, 5),
)


SOURCE_DTYPES = {
    "Order ID": "int64",
    "Region": "str",
    "Sales": "str",
    "Profit": "float64",
    "Order Date": "str",
    "Notes": "str",
}


OUTPUT_DTYPES = {
    "order_id": "int64",
    "region": "str",
    "sales": "Int64",
    "profit": "float64",
    "order_date": "datetime64[s]",
}


def make_source():
    """Construct independent synthetic file input."""

    return pd.DataFrame(
        {
            "Order ID": pd.array(
                [101, 101, 102, 103, 104, 105, 106, 107],
                dtype="Int64",
            ),
            "Region": pd.array(
                [
                    " Mumbai ",
                    "MUMBAI",
                    "BOMBAY",
                    "Pune",
                    "Delhi",
                    "Nashik",
                    "Mumbai",
                    "Pune",
                ],
                dtype="str",
            ),
            "Sales": pd.array(
                [
                    "100",
                    "100",
                    "200",
                    "150",
                    "250",
                    "invalid",
                    "300",
                    "500",
                ],
                dtype="str",
            ),
            "Profit": pd.array(
                [
                    20.0,
                    20.0,
                    40.0,
                    np.inf,
                    -np.inf,
                    10.0,
                    60.0,
                    100.0,
                ],
                dtype="Float64",
            ),
            "Order Date": pd.array(
                [
                    "2026-01-01",
                    "2026-01-01",
                    "2026-01-02",
                    "2026-01-03",
                    "2026-01-04",
                    "2026-01-05",
                    "invalid",
                    "2026-01-07",
                ],
                dtype="str",
            ),
            "Notes": pd.array(
                list("ABCDEFGH"),
                dtype="str",
            ),
        }
    )


def expected_ingested():
    """Construct the verified file-inferred source contract."""

    expected = make_source()

    # These casts apply only to independent expected data.
    # Never cast the actual production ingestion result.
    return expected.astype(SOURCE_DTYPES)


def expected_final():
    """Construct expected output independently of production."""

    return pd.DataFrame(
        {
            "order_id": np.array(
                [101, 102, 103, 104, 105, 107],
                dtype="int64",
            ),
            "region": pd.array(
                [
                    "mumbai",
                    "mumbai",
                    "pune",
                    "delhi",
                    "nashik",
                    "pune",
                ],
                dtype="str",
            ),
            "sales": pd.array(
                [100, 200, 150, 250, 0, 500],
                dtype="Int64",
            ),
            "profit": np.array(
                [20.0, 40.0, 0.0, 0.0, 10.0, 100.0],
                dtype="float64",
            ),
            "order_date": np.array(
                [
                    "2026-01-01",
                    "2026-01-02",
                    "2026-01-03",
                    "2026-01-04",
                    "2026-01-05",
                    "2026-01-07",
                ],
                dtype="datetime64[s]",
            ),
        },
        index=pd.Index(
            [0, 2, 3, 4, 5, 7],
            dtype="int64",
        ),
    )


def make_plan():
    return CleaningPlan(
        operations=(
            NormalizeColumnsOperation(),
            DropColumnsOperation(
                columns=("notes",),
            ),
            CleanTextOperation(
                column="region",
                strip_whitespace=True,
                collapse_whitespace=True,
                case="lower",
            ),
            ReplaceValuesOperation(
                column="region",
                old_value="bombay",
                new_value="mumbai",
            ),
            RemoveDuplicatesOperation(
                keep="first",
            ),
            ConvertNumericOperation(
                column="sales",
                errors="coerce",
            ),
            HandleInfinityOperation(
                column="profit",
                strategy="replace_with_constant",
                value=0.0,
            ),
            FillMissingOperation(
                column="sales",
                strategy="constant",
                value=0,
            ),
            ConvertDatetimeOperation(
                column="order_date",
                date_format="%Y-%m-%d",
                errors="coerce",
            ),
            DropMissingOperation(
                subset=("order_date",),
                how="any",
            ),
        )
    )


def assert_exact_frame(actual, expected):
    pd.testing.assert_frame_equal(
        actual,
        expected,
        check_exact=True,
        check_dtype=True,
        check_index_type=True,
        check_column_type=True,
        check_names=True,
        check_like=False,
    )


def dtype_mapping(frame):
    return {
        column: str(dtype)
        for column, dtype in frame.dtypes.items()
    }


def sha256(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def stable_audit(audit):
    """Remove only nondeterministic execution timing."""

    def strip_timing(value):
        if isinstance(value, dict):
            return {
                key: strip_timing(item)
                for key, item in value.items()
                if key != "execution_duration_ms"
            }

        if isinstance(value, list):
            return [
                strip_timing(item)
                for item in value
            ]

        return value

    return strip_timing(
        audit.model_dump(mode="json")
    )


def write_dataset(directory, file_format):
    source = make_source()

    snapshot = source.copy(deep=True)

    if file_format == "csv":
        path = directory / "retail.csv"

        source.to_csv(
            path,
            index=False,
            encoding="utf-8-sig",
        )

        kwargs = {}

    elif file_format == "xlsx":
        path = directory / "retail.xlsx"

        source.to_excel(
            path,
            sheet_name="Sales",
            index=False,
            engine="openpyxl",
        )

        kwargs = {"sheet_name": "Sales"}

    else:
        raise ValueError("Unsupported test format.")

    assert path.is_file()
    assert path.stat().st_size > 0

    assert_exact_frame(source, snapshot)

    return path, kwargs


@pytest.fixture(params=("csv", "xlsx"))
def dataset_file(request, tmp_path):
    return write_dataset(
        tmp_path,
        request.param,
    )


@pytest.fixture
def ingested(dataset_file):
    path, kwargs = dataset_file

    return load_dataset(
        path,
        **kwargs,
    )


@pytest.fixture
def execution(ingested):
    return execute_cleaning_plan(
        ingested,
        make_plan(),
    )


class TestFileIngestionContracts:

    def test_exact_ingested_dataset(self, ingested):
        assert_exact_frame(
            ingested,
            expected_ingested(),
        )

    def test_inferred_dtypes(self, ingested):
        assert dtype_mapping(
            ingested
        ) == SOURCE_DTYPES

    def test_numeric_infinity_preserved(self, ingested):
        profit = ingested["Profit"].to_numpy()

        assert profit.dtype == np.dtype("float64")

        assert np.flatnonzero(
            np.isposinf(profit)
        ).tolist() == [3]

        assert np.flatnonzero(
            np.isneginf(profit)
        ).tolist() == [4]

        assert int(
            np.isinf(profit).sum()
        ) == 2

    def test_raw_invalid_values_preserved(self, ingested):
        assert ingested.at[5, "Sales"] == "invalid"

        assert (
            ingested.at[6, "Order Date"]
            == "invalid"
        )

        assert ingested.at[0, "Region"] == " Mumbai "

        assert int(
            ingested.isna().sum().sum()
        ) == 0


class TestFileIntegrationOutput:

    def test_exact_final_dataset(self, execution):
        assert_exact_frame(
            execution.dataframe,
            expected_final(),
        )

    def test_final_dtypes(self, execution):
        assert dtype_mapping(
            execution.dataframe
        ) == OUTPUT_DTYPES

    def test_business_totals(self, execution):
        frame = execution.dataframe

        assert frame.shape == (6, 5)

        assert int(frame["sales"].sum()) == 1200

        assert float(frame["profit"].sum()) == 170.0

        regional = frame.groupby(
            "region"
        )[["sales", "profit"]].sum()

        assert regional["sales"].to_dict() == {
            "delhi": 250,
            "mumbai": 300,
            "nashik": 0,
            "pune": 650,
        }

        assert regional["profit"].to_dict() == {
            "delhi": 0.0,
            "mumbai": 60.0,
            "nashik": 10.0,
            "pune": 100.0,
        }

    def test_final_data_quality(self, execution):
        frame = execution.dataframe

        assert frame["order_id"].is_unique

        assert frame.index.tolist() == [
            0, 2, 3, 4, 5, 7
        ]

        assert not frame.isna().any().any()

        assert not np.isinf(
            frame["profit"].to_numpy()
        ).any()

        assert "notes" not in frame.columns

        assert frame["region"].tolist() == [
            "mumbai",
            "mumbai",
            "pune",
            "delhi",
            "nashik",
            "pune",
        ]


class TestFileIntegrationAudit:

    def test_consolidated_dimensions(self, execution):
        audit = execution.audit

        assert audit.operation_count == 10

        assert audit.rows_before == 8
        assert audit.rows_after == 6

        assert audit.columns_before == 6
        assert audit.columns_after == 5

        assert audit.rows_removed == 2
        assert audit.columns_removed == 1

        assert audit.status == "completed"

    def test_operation_order_and_continuity(self, execution):
        operations = execution.audit.operations

        assert tuple(
            item.operation
            for item in operations
        ) == OPERATION_NAMES

        assert tuple(
            item.operation_index
            for item in operations
        ) == tuple(range(10))

        assert tuple(
            (
                item.rows_before,
                item.columns_before,
                item.rows_after,
                item.columns_after,
            )
            for item in operations
        ) == EXPECTED_DIMENSIONS

        for previous, current in zip(
            operations,
            operations[1:],
        ):
            assert (
                previous.rows_after
                == current.rows_before
            )

            assert (
                previous.columns_after
                == current.columns_before
            )

    def test_structural_and_text_metadata(self, execution):
        operations = execution.audit.operations

        assert operations[0].metadata.renamed_count == 6

        drop = operations[1].metadata

        assert drop.columns == ("notes",)
        assert drop.columns_removed == 1
        assert drop.rows_before == drop.rows_after == 8

        text = operations[2].metadata

        assert text.values_changed == 8
        assert text.missing_before == 0
        assert text.missing_after == 0
        assert text.dtype_before == "str"
        assert text.dtype_after == "str"

        replace = operations[3].metadata

        assert replace.values_replaced == 1
        assert replace.replacement_with_missing is False

        duplicate = operations[4].metadata

        assert duplicate.rows_removed == 1
        assert duplicate.duplicate_groups_before == 1
        assert duplicate.duplicate_excess_rows_after == 0

    def test_numeric_and_infinity_metadata(self, execution):
        operations = execution.audit.operations

        numeric = operations[5].metadata

        assert numeric.source_dtype == "str"
        assert numeric.target_dtype == "Int64"
        assert numeric.total_count == 7
        assert numeric.invalid_count == 1
        assert numeric.projected_missing_count == 1

        infinity = operations[6].metadata

        assert infinity.positive_infinity_count == 1
        assert infinity.negative_infinity_count == 1
        assert infinity.infinity_before == 2
        assert infinity.infinity_after == 0
        assert infinity.values_replaced == 2
        assert infinity.rows_removed == 0

        assert infinity.dtype_before == "float64"
        assert infinity.dtype_after == "float64"

        assert infinity.status == "completed"

    def test_missing_and_datetime_metadata(self, execution):
        operations = execution.audit.operations

        fill = operations[7].metadata

        assert fill.missing_before == 1
        assert fill.missing_after == 0
        assert fill.values_filled == 1
        assert fill.dtype_before == "Int64"
        assert fill.dtype_after == "Int64"

        dates = operations[8].metadata

        assert dates.invalid_count == 1
        assert dates.projected_missing_count == 1
        assert dates.target_dtype == "datetime64[s]"

        drop = operations[9].metadata

        assert drop.rows_removed == 1
        assert drop.missing_before == 1
        assert drop.missing_after == 0

    def test_strict_audit_serialization(self, execution):
        audit = execution.audit

        payload = audit.model_dump(mode="json")

        serialized = json.dumps(
            payload,
            allow_nan=False,
        )

        restored = (
            CleaningExecutionAudit.model_validate_json(
                serialized,
                strict=True,
            )
        )

        assert restored == audit

        assert all(
            item.metadata is not None
            for item in restored.operations
        )


class TestFileIntegrationPreservation:

    def test_original_file_unchanged(self, dataset_file):
        path, kwargs = dataset_file

        original_bytes = path.read_bytes()
        original_digest = sha256(path)

        source = load_dataset(
            path,
            **kwargs,
        )

        result = execute_cleaning_plan(
            source,
            make_plan(),
        )

        assert_exact_frame(
            result.dataframe,
            expected_final(),
        )

        assert path.read_bytes() == original_bytes

        assert sha256(path) == original_digest

    def test_ingested_dataframe_unchanged(self, ingested):
        snapshot = ingested.copy(deep=True)

        result = execute_cleaning_plan(
            ingested,
            make_plan(),
        )

        assert result.dataframe is not ingested

        assert_exact_frame(
            ingested,
            snapshot,
        )

    def test_cleaning_plan_unchanged(self, ingested):
        plan = make_plan()

        snapshot = plan.model_dump_json()

        execute_cleaning_plan(
            ingested,
            plan,
        )

        assert plan.model_dump_json() == snapshot


class TestFileIntegrationRepeatability:

    def test_repeated_execution(self, ingested):
        plan = make_plan()

        first = execute_cleaning_plan(
            ingested,
            plan,
        )

        second = execute_cleaning_plan(
            ingested,
            plan,
        )

        assert_exact_frame(
            first.dataframe,
            expected_final(),
        )

        assert_exact_frame(
            first.dataframe,
            second.dataframe,
        )

        assert stable_audit(
            first.audit
        ) == stable_audit(
            second.audit
        )

    def test_result_independence(self, ingested):
        snapshot = ingested.copy(deep=True)

        plan = make_plan()

        first = execute_cleaning_plan(
            ingested,
            plan,
        )

        second = execute_cleaning_plan(
            ingested,
            plan,
        )

        first.dataframe.at[0, "sales"] = 999

        first.dataframe.at[0, "region"] = "changed"

        assert_exact_frame(
            second.dataframe,
            expected_final(),
        )

        assert_exact_frame(
            ingested,
            snapshot,
        )


@pytest.fixture
def cross_format_sources(tmp_path):
    csv_path, csv_kwargs = write_dataset(
        tmp_path,
        "csv",
    )

    excel_path, excel_kwargs = write_dataset(
        tmp_path,
        "xlsx",
    )

    return (
        load_dataset(
            csv_path,
            **csv_kwargs,
        ),
        load_dataset(
            excel_path,
            **excel_kwargs,
        ),
    )


class TestCrossFormatEquivalence:

    def test_exact_ingestion_equivalence(
        self,
        cross_format_sources,
    ):
        csv_source, excel_source = cross_format_sources

        assert_exact_frame(
            csv_source,
            expected_ingested(),
        )

        assert_exact_frame(
            csv_source,
            excel_source,
        )

    def test_exact_cleaned_equivalence(
        self,
        cross_format_sources,
    ):
        csv_source, excel_source = cross_format_sources

        plan = make_plan()

        csv_result = execute_cleaning_plan(
            csv_source,
            plan,
        )

        excel_result = execute_cleaning_plan(
            excel_source,
            plan,
        )

        assert_exact_frame(
            csv_result.dataframe,
            expected_final(),
        )

        assert_exact_frame(
            csv_result.dataframe,
            excel_result.dataframe,
        )

    def test_non_timing_audit_equivalence(
        self,
        cross_format_sources,
    ):
        csv_source, excel_source = cross_format_sources

        plan = make_plan()

        csv_result = execute_cleaning_plan(
            csv_source,
            plan,
        )

        excel_result = execute_cleaning_plan(
            excel_source,
            plan,
        )

        assert stable_audit(
            csv_result.audit
        ) == stable_audit(
            excel_result.audit
        )
