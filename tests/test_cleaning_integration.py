import csv
import hashlib
import json

import pandas as pd
import pytest

from openpyxl import Workbook

from app.schemas.cleaning import (
    CleaningPlan,
    NormalizeColumnsOperation,
    RemoveDuplicatesOperation,
    ConvertNumericOperation,
    FillMissingOperation,
    ConvertDatetimeOperation,
    DropMissingOperation,
)

from app.schemas.cleaning_execution import (
    CleaningExecutionAudit,
)

from app.services.cleaning_service import (
    CleaningExecutionError,
    execute_cleaning_plan,
)

from app.tools.ingestion import load_dataset


HEADERS = (
    "Order ID",
    "Sales Amount",
    "Order Date",
    "Region",
)

ROWS = (
    ("ORD001", "100", "2026-01-01", "Mumbai"),
    ("ORD001", "100", "2026-01-01", "Mumbai"),
    ("ORD002", "invalid", "2026-01-02", "Pune"),
    ("ORD003", "300", "invalid", "Delhi"),
    ("ORD004", "500", "2026-01-04", "Chennai"),
    ("ORD005", None, "2026-01-05", "Nashik"),
)


@pytest.fixture
def source_files(tmp_path):
    csv_path = tmp_path / "sales.csv"
    excel_path = tmp_path / "sales.xlsx"

    with csv_path.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(HEADERS)
        writer.writerows(ROWS)

    workbook = Workbook()

    try:
        sheet = workbook.active
        sheet.title = "Sales"
        sheet.append(HEADERS)

        for row in ROWS:
            sheet.append(row)

        workbook.save(excel_path)

    finally:
        workbook.close()

    return {
        "csv": csv_path,
        "xlsx": excel_path,
    }


def file_digest(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def load_source(path):
    if path.suffix == ".xlsx":
        return load_dataset(
            path,
            sheet_name="Sales",
        )

    return load_dataset(path)


def make_plan(
    numeric_errors="coerce",
    datetime_errors="coerce",
):
    return CleaningPlan(
        description="End-to-end integration",
        operations=(
            NormalizeColumnsOperation(),

            RemoveDuplicatesOperation(
                keep="first",
            ),

            ConvertNumericOperation(
                column="sales_amount",
                errors=numeric_errors,
            ),

            FillMissingOperation(
                column="sales_amount",
                strategy="mean",
            ),

            ConvertDatetimeOperation(
                column="order_date",
                errors=datetime_errors,
            ),

            DropMissingOperation(
                subset=("order_date",),
                how="any",
            ),
        ),
    )


def expected_frame():
    return pd.DataFrame(
        {
            "order_id": pd.array(
                [
                    "ORD001",
                    "ORD002",
                    "ORD004",
                    "ORD005",
                ],
                dtype="str",
            ),

            "sales_amount": pd.array(
                [100, 300, 500, 300],
                dtype="Int64",
            ),

            "order_date": pd.array(
                [
                    "2026-01-01",
                    "2026-01-02",
                    "2026-01-04",
                    "2026-01-05",
                ],
                dtype="datetime64[s]",
            ),

            "region": pd.array(
                [
                    "Mumbai",
                    "Pune",
                    "Chennai",
                    "Nashik",
                ],
                dtype="str",
            ),
        },
        index=pd.Index(
            [0, 2, 4, 5],
            dtype="int64",
        ),
    )


def assert_exact_frame(actual, expected):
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


def stable_audit(audit):
    payload = audit.model_dump(mode="json")

    payload.pop("execution_duration_ms")

    for operation in payload["operations"]:
        operation.pop("execution_duration_ms")

        if operation["operation"] == "remove_duplicates":
            operation["metadata"].pop(
                "execution_duration_ms"
            )

    return payload


def assert_successful_result(result):
    assert_exact_frame(
        result.dataframe,
        expected_frame(),
    )

    assert result.dataframe.shape == (4, 4)

    assert int(
        result.dataframe["sales_amount"].sum()
    ) == 1200

    assert not result.dataframe.isna().any().any()

    assert result.dataframe["order_id"].is_unique

    audit = result.audit

    assert audit.status == "completed"
    assert audit.operation_count == 6

    assert audit.rows_before == 6
    assert audit.rows_after == 4

    assert audit.columns_before == 4
    assert audit.columns_after == 4

    assert tuple(
        operation.operation
        for operation in audit.operations
    ) == (
        "normalize_columns",
        "remove_duplicates",
        "convert_numeric",
        "fill_missing",
        "convert_datetime",
        "drop_missing",
    )

    assert tuple(
        (
            operation.rows_before,
            operation.rows_after,
        )
        for operation in audit.operations
    ) == (
        (6, 6),
        (6, 5),
        (5, 5),
        (5, 5),
        (5, 5),
        (5, 4),
    )

    assert all(
        operation.metadata is not None
        for operation in audit.operations
    )

    assert audit.operations[0].metadata.renamed_count == 4
    assert audit.operations[1].metadata.rows_removed == 1

    numeric = audit.operations[2].metadata

    assert numeric.invalid_count == 1
    assert numeric.original_missing_count == 1
    assert numeric.projected_missing_count == 2

    assert audit.operations[3].metadata.values_filled == 2

    datetime = audit.operations[4].metadata

    assert datetime.invalid_count == 1
    assert datetime.projected_missing_count == 1

    assert audit.operations[5].metadata.rows_removed == 1

    serialized = json.dumps(
        audit.model_dump(mode="json"),
        allow_nan=False,
    )

    restored = CleaningExecutionAudit.model_validate_json(
        serialized,
        strict=True,
    )

    assert restored == audit


@pytest.mark.parametrize(
    "file_format",
    ["csv", "xlsx"],
)
def test_ingestion_to_cleaning(
    source_files,
    file_format,
):
    path = source_files[file_format]
    digest = file_digest(path)

    source = load_source(path)
    snapshot = source.copy(deep=True)

    plan = make_plan()
    plan_snapshot = plan.model_dump_json()

    result = execute_cleaning_plan(
        source,
        plan,
    )

    assert_successful_result(result)

    assert result.dataframe is not source

    assert_exact_frame(
        source,
        snapshot,
    )

    assert plan.model_dump_json() == plan_snapshot
    assert file_digest(path) == digest


def test_cross_format_equivalence(source_files):
    csv_path = source_files["csv"]
    excel_path = source_files["xlsx"]

    csv_digest = file_digest(csv_path)
    excel_digest = file_digest(excel_path)

    csv_source = load_source(csv_path)
    excel_source = load_source(excel_path)

    csv_snapshot = csv_source.copy(deep=True)
    excel_snapshot = excel_source.copy(deep=True)

    plan = make_plan()
    plan_snapshot = plan.model_dump_json()

    csv_result = execute_cleaning_plan(
        csv_source,
        plan,
    )

    excel_result = execute_cleaning_plan(
        excel_source,
        plan,
    )

    assert_successful_result(csv_result)
    assert_successful_result(excel_result)

    assert_exact_frame(
        csv_result.dataframe,
        excel_result.dataframe,
    )

    assert stable_audit(
        csv_result.audit
    ) == stable_audit(
        excel_result.audit
    )

    assert_exact_frame(csv_source, csv_snapshot)
    assert_exact_frame(excel_source, excel_snapshot)

    assert plan.model_dump_json() == plan_snapshot

    assert file_digest(csv_path) == csv_digest
    assert file_digest(excel_path) == excel_digest


def test_failure_and_recovery(source_files):
    path = source_files["csv"]
    digest = file_digest(path)

    source = load_source(path)
    snapshot = source.copy(deep=True)

    failure_cases = (
        (
            make_plan(numeric_errors="raise"),
            2,
            "convert_numeric",
        ),
        (
            make_plan(datetime_errors="raise"),
            4,
            "convert_datetime",
        ),
    )

    for plan, index, operation in failure_cases:
        plan_snapshot = plan.model_dump_json()

        with pytest.raises(
            CleaningExecutionError
        ) as captured:
            execute_cleaning_plan(
                source,
                plan,
            )

        detail = captured.value.to_detail()

        assert detail.status == "failed"

        assert (
            detail.error_code
            == "OPERATION_EXECUTION_FAILED"
        )

        assert detail.stage == "execution"
        assert detail.operation_index == index
        assert detail.operation == operation

        assert_exact_frame(source, snapshot)

        assert plan.model_dump_json() == plan_snapshot
        assert file_digest(path) == digest

    recovery_plan = make_plan()

    recovery_snapshot = (
        recovery_plan.model_dump_json()
    )

    first = execute_cleaning_plan(
        source,
        recovery_plan,
    )

    second = execute_cleaning_plan(
        source,
        recovery_plan,
    )

    assert_successful_result(first)
    assert_successful_result(second)

    assert stable_audit(
        first.audit
    ) == stable_audit(
        second.audit
    )

    assert first.dataframe is not second.dataframe

    first.dataframe.loc[0, "sales_amount"] = 999999

    assert_exact_frame(
        second.dataframe,
        expected_frame(),
    )

    assert_exact_frame(source, snapshot)

    assert (
        recovery_plan.model_dump_json()
        == recovery_snapshot
    )

    assert file_digest(path) == digest
