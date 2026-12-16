"""Regression tests for cleaning metadata contracts."""

import json
from unittest.mock import patch

import pandas as pd
import pytest

from pydantic import TypeAdapter, ValidationError

from app.schemas.cleaning import (
    CleaningPlan,
    NormalizeColumnsOperation,
    RemoveDuplicatesOperation,
    FillMissingOperation,
    DropMissingOperation,
    ConvertNumericOperation,
    ConvertDatetimeOperation,
)
from app.schemas.cleaning_metadata import (
    CleaningOperationMetadata,
)
from app.schemas.cleaning_execution import (
    CleaningOperationAudit,
    CleaningExecutionAudit,
)
from app.services import cleaning_service as service


ADAPTER = TypeAdapter(CleaningOperationMetadata)


def make_frame():
    return pd.DataFrame(
        {
            "Sales Amount": pd.array(
                [100, 100, None, 300],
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
            [10, 10, 20, 30],
            name="transaction_id",
        ),
    )


def make_numeric_frame():
    return pd.DataFrame(
        {
            "sales": [
                "100",
                "invalid",
                None,
                "300",
            ],
        },
        index=[10, 20, 30, 40],
    )


def make_datetime_frame():
    return pd.DataFrame(
        {
            "date": [
                "2026-01-01",
                "invalid",
                None,
                "2026-01-04",
            ],
        },
        index=[10, 20, 30, 40],
    )


def make_case(name):
    if name == "normalize_columns":
        return (
            make_frame(),
            NormalizeColumnsOperation(),
        )

    if name == "remove_duplicates":
        return (
            make_frame(),
            RemoveDuplicatesOperation(),
        )

    if name == "fill_missing":
        return (
            make_frame(),
            FillMissingOperation(
                column="Sales Amount",
                strategy="constant",
                value=200,
            ),
        )

    if name == "drop_missing":
        return (
            make_frame(),
            DropMissingOperation(
                subset=("Sales Amount",),
            ),
        )

    if name == "convert_numeric":
        return (
            make_numeric_frame(),
            ConvertNumericOperation(
                column="sales",
                errors="coerce",
            ),
        )

    if name == "convert_datetime":
        return (
            make_datetime_frame(),
            ConvertDatetimeOperation(
                column="date",
                errors="coerce",
            ),
        )

    raise ValueError(f"Unknown test case: {name}")


OPERATIONS = (
    "normalize_columns",
    "remove_duplicates",
    "fill_missing",
    "drop_missing",
    "convert_numeric",
    "convert_datetime",
)


def execute_case(name):
    frame, operation = make_case(name)

    snapshot = frame.copy(deep=True)

    result = service.execute_cleaning_operation(
        frame,
        operation,
    )

    pd.testing.assert_frame_equal(
        frame,
        snapshot,
        check_dtype=True,
        check_exact=True,
        check_index_type=True,
        check_column_type=True,
        check_names=True,
    )

    assert result.audit.operation_count == 1

    audit = result.audit.operations[0]

    assert audit.operation == name
    assert audit.operation_index == 0
    assert audit.metadata is not None
    assert audit.metadata.operation == name

    assert (
        audit.rows_before,
        audit.columns_before,
    ) == frame.shape

    assert (
        audit.rows_after,
        audit.columns_after,
    ) == result.dataframe.shape

    return result


class TestMetadataContracts:

    def test_normalize_columns(self):
        result = execute_case("normalize_columns")

        metadata = result.audit.operations[0].metadata

        assert metadata.renamed_count == 2

        assert tuple(
            (item.original, item.normalized)
            for item in metadata.column_mapping
        ) == (
            ("Sales Amount", "sales_amount"),
            ("Region", "region"),
        )

        assert tuple(result.dataframe.columns) == (
            "sales_amount",
            "region",
        )

    def test_remove_duplicates(self):
        result = execute_case("remove_duplicates")

        metadata = result.audit.operations[0].metadata

        assert metadata.rows_before == 4
        assert metadata.rows_after == 3
        assert metadata.rows_removed == 1
        assert metadata.removal_percentage == 25.0
        assert metadata.status == "completed"

        expected = make_frame().iloc[[0, 2, 3]]

        pd.testing.assert_frame_equal(
            result.dataframe,
            expected,
            check_exact=True,
        )

    def test_fill_missing(self):
        result = execute_case("fill_missing")

        metadata = result.audit.operations[0].metadata

        assert metadata.column == "Sales Amount"
        assert metadata.strategy == "constant"
        assert metadata.rows_before == 4
        assert metadata.rows_after == 4
        assert metadata.missing_before == 1
        assert metadata.missing_after == 0
        assert metadata.values_filled == 1
        assert metadata.dtype_before == "Int64"
        assert metadata.dtype_after == "Int64"
        assert metadata.status == "completed"

        expected = pd.array(
            [100, 100, 200, 300],
            dtype="Int64",
        )

        pd.testing.assert_extension_array_equal(
            result.dataframe["Sales Amount"].array,
            expected,
        )

    def test_drop_missing(self):
        result = execute_case("drop_missing")

        metadata = result.audit.operations[0].metadata

        assert metadata.subset == ("Sales Amount",)
        assert metadata.how == "any"
        assert metadata.rows_before == 4
        assert metadata.rows_after == 3
        assert metadata.rows_removed == 1
        assert metadata.removal_percentage == 25.0
        assert metadata.missing_before == 1
        assert metadata.missing_after == 0
        assert metadata.status == "completed"

        expected = make_frame().iloc[[0, 1, 3]]

        pd.testing.assert_frame_equal(
            result.dataframe,
            expected,
            check_exact=True,
        )

    def test_numeric_conversion(self):
        result = execute_case("convert_numeric")

        metadata = result.audit.operations[0].metadata

        assert metadata.column == "sales"
        assert metadata.errors == "coerce"
        assert metadata.total_count == 4
        assert metadata.valid_count == 2
        assert metadata.original_missing_count == 1
        assert metadata.invalid_count == 1
        assert metadata.projected_missing_count == 2
        assert metadata.conversion_percentage == pytest.approx(
            66.67
        )
        assert metadata.rounded_count == 0
        assert metadata.target_dtype == "Int64"

        expected = pd.array(
            [100, None, None, 300],
            dtype="Int64",
        )

        pd.testing.assert_extension_array_equal(
            result.dataframe["sales"].array,
            expected,
        )

    def test_datetime_conversion(self):
        result = execute_case("convert_datetime")

        metadata = result.audit.operations[0].metadata

        assert metadata.column == "date"
        assert metadata.errors == "coerce"
        assert metadata.total_count == 4
        assert metadata.valid_count == 2
        assert metadata.original_missing_count == 1
        assert metadata.invalid_count == 1
        assert metadata.projected_missing_count == 2
        assert metadata.date_count == 2
        assert metadata.datetime_count == 0
        assert metadata.naive_count == 2
        assert metadata.aware_count == 0
        assert metadata.timezone_offset_minutes is None
        assert metadata.target_unit == "s"
        assert metadata.target_dtype == "datetime64[s]"
        assert metadata.conversion_percentage == pytest.approx(
            200 / 3
        )

        expected = pd.Series(
            [
                pd.Timestamp("2026-01-01"),
                pd.NaT,
                pd.NaT,
                pd.Timestamp("2026-01-04"),
            ],
            dtype="datetime64[s]",
            index=[10, 20, 30, 40],
            name="date",
        )

        pd.testing.assert_series_equal(
            result.dataframe["date"],
            expected,
            check_exact=True,
        )


class TestMetadataSerialization:

    @pytest.mark.parametrize("name", OPERATIONS)
    def test_strict_json_round_trip(self, name):
        result = execute_case(name)

        metadata = result.audit.operations[0].metadata

        encoded = ADAPTER.dump_json(metadata)

        reconstructed = ADAPTER.validate_json(
            encoded,
            strict=True,
        )

        assert type(reconstructed) is type(metadata)
        assert reconstructed == metadata

        payload = json.loads(encoded)

        json.dumps(
            payload,
            allow_nan=False,
        )

        audit_json = result.audit.model_dump_json()

        restored_audit = (
            CleaningExecutionAudit.model_validate_json(
                audit_json,
                strict=True,
            )
        )

        assert restored_audit == result.audit

    @pytest.mark.parametrize("name", OPERATIONS)
    def test_metadata_is_frozen(self, name):
        result = execute_case(name)

        metadata = result.audit.operations[0].metadata

        with pytest.raises(ValidationError):
            metadata.operation = "invalid"

    def test_replacement_values_excluded(self):
        private_value = "PRIVATE_REPLACEMENT_987"

        frame = pd.DataFrame(
            {
                "region": [
                    "Mumbai",
                    None,
                    "Delhi",
                ],
            }
        )

        result = service.execute_cleaning_operation(
            frame,
            FillMissingOperation(
                column="region",
                strategy="constant",
                value=private_value,
            ),
        )

        metadata = result.audit.operations[0].metadata

        payload = metadata.model_dump()

        assert "replacement_value" not in payload
        assert "requested_replacement_value" not in payload

        assert (
            private_value
            not in result.audit.model_dump_json()
        )

        assert result.dataframe["region"].iloc[1] == (
            private_value
        )


class TestMetadataValidation:

    @pytest.mark.parametrize(
        "name,updates",
        [
            (
                "normalize_columns",
                {"renamed_count": 999},
            ),
            (
                "remove_duplicates",
                {"rows_removed": 999},
            ),
            (
                "fill_missing",
                {"values_filled": 999},
            ),
            (
                "fill_missing",
                {"replacement_value": "PRIVATE"},
            ),
            (
                "drop_missing",
                {"rows_after": 999},
            ),
            (
                "convert_numeric",
                {"valid_count": 999},
            ),
            (
                "convert_numeric",
                {"rounded_count": 999},
            ),
            (
                "convert_numeric",
                {"conversion_percentage": float("nan")},
            ),
            (
                "convert_numeric",
                {"conversion_percentage": 50.0},
            ),
            (
                "convert_numeric",
                {"total_count": True},
            ),
            (
                "convert_datetime",
                {"target_unit": "minutes"},
            ),
            (
                "convert_datetime",
                {"timezone_offset_minutes": 330},
            ),
            (
                "convert_datetime",
                {"date_count": 999},
            ),
            (
                "convert_datetime",
                {"target_dtype": "datetime64[ns]"},
            ),
            (
                "convert_datetime",
                {"utc": True},
            ),
            (
                "convert_datetime",
                {"aware_count": 999},
            ),
        ],
    )
    def test_inconsistent_metadata_rejected(
        self,
        name,
        updates,
    ):
        result = execute_case(name)

        metadata = result.audit.operations[0].metadata

        payload = metadata.model_dump()
        payload.update(updates)

        with pytest.raises(ValidationError):
            ADAPTER.validate_python(
                payload,
                strict=True,
            )

    def test_unknown_operation_rejected(self):
        result = execute_case("normalize_columns")

        payload = (
            result.audit.operations[0]
            .metadata.model_dump()
        )

        payload["operation"] = "unknown_operation"

        with pytest.raises(ValidationError):
            ADAPTER.validate_python(
                payload,
                strict=True,
            )

    def test_audit_metadata_operation_mismatch(self):
        normalized = execute_case("normalize_columns")
        numeric = execute_case("convert_numeric")

        audit = normalized.audit.operations[0]

        payload = audit.model_dump()

        payload["metadata"] = (
            numeric.audit.operations[0]
            .metadata.model_dump()
        )

        with pytest.raises(ValidationError):
            CleaningOperationAudit.model_validate(
                payload,
                strict=True,
            )


class TestNoChangeMetadata:

    @pytest.mark.parametrize(
        "operation_name",
        [
            "normalize_columns",
            "remove_duplicates",
            "fill_missing",
            "drop_missing",
        ],
    )
    def test_no_change(self, operation_name):
        frame = pd.DataFrame(
            {
                "sales": pd.array(
                    [100, 200, 300],
                    dtype="Int64",
                ),
                "region": [
                    "Mumbai",
                    "Pune",
                    "Delhi",
                ],
            }
        )

        operations = {
            "normalize_columns":
                NormalizeColumnsOperation(),

            "remove_duplicates":
                RemoveDuplicatesOperation(),

            "fill_missing":
                FillMissingOperation(
                    column="sales",
                    strategy="constant",
                    value=500,
                ),

            "drop_missing":
                DropMissingOperation(
                    subset=("sales",),
                ),
        }

        result = service.execute_cleaning_operation(
            frame,
            operations[operation_name],
        )

        metadata = result.audit.operations[0].metadata

        pd.testing.assert_frame_equal(
            result.dataframe,
            frame,
            check_exact=True,
        )

        if operation_name == "normalize_columns":
            assert metadata.renamed_count == 0

            assert all(
                item.original == item.normalized
                for item in metadata.column_mapping
            )

        elif operation_name == "fill_missing":
            assert metadata.status == "no_change"
            assert metadata.values_filled == 0
            assert metadata.missing_before == 0
            assert metadata.missing_after == 0

        else:
            assert metadata.status == "no_change"
            assert metadata.rows_removed == 0
            assert metadata.removal_percentage == 0.0


class TestConversionMetadataVariants:

    def test_fractional_numeric_conversion(self):
        frame = pd.DataFrame(
            {"sales": ["1.5", "2.25", None]}
        )

        result = service.execute_cleaning_operation(
            frame,
            ConvertNumericOperation(column="sales"),
        )

        metadata = result.audit.operations[0].metadata

        assert metadata.target_dtype == "Float64"
        assert metadata.total_count == 3
        assert metadata.valid_count == 2
        assert metadata.original_missing_count == 1
        assert metadata.invalid_count == 0
        assert metadata.conversion_percentage == 100.0

        assert str(
            result.dataframe["sales"].dtype
        ) == "Float64"

    def test_fixed_offset_datetime_conversion(self):
        frame = pd.DataFrame(
            {
                "date": [
                    "2026-01-01T10:00:00+05:30",
                    "2026-01-02T11:00:00+05:30",
                    None,
                ]
            }
        )

        result = service.execute_cleaning_operation(
            frame,
            ConvertDatetimeOperation(column="date"),
        )

        metadata = result.audit.operations[0].metadata

        assert metadata.valid_count == 2
        assert metadata.datetime_count == 2
        assert metadata.aware_count == 2
        assert metadata.naive_count == 0
        assert metadata.timezone_offset_minutes == 330
        assert metadata.target_unit == "s"

        assert metadata.target_dtype == (
            "datetime64[s, UTC+05:30]"
        )

        assert str(
            result.dataframe["date"].dtype
        ) == metadata.target_dtype


class TestSequentialMetadata:

    def test_all_six_operations_preserve_metadata(self):
        frame = pd.DataFrame(
            {
                "Sales Amount": [
                    "100",
                    "100",
                    "invalid",
                    "300",
                ],
                "Order Date": [
                    "2026-01-01",
                    "2026-01-01",
                    "2026-01-02",
                    "2026-01-03",
                ],
                "Region": [
                    "Mumbai",
                    "Mumbai",
                    "Pune",
                    "Delhi",
                ],
            },
            index=pd.Index(
                [10, 10, 20, 30],
                name="transaction_id",
            ),
        )

        snapshot = frame.copy(deep=True)

        plan = CleaningPlan(
            operations=(
                NormalizeColumnsOperation(),

                RemoveDuplicatesOperation(),

                ConvertNumericOperation(
                    column="sales_amount",
                    errors="coerce",
                ),

                FillMissingOperation(
                    column="sales_amount",
                    strategy="mean",
                ),

                ConvertDatetimeOperation(
                    column="order_date",
                ),

                DropMissingOperation(
                    subset=("sales_amount",),
                ),
            )
        )

        result = service.execute_cleaning_plan(
            frame,
            plan,
        )

        assert result.audit.operation_count == 6

        assert tuple(
            audit.operation_index
            for audit in result.audit.operations
        ) == tuple(range(6))

        assert tuple(
            audit.metadata.operation
            for audit in result.audit.operations
        ) == tuple(
            operation.operation
            for operation in plan.operations
        )

        assert result.audit.rows_before == 4
        assert result.audit.rows_after == 3

        expected = pd.DataFrame(
            {
                "sales_amount": pd.array(
                    [100, 200, 300],
                    dtype="Int64",
                ),
                "order_date": pd.array(
                    [
                        "2026-01-01",
                        "2026-01-02",
                        "2026-01-03",
                    ],
                    dtype="datetime64[s]",
                ),
                "region": [
                    "Mumbai",
                    "Pune",
                    "Delhi",
                ],
            },
            index=pd.Index(
                [10, 20, 30],
                name="transaction_id",
            ),
        )

        pd.testing.assert_frame_equal(
            result.dataframe,
            expected,
            check_exact=True,
        )

        restored = (
            CleaningExecutionAudit.model_validate_json(
                result.audit.model_dump_json(),
                strict=True,
            )
        )

        assert restored == result.audit

        pd.testing.assert_frame_equal(
            frame,
            snapshot,
            check_exact=True,
        )


class TestMetadataFailureBoundary:

    @pytest.mark.parametrize(
        "raw_metadata",
        [
            {},
            [],
            None,
        ],
    )
    def test_invalid_engine_metadata(self, raw_metadata):
        frame = make_frame()
        snapshot = frame.copy(deep=True)

        with patch.object(
            service,
            "_dispatch_cleaning_engine",
            return_value=(
                frame.copy(deep=True),
                raw_metadata,
            ),
        ):
            with pytest.raises(
                service.CleaningExecutionError
            ) as caught:
                service.execute_cleaning_operation(
                    frame,
                    NormalizeColumnsOperation(),
                )

        detail = caught.value.to_detail()

        assert detail.error_code == (
            "METADATA_VALIDATION_FAILED"
        )
        assert detail.stage == "audit"
        assert detail.operation_index == 0
        assert detail.operation == "normalize_columns"

        pd.testing.assert_frame_equal(
            frame,
            snapshot,
            check_exact=True,
        )
