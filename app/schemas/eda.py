"""Explicit EDA configuration and structured evidence."""
from typing import Annotated, Literal
from pydantic import Field, model_validator
from app.schemas.statistics import StatisticsSchema, NumericalSummary, CategoricalSummary
from app.schemas.relationships import OutlierSummary, CorrelationSummary
from app.schemas.aggregation import AggregationReport
from app.schemas.data_quality import DataQualityReport

class AggregationRequest(StatisticsSchema):
    key: str
    measure: str
    frequency: Literal["category", "day", "month", "year"] = "category"

    @model_validator(mode="after")
    def check(self):
        if not self.key.strip() or not self.measure.strip() or self.key == self.measure:
            raise ValueError("Invalid aggregation request")
        return self

class EDAConfig(StatisticsSchema):
    numerical_columns: tuple[str, ...] | None = None
    categorical_columns: tuple[str, ...] | None = None
    max_columns: Annotated[int, Field(ge=1, le=30)] = 10
    top_n: Annotated[int, Field(ge=1, le=1000)] = 10
    include_outliers: bool = True
    include_correlations: bool = True
    aggregations: Annotated[tuple[AggregationRequest, ...], Field(max_length=20)] = ()

    @model_validator(mode="after")
    def check(self):
        for columns in (self.numerical_columns, self.categorical_columns):
            if columns is not None and (len(columns)>self.max_columns or len(set(columns))!=len(columns) or any(not c.strip() for c in columns)):
                raise ValueError("Invalid column selection")
        return self

class AnalysisNotice(StatisticsSchema):
    column: str
    reason: Literal["identifier_heuristic", "unsupported_dtype", "column_limit", "mixed_categories", "datetime_requires_request"]

class EDAReport(StatisticsSchema):
    schema_version: Literal["1.0"] = "1.0"
    config: EDAConfig
    quality: DataQualityReport
    numerical: tuple[NumericalSummary, ...] = ()
    categorical: tuple[CategoricalSummary, ...] = ()
    outliers: tuple[OutlierSummary, ...] = ()
    correlations: tuple[CorrelationSummary, ...] = ()
    aggregations: tuple[AggregationReport, ...] = ()
    notices: tuple[AnalysisNotice, ...] = ()

    @model_validator(mode="after")
    def check(self):
        rows = self.quality.structure.rows
        evidence = self.numerical + self.categorical + self.outliers + self.correlations + self.aggregations
        if any(item.row_count != rows for item in evidence):
            raise ValueError("Evidence row counts mismatch")
        if not self.quality.has_full_assessment and evidence:
            raise ValueError("Unsupported structure contains analytical evidence")
        names = {c.column for c in self.quality.columns}
        for item in self.numerical + self.categorical + self.outliers:
            if item.column not in names:
                raise ValueError("Unknown evidence column")
        for item in self.correlations:
            if not {item.left, item.right} <= names:
                raise ValueError("Unknown correlation column")
        for item in self.aggregations:
            if not {item.group_column, item.measure_column} <= names:
                raise ValueError("Unknown aggregation column")
        return self
