"""Structured grouped and calendar-period evidence."""
from typing import Literal
from pydantic import model_validator
from app.schemas.statistics import StatisticsSchema, Count, PositiveCount

class AggregateRow(StatisticsSchema):
    key: str
    row_count: PositiveCount
    valid_count: Count
    total: int | float | None
    mean: float | None
    growth_percentage: float | None = None

    @model_validator(mode="after")
    def reconcile(self):
        if self.valid_count > self.row_count:
            raise ValueError("Invalid valid count")
        if not self.valid_count and any(v is not None for v in (self.total,self.mean,self.growth_percentage)):
            raise ValueError("Empty sample contains statistics")
        return self

class AggregationReport(StatisticsSchema):
    group_column: str
    measure_column: str
    frequency: Literal["category", "day", "month", "year"]
    row_count: PositiveCount
    excluded_key_count: Count
    rows: tuple[AggregateRow, ...]

    @model_validator(mode="after")
    def reconcile(self):
        keys = [r.key for r in self.rows]
        if keys != sorted(set(keys)):
            raise ValueError("Keys must be unique and sorted")
        if sum(r.row_count for r in self.rows) + self.excluded_key_count != self.row_count:
            raise ValueError("Rows do not reconcile")
        if self.frequency == "category" and any(r.growth_percentage is not None for r in self.rows):
            raise ValueError("Category growth is undefined")
        return self
