"""Validated outlier and pairwise correlation evidence."""
from typing import Literal
from pydantic import model_validator
from app.schemas.statistics import StatisticsSchema, Count, PositiveCount

class OutlierSummary(StatisticsSchema):
    column: str
    row_count: PositiveCount
    valid_count: Count
    excluded_count: Count
    multiplier: float
    status: Literal["available", "insufficient_observations", "unrepresentable_fences"]
    lower_fence: float | None = None
    upper_fence: float | None = None
    positions: tuple[Count, ...] = ()

    @model_validator(mode="after")
    def reconcile(self):
        if not self.column.strip() or not 0 < self.multiplier <= 100:
            raise ValueError("Invalid outlier parameters")
        if self.valid_count + self.excluded_count != self.row_count:
            raise ValueError("Counts do not reconcile")
        if self.status == "available":
            if self.valid_count < 4 or self.lower_fence is None or self.upper_fence is None or self.lower_fence > self.upper_fence:
                raise ValueError("Invalid fences")
        elif self.positions or self.lower_fence is not None or self.upper_fence is not None:
            raise ValueError("Unavailable result contains evidence")
        if (self.status == "insufficient_observations") != (self.valid_count < 4):
            raise ValueError("Invalid sample status")
        if tuple(sorted(set(self.positions))) != self.positions or len(self.positions)>self.valid_count or any(p>=self.row_count for p in self.positions):
            raise ValueError("Invalid positions")
        return self

class CorrelationSummary(StatisticsSchema):
    left: str
    right: str
    row_count: PositiveCount
    paired_count: Count
    excluded_count: Count
    status: Literal["available", "insufficient_observations", "constant_column", "numerical_failure"]
    coefficient: float | None = None
    method: Literal["pearson"] = "pearson"

    @model_validator(mode="after")
    def reconcile(self):
        if not self.left.strip() or not self.right.strip() or self.left==self.right:
            raise ValueError("Invalid column pair")
        if self.paired_count+self.excluded_count!=self.row_count:
            raise ValueError("Counts do not reconcile")
        if (self.status=="insufficient_observations") != (self.paired_count<3):
            raise ValueError("Invalid sample status")
        if self.status=="available":
            if self.coefficient is None or not -1<=self.coefficient<=1:
                raise ValueError("Invalid coefficient")
        elif self.coefficient is not None:
            raise ValueError("Unavailable coefficient")
        return self
