"""Validated descriptive analytical evidence."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


Count = Annotated[int, Field(ge=0)]
PositiveCount = Annotated[int, Field(gt=0)]
Number = int | float
Percentage = Annotated[float, Field(ge=0, le=100)]
ColumnName = Annotated[str, Field(min_length=1)]


class StatisticsSchema(BaseModel):
    model_config = ConfigDict(
        strict=True,
        frozen=True,
        extra="forbid",
        allow_inf_nan=False,
        revalidate_instances="always",
    )


class NumericalSummary(StatisticsSchema):
    """Descriptive statistics over finite numerical observations."""

    schema_version: Literal["1.0"] = "1.0"

    column: ColumnName
    dtype: str

    row_count: PositiveCount
    missing_count: Count
    non_finite_count: Count
    count: Count

    sum: Number | None
    mean: Number | None
    median: Number | None
    std: Number | None
    min: Number | None
    max: Number | None
    range: Number | None
    q1: Number | None
    q3: Number | None
    iqr: Number | None

    standard_deviation_ddof: Literal[1] = 1
    quantile_method: Literal["linear"] = "linear"

    @model_validator(mode="after")
    def validate_summary(self):
        if not self.column.strip():
            raise ValueError("Column name cannot be blank.")

        if not self.dtype.strip():
            raise ValueError("Dtype cannot be blank.")

        if (
            self.missing_count
            + self.non_finite_count
            + self.count
            != self.row_count
        ):
            raise ValueError("Observation counts do not reconcile.")

        fields = (
            "sum", "mean", "median", "std",
            "min", "max", "range", "q1", "q3", "iqr",
        )

        if self.count == 0:
            if any(getattr(self, name) is not None for name in fields):
                raise ValueError("Empty finite sample has statistics.")

            return self

        if self.min is None or self.max is None:
            raise ValueError("Finite sample requires extrema.")

        if self.min > self.max:
            raise ValueError("Invalid numerical extrema.")

        if self.count == 1 and self.std is not None:
            raise ValueError("Sample deviation requires two observations.")

        for name in ("std", "range", "iqr"):
            value = getattr(self, name)

            if value is not None and value < 0:
                raise ValueError("Spread cannot be negative.")

        if self.q1 is not None and self.q3 is not None:
            if self.q1 > self.q3:
                raise ValueError("Invalid quartile ordering.")

        return self


class CategoryFrequency(StatisticsSchema):
    """One observed text category."""

    value: str
    count: PositiveCount
    percentage: Percentage


class CategoricalSummary(StatisticsSchema):
    """Frequency evidence over non-missing text observations."""

    schema_version: Literal["1.0"] = "1.0"

    column: ColumnName
    dtype: str

    row_count: PositiveCount
    missing_count: Count
    non_missing_count: Count
    distinct_count: Count

    top_n: Annotated[int, Field(ge=1, le=1000)]

    frequencies: tuple[CategoryFrequency, ...]

    omitted_category_count: Count
    omitted_observation_count: Count

    percentage_denominator: Literal["non_missing"] = "non_missing"

    @model_validator(mode="after")
    def validate_summary(self):
        if not self.column.strip() or not self.dtype.strip():
            raise ValueError("Column and dtype cannot be blank.")

        if self.missing_count + self.non_missing_count != self.row_count:
            raise ValueError("Observation counts do not reconcile.")

        if self.distinct_count > self.non_missing_count:
            raise ValueError("Distinct count exceeds observations.")

        if bool(self.distinct_count) != bool(self.non_missing_count):
            raise ValueError("Distinct count is inconsistent.")

        if len(self.frequencies) != min(self.top_n, self.distinct_count):
            raise ValueError("Incorrect frequency list length.")

        values = [item.value for item in self.frequencies]

        if len(set(values)) != len(values):
            raise ValueError("Duplicate frequency labels.")

        if self.omitted_category_count != self.distinct_count - len(values):
            raise ValueError("Omitted category count mismatch.")

        observed = sum(item.count for item in self.frequencies)

        if observed + self.omitted_observation_count != self.non_missing_count:
            raise ValueError("Frequency counts do not reconcile.")

        if self.omitted_observation_count < self.omitted_category_count:
            raise ValueError("Omitted observation count is too small.")

        if self.omitted_category_count == 0 and self.omitted_observation_count:
            raise ValueError("Unexpected omitted observations.")

        ordered = sorted(
            self.frequencies,
            key=lambda item: (-item.count, item.value),
        )

        if tuple(ordered) != self.frequencies:
            raise ValueError("Frequency ordering is not deterministic.")

        for item in self.frequencies:
            expected = item.count / self.non_missing_count * 100

            if abs(item.percentage - expected) > 1e-10:
                raise ValueError("Frequency percentage mismatch.")

        return self
