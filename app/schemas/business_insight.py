from typing import Annotated, Literal

from pydantic import Field, model_validator

from app.schemas.statistics import StatisticsSchema


ShortText = Annotated[str, Field(min_length=1, max_length=500)]
LongText = Annotated[str, Field(min_length=1, max_length=2000)]
Number = int | float


class InsightEvidence(StatisticsSchema):
    evidence_id: ShortText
    source: Literal[
        "numerical",
        "categorical",
        "aggregation",
        "outlier",
        "correlation",
        "quality",
    ]
    metric: ShortText
    columns: tuple[ShortText, ...] = Field(min_length=1, max_length=100)
    value: Number
    unit: Literal["count", "number", "percentage", "ratio", "coefficient"]
    source_rows: int = Field(gt=0)
    observed_rows: int = Field(ge=0)
    group: ShortText | None = None

    @model_validator(mode="after")
    def validate_evidence(self):
        texts = (
            self.evidence_id,
            self.metric,
            *self.columns,
        )
        if any(not text.strip() for text in texts):
            raise ValueError("Blank evidence text")

        if self.group is not None and not self.group.strip():
            raise ValueError("Blank group")

        if len(set(self.columns)) != len(self.columns):
            raise ValueError("Duplicate evidence columns")

        if self.observed_rows > self.source_rows:
            raise ValueError("Observed rows exceed source rows")

        if self.unit == "count":
            if type(self.value) is not int or self.value < 0:
                raise ValueError("Invalid count")

        if self.unit == "percentage" and not 0 <= self.value <= 100:
            raise ValueError("Invalid percentage")

        if self.unit == "ratio" and self.value < 0:
            raise ValueError("Invalid ratio")

        if self.unit == "coefficient" and not -1 <= self.value <= 1:
            raise ValueError("Invalid coefficient")

        return self


class BusinessInsight(StatisticsSchema):
    insight_id: ShortText
    category: Literal[
        "concentration",
        "trend",
        "anomaly",
        "performance",
        "quality",
    ]
    priority: Literal["high", "medium", "low"]
    finding: LongText
    implication: LongText
    recommendation: LongText
    evidence: tuple[InsightEvidence, ...] = Field(
        min_length=1, max_length=20
    )
    limitations: tuple[LongText, ...] = Field(
        min_length=1, max_length=10
    )

    @model_validator(mode="after")
    def validate_insight(self):
        texts = (
            self.insight_id,
            self.finding,
            self.implication,
            self.recommendation,
            *self.limitations,
        )

        if any(not text.strip() for text in texts):
            raise ValueError("Blank insight text")

        ids = [item.evidence_id for item in self.evidence]

        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate evidence identifiers")

        return self


class BusinessInsightReport(StatisticsSchema):
    schema_version: Literal["1.0"] = "1.0"
    session_id: ShortText
    revision: int = Field(ge=0)
    source_rows: int = Field(gt=0)
    source_columns: tuple[ShortText, ...] = Field(
        min_length=1, max_length=100
    )
    insights: tuple[BusinessInsight, ...] = Field(max_length=100)
    limitations: tuple[LongText, ...] = Field(
        min_length=1, max_length=20
    )

    @model_validator(mode="after")
    def validate_report(self):
        texts = (
            self.session_id,
            *self.source_columns,
            *self.limitations,
        )

        if any(not text.strip() for text in texts):
            raise ValueError("Blank report text")

        columns = set(self.source_columns)

        if len(columns) != len(self.source_columns):
            raise ValueError("Duplicate source columns")

        ids = [item.insight_id for item in self.insights]

        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate insight identifiers")

        for insight in self.insights:
            for evidence in insight.evidence:
                if evidence.source_rows != self.source_rows:
                    raise ValueError("Evidence row count mismatch")

                if not set(evidence.columns).issubset(columns):
                    raise ValueError("Unknown evidence column")

        return self
