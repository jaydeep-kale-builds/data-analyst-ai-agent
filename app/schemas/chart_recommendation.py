from typing import Literal
from pydantic import model_validator
from app.schemas.statistics import StatisticsSchema
from app.schemas.visualization import ChartArtifact


class ChartRecommendation(StatisticsSchema):
    kind: Literal["bar", "line", "histogram", "scatter", "box", "heatmap"]
    source: Literal["categorical", "aggregation", "numerical", "correlation"]
    columns: tuple[str, ...]
    evidence_index: int | None = None
    reason: str

    @model_validator(mode="after")
    def validate_request(self):
        allowed = {
            "categorical": {"bar"},
            "aggregation": {"bar", "line"},
            "numerical": {"histogram", "box"},
            "correlation": {"scatter", "heatmap"},
        }
        if self.kind not in allowed[self.source]:
            raise ValueError("Invalid chart source")
        if not self.columns or len(set(self.columns)) != len(self.columns):
            raise ValueError("Invalid chart columns")
        if any(not c.strip() for c in self.columns):
            raise ValueError("Blank column")
        if not self.reason.strip():
            raise ValueError("Missing recommendation reason")
        if self.kind == "heatmap":
            if self.evidence_index is not None or not 2 <= len(self.columns) <= 30:
                raise ValueError("Invalid heatmap request")
        else:
            if self.evidence_index is None or self.evidence_index < 0:
                raise ValueError("Missing evidence index")
            expected = 2 if self.source == "aggregation" or self.kind == "scatter" else 1
            if len(self.columns) != expected:
                raise ValueError("Invalid column count")
        return self


class ChartOutcome(StatisticsSchema):
    recommendation: ChartRecommendation
    status: Literal["generated", "unavailable"]
    artifact: ChartArtifact | None = None
    reason: str | None = None

    @model_validator(mode="after")
    def reconcile(self):
        if self.status == "generated":
            if self.artifact is None or self.reason is not None:
                raise ValueError("Invalid generated outcome")
            if self.artifact.kind != self.recommendation.kind:
                raise ValueError("Chart kind mismatch")
            if self.artifact.columns != self.recommendation.columns:
                raise ValueError("Chart columns mismatch")
        elif self.artifact is not None or not self.reason:
            raise ValueError("Invalid unavailable outcome")
        return self
