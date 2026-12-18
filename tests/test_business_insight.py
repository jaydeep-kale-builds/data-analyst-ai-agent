import pytest
from pydantic import ValidationError

from app.schemas.business_insight import (
    InsightEvidence,
    BusinessInsight,
    BusinessInsightReport,
)


def evidence(**changes):
    values = dict(
        evidence_id="e1",
        source="aggregation",
        metric="revenue_share",
        columns=("Region", "Sales"),
        value=58.14,
        unit="percentage",
        source_rows=10,
        observed_rows=3,
        group="West",
    )
    values.update(changes)
    return InsightEvidence(**values)


def insight(**changes):
    values = dict(
        insight_id="i1",
        category="concentration",
        priority="high",
        finding="West contributes 58.14% of sales.",
        implication="Revenue may be regionally concentrated.",
        recommendation="Investigate regional demand.",
        evidence=(evidence(),),
        limitations=("Only ten transactions observed.",),
    )
    values.update(changes)
    return BusinessInsight(**values)


def report(**changes):
    values = dict(
        session_id="session-1",
        revision=0,
        source_rows=10,
        source_columns=("Region", "Sales"),
        insights=(insight(),),
        limitations=("Descriptive evidence only.",),
    )
    values.update(changes)
    return BusinessInsightReport(**values)


def test_roundtrip():
    original = report()
    restored = BusinessInsightReport.model_validate_json(
        original.model_dump_json()
    )
    assert restored == original


def test_frozen():
    with pytest.raises(ValidationError):
        report().revision = 1


@pytest.mark.parametrize("changes", [
    {"value": float("nan")},
    {"value": float("inf")},
    {"value": -1},
    {"value": 101},
    {"observed_rows": 11},
    {"observed_rows": -1},
    {"source_rows": 0},
    {"columns": ("Sales", "Sales")},
    {"columns": (" ",)},
    {"metric": " "},
    {"unit": "count", "value": 1.5},
    {"unit": "coefficient", "value": 1.1},
    {"unit": "ratio", "value": -0.5},
    {"value": True},
    {"unexpected": 1},
])
def test_invalid_evidence(changes):
    with pytest.raises(ValidationError):
        evidence(**changes)


@pytest.mark.parametrize("changes", [
    {"evidence": ()},
    {"evidence": (evidence(), evidence())},
    {"finding": " "},
    {"limitations": ()},
    {"priority": "critical"},
])
def test_invalid_insight(changes):
    with pytest.raises(ValidationError):
        insight(**changes)


@pytest.mark.parametrize("changes", [
    {"revision": -1},
    {"session_id": " "},
    {"source_rows": 11},
    {"source_columns": ("Region",)},
    {"source_columns": ("Region", "Region")},
    {"insights": (insight(), insight())},
    {"limitations": ()},
])
def test_invalid_report(changes):
    with pytest.raises(ValidationError):
        report(**changes)


def test_empty_insights():
    assert report(insights=()).insights == ()
