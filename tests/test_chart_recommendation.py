import pandas as pd
import pytest
from app.schemas.eda import EDAConfig, AggregationRequest
from app.services.eda import analyze_dataset
from app.services.chart_recommendation import (
    recommend_charts,
    generate_recommended_charts,
)
from app.schemas.chart_recommendation import ChartOutcome
from app.tools import visualization as viz


def frame():
    return pd.DataFrame({
        "Category": ["A", "B", "A", "B", "A"],
        "Sales": [10, 20, 30, 40, 100],
        "Profit": [1, 2, 3, 4, 10],
        "Date": pd.date_range("2026-01-01", periods=5),
    })


def test_recommendations():
    report = analyze_dataset(frame())
    requests = recommend_charts(report, max_charts=30)
    kinds = {r.kind for r in requests}
    assert {"bar", "histogram", "scatter", "box", "heatmap"} <= kinds
    assert requests == recommend_charts(report, max_charts=30)


def test_generation_and_preservation():
    df = frame()
    original = df.copy(deep=True)
    report, outcomes = generate_recommended_charts(df, max_charts=30)
    assert outcomes
    assert all(o.status == "generated" for o in outcomes)
    for item in outcomes:
        assert ChartOutcome.model_validate_json(
            item.model_dump_json()
        ) == item
    pd.testing.assert_frame_equal(df, original)


def test_aggregations():
    config = EDAConfig(aggregations=(
        AggregationRequest(key="Category", measure="Sales"),
        AggregationRequest(key="Date", measure="Sales", frequency="day"),
    ))
    _, outcomes = generate_recommended_charts(
        frame(), config=config, max_charts=2
    )
    assert [o.artifact.kind for o in outcomes] == ["bar", "line"]


def test_limit():
    report = analyze_dataset(frame())
    assert len(recommend_charts(report, max_charts=1)) == 1


@pytest.mark.parametrize("limit", [0, 31, True, 1.5])
def test_invalid_limit(limit):
    with pytest.raises(viz.VisualizationError):
        recommend_charts(analyze_dataset(frame()), max_charts=limit)


def test_empty_structure():
    report, outcomes = generate_recommended_charts(pd.DataFrame())
    assert not outcomes


def test_missing_observations():
    df = pd.DataFrame({"Sales": [float("nan")] * 5})
    report = analyze_dataset(df)
    assert not recommend_charts(report)


def test_unavailable_chart(monkeypatch):
    def unavailable(*args, **kwargs):
        raise viz.VisualizationError("Expected unavailable chart")
    monkeypatch.setattr(viz, "histogram", unavailable)
    _, outcomes = generate_recommended_charts(frame(), max_charts=30)
    failed = [o for o in outcomes if o.recommendation.kind == "histogram"]
    assert failed
    assert all(o.status == "unavailable" for o in failed)


def test_unexpected_failure(monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("Unexpected dependency failure")
    monkeypatch.setattr(viz, "histogram", broken)
    with pytest.raises(RuntimeError, match="Unexpected dependency"):
        generate_recommended_charts(frame(), max_charts=30)


def test_constant_correlation():
    df = pd.DataFrame({"A": [1, 1, 1, 1], "B": [2, 3, 4, 5]})
    requests = recommend_charts(analyze_dataset(df))
    assert not any(r.kind in ("heatmap", "scatter") for r in requests)
