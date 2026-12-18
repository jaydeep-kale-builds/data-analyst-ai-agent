from pathlib import Path
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "streamlit_app.py"


def click(app, label):
    return next(b for b in app.button if b.label == label).click().run(timeout=30)


def start():
    app = AppTest.from_file(APP).run(timeout=30)
    return click(app, "Load sample dataset")


def test_exploration():
    app = start()
    click(app, "Run exploratory analysis")
    assert not app.exception and not app.error
    _, report, charts, insights = app.session_state["exploration_result"]
    assert report.numerical and charts and insights.source_rows == 10
    assert any(c.artifact is not None for c in charts)


def test_grouped_exploration():
    app = start()
    next(s for s in app.selectbox if s.label == "Group column").select("Region").run(timeout=30)
    next(s for s in app.selectbox if s.label == "Measure column").select("Sales").run(timeout=30)
    click(app, "Run exploratory analysis")
    assert not app.exception and not app.error
    _, report, _, insights = app.session_state["exploration_result"]
    assert sum(r.total for r in report.aggregations[0].rows) == 258000
    assert any(i.category == "concentration" for i in insights.insights)


def test_exploration_invalidation():
    app = start()
    click(app, "Run exploratory analysis")
    assert "exploration_result" in app.session_state
    click(app, "Load sample dataset")
    assert not app.exception and "exploration_result" not in app.session_state
    click(app, "Run exploratory analysis")
    click(app, "Remove dataset")
    assert not app.exception and "exploration_result" not in app.session_state
