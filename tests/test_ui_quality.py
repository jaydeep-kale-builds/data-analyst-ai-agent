from pathlib import Path
from streamlit.testing.v1 import AppTest
from app.ui.dataset import load_upload

APP = Path(__file__).resolve().parents[1] / "streamlit_app.py"


def start():
    app = AppTest.from_file(APP).run(timeout=30)
    app.session_state["dataset_session"] = load_upload("test.csv", b"Region,Sales\n West ,10\nEast,20\n")
    app.session_state["dataset_name"] = "test.csv"
    return app.run(timeout=30)


def click(app, label):
    return next(b for b in app.button if b.label == label).click().run(timeout=30)


def test_quality():
    app = start()
    click(app, "Assess data quality")
    assert not app.exception
    assert app.session_state["quality_report"].summary.missing_cell_count == 0


def test_approval():
    app = start()
    next(c for c in app.checkbox if c.label == "Strip outer whitespace").check().run(timeout=30)
    click(app, "Prepare cleaning proposal")
    assert not app.exception
    session = app.session_state["dataset_session"]
    assert session.revision == 0
    assert next(b for b in app.button if b.label == "Apply approved cleaning").disabled
    next(c for c in app.checkbox if c.label == "Approve this cleaning proposal").check().run(timeout=30)
    click(app, "Apply approved cleaning")
    assert not app.exception and session.revision == 1
    assert session.snapshot().dataframe.iloc[0, 0] == "West"
    assert app.session_state["cleaning_comparison"] is not None


def test_replacement_invalidates_quality():
    app = start()
    click(app, "Assess data quality")
    click(app, "Load sample dataset")
    assert not app.exception
    assert "quality_report" not in app.session_state
