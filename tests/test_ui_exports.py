from pathlib import Path
import pandas as pd
from streamlit.testing.v1 import AppTest
from app.ui.exports import build_report, safe_csv
from app.services.dataset_session import DatasetSession

APP = Path(__file__).resolve().parents[1] / "streamlit_app.py"


def test_csv_safety():
    df = pd.DataFrame({"=header": ["=1+1", "normal"], "Sales": [-2, 3]})
    text = safe_csv(df).decode("utf-8-sig")
    assert "'=header" in text and "'=1+1" in text and "normal,3" in text
    assert df.iloc[0, 0] == "=1+1"


def test_report_freshness():
    session = DatasetSession(pd.DataFrame({"Sales": [1, 2]}))
    identity = (session.session_id, session.revision)
    state = {"quality_identity": identity, "quality_report": session.quality(), "api_key": "secret"}
    report = build_report(session, state)
    assert "quality_report" in report and "api_key" not in report
    other = DatasetSession(pd.DataFrame({"Sales": [3]}))
    assert "quality_report" not in build_report(other, state)


def test_export_ui():
    app = AppTest.from_file(APP).run(timeout=30)
    next(b for b in app.button if b.label == "Load sample dataset").click().run(timeout=30)
    assert not app.exception
    next(b for b in app.button if b.label == "Assess data quality").click().run(timeout=30)
    assert not app.exception
    report = build_report(app.session_state["dataset_session"], {k: app.session_state[k] for k in ("quality_identity", "quality_report")})
    assert "quality_report" in report and report["revision"] == 0
