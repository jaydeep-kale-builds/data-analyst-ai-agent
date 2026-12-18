from pathlib import Path
from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parents[1] / "streamlit_app.py"


def test_home():
    app = AppTest.from_file(APP_PATH).run(timeout=30)
    assert not app.exception
    assert app.title[0].value == "Data Analyst AI Agent"
    assert app.sidebar.caption[0].value == "No dataset loaded"


def test_rerun():
    app = AppTest.from_file(APP_PATH).run(timeout=30)
    app.run(timeout=30)
    assert not app.exception
    assert len(app.title) == 1
