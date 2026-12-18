from pathlib import Path
from io import BytesIO
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest
from app.ui.dataset import load_upload, replace_dataset, clear_dataset, MAX_UPLOAD

APP = Path(__file__).resolve().parents[1] / "streamlit_app.py"


def test_csv():
    session = load_upload("../example.csv", b"Region,Sales\nWest,10\n")
    assert session.snapshot().dataframe.shape == (1, 2)


def test_excel():
    buffer = BytesIO()
    pd.DataFrame({"Sales": [10]}).to_excel(buffer, index=False, engine="openpyxl")
    assert load_upload("sales.xlsx", buffer.getvalue()).snapshot().dataframe.iloc[0, 0] == 10


@pytest.mark.parametrize("name,payload", [("a.txt", b"x"), ("a.csv", b""), ("a.xlsx", b"invalid")])
def test_invalid(name, payload):
    with pytest.raises(ValueError):
        load_upload(name, payload)


def test_size():
    with pytest.raises(ValueError):
        load_upload("a.csv", b"x" * (MAX_UPLOAD + 1))


def test_replacement():
    state = {}
    first = load_upload("a.csv", b"x\n1\n")
    replace_dataset(state, first, "a.csv")
    with pytest.raises(ValueError):
        replace_dataset(state, load_upload("b.csv", b""), "b.csv")
    assert state["dataset_session"] is first and not first.closed
    second = load_upload("b.csv", b"x\n2\n")
    replace_dataset(state, second, "b.csv")
    assert first.closed and state["dataset_session"] is second
    clear_dataset(state)
    assert second.closed and not state


def test_sample_rerun_remove():
    app = AppTest.from_file(APP).run(timeout=30)
    next(b for b in app.button if b.label == "Load sample dataset").click().run(timeout=30)
    assert not app.exception
    session = app.session_state["dataset_session"]
    assert session.snapshot().dataframe.shape == (10, 9)
    app.run(timeout=30)
    assert app.session_state["dataset_session"] is session
    next(b for b in app.button if b.label == "Remove dataset").click().run(timeout=30)
    assert not app.exception and session.closed
    assert app.sidebar.caption[0].value == "No dataset loaded"


@pytest.mark.parametrize("suffix", ["csv", "xlsx"])
def test_public_upload_size_limit(suffix):
    from app.ui.dataset import MAX_PUBLIC_UPLOAD

    with pytest.raises(ValueError, match="5 MiB"):
        load_upload(
            "dataset." + suffix,
            b"x" * (MAX_PUBLIC_UPLOAD + 1),
            public_demo=True,
        )


def test_public_csv_upload():
    session = load_upload(
        "sales.csv",
        b"Region,Sales\nWest,10\n",
        public_demo=True,
    )
    try:
        assert session.snapshot().dataframe.shape == (1, 2)
    finally:
        session.close()


def test_public_excel_upload():
    buffer = BytesIO()
    pd.DataFrame({"Sales": [10]}).to_excel(
        buffer, index=False, engine="openpyxl"
    )
    session = load_upload(
        "sales.xlsx",
        buffer.getvalue(),
        public_demo=True,
    )
    try:
        assert session.snapshot().dataframe.iloc[0, 0] == 10
    finally:
        session.close()


def test_invalid_upload_mode():
    with pytest.raises(ValueError, match="Invalid upload mode"):
        load_upload("a.csv", b"x", public_demo="false")


def test_public_upload_limit_configuration():
    from app.ui.dataset import MAX_PUBLIC_UPLOAD

    assert MAX_PUBLIC_UPLOAD == 5 * 1024**2
    assert MAX_UPLOAD == 20 * 1024**2


def test_public_excel_expansion_limit():
    from zipfile import ZipFile, ZIP_DEFLATED

    buffer = BytesIO()

    with ZipFile(buffer, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr(
            "oversized.xml",
            b"x" * (25 * 1024**2 + 1),
        )

    with pytest.raises(ValueError, match="expansion limits"):
        load_upload(
            "dataset.xlsx",
            buffer.getvalue(),
            public_demo=True,
        )
