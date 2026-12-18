from pathlib import Path
from streamlit.testing.v1 import AppTest
from app.schemas.llm import LLMResponse, LLMMessage, ToolCall
from app.ui import assistant

APP = Path(__file__).resolve().parents[1] / "streamlit_app.py"


def click(app, label):
    return next(b for b in app.button if b.label == label).click().run(timeout=30)


def start():
    return click(AppTest.from_file(APP).run(timeout=30), "Load sample dataset")


class FakeProvider:
    def __init__(self):
        self.calls = 0

    def complete(self, request):
        self.calls += 1
        if self.calls == 1:
            return LLMResponse(message=LLMMessage(role="assistant", tool_calls=(ToolCall(id="c1", name="aggregate_groups", arguments_json='{"group_column":"Region","measure_column":"Sales"}'),)), finish_reason="tool_calls")
        return LLMResponse(message=LLMMessage(role="assistant", content="See grouped sales evidence."), finish_reason="stop")


def ask(app, consent):
    next(t for t in app.text_area if t.label == "Ask a dataset question").set_value("Sales by region?")
    next(c for c in app.checkbox if c.label == "Allow external disclosure for this request").set_value(consent)
    return click(app, "Ask AI analyst")


def test_assistant_consent(monkeypatch):
    calls = []
    monkeypatch.setattr(assistant, "make_provider", lambda: calls.append(1))
    app = ask(start(), False)
    assert not app.exception and not calls and "assistant_result" not in app.session_state


def test_assistant_evidence(monkeypatch):
    provider = FakeProvider()
    monkeypatch.setattr(assistant, "make_provider", lambda: provider)
    app = ask(start(), True)
    assert not app.exception and not app.error and provider.calls == 2
    result = app.session_state["assistant_result"][2]
    assert result.analysis.evidence[0].status == "ok"
    import json
    rows = json.loads(result.analysis.evidence[0].content_json)["data"]["rows"]
    assert sum(r["total"] for r in rows) == 258000
    app.run(timeout=30)
    assert provider.calls == 2
    click(app, "Load sample dataset")
    assert "assistant_result" not in app.session_state


def test_assistant_failure(monkeypatch):
    def fail():
        raise ValueError("private diagnostic")
    monkeypatch.setattr(assistant, "make_provider", fail)
    app = ask(start(), True)
    assert not app.exception and app.error and "assistant_result" not in app.session_state
    assert all("private diagnostic" not in e.value for e in app.error)


import pytest


@pytest.fixture(autouse=True)
def enable_test_cloud_mode(monkeypatch):
    monkeypatch.setenv("PUBLIC_DEMO_MODE", "0")
    monkeypatch.setenv("ENABLE_CLOUD_AI", "1")
    monkeypatch.setenv("OPENAI_API_KEY", "test-only-placeholder")
    monkeypatch.setenv("LLM_MODEL", "test-model")
