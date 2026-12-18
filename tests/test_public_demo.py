from streamlit.testing.v1 import AppTest


def launch_sample():
    app = AppTest.from_file(__import__("pathlib").Path(__file__).resolve().parents[1] / "streamlit_app.py", default_timeout=15).run()
    assert not app.exception
    buttons = [
        button for button in app.button
        if button.label == "Load sample dataset"
    ]
    assert len(buttons) == 1
    buttons[0].click().run()
    assert not app.exception
    return app


def test_public_demo_enables_uploads(monkeypatch):
    monkeypatch.delenv("PUBLIC_DEMO_MODE", raising=False)
    app = launch_sample()
    assert any(
        button.label == "Load upload" and button.disabled
        for button in app.button
    )
    assert any(
        metric.label == "Rows" and metric.value == "10"
        for metric in app.metric
    )


def test_public_demo_never_enables_cloud_ai(monkeypatch):
    monkeypatch.setenv("PUBLIC_DEMO_MODE", "1")
    monkeypatch.setenv("ENABLE_CLOUD_AI", "1")
    monkeypatch.setenv("OPENAI_API_KEY", "test-only-placeholder")
    monkeypatch.setenv("LLM_MODEL", "test-model")

    def forbidden_provider():
        raise AssertionError("Provider must not be initialized")

    monkeypatch.setattr(
        "app.ui.assistant.make_provider", forbidden_provider
    )

    app = launch_sample()

    buttons = [
        button for button in app.button
        if button.label == "Ask AI analyst"
    ]

    assert len(buttons) == 1
    assert buttons[0].disabled


def test_local_mode_without_credentials(monkeypatch):
    monkeypatch.setenv("PUBLIC_DEMO_MODE", "0")
    monkeypatch.setenv("ENABLE_CLOUD_AI", "1")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)

    app = launch_sample()

    assert any(
        button.label == "Load upload"
        for button in app.button
    )

    assert any(
        button.label == "Ask AI analyst" and button.disabled
        for button in app.button
    )
