"""Saved credentials stay server-side and do not bypass API consent."""
from streamlit.testing.v1 import AppTest

from conftest import ROOT
from healthcare_app import configuration, summary


def test_local_credentials_are_disabled_for_tests():
    assert configuration.local_groq_key() == ""


def test_public_deployment_withholds_local_key(monkeypatch):
    monkeypatch.setenv("APP_USE_LOCAL_CREDENTIALS", "1")
    monkeypatch.setenv("APP_PUBLIC_DEPLOYMENT", "1")
    assert configuration.local_groq_key() == ""


def test_configured_groq_key_is_hidden_and_requires_consent(monkeypatch):
    fake_key = "gsk_local_test_only"
    monkeypatch.setattr(configuration, "local_groq_key", lambda: fake_key)
    calls = []
    def fake_summary(analysis, api_key, consent, **kwargs):
        calls.append((api_key, consent, kwargs["model"]))
        return summary.local_summary(analysis)
    monkeypatch.setattr(summary, "synthesize_summary", fake_summary)
    app = AppTest.from_file(str(ROOT / "Phase_5_Application" / "legacy_workspaces.py"), default_timeout=30).run()
    next(b for b in app.button if b.label == "Try a fictional example").click().run()
    next(c for c in app.checkbox if c.label.startswith("I checked")).check().run()
    next(b for b in app.button if b.label == "Explain reviewed findings").click().run()
    assert not app.exception
    assert app.selectbox(key="llm_model").value == "openai/gpt-oss-120b"
    assert app.text_input(key="api_key").value == ""
    assert calls == []
    button = next(b for b in app.button if b.label == "Compose patient summary with LLM")
    assert button.disabled
    app.checkbox(key="llm_consent").check().run()
    next(b for b in app.button if b.label == "Compose patient summary with LLM").click().run()
    assert not app.exception and calls == [(fake_key, True, "openai/gpt-oss-120b")]
    # The server key is not serialized as an input value or displayed text.
    assert app.text_input(key="api_key").value == ""
    assert all(fake_key not in m.value for m in app.markdown)
