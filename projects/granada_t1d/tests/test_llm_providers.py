"""Provider routing, credential isolation and constrained Groq output checks."""
import json
from types import SimpleNamespace

import pytest
from streamlit.testing.v1 import AppTest

from healthcare_app.analysis import build_analysis
from healthcare_app.documents import extract_document
from healthcare_app.llm import LLMError, create_completion, select_explanations
from healthcare_app.summary import local_summary, synthesize_summary, render_summary
from conftest import ROOT


class FakeClient:
    def __init__(self, plan):
        self.calls = []
        self.plan = plan
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=json.dumps(self.plan), refusal=None))])


def analysis_fixture():
    doc = extract_document(b"Patient: Fictional Person\nReport date: 2026-10-01\nGlucose 146 mg/dL 70-99\nDiagnosis: no nephropathy", "private.txt").to_dict()
    return build_analysis([doc], user_reviewed=True)


@pytest.mark.parametrize("model", ["openai/gpt-oss-120b", "openai/gpt-oss-20b"])
def test_groq_summary_preserves_all_claims_and_citations(model):
    analysis = analysis_fixture()
    client = FakeClient({"sections": local_summary(analysis)["sections"]})
    plan = synthesize_summary(analysis, "gsk_test_only", True, client, model=model)
    request = client.calls[0]
    assert request["response_format"]["json_schema"]["strict"] is True
    assert request["reasoning_effort"] == "low"
    assert "store" not in request
    for private in ("Fictional Person", "2026-10-01", "private.txt"):
        assert private not in request["messages"][1]["content"]
    rendered = render_summary(analysis, plan)
    assert "146" in rendered and "Negated in report" in rendered
    assert "NLM-GLUCOSE" in rendered


def test_groq_client_uses_fixed_endpoint_and_no_retries(monkeypatch):
    import openai
    options = []
    client = FakeClient({"items": []})
    def factory(**kwargs):
        options.append(kwargs)
        return client
    monkeypatch.setattr(openai, "OpenAI", factory)
    create_completion("openai/gpt-oss-120b", " gsk_test_only ", {}, "fixture", "JSON", {})
    assert options == [{"api_key": "gsk_test_only", "base_url": "https://api.groq.com/openai/v1", "timeout": 45, "max_retries": 0}]


@pytest.mark.parametrize("model,key", [("gpt-6-astra", "gsk_test_only"), ("openai/gpt-oss-120b", "sk-test-only"), ("unknown-model", "fake"), ("gpt-6-astra", " ")])
def test_bad_provider_or_key_fails_before_network(model, key):
    client = FakeClient({})
    with pytest.raises(LLMError):
        create_completion(model, key, {}, "fixture", "JSON", {}, client)
    assert client.calls == []


def test_groq_rejects_inapplicable_evidence_even_with_valid_json():
    analysis = analysis_fixture()
    client = FakeClient({"items": [{"finding_id": analysis["findings"][0]["id"], "evidence_id": "NLM-CREATININE"}]})
    with pytest.raises(LLMError):
        select_explanations(analysis, "gsk_test_only", True, client, model="openai/gpt-oss-120b")


def test_ui_provider_change_clears_key_and_consent():
    app = AppTest.from_file(str(ROOT / "Phase_5_Application" / "legacy_workspaces.py"), default_timeout=30).run()
    next(b for b in app.button if b.label == "Try a fictional example").click().run()
    next(c for c in app.checkbox if c.label.startswith("I checked")).check().run()
    next(b for b in app.button if b.label == "Explain reviewed findings").click().run()
    app.text_input(key="api_key").set_value("sk-test-only").run()
    app.checkbox(key="llm_consent").check().run()
    app.selectbox(key="llm_model").set_value("openai/gpt-oss-120b").run()
    assert not app.exception
    assert app.text_input(key="api_key").label == "Your Groq API key"
    assert app.text_input(key="api_key").value == ""
    assert not app.checkbox(key="llm_consent").value
    assert "to Groq" in app.checkbox(key="llm_consent").label
    assert next(b for b in app.button if b.label == "Compose patient summary with LLM").disabled
