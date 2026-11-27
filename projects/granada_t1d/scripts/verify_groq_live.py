"""Explicit, bounded live smoke test using only fictional reviewed facts.

Reads the credential through a hidden terminal prompt; never persists it.
Run separately from pytest, whose external network access is disabled.
"""
import getpass
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.dont_write_bytecode = True

from healthcare_app.analysis import build_analysis, attach_simulation
from healthcare_app.documents import extract_document
from healthcare_app.cgm import read_cgm_upload
from healthcare_app.llm import select_explanations, LLMError
from healthcare_app.summary import synthesize_summary, render_summary, claim_library
from healthcare_app.trajectory_v2 import CorrectedSimulator
from openai import OpenAI


class MeasuredClient:
    def __init__(self, sdk):
        from types import SimpleNamespace
        self.sdk = sdk
        self.chat = SimpleNamespace(completions=self)
        self.calls = []

    def create(self, **kwargs):
        start = time.perf_counter()
        response = self.sdk.chat.completions.create(**kwargs)
        usage = response.usage
        self.calls.append({"model": kwargs["model"], "seconds": time.perf_counter() - start,
                           "finish_reason": response.choices[0].finish_reason,
                           "prompt_tokens": usage.prompt_tokens if usage else None,
                           "completion_tokens": usage.completion_tokens if usage else None,
                           "strict_schema": kwargs["response_format"]["json_schema"]["strict"]})
        return response


def main():
    key = getpass.getpass("Groq key (hidden, not saved): ").strip()
    out = ROOT / "docs/verification/provider"
    out.mkdir(parents=True, exist_ok=True)
    results = {"provider": "Groq", "fixture": "Fictional reports and fictional measured-CGM fixture only", "checks": []}
    try:
        sdk = OpenAI(api_key=key, base_url="https://api.groq.com/openai/v1", timeout=45, max_retries=0)
        available = {m.id for m in sdk.models.list().data}
        results["supported_available_models"] = sorted(available.intersection({"openai/gpt-oss-120b", "openai/gpt-oss-20b"}))
        texts = ["Patient: Fictional Private Person\nReport date: 2026-09-01\nGlucose 165 mg/dL 70-99\nHbA1c 8.2 % 4-6\nDiagnosis: Type 1 diabetes; no nephropathy",
                 "Report date: 2026-10-01\nGlucose 146 mg/dL 70-99\nHbA1c 7.8 % 4-6\nMedication: insulin glargine 12 units nightly"]
        documents = [extract_document(t.encode(), "fictional.txt", f"Report {i+1}").to_dict() for i, t in enumerate(texts)]
        analysis = build_analysis(documents, user_reviewed=True)
        daily, _ = read_cgm_upload((ROOT / "tests/fixtures/fictional_cgm.csv").read_bytes())
        analysis = attach_simulation(analysis, CorrectedSimulator().run(daily, 10))
        measured = MeasuredClient(sdk)
        # Two bounded calls exercise both operations and both advertised Groq models.
        for model, operation in (("openai/gpt-oss-20b", "organize_findings"), ("openai/gpt-oss-120b", "compose_linked_summary")):
            start = time.perf_counter()
            try:
                if model not in available:
                    raise LLMError("Selected Groq model is unavailable to this account.")
                if operation == "organize_findings":
                    plan = select_explanations(analysis, key, True, measured, model=model)
                    detail = {"reviewed_findings": len(analysis["findings"]), "accepted_items": len(plan)}
                    (out / "groq_fictional_organization.json").write_text(json.dumps(plan, indent=2))
                else:
                    plan = synthesize_summary(analysis, key, True, measured, model=model)
                    rendered = render_summary(analysis, plan)
                    assert "[S1]" in rendered and "Negated in report" in rendered and "https://" in rendered
                    (out / "groq_fictional_summary.md").write_text(rendered, encoding="utf-8")
                    detail = {"approved_claims": len(claim_library(analysis)), "accepted_claims": sum(len(s["claim_ids"]) for s in plan["sections"]),
                              "sections": len(plan["sections"]), "citations_present": True, "simulation_claim_preserved": True}
                row = {"operation": operation, "model": model, "status": "PASS", "seconds": time.perf_counter() - start, **detail}
            except Exception as exc:
                # LLMError text is deliberately sanitized by the application.
                cause = exc.__cause__ or exc
                row = {"operation": operation, "model": model, "status": "FAIL", "seconds": time.perf_counter() - start,
                       "error_type": type(cause).__name__, "http_status": getattr(cause, "status_code", None)}
                if isinstance(exc, LLMError):
                    row["application_error"] = str(exc)
            results["checks"].append(row)
            print(json.dumps(row), flush=True)
        results["api_calls"] = measured.calls
    except Exception as exc:
        results["connection_error"] = {"type": type(exc).__name__, "http_status": getattr(exc, "status_code", None)}
        print(json.dumps(results["connection_error"]), flush=True)
    finally:
        key = ""
        (out / "groq_live_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    raise SystemExit(bool(results.get("connection_error")) or len(results["checks"]) != 2 or any(c["status"] != "PASS" for c in results["checks"]))


if __name__ == "__main__":
    main()
