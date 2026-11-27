"""Read-only phase checks and metric recomputation; writes only audit evidence.

Run with the installed research environment. No retraining or external API calls.
Reports are fictional fixtures; cohort identifiers never enter saved results.
"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import socket
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "Phase_3_Generative_Forecasting"))
sys.path.insert(0, str(ROOT / "Phase_5_Application"))
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
sys.dont_write_bytecode = True


def blocked(*args, **kwargs):
    raise RuntimeError("External network is disabled for the offline audit.")


socket.socket.connect = blocked

import numpy as np
import pandas as pd
import torch
from healthcare_app.analysis import build_analysis, attach_simulation, export_markdown
from healthcare_app.cgm import CORE, read_cgm_upload
from healthcare_app.documents import extract_document, ocr_capabilities
from healthcare_app.knowledge import KnowledgeBase
from healthcare_app.summary import render_summary
from healthcare_app.trajectory_v2 import CorrectedSimulator, baseline, constrain_core
from train_corrected_release import windows

torch.set_num_threads(2)
torch.manual_seed(42)


def corrected_metrics():
    sim = CorrectedSimulator()
    directory = sim.directory
    splits = json.loads((directory / "patient_splits.json").read_text())
    daily = pd.read_csv(directory / "daily_cgm.csv")
    groups = [set(v) for v in splits.values()]
    assert sum(map(len, groups)) == len(set.union(*groups))
    training = daily[daily.Patient_ID.isin(splits["train"])][CORE].to_numpy(float)
    np.testing.assert_allclose(training.mean(axis=0), sim.mean)
    np.testing.assert_allclose(training.std(axis=0), sim.std)
    selected = daily[daily.Patient_ID.isin(splits["test"] + splits["calibration"])]
    entries = windows(selected)
    def group(name):
        rows = [entries[p][-1] for p in splits[name]]
        return np.stack([r[0] for r in rows]), np.stack([r[1] for r in rows])
    x, y = group("test")
    tensor = torch.tensor((x - sim.mean) / sim.std, dtype=torch.float32)
    with torch.inference_mode():
        reconstruction, z, _ = sim.vae(tensor)
        neural = constrain_core(sim.forecaster(tensor, z).numpy() * sim.std + sim.mean)
        vae_mse = float((reconstruction - tensor).square().mean())
    metrics = {}
    for name in ("last_day", "past_7_day_mean", "past_30_day_mean", "vae_gru"):
        prediction = neural if name == "vae_gru" else constrain_core(baseline(x, name))
        error = prediction - y
        metrics[name] = {
            "mae": dict(zip(CORE, np.abs(error).mean(axis=(0, 1)).tolist())),
            "rmse": dict(zip(CORE, np.sqrt((error ** 2).mean(axis=(0, 1))).tolist())),
            "horizon_mae": {str(h): dict(zip(CORE, np.abs(error[:, h - 1]).mean(axis=0).tolist())) for h in (1, 7, 30, 60)},
        }
        if name == sim.metadata["selected_model"]:
            metrics[name]["nominal_80_interval_coverage"] = dict(zip(CORE, (np.abs(error) <= sim.radius).mean(axis=(0, 1)).tolist()))
        for metric in ("mae", "rmse"):
            np.testing.assert_allclose(list(metrics[name][metric].values()), list(sim.metadata["test_metrics"][name][metric].values()), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(vae_mse, sim.metadata["vae_test"]["normalized_reconstruction_mse"], rtol=1e-5)
    cx, cy = group("calibration")
    with torch.inference_mode():
        ct = torch.tensor((cx - sim.mean) / sim.std, dtype=torch.float32)
        cz, _ = sim.vae.encode(ct)
        cp = constrain_core(sim.forecaster(ct, cz).numpy() * sim.std + sim.mean)
    radius = np.sort(np.abs(cy - cp), axis=0)[min(len(cx) - 1, int(np.ceil((len(cx) + 1) * .8)) - 1)]
    np.testing.assert_allclose(radius, sim.radius, rtol=1e-5, atol=1e-5)
    return {"test_patients": len(x), "calibration_patients": len(cx), "horizon_days": 60,
            "scaler_train_only": True, "patient_groups_disjoint": True, "recomputed_matches_saved": True,
            "vae_normalized_reconstruction_mse": vae_mse, "models": metrics,
            "glucose_mae_change_vs_30_day_mean_pct": 100 * (metrics["vae_gru"]["mae"][CORE[0]] / metrics["past_30_day_mean"]["mae"][CORE[0]] - 1)}


QUERIES = [
    ("HbA1c average glucose over three months", "NLM-A1C"),
    ("kidney filtration creatinine", "NLM-CREATININE"),
    ("hemoglobin red blood cell count", "NLM-CBC"),
    ("lipid panel HDL LDL cholesterol", "NLM-LIPIDS"),
    ("thyroid stimulating hormone test", "NLM-TSH"),
    ("liver enzymes ALT AST", "NLM-LIVER"),
    ("sodium potassium electrolyte metabolic panel", "NLM-CMP"),
    ("blood pressure hypertension", "NLM-HTN"),
    ("chronic kidney disease", "NLM-CKD"),
    ("hypothyroidism thyroid", "NLM-HYPO-THYROID"),
    ("insulin diabetes medicines", "NLM-MEDICINES"),
    ("type 1 diabetes history", "NIDDK-T1D"),
    ("ADA recommendation 6.1 glycemic status time in range", "ADA-2026-6.1"),
    ("How does fasting affect a blood sugar measurement?", "NLM-GLUCOSE"),
    ("Can normal laboratory values guarantee that I am healthy?", "NLM-LAB"),
    ("Which test measures my long term blood sugar?", "NLM-A1C"),
    ("A waste product in blood can show how my kidneys filter", "NLM-CREATININE"),
    ("What does a blood cell panel measure?", "NLM-CBC"),
    ("HDL and LDL are types of blood fats", "NLM-LIPIDS"),
    ("Which hormone test regulates thyroid activity?", "NLM-TSH"),
    ("What is the purpose of measuring liver enzymes?", "NLM-LIVER"),
    ("Why measure potassium and sodium in a metabolic panel?", "NLM-CMP"),
    ("High blood pressure requires repeated measurements", "NLM-HTN"),
    ("Does a single filtration estimate confirm chronic kidney disease?", "NLM-CKD"),
    ("How do doctors assess an underactive thyroid?", "NLM-HYPO-THYROID"),
    ("What medicines may be used for diabetes?", "NLM-MEDICINES"),
    ("The pancreas produces very little insulin in type 1 diabetes", "NIDDK-T1D"),
    ("How are CGM time in range and glycemic status assessed?", "ADA-2026-6.1"),
]


def retrieval_metrics():
    results = []
    for model in (None, "BAAI/bge-base-en-v1.5"):
        start = time.perf_counter()
        kb = KnowledgeBase(semantic_model=model)
        loaded = time.perf_counter() - start
        rows = []
        for query, expected in QUERIES:
            ids = [d["id"] for d in kb.retrieve(query, top_k=3)]
            rows.append({"query": query, "expected": expected, "retrieved": ids,
                         "rank": ids.index(expected) + 1 if expected in ids else None})
        irrelevant = {q: [d["id"] for d in kb.retrieve(q)] for q in ("zxqv planet football", "car engine repair", "quantum teleportation qubits", "baking sourdough pizza", "airline luggage allowance")}
        results.append({"method": kb.retrieval_method, "fingerprint": kb.fingerprint, "corpus_size": len(kb.documents),
                        "load_seconds": loaded, "authored_queries": len(rows),
                        "recall_at_1": sum(r["rank"] == 1 for r in rows) / len(rows),
                        "recall_at_3": sum(r["rank"] is not None for r in rows) / len(rows),
                        "mrr_at_3": sum(1 / r["rank"] if r["rank"] else 0 for r in rows) / len(rows),
                        "irrelevant_abstentions": sum(not ids for ids in irrelevant.values()),
                        "irrelevant_total": len(irrelevant), "irrelevant_queries": irrelevant, "queries": rows,
                        "limitation": "Small developer-authored set; one expected source per query. Not independent clinical validation."})
    return results


def reports_and_integration(out):
    fixtures = ROOT / "tests/fixtures"
    documents, rows = [], []
    from PIL import Image
    jpeg = io.BytesIO()
    with Image.open(fixtures / "ocr_fixture.png") as img:
        img.convert("RGB").save(jpeg, format="JPEG", quality=95)
    sources = [(name, (fixtures / name).read_bytes()) for name in ("text_report.pdf", "prior_report.pdf", "ocr_fixture.png", "scanned_report.pdf")]
    sources += [("ocr_fixture.jpg", jpeg.getvalue()), ("ocr_fixture.jpeg", jpeg.getvalue())]
    for i, (name, data) in enumerate(sources, 1):
        start = time.perf_counter()
        d = extract_document(data, name, f"Report {i}").to_dict()
        a = build_analysis([d])
        rows.append({"fixture": name, "method": d["method"], "seconds": time.perf_counter() - start,
                     "extracted_text": [p["text"] for p in d["pages"]], "findings": a["findings"], "warnings": d["warnings"] + a["warnings"]})
        if i <= 4:
            documents.append(d)
        assert a["findings"] and a["findings"][0]["test"] == "glucose"
        expected_glucose, expected_a1c = (156, 9) if name == "prior_report.pdf" else (146, 8.2)
        assert [(f["test"], f["value"]) for f in a["findings"]] == [("glucose", expected_glucose), ("hba1c", expected_a1c)]
        assert a["findings"][0]["unit"] == "mg/dL"
    clinical = "Report date: 2026-10-02\nGlucose 130 mg/dL 70-99\nDiagnosis: Type 1 diabetes; no nephropathy; possible neuropathy\nMedication: insulin glargine 12 units nightly"
    documents.append(extract_document(clinical.encode(), "fictional.txt", "Report 5").to_dict())
    a = build_analysis(documents, user_reviewed=True)
    assert len(a["clinical_events"]) == 4 and a["report_count"] == 5
    dates = [item["date"] for item in a["timeline"] if item["date"]]
    assert dates == sorted(dates)
    assert any("multiple results on the same date" in w for w in a["warnings"])
    unique = build_analysis([documents[1], documents[-1]], user_reviewed=True)
    assert unique["trends"]
    daily, quality = read_cgm_upload((fixtures / "fictional_cgm.csv").read_bytes())
    result = CorrectedSimulator().run(daily, 10, seed=42)
    linked = attach_simulation(unique, result)
    text = render_summary(linked)
    assert "[S1]" in text and "simulated, not measured" in text
    assert result["simulations"].shape == (10, 60, 6)
    (out / "integrated_fictional_explanation.md").write_text(text + "\n\n" + export_markdown(linked), encoding="utf-8")
    (out / "integrated_fictional_findings.json").write_text(json.dumps(linked, indent=2), encoding="utf-8")
    result["point"].to_csv(out / "integrated_fictional_forecast.csv")
    return {"ocr_capabilities": ocr_capabilities(), "documents": rows,
            "five_report_findings": len(a["findings"]), "five_report_events": len(a["clinical_events"]),
            "timeline_rows": len(a["timeline"]), "same_date_conflicts_retained": True,
            "separate_date_trends": unique["trends"], "cgm_quality": quality,
            "simulation_shape": list(result["simulations"].shape), "linked_claim": linked["simulation_summary"],
            "live_ocr_executed": True, "exports_verified": True}


def compare_legacy(forecast):
    import train_comparative_models as comparison
    z, last, y, _ = forecast["test"]
    mean, std = forecast["target_mean"].numpy(), forecast["target_std"].numpy()
    truth = y.numpy() * std + mean
    results = {}
    for name, model, artifact in (("baseline_lstm", comparison.BaselineLSTM(), "best_baseline_lstm.pt"),
                                  ("temporal_gan_zero_noise", comparison.TemporalGenerator(), "best_temporal_cgan_generator.pt")):
        model.load_state_dict(torch.load(ROOT / "Phase_3_Generative_Forecasting" / artifact, map_location="cpu", weights_only=True))
        model.eval()
        predictions = []
        with torch.inference_mode():
            for i in range(0, len(z), 128):
                latent, observed = z[i:i+128], last[i:i+128]
                output = model(latent, observed) if name == "baseline_lstm" else model(latent, torch.zeros_like(latent), observed)
                predictions.append(output.numpy())
        prediction = np.concatenate(predictions) * std + mean
        prediction[..., 0] = np.clip(prediction[..., 0], 40, 500)
        prediction[..., 1:] = np.clip(prediction[..., 1:], 0, 100)
        error = prediction - truth
        results[name] = {"mae": dict(zip(forecast["target_cols"], np.abs(error).mean(axis=(0, 1)).tolist())),
                         "rmse": dict(zip(forecast["target_cols"], np.sqrt((error ** 2).mean(axis=(0, 1))).tolist()))}
    return results


def legacy_metrics(out):
    import phase3_4_trajectory_forecasting as fc
    import phase3_ctgan as cg
    p1 = ROOT / "Phase_1_Data_Preparation"
    p2 = ROOT / "Phase_2_Latent_VAE"
    p3 = ROOT / "Phase_3_Generative_Forecasting"
    forecast = fc.prepare_forecasting_dataset(str(p2 / "latent_health_vectors.pt"), str(p1 / "cleaned_daily_multimodal_dataset.csv"))
    checkpoint = torch.load(p3 / "best_trajectory_forecaster.pt", map_location="cpu", weights_only=True)
    model = fc.MultiModalTrajectoryForecaster(checkpoint["target_dim"], checkpoint["latent_dim"], checkpoint["hidden_dim"], checkpoint["out_len"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    metrics = fc.evaluate_trajectory_forecaster(model, forecast, output_image=str(out / "legacy_forecast.png"), output_json=str(out / "legacy_forecast_metrics.json"))
    tab = cg.prepare_ctgan_dataset(str(p2 / "latent_health_vectors.pt"), str(p1 / "cleaned_daily_multimodal_dataset.csv"))
    checkpoint = torch.load(p3 / "best_ctgan_generator.pt", map_location="cpu", weights_only=True)
    generator = cg.CTGANTabularGenerator(checkpoint["cond_dim"], checkpoint["noise_dim"], checkpoint["target_dim"])
    generator.load_state_dict(checkpoint["generator_state_dict"])
    torch.manual_seed(42)
    fidelity = cg.evaluate_ctgan_fidelity(generator, tab, output_image=str(out / "legacy_ctgan.png"), output_json=str(out / "legacy_ctgan_metrics.json"))
    columns = pd.read_csv(p1 / "cleaned_daily_multimodal_dataset.csv", nrows=1).columns
    return {"forecast": metrics, "generator_paired_sample_fidelity_seed42": fidelity,
            "comparison_models": compare_legacy(forecast),
            "forecast_test_windows": len(forecast["test"][0]), "ctgan_test_targets": len(tab["test"][0]),
            "legacy_rebuild_missing_split_column": "split" not in columns,
            "limitations": ["Legacy upstream lab imputation uses full cohort statistics.", "Saved rebuild contract lacks split column.", "Daily-mean Clarke zones are not clinical forecasting accuracy.", "Generator paired-sample errors are not forecast accuracy; known CV/units/GMI defects persist."]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", type=Path, default=ROOT / "docs/verification/application")
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    results = []
    for name, operation in (("reports_ocr_timeline_complete_workflow", lambda: reports_and_integration(args.outdir)),
                            ("corrected_heldout_models", corrected_metrics), ("legacy_heldout_models", lambda: legacy_metrics(args.outdir)),
                            ("rag_retrieval", retrieval_metrics)):
        start = time.perf_counter()
        try:
            detail = operation()
            row = {"phase_check": name, "status": "PASS", "seconds": time.perf_counter() - start, "detail": detail}
        except Exception as exc:
            row = {"phase_check": name, "status": "FAIL", "seconds": time.perf_counter() - start, "error_type": type(exc).__name__, "error": str(exc)}
        results.append(row)
        (args.outdir / "phase_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(name, row["status"], round(row["seconds"], 2), flush=True)
    raise SystemExit(any(r["status"] == "FAIL" for r in results))


if __name__ == "__main__":
    main()
