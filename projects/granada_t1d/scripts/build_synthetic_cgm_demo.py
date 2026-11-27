"""Create Maya Rao's fictional 30-day CGM upload and verify the demo route."""
from pathlib import Path
from datetime import date, timedelta
import json
import shutil
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from healthcare_app.cgm import read_cgm_upload
from healthcare_app.trajectory_v2 import CorrectedSimulator


def build_readings():
    rng = np.random.default_rng(20261118)
    timestamps = pd.date_range("2026-10-20", periods=30 * 96, freq="15min")
    hours = np.arange(len(timestamps)) / 4
    glucose = np.full(len(timestamps), 140.0)
    daily_offsets = rng.normal(0, 11, 32)
    glucose += np.interp(hours / 24, np.arange(-1, 31), daily_offsets)
    glucose += 9 * np.sin(2 * np.pi * (hours - 4) / 24)

    # Extend events beyond the window so its boundaries are ordinary trace points.
    for day in range(-1, 31):
        weekend = (date(2026, 10, 20) + timedelta(days=day)).weekday() >= 5
        for meal_hour, amplitude in ((8, 65), (13.5, 88), (20, 95)):
            onset = day * 24 + meal_hour + rng.normal(0.35 if weekend else 0, 0.45)
            elapsed = hours - onset
            positive = np.maximum(elapsed, 0)
            rise_time = rng.uniform(0.55, 1.05)
            response = (positive / rise_time) * np.exp(1 - positive / rise_time)
            response[elapsed < 0] = 0
            glucose += amplitude * rng.uniform(0.6, 1.4) * response
            # Some excursions have a gradual return below the usual baseline.
            if rng.random() < 0.4:
                glucose -= rng.uniform(18, 40) * np.exp(-0.5 * ((hours - onset - 3.6) / 0.9) ** 2)
        glucose += rng.uniform(7, 21) * np.exp(-0.5 * ((hours - day * 24 - 6.2) / 1.0) ** 2)

    # Smooth latent variation and modest sensor noise avoid identical daily curves.
    variation = np.zeros(len(hours))
    for index in range(1, len(hours)):
        variation[index] = 0.91 * variation[index - 1] + rng.normal(0, 4)
    glucose += variation + rng.normal(0, 1.6, len(hours))
    for day, hour, depth, width in ((3, 3.1, 60, .85), (8, 17.5, 45, 1.0),
                                     (15, 4.0, 60, .8), (22, 18.0, 52, 1.1),
                                     (27, 2.6, 55, .75)):
        glucose -= depth * np.exp(-.5 * ((hours - day * 24 - hour) / width) ** 2)

    keep = np.ones(len(hours), dtype=bool)
    # Short fictional sensor gaps, while preserving every qualifying calendar day.
    for day, first_bin, length in ((2, 43, 3), (6, 76, 5), (11, 18, 4),
                                   (17, 55, 6), (23, 36, 4), (28, 82, 3)):
        keep[day * 96 + first_bin:day * 96 + first_bin + length] = False
    return pd.DataFrame({
        "timestamp": timestamps[keep].strftime("%Y-%m-%d %H:%M:%S"),
        "glucose_mg_dl": np.round(glucose[keep], 1),
    })


def main():
    readings = build_readings()
    payload = readings.to_csv(index=False).encode("utf-8")
    daily, quality = read_cgm_upload(payload)
    result = CorrectedSimulator().run(daily, n_paths=100, seed=42)
    assert len(daily) == 30 and daily.readings_count.min() >= 64
    assert not readings.timestamp.duplicated().any()
    assert result["point"].shape == (60, 6)
    assert np.isfinite(result["point"].to_numpy()).all()

    output = ROOT / "demo_inputs"
    target = output / "Maya_Rao_Synthetic_CGM_30_Days.csv"
    archive = ROOT / ".runtime" / "synthetic_cgm_demo"
    archive.mkdir(parents=True, exist_ok=True)
    backup = archive / "Maya_Rao_Previous_CGM.csv"
    if target.exists() and not backup.exists():
        shutil.copy2(target, backup)
    target.write_bytes(payload)

    values = readings.glucose_mg_dl
    summary = {
        "fictional_patient": "Maya Rao",
        "provenance": "Entirely synthetic software demonstration data",
        "start": readings.timestamp.iloc[0],
        "end": readings.timestamp.iloc[-1],
        "readings": len(readings),
        "sensor_coverage_percent": round(100 * len(readings) / (30 * 96), 2),
        "mean_glucose_mg_dl": round(values.mean(), 1),
        "coefficient_of_variation_percent": round(100 * values.std() / values.mean(), 1),
        "time_in_70_180_percent": round(100 * values.between(70, 180).mean(), 1),
        "time_below_70_percent": round(100 * values.lt(70).mean(), 1),
        "time_above_180_percent": round(100 * values.gt(180).mean(), 1),
        "range_mg_dl": [float(values.min()), float(values.max())],
        "qualifying_days": len(daily),
        "minimum_daily_readings": int(daily.readings_count.min()),
        "forecast_route_verified": True,
        "quality": quality,
    }
    lines = [
        "MAYA RAO - SYNTHETIC CGM DEMO",
        "All readings are generated for a fictional patient.",
        "Period: 20 October to 18 November 2026 (30 consecutive days).",
        "Nominal sample interval: 15 minutes, with six short sensor gaps.",
        "Dates match the existing fictional report dated 18 November 2026.",
        "The report's HbA1c remains a separate invented lab result.",
        "",
        f"Readings: {len(readings):,} of 2,880 scheduled samples",
        f"Coverage: {summary['sensor_coverage_percent']}%",
        f"Mean glucose: {summary['mean_glucose_mg_dl']} mg/dL",
        f"Coefficient of variation: {summary['coefficient_of_variation_percent']}%",
        f"Time 70-180 mg/dL: {summary['time_in_70_180_percent']}%",
        f"Time below 70 mg/dL: {summary['time_below_70_percent']}%",
        f"Time above 180 mg/dL: {summary['time_above_180_percent']}%",
        "",
        "Upload Maya_Rao_Synthetic_CGM_30_Days.csv in a chat to demonstrate the CGM route.",
        "The CSV contains only timestamp and glucose_mg_dl, as required by the app.",
        "All 30 days pass the app's coverage check. The saved forecasting release also runs successfully.",
        "Use the file as synthetic demonstration data and describe the resulting forecast accordingly.",
    ]
    (output / "Maya_Rao_Synthetic_CGM_Notes.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (archive / "validation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
