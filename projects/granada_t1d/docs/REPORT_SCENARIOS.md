# Report-only seven-day research scenarios

## User experience

Send a readable, dated report with an exact HbA1c result in percent. Without CGM,
ClinicaGen now produces the three-card layout, seven-day scenario graph, simulated
low/in-range/high bar, two short observations and expandable sources. The HbA1c
card comes from the PDF; the other two cards explicitly say **simulated**. The
graph has no fabricated measured-history segment. Dates begin the day after the
report's latest HbA1c date, which may be earlier than the upload date.

Multiple scenarios are the main visual. Three coloured paths are actual complete
samples from the generated ensemble, selected at the nearest 20th, 50th and 80th
percentile ranks of their seven-day mean glucose. This illustrates lower, middle
and higher weekly averages without stitching together daily quantiles or showing
only extremes. The ranks are display choices, not individual outcome probabilities.
Hovering a path point shows its own daily average and low/in-range/high fractions,
plus the unchanged overall daily calibration bounds. The dotted grey centre and
pale 80% marginal daily interval remain summaries, separate from the example paths.
Cards and the range bar use the same central summary as before; they do not switch
silently to one selected path. Reported/Measured/Simulated badges show provenance.
The measured-CGM route uses the same three-path display after its recorded history.

Supplying valid CGM switches to the existing measured-history route. Its average,
range percentages, coverage and history segment are calculated from actual
uploaded bins. The original CGM models and releases are retained.

## What the new model does

The new isolated release is `Phase_5_Application/models/report/report_001`.
Input is HbA1c percent only. The dataset paper documents percent as the HbA1c unit
in [Table 5](https://pmc.ncbi.nlm.nih.gov/articles/PMC10733323/). Fasting glucose,
age, sex, medications and other lab results are not secretly imputed or used as
conditioning variables by this release.

The training script pairs each unambiguous HbA1c reception date with the following
seven consecutive covered CGM days. Same-day conflicting HbA1c records are excluded.
Each target day has four metrics: average glucose, time in range, time below range
and CV. The saved CGM daily aggregates supply those targets, not their future
values as inference inputs.

A train-fitted ridge curve captures the broad relationship with HbA1c. A small
conditional GAN generates seven-day residual patterns around it from HbA1c and
random noise. A comparator samples and recenters matched training residuals with
small noise. Both candidates undergo the same bounded moment construction. This
checks compatibility of daily summaries with a glucose distribution; it does not
establish physiological ordering or model treatment effects.

This is an additional route in the project's generation stage. It does not call
the CGM VAE or forecaster using fabricated input history. Those models remain in
the existing measured-CGM route. The five-phase project is retained.

## Training and evaluation

The existing patient IDs retain their original train/validation/calibration/test
assignment. Training uses 366 lab episodes from 161 patients, with patient-balanced
sampling. Validation, calibration and test each use the latest eligible episode
per patient: 44, 30 and 35 patients respectively. Fourteen conflicting lab rows
are excluded. Target scaling and conditional ridge fitting use training data only.

The GAN trains for 120 epochs. Validation selects the checkpoint and sampler;
test performance does not select either. The model uses at least eight distinct
training patients within one HbA1c percentage point and stays within the observed
training range. Sparse support, missing dates, ambiguous results, comparator-only
values and unsupported HbA1c units withhold scenarios while retaining report facts.

| Distribution energy score (lower is better) | GAN | Matched residual baseline |
|---|---:|---:|
| Validation, 44 patients | 3.47439 | 3.47574 |
| Test, 35 patients | 3.15296 | 3.11527 |

The GAN is selected by its slightly lower validation score. The baseline has the
better test distribution score. This near tie and reversal do not support a claim
of GAN superiority or established novelty.

The serving centre uses 100 generated paths with fixed seed 42 and is projected
to compatible daily moments. Separate calibration patients determine nominal 80%
marginal intervals around that exact centre. Changing the returned sensitivity
sample count/seed does not change the calibrated displayed centre.

Independent checks on the 35 test patients find:

- Daily average glucose MAE: **22.32 mg/dL**.
- Time-in-range MAE: **15.50 percentage points**.
- Glucose marginal interval coverage: **84.90%**.
- Mean glucose interval width: **83.01 mg/dL**.
- **24,500** sampled daily states checked; zero moment-consistency violations.

These are results from one small held-out Granada cohort. They are not external,
prospective or individual clinical validation, whole-path coverage guarantees,
or evidence for changing medication, diet or exercise. Laboratory reception dates
also do not specify when results became available to the patient.

## Verification and reproduction

```powershell
python -B -m pytest tests -q
python -B scripts/verify_report_scenarios.py
```

To train a separate candidate without replacing this release:

```powershell
python -B Phase_5_Application/train_report_scenarios.py --epochs 120 --output outputs/report_candidate
```

Serving verifies SHA-256 hashes and uses restricted tensor loading. The independent
verification script reconstructs training residuals from the raw lab file and saved
CGM aggregates, checks unchanged source hashes and patient splits, recomputes the
calibration radii and measures serving-mode test results. Evidence is saved in
`docs/verification/report_scenario_metrics.json`.

The PDF integration test builds a text PDF with the same 12 laboratory values as
the fictional sample (HbA1c 8.1%, fasting glucose 162 mg/dL, report 2026-10-16).
It verifies automatic report-only charts, generated labels, two observations,
sources, no preview/checkbox steps, and switching to measured CGM when supplied.
`verification/visual_checks.json` records the actual Streamlit test output. Live browser
verification remains unavailable while local browser use is disabled.
