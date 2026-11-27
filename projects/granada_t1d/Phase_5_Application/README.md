# Phase 5: Integrated application

The current ClinicaGen chat, retained advanced workspaces, CLI and model-training
entry points live here. Shared backend modules are in `../src/healthcare_app`.

| Item | Purpose |
|---|---|
| `app.py` | Current upload/chat interface with multiple seven-day scenarios |
| `legacy_workspaces.py` | Retained earlier report and research interfaces |
| `end_to_end_pipeline.py` | Report and research command-line workflows |
| `train_corrected_release.py` | CGM preparation, training, baselines and calibration |
| `train_clinicagen_generator.py` | Separate CGM-conditioned GAN comparison |
| `train_report_scenarios.py` | HbA1c-conditioned seven-day report generator |
| `models/cgm/clinicagen_001` | Current CGM release |
| `models/cgm/release_001` | Base release used by tests and generator training |
| `models/report/report_001` | Current report-conditioned GAN release |

Run from the project root with `python -m streamlit run app.py`.
See [implementation](../docs/CLINICAGEN_IMPLEMENTATION.md),
[report scenarios](../docs/REPORT_SCENARIOS.md),
[CGM model card](../docs/CGM_MODEL_CARD.md) and
[run instructions](../docs/RUN_AND_DEPLOY.md).
