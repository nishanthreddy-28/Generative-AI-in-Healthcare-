# Run and configuration

## Local application

From the project root, using the installed Python environment:

```powershell
python -m streamlit run app.py
```

Open http://127.0.0.1:8501. Use **+** to attach reports or a measured CGM CSV and
send. The root launcher opens `Phase_5_Application/app.py`. The current chat
processes valid uploads automatically; preview and checkbox flows exist only
in retained earlier workspaces.

Dependency lists are in `requirements/app.txt`, `requirements/dev.txt` and
`requirements/research.txt`. Research inference needs PyTorch.

## Local research assets

Restore complete versioned bundles from your local project copy, including each
model's manifest and calibration files:

| Local path | Use |
|---|---|
| `Phase_5_Application/models/report/report_001/` | Single-report scenarios |
| `Phase_5_Application/models/cgm/clinicagen_001/` | Current CGM forecast |
| `Phase_5_Application/models/cgm/release_001/` | Earlier CGM release used by legacy verification |
| `Phase_1_Data_Preparation/raw_data/` | Granada CSVs for training and dataset-based verification |

The original research phases also use local generated CSVs, tensors, checkpoints,
and a retrieval index in their respective phase folders. The repository keeps
these data and model assets local. The complete regression suite expects the
local artifacts in addition to the application, development, and research
dependencies.

## Inputs and simulation

- Reports: PDF, supported images and UTF-8 text. At most five files, 10 MB each
  and 20 MB per batch. PDF extraction is bounded to 20 pages. Unrelated or
  unreadable documents receive an error without replacing valid prior context.
- Report scenarios: an exact dated HbA1c value in percent, with sufficient
  support in the Granada training data. Other lab values are not conditioning
  inputs. The generator produces seven-day scenarios without inventing measured
  history or running the history-based VAE.
- CGM: CSV columns `timestamp,glucose_mg_dl`, ISO timestamps and measured mg/dL.
  The route needs 30 consecutive days with at least 64 occupied 15-minute bins
  per day. Missing readings are not interpolated into observations.

One chat treats uploads as one person's records. Dates follow the latest usable
report result or selected measured window; they do not automatically follow the
upload date. Automatic extraction is not human review.

## Local OCR and retrieval

Windows OCR uses installed Windows OCR/PDF facilities through the bundled
PowerShell helper. Linux OCR requires `tesseract` and `pdftoppm`. OCR accuracy
depends on readable source documents and installed language support.

Retrieval defaults to word/character TF-IDF plus BM25 over 19 sourced passages.
To use already installed offline BGE weights:

```powershell
$env:APP_SEMANTIC_MODEL = 'BAAI/bge-base-en-v1.5'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
python -m streamlit run app.py
```

The loader pins a reviewed revision, uses local files and rejects arbitrary
model code. Missing optional resources fall back to lexical retrieval.

## Verification

```powershell
python -B -m pytest tests -q --junitxml=docs/verification/latest_tests.xml
python -B scripts/verify_report_scenarios.py
python -B scripts/verify_clinicagen.py
```

`python -B scripts/verify_application.py` additionally exercises fictional OCR
fixtures and broader retained models. It writes technical results under
`docs/verification/application`. `scripts/verify_scenario_visuals.py` checks the
current Streamlit response and numerical chart data. No current verification
command needs the removed historical evidence directories.

The optional `verify_groq_live.py` script asks for a key and makes provider calls;
it is separate from the offline test suite and was not run during cleanup.
Main-chat explanations are local. Earlier provider controls remain in
`Phase_5_Application/legacy_workspaces.py` and require explicit key/consent.
Private saved credentials remain in their existing ignored local file.

## Public deployment boundary

Public mode uses `APP_PUBLIC_DEPLOYMENT=1`, requires `APP_ACCESS_TOKEN`, disables
saved local credentials and defaults research simulations off. A shared token is
basic access gating, not production identity/access management. Keep the service
local unless a separate deployment review is completed.

The Dockerfile is retained, but a clean build, Linux OCR and public deployment
have not been verified here. Models remain experimental research artifacts;
internal test success is not clinical validation. See [the implementation](CLINICAGEN_IMPLEMENTATION.md),
[report model](REPORT_SCENARIOS.md) and [CGM model card](CGM_MODEL_CARD.md).
