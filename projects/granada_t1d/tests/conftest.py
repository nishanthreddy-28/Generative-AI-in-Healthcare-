"""No paid/external network calls in the test suite."""
import os
from pathlib import Path
import socket
import sys
import tempfile
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(1, str(ROOT))
TEMP = ROOT / ".runtime" / "test_temp"
TEMP.mkdir(parents=True, exist_ok=True)
tempfile.tempdir = str(TEMP)
os.environ["TEMP"] = str(TEMP)
os.environ["TMP"] = str(TEMP)
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True


@pytest.fixture(autouse=True)
def no_external_network(monkeypatch):
    def blocked(*args, **kwargs):
        raise AssertionError("External network access is forbidden in automated tests.")
    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("APP_USE_LOCAL_CREDENTIALS", "0")
    monkeypatch.delenv("APP_ACCESS_TOKEN", raising=False)
    monkeypatch.delenv("APP_PUBLIC_DEPLOYMENT", raising=False)


@pytest.fixture(scope="session")
def local_cohort_example():
    """Select an eligible record from local research data at test time."""
    import pandas as pd
    from healthcare_app.model_inputs import model_schema, validate_daily_frame
    from healthcare_app.research import latest_contiguous_window

    path = ROOT / "Phase_1_Data_Preparation" / "cleaned_daily_multimodal_dataset.csv"
    data = pd.read_csv(path)
    columns = ["date", *model_schema()["input_cols"]]
    for patient_id, history in data.groupby("Patient_ID"):
        try:
            window = latest_contiguous_window(history)
            validate_daily_frame(window[columns])
        except ValueError:
            continue
        return patient_id, window[columns].copy()
    pytest.fail("The local cohort contains no compatible 30-day window.")


@pytest.fixture
def cohort_patient_id(local_cohort_example):
    return local_cohort_example[0]


@pytest.fixture
def cohort_upload_frame(local_cohort_example):
    return local_cohort_example[1].copy()
