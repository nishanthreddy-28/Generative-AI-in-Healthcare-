"""A corrected multi-report review must survive a linked CGM round trip."""
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from conftest import ROOT
from healthcare_app.documents import extract_document


def button(app, name):
    return next(b for b in app.button if b.label == name)


def test_corrected_reports_review_and_linked_simulation_survive_navigation():
    app = AppTest.from_file(str(ROOT / "Phase_5_Application" / "legacy_workspaces.py"), default_timeout=60).run()
    texts = ["Report date: 2026-09-01\nGlucose 156 mg/dL 70-99\nHbA1c 9.0 % 4-6",
             "Report date: 2026-10-01\nGlucose 146 mg/dL 70-99\nHbA1c 8.2 0/0 4-6"]
    app.session_state.report_documents = [extract_document(t.encode(), "fictional.txt", f"Report {i+1}").to_dict() for i, t in enumerate(texts)]
    app.run()
    editors = [a for a in app.text_area if a.label.startswith("Page 1")]
    editors[1].set_value(texts[1].replace("0/0", "%")).run()
    next(c for c in app.checkbox if c.label.startswith("I checked")).check().run()
    next(c for c in app.checkbox if c.label == "All reports belong to the same patient.").check().run()
    button(app, "Explain reviewed findings").click().run()
    original_fingerprint = app.session_state.analysis["fingerprint"]
    button(app, "Check my history for glucose simulation").click().run()
    times = pd.date_range("2026-09-01", periods=30 * 96, freq="15min")
    cgm = pd.DataFrame({"timestamp": times.strftime("%Y-%m-%d %H:%M:%S"), "glucose_mg_dl": 150 + 30 * np.sin(np.arange(len(times)) / 8)})
    app.text_area(key="simulation_cgm_pasted").set_value(cgm.to_csv(index=False))
    button(app, "Validate measured CGM").click().run()
    next(c for c in app.checkbox if c.label.startswith("These are reviewed")).check().run()
    next(c for c in app.checkbox if c.label.startswith("This CGM history")).check().run()
    app.slider(key="simulation_v2_count").set_value(30).run()
    button(app, "Run corrected glucose simulation").click().run()
    assert not app.exception and app.session_state.simulation_v2_result["simulations"].shape == (30, 60, 6)
    app.radio(key="workspace").set_value("My medical reports").run()
    assert not app.exception
    assert [a for a in app.text_area if a.label.startswith("Page 1")][1].value == texts[1].replace("0/0", "%")
    assert app.session_state.analysis["fingerprint"] == original_fingerprint
    assert next(c for c in app.checkbox if c.label.startswith("I checked")).value
    assert next(c for c in app.checkbox if c.label == "All reports belong to the same patient.").value
    assert any("[S1]" in m.value and "simulated, not measured" in m.value for m in app.markdown)
    # Returning to the CGM screen also preserves the selected count and result.
    app.radio(key="workspace").set_value("My glucose simulation").run()
    assert not app.exception and app.slider(key="simulation_v2_count").value == 30
    app.radio(key="workspace").set_value("My medical reports").run()
    [a for a in app.text_area if a.label.startswith("Page 1")][1].set_value(texts[1].replace("0/0", "%").replace("146", "140")).run()
    assert button(app, "Explain reviewed findings").disabled
    assert not app.tabs  # old report and linked claims are hidden until re-reviewed
    button(app, "Clear reports and API key").click().run()
    for key in ("report_transcriptions", "report_review_ack", "simulation_v2_selected_count", "simulation_v2_result"):
        assert key not in app.session_state
