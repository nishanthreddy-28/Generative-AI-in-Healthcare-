"""Report-only scenario serving, provenance, exact PDF path and patient holdouts."""
import json
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from healthcare_app.analysis import build_analysis
from healthcare_app.chat_uploads import prepare_uploads
from healthcare_app.chat_intake import analyze_upload
from healthcare_app.documents import extract_document
from healthcare_app.knowledge import KnowledgeBase
from healthcare_app.report_scenarios import ReportScenarioSimulator, report_condition, draw_paths, center_paths
from healthcare_app.glucose_summary import simulated_summary
from healthcare_app.patient_context import build_context
from healthcare_app.cgm_feasibility import central_validity
from healthcare_app.charts import report_scenario_chart, range_bar
from test_clinicagen import start, stage, measured, button, ROOT
from test_reports import pdf_bytes

REPORT = '''SYNTHETIC SAMPLE | SOFTWARE TESTING ONLY
Patient: Rohan Sample (fictional)
Report date: 2026-10-16
Diagnosis: Type 1 diabetes
Medication: insulin glargine; insulin lispro
HbA1c 8.1 % 4.0-5.6
Fasting glucose 162 mg/dL 70-99
Serum creatinine 0.94 mg/dL 0.70-1.30
eGFR 112 mL/min/1.73m2 >90
Total cholesterol 176 mg/dL 0-199
LDL cholesterol 102 mg/dL 0-99
HDL cholesterol 49 mg/dL 40-100
Triglycerides 126 mg/dL 0-149
Hemoglobin 14.6 g/dL 13-17
TSH 2.1 mIU/L 0.4-4.0
ALT 24 U/L 7-56
Serum potassium 4.3 mmol/L 3.5-5.1'''


def analysis(text=REPORT):
    return analyze_upload(prepare_uploads([{'name': 'report.txt', 'data': text.encode()}]), KnowledgeBase())


@pytest.fixture(scope='module')
def simulator():
    return ReportScenarioSimulator()


def test_same_lab_pdf_produces_full_visual_response_without_cgm_or_clickthroughs():
    app = start()
    stage(app, [{'name': 'fictional_type1_diabetes_report.pdf', 'data': pdf_bytes(REPORT)}])
    assert not app.exception and not app.error
    assert len(app.session_state.cg_analysis['findings']) == 12
    assert app.session_state.cg_context['simulation_mode'] == 'report_scenarios'
    assert app.session_state.cg_context['has_simulation'] and not app.session_state.cg_context['has_measured_history']
    assert {m.label for m in app.metric} == {'Latest HbA1c', 'Average glucose', 'Time in range'}
    cards = [column for column in app.columns if column.metric]
    assert len(cards) == 3
    assert 'data-reported' in cards[0].markdown[0].value
    assert all('data-simulated' in column.markdown[0].value for column in cards[1:])
    assert len(app.get('vega_lite_chart')) == 2
    assert not app.checkbox and not app.tabs and not app.text_area
    assert any(b.label == 'New chat' for b in app.sidebar.button)
    assert len(app.session_state.cg_messages) == 2 and app.session_state.cg_messages[-1]['scenario_mode']
    assert all(e.label == 'Sources used in this answer' for e in app.expander)
    text = ' '.join(m.value for m in list(app.markdown)+list(app.caption))
    assert 'No measured glucose history was supplied' in text
    assert '**Reported:**' in text and '**Simulated:**' in text
    assert '**Measured:**' not in text and 'For a 7-day glucose outlook' not in text
    assert '3 examples from 100 generated paths' in text
    assert 'class="data-badge data-measured"' not in text
    assert '**Possible 7-day glucose scenarios**' in text


def test_validated_report_without_hba1c_gets_values_and_specific_explanation():
    app = start()
    stage(app, [{'name': 'glucose.txt', 'data': b'Report date: 2026-10-16\nGlucose 162 mg/dL 70-99'}])
    assert not app.exception and app.session_state.cg_context['has_reports']
    assert not app.session_state.cg_context['has_simulation'] and not app.get('vega_lite_chart')
    assert any('HbA1c' in item.value for item in app.info)
    assert any(m.value == '162 mg/dL' for m in app.metric)


def test_cgm_upload_replaces_report_scenarios_with_measured_route():
    app = start()
    stage(app, [{'name': 'report.pdf', 'data': pdf_bytes(REPORT)}])
    csv_bytes = measured().to_csv(index=False).encode()
    stage(app, [{'name': 'measured.csv', 'data': csv_bytes}])
    assert not app.exception and app.session_state.cg_context['simulation_mode'] == 'measured_history'
    assert app.session_state.cg_context['has_measured_history'] and app.session_state.cg_report_scenario is None
    assert app.session_state.cg_messages[-2]['attachments'] == [{'name': 'measured.csv', 'data': csv_bytes}]
    assert [item.label for item in app.get('download_button')] == ['Download report.pdf', 'Download measured.csv']
    assert {m.label for m in app.metric} >= {'Average glucose', 'Time in range'}
    cards = [column for column in app.columns if column.metric]
    assert len(cards) == 6  # Original report response remains above the new CGM response.
    assert all('data-simulated' in column.markdown[0].value for column in cards[1:3])
    assert all('data-measured' in column.markdown[0].value for column in cards[4:])
    chart = app.get('vega_lite_chart')[0]
    assert chart


def test_scenario_values_dates_and_ranges_are_generated_and_feasible(simulator):
    a = analysis()
    r = simulator.run(a)
    assert list(r['point'].index.strftime('%Y-%m-%d')) == list(pd.date_range('2026-10-17', periods=7).strftime('%Y-%m-%d'))
    assert r['simulations'].shape == (100, 7, 4) and r['has_measured_history'] is False
    assert central_validity(r['simulations'])['valid'].all()
    assert central_validity(r['point'].to_numpy())['valid'].all()
    summary = simulated_summary(r)
    assert summary['low']+summary['in_range']+summary['high'] == pytest.approx(100)
    context = build_context(a, scenario=r)
    assert not any(f['kind'] == 'measured CGM' for f in context['facts'])
    assert all('simulated' in f['text'].lower() for f in context['facts'] if f['kind'] == 'simulated')
    assert len(report_scenario_chart(r)['data']['values']) == 7
    assert all(v['series'] == 'Simulated' for v in report_scenario_chart(r)['data']['values'])
    json.dumps(report_scenario_chart(r), allow_nan=False)
    assert range_bar(summary, simulated=True)['encoding']['tooltip'][0]['title'].startswith('Simulated')


def test_changing_sample_count_does_not_change_calibrated_center(simulator):
    first, second = simulator.run(analysis()), simulator.run(analysis(), n_paths=20, seed=123)
    np.testing.assert_allclose(first['point'], second['point'])
    np.testing.assert_allclose(first['core_interval_low'], second['core_interval_low'])
    assert first['simulations'].shape != second['simulations'].shape


def test_scenario_cannot_be_attached_to_a_different_report(simulator):
    original = analysis()
    scenario = simulator.run(original)
    changed = analysis(REPORT.replace('8.1 %', '7.4 %'))
    with pytest.raises(ValueError, match='does not match'):
        build_context(changed, scenario=scenario)


@pytest.mark.parametrize('text,match', [
    ('Report date: 2026-10-16\nGlucose 162 mg/dL 70-99', 'HbA1c'),
    ('HbA1c 8.1 % 4-6', 'date'),
    ('Report date: 2026-10-16\nHbA1c 65 mmol/mol 20-42', 'in %'),
    ('Report date: 2026-10-16\nHbA1c >8.1 % 4-6', 'read reliably'),
    ('Report date: 2026-10-16\nHbA1c 8.1 % 4-6\nHbA1c 9.1 % 4-6', 'conflicting'),
    ('Report date: 2026-10-16\nHbA1c 16 % 4-6', 'too little'),
])
def test_unsupported_condition_never_fabricates_scenarios(simulator, text, match):
    with pytest.raises(ValueError, match=match):
        simulator.run(analysis(text))


def test_model_selection_uses_validation_and_patient_splits_remain_disjoint(simulator):
    meta = simulator.metadata
    assert meta['selected_sampler'] == min(meta['validation'], key=lambda name: meta['validation'][name]['energy_score'])
    splits = json.loads((simulator.directory/'patient_splits.json').read_text())
    owners = [p for split in splits.values() for p in split]
    assert len(owners) == len(set(owners))
    assert meta['counts']['train']['patients'] == len(np.unique(simulator.arrays['owner_codes']))
    assert meta['supported_evaluation_counts']['calibration'] >= 15
    assert meta['supported_evaluation_counts']['test'] >= 15


def test_comparator_is_rejected_even_for_a_manually_reviewed_report(simulator):
    document = extract_document(b'Report date: 2026-10-16\nHbA1c >8.1 % 4-6', 'report.txt').to_dict()
    with pytest.raises(ValueError, match='exact'):
        simulator.run(build_analysis([document], user_reviewed=True))


def test_report_model_artifact_tampering_is_rejected(simulator, tmp_path):
    for name in ('release.json', 'generator.pt', 'training_residuals.npz', 'calibration.npz', 'manifest.json'):
        shutil.copyfile(simulator.directory/name, tmp_path/name)
    with (tmp_path/'generator.pt').open('ab') as handle:
        handle.write(b'altered')
    with pytest.raises(ValueError, match='changed'):
        ReportScenarioSimulator(tmp_path)


def test_training_episode_targets_are_strictly_after_lab_and_conflicts_excluded():
    import importlib.util
    spec = importlib.util.spec_from_file_location('train_report_test', ROOT/'Phase_5_Application/train_report_scenarios.py')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    dates = pd.date_range('2026-10-01', periods=10)
    daily = pd.DataFrame({'Patient_ID': 'A', 'date': dates.strftime('%Y-%m-%d'),
                          'glucose_mean': np.arange(10)+140., 'tir_70_180': 100.,
                          'tbr_below_70': 0., 'glucose_cv': 5.})
    labs = pd.DataFrame({'Patient_ID': ['A', 'A', 'A'], 'Reception_date': ['2026-10-01', '2026-10-02', '2026-10-02'],
                         'Name': 'Glycated hemoglobin (A1c)', 'Value': [8.1, 7.4, 9.2]})
    bundle, conflicts = module.build_episodes(daily, labs, {'train': ['A'], 'validation': [], 'calibration': [], 'test': []})
    assert conflicts == 2 and len(bundle['train']) == 1
    assert bundle['train'][0]['target'][:, 0].tolist() == [141., 142., 143., 144., 145., 146., 147.]
