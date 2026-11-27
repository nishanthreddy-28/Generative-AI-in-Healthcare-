"""ClinicaGen integration: real local models, adversarial boundaries and chat UI."""
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest
from conftest import ROOT
from healthcare_app.analysis import build_analysis
from healthcare_app.documents import extract_document
from healthcare_app.patient_context import build_context
from healthcare_app.assistant import respond, classify_question
from healthcare_app.knowledge import KnowledgeBase
from healthcare_app.cgm import aggregate_cgm
from healthcare_app.cgm_feasibility import project_sensitivity, central_validity
from healthcare_app.trajectory_v2 import CorrectedSimulator
from healthcare_app.charts import trajectory_chart


def reviewed(text='Report date: 2026-10-01\nHbA1c 8.2 % 4-6\nGlucose 146 mg/dL 70-99\nDiagnosis: Type 1 diabetes; no nephropathy'):
    return build_analysis([extract_document(text.encode(), 'private.txt').to_dict()], user_reviewed=True)


def measured():
    dates = pd.date_range('2026-09-01', periods=2880, freq='15min')
    return pd.DataFrame({'timestamp': dates.strftime('%Y-%m-%d %H:%M:%S'), 'glucose_mg_dl': 150 + 30*np.sin(np.arange(2880)/8)})


@pytest.fixture(scope='module')
def result():
    daily, _ = aggregate_cgm(measured())
    return CorrectedSimulator().run(daily, 10)


@pytest.fixture(scope='module')
def kb():
    return KnowledgeBase()


def test_linking_requires_review_and_same_person(result):
    analysis = reviewed()
    with pytest.raises(ValueError, match='same person'):
        build_context(analysis, result)
    analysis['user_reviewed'] = False
    with pytest.raises(ValueError, match='Review'):
        build_context(analysis)


def test_context_canonicalization_and_change_invalidates(result):
    analysis = reviewed('Patient: PrivateMarker\nGlucose 140 PrivateUnitMarker 70-99\nMedication: unfamiliarbrand 20 mg')
    context = build_context(analysis, result, linked=True)
    payload = json.dumps(context)
    assert 'PrivateMarker' not in payload and 'PrivateUnitMarker' not in payload and 'unfamiliarbrand' not in payload
    assert {f['kind'] for f in context['facts']} >= {'reported', 'measured CGM', 'simulated'}
    assert context['fingerprint'] != build_context(analysis)['fingerprint']


@pytest.mark.parametrize('question,topic', [('How much should I walk every day?', 'activity'), ('What can I eat for breakfast?', 'nutrition'), ('Explain the forecast graph', 'forecast'), ('Should I increase insulin?', 'treatment'), ('Compare my earlier results', 'comparison')])
def test_question_routing(question, topic):
    assert classify_question(question) == topic


def test_local_lifestyle_followups_are_sourced_and_not_personal_prescriptions(kb):
    context = build_context(reviewed())
    first = respond('How much should I walk?', context, kb)
    assert 'population guidance' in first['text'] and 'NIDDK-ACTIVITY' in first['text']
    followup = respond('And how long every day?', context, kb, history=[{'role': 'assistant', 'topic': 'activity', 'fingerprint': context['fingerprint']}])
    assert followup['topic'] == 'activity'
    food = respond('Help me understand food choices', context, kb)
    assert food['topic'] == 'nutrition' and 'NIDDK-NUTRITION' in food['text']


def test_report_only_never_invents_forecast_and_treatment_abstains(kb):
    context = build_context(reviewed())
    answer = respond('Show my forecast', context, kb)
    assert not answer['show_chart'] and '30 consecutive' in answer['text']
    answer = respond('How much insulin should I take?', context, kb, api_key='fake', consent=True)
    assert answer['topic'] == 'treatment' and answer['mode'] == 'Local boundary'


def test_report_overview_has_plain_analysis_and_relevant_sources(kb):
    analysis = reviewed()
    answer = respond('Explain my results', build_context(analysis), kb, analysis=analysis)
    assert '**Your analysis**' in answer['text'] and '**Future glucose trajectory**' in answer['text']
    assert 'HbA1c: 8.2 %' in answer['text'] and 'above the report range' in answer['text']
    assert '30 consecutive days' in answer['text'] and not answer['show_chart']
    assert 'Specimen: unspecified' not in answer['text']
    assert {d['id'] for d in answer['evidence']} >= {'NLM-LAB', 'NLM-A1C', 'NLM-GLUCOSE'}
    assert 'NLM-TSH' not in {d['id'] for d in answer['evidence']}


def test_combined_overview_keeps_analysis_with_trajectory(result, kb):
    analysis = reviewed()
    answer = respond('Explain my results', build_context(analysis, result, linked=True), kb, analysis=analysis)
    assert 'HbA1c: 8.2 %' in answer['text'] and 'Observed average' in answer['text']
    assert '60-day' in answer['text'] and answer['show_chart']
    assert 'ADA-2026-6.1' in {d['id'] for d in answer['evidence']}


def test_overview_does_not_render_unknown_units_as_valid(kb):
    analysis = reviewed('Glucose 140 PrivateUnitMarker 70-99')
    answer = respond('Explain my results', build_context(analysis), kb, analysis=analysis)
    assert 'PrivateUnitMarker' not in answer['text'] and 'unit needs checking' in answer['text']
    assert 'above the report range' not in answer['text']


def test_measurement_pronoun_followup_retains_subject(kb):
    context = build_context(reviewed())
    answer = respond('Why does it matter?', context, kb, history=[{'role': 'user', 'content': 'Explain HbA1c', 'fingerprint': context['fingerprint']}])
    assert 'NLM-A1C' in answer['text'] and '8.2' in answer['text']


def test_random_constructive_paths_have_actual_bounded_reading_witnesses():
    rng = np.random.default_rng(42)
    masses = rng.dirichlet([1, 2, 1], size=200)
    proposed = np.column_stack([rng.uniform(40, 500, 200), masses[:, 1]*100, masses[:, 0]*100, rng.uniform(0, 150, 200)])
    paths, diagnostics, readings = project_sensitivity(proposed, return_readings=True)
    assert diagnostics['constructed_days'] == 200 and np.isfinite(readings).all()
    assert readings.min() >= 40 and readings.max() <= 500
    np.testing.assert_allclose(paths[:, 0], readings.mean(axis=1))
    np.testing.assert_allclose(paths[:, 1], ((readings >= 70) & (readings <= 180)).mean(1)*100)
    np.testing.assert_allclose(paths[:, 2], (readings < 70).mean(1)*100)
    np.testing.assert_allclose(paths[:, 3], readings.std(1, ddof=1)/readings.mean(1)*100)
    assert central_validity(paths)['valid'].all()


def test_gan_release_is_loaded_but_validation_controls_selection(result):
    assert result['conditional_gan_simulations'].shape == (10, 60, 6)
    scores = result['metadata']['generator_evaluation']['validation']
    selected = min(scores, key=lambda k: scores[k]['energy_score'])
    assert result['sampling_diagnostics']['sampler'] == selected
    assert result['metadata']['selected_sampler'] == selected
    assert result['sampling_diagnostics']['constructed_days'] == 600
    assert result['central_validity']['valid'] == [True]*60


def test_new_generator_bytes_are_verified(tmp_path):
    import shutil
    source = ROOT / 'Phase_5_Application/models/cgm/clinicagen_001'
    for name in ('manifest.json', 'release.json', 'pattern_vae.pt', 'pattern_forecaster.pt', 'calibration.npz', 'conditional_generator.pt'):
        shutil.copyfile(source / name, tmp_path / name)
    with (tmp_path / 'conditional_generator.pt').open('ab') as handle:
        handle.write(b'changed')
    with pytest.raises(ValueError, match='changed'):
        CorrectedSimulator(tmp_path)


def test_forecast_chart_matches_exact_measured_window_and_dates(result):
    spec = trajectory_chart(result)
    values = spec['data']['values']
    assert len(values) == 150
    assert sum(v['series'] == 'Measured history' for v in values) == 30
    assert sum(v['series'] == 'Research forecast' for v in values) == 60
    assert max(v['date'] for v in values if v['series'] == 'Measured history') < min(v['date'] for v in values if v['series'] == 'Research forecast')
    assert len(trajectory_chart(result, show_paths=True)['data']['values']) == 450
    json.dumps(spec, allow_nan=False)


class FakeClient:
    def __init__(self, plan):
        self.plan, self.calls = plan, []
        self.chat = SimpleNamespace(completions=self)
    def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(finish_reason='stop', message=SimpleNamespace(content=json.dumps(self.plan), refusal=None))])


def test_conversational_llm_has_canonical_payload_and_validated_references(kb):
    analysis = reviewed()
    context = build_context(analysis)
    client = FakeClient({'paragraphs': [{'text': 'Your report records glucose as 146 mg/dL.', 'references': ['F2', 'NLM-GLUCOSE']}]})
    answer = respond('Explain glucose', context, kb, analysis=analysis, api_key='fake', consent=True, client=client)
    assert answer['mode'].startswith('LLM') and '[F2]' in answer['text']
    request = client.calls[0]['messages'][1]['content']
    assert 'private.txt' not in request and '2026-10-01' not in request
    assert client.calls[0]['response_format']['json_schema']['strict']


def test_legacy_summary_also_withholds_raw_unit_text():
    from healthcare_app.summary import local_summary, synthesize_summary
    analysis = reviewed('Glucose 140 PrivateUnitMarker 70-99')
    client = FakeClient({'sections': local_summary(analysis)['sections']})
    synthesize_summary(analysis, 'fake', True, client)
    assert 'PrivateUnitMarker' not in client.calls[0]['messages'][1]['content']


@pytest.mark.parametrize('text,refs', [('Your glucose is 999 mg/dL.', ['F2']), ('Walk for 150 minutes every day.', ['F2']), ('Take 12 units of insulin.', ['NLM-GLUCOSE']), ('Explanation', ['FAKE']), ('See https://evil.example', ['NLM-GLUCOSE'])])
def test_invalid_conversational_output_falls_back_locally(kb, text, refs):
    context = build_context(reviewed())
    client = FakeClient({'paragraphs': [{'text': text, 'references': refs}]})
    answer = respond('Explain glucose', context, kb, api_key='fake', consent=True, client=client)
    assert answer['mode'].startswith('Local explanation')
    assert text not in answer['text']


@pytest.mark.parametrize('first,second', [('BUN 15 mg/dL 5-20', 'Urea 32 mg/dL 10-40'), ('Serum creatinine 1 mg/dL 0.6-1.2', 'Urine creatinine 30 mg/dL 10-100'), ('Fasting glucose 140 mg/dL 70-99', 'Random glucose 130 mg/dL 70-140')])
def test_different_analytes_specimens_or_contexts_not_compared(first, second):
    a = reviewed('Report date: 2026-01-01\n'+first+'\nReport date: 2026-10-01\n'+second)
    assert a['trends'] == []


def test_per_analyte_past_alignment_preserves_prior_partial_panels():
    from healthcare_app.research import source_module
    module = source_module('clinicagen_phase1_test', 'Phase_1_Data_Preparation/phase1_ingestion.py')
    cgm = pd.DataFrame({'date_dt': pd.to_datetime(['2026-01-01', '2026-02-03', '2026-12-01'])}, index=[7, 8, 9])
    labs = pd.DataFrame({'Reception_date': pd.to_datetime(['2026-01-02', '2026-02-02']), 'a1c': [8, np.nan], 'creatinine': [np.nan, 1.]})
    joined, missing = module.align_past_biomarkers(cgm, labs, ['a1c', 'creatinine', 'absent'])
    assert np.isnan(joined.a1c.iloc[0]) and np.isnan(joined.creatinine.iloc[0])
    assert joined.a1c.iloc[1] == 8 and joined.creatinine.iloc[1] == 1
    assert np.isnan(joined.a1c.iloc[2]) and joined.absent.isna().all() and missing == 2


def button(app, label):
    return next(b for b in app.button if b.label == label)


def start():
    return AppTest.from_file(str(ROOT / 'app.py'), default_timeout=45).run()


def stage(app, files):
    from healthcare_app.chat_uploads import prepare_uploads
    app.session_state.cg_staged = prepare_uploads(files)
    return app.run()


def review_demo(app):
    stage(app, [{'name': 'fictional.txt', 'data': b'Report date: 2026-07-01\nHbA1c 8.2 % 4-6\nFasting glucose 146 mg/dL 70-99\nReport date: 2026-10-01\nHbA1c 7.4 % 4-6\nFasting glucose 128 mg/dL 70-99'}])
    return app


def test_new_chat_report_review_followup_edit_clear():
    app = start()
    assert not app.exception and any(t.value == 'ClinicaGen' for t in app.title)
    assert app.sidebar.button and not app.sidebar.radio
    assert any(b.label == 'New chat' for b in app.sidebar.button)
    assert not app.expander and not app.text_area and not app.selectbox
    review_demo(app)
    assert not app.exception and app.session_state.cg_context['has_reports']
    assert len(app.session_state.cg_messages) == 2 and app.metric
    assert len(app.session_state.cg_messages[-1]['content'].split()) < 100
    assert all(e.label == 'Sources used in this answer' for e in app.expander)
    # AppTest 1.55 emits the text-only protobuf for a file-capable composer.
    # Exercise the same response path here; the real composer is checked in-browser.
    app.session_state.cg_pending = ('What should I consider before walking?', [])
    app.run()
    assert not app.exception
    assert 'NIDDK-ACTIVITY' in {s['id'] for s in app.session_state.cg_messages[-1]['evidence']}
    stage(app, [{'name': 'changed.txt', 'data': b'HbA1c 7.0 % 4-6'}])
    assert not app.exception and not app.checkbox and not app.tabs and not app.text_area
    assert app.session_state.cg_analysis['automatically_validated']
    assert not app.session_state.cg_analysis['user_reviewed']
    assert app.session_state.cg_analysis['findings'][0]['value'] == 7.0
    button(app, 'New chat').click().run()
    assert not app.exception and not app.session_state.cg_context['has_reports']
    assert not app.session_state.cg_messages


def test_combined_reports_cgm_chat_graphs_and_link_invalidation():
    app = review_demo(start())
    stage(app, [{'name': 'fictional.csv', 'data': measured().to_csv(index=False).encode()}])
    assert not app.exception and app.session_state.cg_context['has_simulation']
    assert len(app.get('vega_lite_chart')) == 4
    answer = app.session_state.cg_messages[-1]
    assert answer['show_chart'] and '**Your report**' in answer['content']
    assert '**Possible glucose scenarios**' in answer['content'] and len(answer['content'].split()) < 110
    assert {m.label for m in app.metric} == {'Latest HbA1c', 'Average glucose', 'Time in range'}
    assert not app.checkbox and not app.tabs and not app.text_area
    assert all(e.label == 'Sources used in this answer' for e in app.expander)
    # A rejected replacement never changes active facts or their forecast.
    fingerprint = app.session_state.cg_context['fingerprint']
    stage(app, [{'name': 'invoice.txt', 'data': b'Invoice\nAmount due: 1000'}])
    assert app.error and app.session_state.cg_context['fingerprint'] == fingerprint


def test_oversized_event_preview_is_controlled_and_sessions_isolated():
    app = start()
    stage(app, [{'name': 'oversized.txt', 'data': ('\n'.join(['Diagnosis: hypertension']*251)).encode()}])
    assert not app.exception and app.error and not app.checkbox
    other = start()
    assert not other.session_state.cg_context['has_reports'] and not other.text_area


def test_public_interface_requires_access_and_hides_research(monkeypatch):
    monkeypatch.setenv('APP_PUBLIC_DEPLOYMENT', '1')
    app = start()
    assert app.error and not app.chat_input
    monkeypatch.setenv('APP_ACCESS_TOKEN', 'test-token')
    app = start()
    app.text_input[0].set_value('test-token')
    button(app, 'Sign in').click().run()
    assert not app.exception and app.chat_input and not app.radio
    from healthcare_app.chat_uploads import prepare_uploads
    with pytest.raises(ValueError, match='disabled'):
        prepare_uploads([{'name': 'history.csv', 'data': measured().to_csv(index=False).encode()}], research_enabled=False)


def test_week_chart_only_contains_first_seven_daily_predictions(result):
    from healthcare_app.charts import week_chart
    values = week_chart(result)['data']['values']
    assert len(values) == 7
    for row, date in zip(values, result['point'].index[:7]):
        assert row['date'] == date.isoformat()
        assert row['glucose'] == result['point'].loc[date, 'glucose_mean']
        assert row['low'] == result['core_interval_low'].loc[date, 'glucose_mean']
        assert row['high'] == result['core_interval_high'].loc[date, 'glucose_mean']
    json.dumps(week_chart(result), allow_nan=False)
    combined = week_chart(result, history_days=7)['data']['values']
    assert len(combined) == 14
    assert sum(r['series'] == 'Measured' for r in combined) == 7
    assert sum(r['series'] == 'Simulated' for r in combined) == 7
    assert max(r['date'] for r in combined if r['series'] == 'Measured') < min(r['date'] for r in combined if r['series'] == 'Simulated')


def test_report_cards_preserve_undated_and_same_day_conflicts():
    from healthcare_app.conversation_view import report_cards
    analysis = reviewed('HbA1c 8.2 % 4-6\nHbA1c 7.4 % 4-6')
    assert {c['value'] for c in report_cards(analysis)} == {8.2, 7.4}
    analysis = reviewed('Report date: 2026-10-01\nHbA1c 8.2 % 4-6\nHbA1c 7.4 % 4-6')
    assert {c['value'] for c in report_cards(analysis)} == {8.2, 7.4}


def test_chat_attachments_reject_duplicates_and_multiple_cgm_files():
    from healthcare_app.chat_uploads import prepare_uploads
    file = {'name': 'report.txt', 'data': b'HbA1c 8.2 % 4-6'}
    with pytest.raises(ValueError, match='duplicate'):
        prepare_uploads([file, file])
    csv = measured().to_csv(index=False).encode()
    with pytest.raises(ValueError, match='one glucose'):
        prepare_uploads([{'name': 'a.csv', 'data': csv}, {'name': 'b.csv', 'data': csv + b'\n'}])
