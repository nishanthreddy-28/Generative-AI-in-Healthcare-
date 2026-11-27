"""Routing and original preview regressions for the chat attachment flow."""
import io
import shutil
import pytest
from PIL import Image
from healthcare_app.analysis import build_analysis
from healthcare_app.chat_uploads import prepare_uploads
from healthcare_app.documents import extract_document, DocumentError
from healthcare_app.upload_review import assess_document
from healthcare_app.document_preview import render_preview
from test_reports import pdf_bytes
from test_clinicagen import start, stage, button, review_demo


def assess(text, method='text'):
    doc = extract_document(text.encode(), 'sample.txt').to_dict()
    doc['method'] = method
    a = build_analysis([doc])
    return assess_document(doc, a['findings'], a['clinical_events'])


@pytest.mark.parametrize('text,code', [
    ('Invoice\nService charge 1200\nAmount due 1400', 'unrelated'),
    ('Resume\nMachine learning project using glucose 140 mg/dL data', 'unrelated'),
    ('Research article\nAbstract\nMethods\nHbA1c 8.2 % 4-6\nReferences', 'article'),
    ('Report date: 2026-10-01\nHemoglobin 14 g/dL 13-17', 'other_medical'),
    ('Diagnosis: Type 2 diabetes\nHbA1c 8.2 % 4-6', 'type2'),
    ('Diagnosis: No type 1 diabetes', 'unrelated'),
    ('Family history: Type 1 diabetes', 'unrelated'),
    ('HbA1c 8.2 badunit 4-6', 'check_units'),
])
def test_unrelated_or_unsupported_documents_are_not_patient_facts(text, code):
    result = assess(text)
    assert not result['accepted'] and result['code'] == code and result['message']


@pytest.mark.parametrize('text', ['HbA1c 8.2 % 4-6', 'Report date: 2026-10-16\nDiagnosis: Type 1 diabetes\nGlucose 162 mg/dL 70-99', 'Diagnosis: Type 1 diabetes\nMedication: insulin glargine'])
def test_diabetes_report_content_is_supported(text):
    assert assess(text)['accepted']


def test_screenshot_with_unreadable_lab_table_cannot_be_accepted():
    result = assess('Report date: 2026-10-16\nDiagnosis: Type 1 diabetes\nLABORATORY RESULTS\nTest\nResult\nUnit\nREPORT NOTES', 'local OCR')
    assert result['code'] == 'unreadable_labs' and not result['accepted']
    assert 'original PDF' in result['message'] and 'guessed' in result['message']


def test_preview_retains_original_pdf_bytes_and_renders_a_real_page():
    data = pdf_bytes('Report date: 2026-10-16\nHbA1c 8.1 % 4-6\nGlucose 162 mg/dL 70-99')
    staged = prepare_uploads([{'name': 'report.pdf', 'data': data}])
    original = next(iter(staged['originals'].values()))
    assert original['data'] == data and original['page_count'] == 1
    if not shutil.which('pdftoppm'):
        pytest.skip('Local Poppler renderer is unavailable')
    preview = render_preview(data, 'report.pdf')
    with Image.open(io.BytesIO(preview)) as image:
        assert image.format == 'PNG' and max(image.size) <= 1400
    assert render_preview(b'example', 'report.txt') is None


def test_unreadable_image_still_has_an_original_preview(monkeypatch):
    from healthcare_app import chat_uploads
    stream = io.BytesIO()
    Image.new('RGB', (80, 80), 'white').save(stream, 'PNG')
    monkeypatch.setattr(chat_uploads, 'extract_document', lambda *args: (_ for _ in ()).throw(DocumentError('No readable text was found. Use a clearer report.')))
    staged = prepare_uploads([{'name': 'blank.png', 'data': stream.getvalue()}])
    original = next(iter(staged['originals'].values()))
    assert render_preview(original['data'], original['name']) == stream.getvalue()
    assert staged['documents'][0]['extraction_error']


def test_unrelated_upload_has_clear_response_without_review_ui():
    app = start()
    stage(app, [{'name': 'invoice.txt', 'data': b'Invoice\nService fee: 1000'}])
    assert not app.exception and any('non-medical' in e.value for e in app.error)
    assert not app.tabs and not app.checkbox and not app.text_area
    assert not app.session_state.cg_context['has_reports']


def test_mixed_upload_does_not_silently_accept_unrelated_file():
    app = start()
    stage(app, [{'name': 'report.txt', 'data': b'HbA1c 8.1 % 4-6'}, {'name': 'invoice.txt', 'data': b'Invoice\nAmount 500'}])
    assert not app.exception and app.error and not app.checkbox
    assert not app.session_state.cg_context['has_reports']


def test_automatic_extraction_does_not_claim_human_review_and_rejection_preserves_it():
    app = review_demo(start())
    assert 'cg_originals' not in app.session_state
    assert not app.checkbox and not app.tabs
    assert app.session_state.cg_analysis['automatically_validated']
    assert not app.session_state.cg_analysis['user_reviewed']
    previous = app.session_state.cg_context['fingerprint']
    stage(app, [{'name': 'other.txt', 'data': b'Invoice\nTotal 500'}])
    assert app.error and app.session_state.cg_context['fingerprint'] == previous
    button(app, 'New chat').click().run()
    assert not app.session_state.cg_context['has_reports']


def test_same_filenames_keep_distinct_measurements():
    app = start()
    stage(app, [{'name': 'report.txt', 'data': b'HbA1c 8.1 % 4-6'},
                {'name': 'report.txt', 'data': b'HbA1c 7.4 % 4-6'}])
    assert not app.exception and not app.checkbox
    assert len(app.session_state.cg_analysis['findings']) == 2


def test_automatic_intake_blocks_ocr_empty_tables():
    from healthcare_app.chat_intake import analyze_upload
    from healthcare_app.knowledge import KnowledgeBase
    staged = prepare_uploads([{'name': 'report.txt', 'data': b'Diagnosis: Type 1 diabetes\nLABORATORY RESULTS\nTest\nUnit\nREPORT NOTES'}])
    staged['documents'][0]['method'] = 'local OCR'
    with pytest.raises(ValueError, match='original PDF'):
        analyze_upload(staged, KnowledgeBase())


def test_sent_attachment_enters_results_without_an_intermediate_step(monkeypatch):
    import streamlit as st
    from types import SimpleNamespace
    native = st.chat_input
    submissions = [SimpleNamespace(text='', files=[SimpleNamespace(name='report.txt', getvalue=lambda: b'Report date: 2026-10-16\nHbA1c 8.1 % 4-6')])]
    def composer(*args, **kwargs):
        return submissions.pop(0) if submissions else native(*args, **kwargs)
    monkeypatch.setattr(st, 'chat_input', composer)
    app = start()
    assert not app.exception and len(app.session_state.cg_messages) == 2
    assert app.session_state.cg_context['has_reports']
    assert not app.checkbox and not app.tabs and not app.text_area
    assert any(b.label == 'New chat' for b in app.sidebar.button)


def test_failed_simulation_does_not_partially_replace_report(monkeypatch):
    from healthcare_app.trajectory_v2 import CorrectedSimulator
    from test_clinicagen import measured
    app = review_demo(start())
    fingerprint = app.session_state.cg_context['fingerprint']
    def reject(*args, **kwargs):
        raise ValueError('This history cannot produce a valid forecast.')
    monkeypatch.setattr(CorrectedSimulator, 'run', reject)
    stage(app, [{'name': 'new.txt', 'data': b'HbA1c 9.5 % 4-6'},
                {'name': 'new.csv', 'data': measured().to_csv(index=False).encode()}])
    assert not app.exception and app.error
    assert app.session_state.cg_context['fingerprint'] == fingerprint
    assert app.session_state.cg_context['simulation_mode'] == 'report_scenarios'
    assert not app.session_state.cg_context['has_measured_history']
