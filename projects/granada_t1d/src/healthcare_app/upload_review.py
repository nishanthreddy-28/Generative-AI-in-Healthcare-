"""Conservative upload routing, separate from diagnosis and report extraction."""
import re
from .records import canonical_unit


def assess_document(document, findings, events):
    text = '\n'.join(page['text'] for page in document['pages'])
    start = text[:1400]
    if re.search(r'\b(?:invoice|curriculum vitae|resume|syllabus|marksheet|academic transcript)\b', start, re.I):
        return {'accepted': False, 'code': 'unrelated', 'message': 'This appears to be a non-medical document. ClinicaGen accepts diabetes medical reports and glucose-monitor CSV files. No health analysis has been created from it.'}
    academic = sum(bool(re.search(pattern, text, re.I)) for pattern in [r'\babstract\b', r'\bmethodology\b|\bmethods\b', r'\breferences\b|\bbibliography\b', r'\bresearch article\b|\bdoi\b'])
    patient = bool(re.search(r'\bpatient\s*(?:name|id|:)|\breport date\s*:', text, re.I))
    if academic >= 2 and not patient:
        return {'accepted': False, 'code': 'article', 'message': 'This looks like a research or educational document, not a patient medical report. Please attach your diabetes report or glucose-monitor CSV. Articles are not used as patient measurements.'}
    if document.get('extraction_error'):
        return {'accepted': False, 'code': 'unreadable', 'message': 'I could not read this document reliably. Please upload the original PDF or a clearer image.'}
    label = document['label']
    local = [f for f in findings if f['source'] == label]
    mentions = [e for e in events if e['source'] == label and e['status'] in {'Documented in report', 'Historical in report'}]
    t1d = any(e['name'] == 'type 1 diabetes' for e in mentions)
    t2d = any(e['name'] == 'type 2 diabetes' for e in mentions)
    lab_layout = bool(re.search(r'\blaboratory results\b|\blab(?:oratory)? report\b|\btest results\b|\breference (?:range|interval)', text, re.I))
    if not local and 'OCR' in document['method'].upper() and lab_layout:
        return {'accepted': False, 'code': 'unreadable_labs', 'message': 'I can read some headings, but not the laboratory values in this image. Please upload the original PDF or a sharper, closer image of the table. No values will be guessed.'}
    if t2d and not t1d:
        return {'accepted': False, 'code': 'type2', 'message': 'This report documents type 2 diabetes. This version of ClinicaGen supports type 1 diabetes records only; no type 1 analysis or simulation has been created.'}
    glycemia = any(f['test'] in {'hba1c', 'glucose'} and canonical_unit(f['test'], f['unit']) is not None for f in local)
    if any(f['test'] in {'hba1c', 'glucose'} for f in local) and not glycemia:
        return {'accepted': False, 'code': 'check_units', 'message': 'A diabetes-related test was found, but its units are missing or unsupported. Please upload a clearer report showing the measurement units.'}
    if t1d or glycemia:
        return {'accepted': True, 'code': 'supported', 'message': 'Diabetes-related report content found. Check it against the original before continuing.'}
    if local or mentions:
        return {'accepted': False, 'code': 'other_medical', 'message': 'This appears to be a medical report, but I could not find diabetes-related results or a documented type 1 diabetes history. Please attach a relevant report; no diabetes analysis has been created from this file.'}
    return {'accepted': False, 'code': 'unrelated', 'message': 'I could not identify a diabetes medical report in this document. Please attach a report containing diabetes history, HbA1c or blood-glucose results, or a glucose-monitor CSV.'}
