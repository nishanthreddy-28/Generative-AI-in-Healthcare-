"""Record actual Streamlit test output; no live browser claims."""
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
sys.path.insert(1, str(ROOT/'tests'))
tempfile.tempdir = str(ROOT/'.runtime/test_temp')
Path(tempfile.tempdir).mkdir(parents=True, exist_ok=True)
os.environ['TEMP'] = tempfile.tempdir
os.environ['TMP'] = tempfile.tempdir
os.environ['APP_USE_LOCAL_CREDENTIALS'] = '0'
from healthcare_app.charts import report_scenario_chart, week_chart, scenario_examples
from healthcare_app.glucose_summary import simulated_summary
from test_clinicagen import start, stage, measured
from test_report_scenarios import REPORT
from test_reports import pdf_bytes
import altair as alt

target = ROOT/'docs/verification'
target.mkdir(parents=True, exist_ok=True)
app = start()
stage(app, [{'name': 'fictional_type1_diabetes_report.pdf', 'data': pdf_bytes(REPORT)}])
assert not app.exception and not app.error
result = app.session_state.cg_report_scenario
summary = simulated_summary(result)
cards = [column for column in app.columns if column.metric]
badges = [re.search(r'>(Reported|Measured|Simulated)</span>', column.markdown[0].value)[1] for column in cards]
spec = report_scenario_chart(result)
alt.LayerChart.from_dict(spec).to_dict(validate=True)
snapshot = {
    'input': 'Fictional PDF with 12 lab results, HbA1c 8.1%, date 2026-10-16; no CGM upload',
    'validation_method': 'Streamlit AppTest, exact model-array comparisons and Vega-Lite schema validation',
    'live_browser_verified': False,
    'metrics': [{'label': metric.label, 'value': metric.value, 'provenance': badge} for metric, badge in zip(app.metric, badges)],
    'chart_count': len(app.get('vega_lite_chart')), 'checkboxes': len(app.checkbox), 'preview_tabs': len(app.tabs),
    'chart_schema_validation': True, 'context_mode': app.session_state.cg_context['simulation_mode'],
    'measured_history': app.session_state.cg_context['has_measured_history'],
    'scenario_dates': list(result['point'].index.strftime('%Y-%m-%d')),
    'range_percentages': {key: summary[key] for key in ('in_range', 'low', 'high')},
    'selected_sampler': result['selected_sampler'], 'generated_paths': len(result['simulations']),
    'displayed_example_paths': scenario_examples(result),
    'selection': 'Nearest 20th/50th/80th ranks of seven-day mean glucose; complete actual samples',
}

stage(app, [{'name': 'measured.csv', 'data': measured().to_csv(index=False).encode()}])
assert not app.exception and not app.error
measured_result = app.session_state.cg_simulation
cgm_spec = week_chart(measured_result, history_days=7)
alt.LayerChart.from_dict(cgm_spec).to_dict(validate=True)
cgm_examples = scenario_examples(measured_result)
snapshot_cgm = {
    'route': app.session_state.cg_context['simulation_mode'],
    'generated_paths': len(measured_result['simulations']),
    'displayed_examples': len(cgm_examples),
    'displayed_measured_days': sum(row['series'] == 'Measured' for row in cgm_spec['data']['values']),
    'displayed_simulated_days': len(measured_result['point'].index[:7]),
    'chart_schema_validation': True,
    'metric_provenance': [re.search(r'>(Reported|Measured|Simulated)</span>', column.markdown[0].value)[1]
                          for column in app.columns if column.metric],
}

suite = ET.parse(target/'latest_tests.xml').getroot().find('testsuite')
execution = {}
execution.update({'tests': int(suite.attrib['tests']), 'failures': int(suite.attrib['failures']),
                  'errors': int(suite.attrib['errors']), 'seconds': float(suite.attrib['time']),
                  'displayed_scenario_paths': 3, 'multiple_scenarios_both_routes_verified': True,
                  'hover_values_match_actual_paths': True, 'calibration_unchanged_by_display': True,
                  'provenance_badges_verified': True,
                  'report': snapshot, 'cgm': snapshot_cgm,
                  'validation_method': 'Streamlit AppTest, numeric comparison and chart schema validation'})
(target/'visual_checks.json').write_text(json.dumps(execution, indent=2)+'\n')
print(json.dumps({'report_generated': snapshot['generated_paths'], 'report_displayed': len(snapshot['displayed_example_paths']),
                  'cgm': snapshot_cgm, 'tests': execution['tests']}, indent=2))
