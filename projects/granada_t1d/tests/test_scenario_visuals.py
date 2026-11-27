"""Visible scenarios must be intact generated paths with truthful day details."""
import json
import altair as alt
import numpy as np
import pandas as pd
import pytest
from healthcare_app.charts import week_chart, report_scenario_chart, scenario_examples
from healthcare_app.cgm import aggregate_cgm
from healthcare_app.report_scenarios import ReportScenarioSimulator
from healthcare_app.trajectory_v2 import CorrectedSimulator
from test_clinicagen import measured, start, stage
from test_report_scenarios import analysis, REPORT


@pytest.fixture(scope='module', params=['report', 'cgm'])
def scenario_result(request):
    if request.param == 'report':
        return ReportScenarioSimulator().run(analysis())
    daily, _ = aggregate_cgm(measured())
    return CorrectedSimulator().run(daily, 20)


def test_examples_keep_complete_sampled_paths_and_rank_only_the_displayed_week(scenario_result):
    result = scenario_result
    examples = scenario_examples(result)
    paths = result['simulations']
    columns = list(result['point'].columns)
    glucose, tir, tbr = [columns.index(name) for name in ('glucose_mean', 'tir_70_180', 'tbr_below_70')]
    order = np.argsort(paths[:, :7, glucose].mean(axis=1), kind='stable')
    expected = [int(order[round((len(order)-1)*q)]) for q in (.2, .5, .8)]
    assert [example['path_index'] for example in examples] == expected
    assert len(set(expected)) == 3
    for example in examples:
        rows = example['values']
        source = paths[example['path_index'], :7]
        assert len(rows) == 7
        assert [row['date'] for row in rows] == [date.isoformat() for date in result['point'].index[:7]]
        np.testing.assert_array_equal([row['glucose'] for row in rows], source[:, glucose])
        np.testing.assert_array_equal([row['in_range'] for row in rows], source[:, tir])
        np.testing.assert_array_equal([row['below_range'] for row in rows], source[:, tbr])
        np.testing.assert_allclose([row['above_range'] for row in rows], 100-source[:, tir]-source[:, tbr])
        assert {row['provenance'] for row in rows} == {'Simulated'}


def test_chart_schema_hover_and_calibration_are_consistent_for_both_routes(scenario_result):
    result = scenario_result
    original = {key: result[key].copy(deep=True) for key in ('point', 'core_interval_low', 'core_interval_high')}
    original_paths = result['simulations'].copy()
    generated = result.get('mode') == 'report_scenarios'
    spec = report_scenario_chart(result) if generated else week_chart(result, history_days=7)
    alt.LayerChart.from_dict(spec).to_dict(validate=True)
    json.dumps(spec, allow_nan=False)
    paths_layer = next(layer for layer in spec['layer'] if layer.get('name') == 'scenario_paths')
    assert len(paths_layer['data']['values']) == 21
    fields = {item['field']: item for item in paths_layer['encoding']['tooltip']}
    assert {'date', 'series', 'provenance', 'glucose', 'in_range', 'below_range', 'above_range', 'low', 'high'} <= fields.keys()
    assert fields['in_range']['title'] == 'In range (%)'
    assert 'Overall 80% daily interval' in fields['low']['title']
    domain = paths_layer['encoding']['color']['scale']['domain']
    assert ('Measured' in domain) is not generated
    assert domain[-3:] == ['Scenario 1', 'Scenario 2', 'Scenario 3']
    for row in paths_layer['data']['values']:
        date = pd.Timestamp(row['date'])
        assert row['low'] == result['core_interval_low'].loc[date, 'glucose_mean']
        assert row['high'] == result['core_interval_high'].loc[date, 'glucose_mean']
        assert row['in_range']+row['below_range']+row['above_range'] == pytest.approx(100)
    for key, frame in original.items():
        pd.testing.assert_frame_equal(result[key], frame)
    np.testing.assert_array_equal(result['simulations'], original_paths)


def test_scenario_followup_renders_paths_in_the_conversation():
    app = start()
    stage(app, [{'name': 'fictional.txt', 'data': REPORT.encode()}])
    assert not app.exception and not app.error
    app.session_state.cg_pending = ('Show the possible scenarios', [])
    app.run()
    assert not app.exception and not app.error
    assert app.session_state.cg_messages[-1]['topic'] == 'forecast'
    assert app.session_state.cg_messages[-1]['show_chart']
    assert len(app.get('vega_lite_chart')) == 4
    assert not app.checkbox and not app.tabs
