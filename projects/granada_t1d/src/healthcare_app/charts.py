"""Shared, date-aligned chart specification for measured and simulated metrics."""
import json
import numpy as np


SCENARIO_COLORS = ['#197c78', '#8271b2', '#cc8b42']


def scenario_examples(result):
    """Three complete sampled paths, ranked by their seven-day mean glucose.

    The nearest 20th/50th/80th ranked paths illustrate spread without stitching
    daily quantiles into invented trajectories. These ranks are not outcome
    probabilities or calibrated bounds.
    """
    paths = np.asarray(result['simulations'], dtype=float)
    columns = list(result.get('columns', result['point'].columns))
    glucose, tir, tbr = [columns.index(name) for name in ('glucose_mean', 'tir_70_180', 'tbr_below_70')]
    order = np.argsort(paths[:, :7, glucose].mean(axis=1), kind='stable')
    positions = sorted({round((len(order)-1)*q) for q in (.2, .5, .8)})
    examples = []
    for number, position in enumerate(positions, 1):
        index = int(order[position])
        values = []
        for date, day in zip(result['point'].index[:7], paths[index, :7]):
            values.append({'date': date.isoformat(), 'glucose': float(day[glucose]),
                           'in_range': float(day[tir]), 'below_range': float(day[tbr]),
                           'above_range': float(100-day[tir]-day[tbr]),
                           'low': float(result['core_interval_low'].loc[date, 'glucose_mean']),
                           'high': float(result['core_interval_high'].loc[date, 'glucose_mean']),
                           'series': f'Scenario {number}', 'provenance': 'Simulated', 'path_index': index})
        examples.append({'name': f'Scenario {number}', 'path_index': index, 'values': values})
    return examples


def week_chart(result, history_days=0):
    """Seven days of sampled scenarios, with unchanged centre and calibration."""
    values = []
    if history_days:
        for date, day in result['observed_window'].iloc[-history_days:].iterrows():
            values.append({'date': date.isoformat(), 'glucose': float(day.glucose_mean), 'series': 'Measured',
                           'provenance': 'Measured', 'in_range': float(day.tir_70_180),
                           'below_range': float(day.tbr_below_70),
                           'above_range': float(100-day.tir_70_180-day.tbr_below_70)})
    for date, day in result['point'].iloc[:7].iterrows():
        values.append({'date': date.isoformat(), 'glucose': float(day.glucose_mean), 'series': 'Simulated',
                       'summary': 'Scenario centre', 'provenance': 'Simulated', 'in_range': float(day.tir_70_180),
                       'below_range': float(day.tbr_below_70),
                       'above_range': float(100-day.tir_70_180-day.tbr_below_70),
                       'low': float(result['core_interval_low'].loc[date, 'glucose_mean']),
                       'high': float(result['core_interval_high'].loc[date, 'glucose_mean'])})
    examples = scenario_examples(result)
    domain = (['Measured'] if history_days else []) + [example['name'] for example in examples]
    colors = (['#4b789e'] if history_days else []) + SCENARIO_COLORS[:len(examples)]
    y = {'field': 'glucose', 'type': 'quantitative', 'title': 'Daily average · mg/dL', 'scale': {'zero': False}}
    tooltip = [{'field': 'date', 'type': 'temporal', 'title': 'Date', 'format': '%d %b %Y'},
               {'field': 'provenance', 'type': 'nominal', 'title': 'Data'},
               {'field': 'glucose', 'type': 'quantitative', 'format': '.0f', 'title': 'Daily average (mg/dL)'},
               {'field': 'in_range', 'type': 'quantitative', 'format': '.1f', 'title': 'In range (%)'},
               {'field': 'below_range', 'type': 'quantitative', 'format': '.1f', 'title': 'Low (%)'},
               {'field': 'above_range', 'type': 'quantitative', 'format': '.1f', 'title': 'High (%)'}]
    interval_tooltip = [
        {'field': 'low', 'type': 'quantitative', 'format': '.0f', 'title': 'Overall 80% daily interval: lower (mg/dL)'},
        {'field': 'high', 'type': 'quantitative', 'format': '.0f', 'title': 'Overall 80% daily interval: upper (mg/dL)'}]
    color = {'field': 'series', 'type': 'nominal', 'title': None,
             'scale': {'domain': domain, 'range': colors}}
    return {'$schema': 'https://vega.github.io/schema/vega-lite/v5.json', 'data': {'values': values},
            'height': 300, 'padding': {'left': 50, 'right': 15, 'top': 15, 'bottom': 10},
            'autosize': {'type': 'fit', 'contains': 'padding'},
            'encoding': {'x': {'field': 'date', 'type': 'temporal', 'title': None,
                               'axis': {'format': '%b %d', 'tickCount': 7, 'labelOverlap': True}}},
            'layer': [
                {'data': {'values': [{'date': result['point'].index[0].isoformat()}]},
                 'mark': {'type': 'rule', 'color': '#94a4a8', 'strokeDash': [3, 3]},
                 'encoding': {'x': {'field': 'date', 'type': 'temporal'}}},
                {'transform': [{'filter': "datum.series === 'Simulated'"}],
                 'mark': {'type': 'area', 'color': '#8ba6af', 'opacity': .14},
                 'encoding': {'y': {'field': 'low', 'type': 'quantitative', 'title': 'Daily average · mg/dL', 'scale': {'zero': False}},
                              'y2': {'field': 'high'}}},
                {'transform': [{'filter': "datum.series === 'Measured'"}],
                 'mark': {'type': 'line', 'point': True, 'strokeWidth': 2},
                 'encoding': {'y': y, 'color': color, 'tooltip': tooltip}},
                {'transform': [{'filter': "datum.series === 'Simulated'"}],
                 'mark': {'type': 'line', 'point': {'size': 20}, 'strokeWidth': 1.4, 'strokeDash': [3, 4], 'color': '#718487', 'opacity': .8},
                 'encoding': {'y': y, 'tooltip': [
                     {'field': 'summary', 'type': 'nominal', 'title': 'Summary'}, *tooltip, *interval_tooltip]}},
                {'name': 'scenario_paths', 'data': {'values': [row for example in examples for row in example['values']]},
                 'mark': {'type': 'line', 'point': {'size': 40}, 'strokeWidth': 2.5, 'opacity': .85},
                 'encoding': {'y': y, 'color': color,
                              'strokeDash': {'field': 'series', 'type': 'nominal', 'legend': None,
                                             'scale': {'domain': [example['name'] for example in examples],
                                                       'range': [[1, 0], [7, 3], [2, 3]]}},
                              'tooltip': [{'field': 'series', 'type': 'nominal', 'title': 'Example path'}, *tooltip, *interval_tooltip]}}],
            'config': {'view': {'stroke': None}, 'axis': {'gridColor': '#eef2f2'}, 'legend': {'orient': 'bottom'}}}


def range_bar(summary, simulated=False):
    values = [{'label': 'Low · below 70', 'value': summary['low'], 'order': 0},
              {'label': 'In range · 70–180', 'value': summary['in_range'], 'order': 1},
              {'label': 'High · above 180', 'value': summary['high'], 'order': 2}]
    return {'$schema': 'https://vega.github.io/schema/vega-lite/v5.json', 'height': 45,
            'data': {'values': values}, 'mark': {'type': 'bar', 'cornerRadius': 3},
            'encoding': {'x': {'field': 'value', 'type': 'quantitative', 'stack': 'zero',
                                'scale': {'domain': [0, 100]}, 'axis': None},
                         'color': {'field': 'label', 'type': 'nominal', 'title': None,
                                   'scale': {'domain': [v['label'] for v in values], 'range': ['#d89445', '#21958b', '#a889b4']}},
                         'order': {'field': 'order', 'type': 'quantitative'},
                         'tooltip': [{'field': 'label', 'title': ('Simulated' if simulated else 'Measured')+' range (mg/dL)'},
                                     {'field': 'value', 'format': '.1f', 'title': '% of readings'}]},
            'config': {'view': {'stroke': None}, 'legend': {'orient': 'bottom'}}}


def report_scenario_chart(result):
    # All visible paths are sampled scenarios; no measured history is invented.
    return week_chart(result)


def trajectory_chart(result, column='glucose_mean', show_paths=False):
    if column not in {'glucose_mean', 'tir_70_180', 'tbr_below_70', 'glucose_cv'}:
        raise ValueError('Unsupported chart metric.')
    values = []
    for date, value in result['observed_window'][column].items():
        values.append({'date': date.isoformat(), 'value': float(value), 'series': 'Measured history'})
    for date, value in result['point'][column].items():
        values.append({'date': date.isoformat(), 'value': float(value), 'series': 'Research forecast',
                       'low': float(result['core_interval_low'].loc[date, column]),
                       'high': float(result['core_interval_high'].loc[date, column])})
    for date, value in result['baseline_point'][column].items():
        values.append({'date': date.isoformat(), 'value': float(value), 'series': 'Historical mean'})
    if show_paths:
        index = result['columns'].index(column)
        for path, sample in enumerate(result['simulations'][:5]):
            for date, value in zip(result['point'].index, sample[:, index]):
                values.append({'date': date.isoformat(), 'value': float(value), 'series': f'Sensitivity path {path + 1}'})
    unit = 'mg/dL' if column == 'glucose_mean' else '%'
    encoding = {'x': {'field': 'date', 'type': 'temporal', 'title': 'Observation / simulation date'},
                'y': {'field': 'value', 'type': 'quantitative', 'title': unit, 'scale': {'zero': False}},
                'color': {'field': 'series', 'type': 'nominal', 'title': None},
                'tooltip': [{'field': 'date', 'type': 'temporal'}, {'field': 'series'}, {'field': 'value', 'format': '.2f'}]}
    title = {'glucose_mean': 'Daily average glucose', 'tir_70_180': 'Time in range (70–180 mg/dL)',
             'tbr_below_70': 'Time below range', 'glucose_cv': 'Glucose variability'}[column]
    return {'$schema': 'https://vega.github.io/schema/vega-lite/v5.json', 'title': title, 'data': {'values': values},
            'height': 300, 'autosize': {'type': 'fit', 'contains': 'padding'},
            'padding': {'left': 60, 'right': 20, 'top': 30, 'bottom': 20}, 'layer': [
                {'transform': [{'filter': "datum.series === 'Research forecast'"}],
                 'mark': {'type': 'area', 'opacity': .12, 'color': '#197c78'},
                 'encoding': {'x': encoding['x'], 'y': {'field': 'low', 'type': 'quantitative', 'title': unit, 'scale': {'zero': False}}, 'y2': {'field': 'high'}}},
                {'mark': {'type': 'line', 'strokeWidth': 2}, 'encoding': encoding}],
            'config': {'legend': {'orient': 'bottom'}, 'view': {'stroke': None}}}
