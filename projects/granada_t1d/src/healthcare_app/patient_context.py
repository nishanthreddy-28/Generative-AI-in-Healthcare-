"""Session-owned reviewed facts and separately identified model results."""
import hashlib
import json


def context_fingerprint(analysis=None, simulation=None, *, linked=False, daily=None, scenario=None):
    if analysis and not (analysis.get('user_reviewed') or analysis.get('automatically_validated')):
        raise ValueError('Review the reports before using them in a conversation.')
    if analysis and simulation and not linked:
        raise ValueError('Confirm that the reports and glucose history belong to the same person.')
    if scenario and simulation:
        raise ValueError('Choose the measured-history route or the report scenario route.')
    payload = {'report': analysis.get('fingerprint') if analysis else None,
               'simulation': None, 'linked': bool(linked)}
    if simulation:
        payload['simulation'] = {'artifact': simulation['artifact_fingerprint'],
                                 'window': list(simulation['window_dates']),
                                 'observations': simulation['observed_window'].to_json(),
                                 'point': simulation['point'].to_json(), 'seed': simulation['seed'],
                                 'sampling': simulation.get('sampling_diagnostics', {}).get('version')}
        if daily is not None:
            payload['simulation']['measured_daily_summaries'] = daily.to_json()
    if scenario:
        if not analysis:
            raise ValueError('Report scenarios require the source report.')
        from .report_scenarios import report_condition
        if scenario.get('mode') != 'report_scenarios' or scenario['condition'] != report_condition(analysis):
            raise ValueError('The report scenario does not match the current report.')
        payload['report_scenario'] = {'artifact': scenario['artifact_fingerprint'], 'condition': scenario['condition'],
                                      'point': scenario['point'].to_json(), 'seed': scenario['seed']}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def build_context(analysis=None, simulation=None, *, linked=False, daily=None, scenario=None):
    fingerprint = context_fingerprint(analysis, simulation, linked=linked, daily=daily, scenario=scenario)
    facts = []
    if analysis:
        from .llm import external_finding, external_event
        for raw in analysis['findings']:
            item = external_finding(raw)
            unit = item['unit'] or '(' + item['unit_state'].replace('_', ' ') + ')'
            facts.append({'id': item['id'], 'kind': 'reported', 'test': item['test'],
                          'text': f"{item['name']}: {item['comparator']}{item['value']:g} {unit}; {item['status']}. Specimen: {item['specimen']}; context: {item['measurement_context']}.",
                          'value': item['value']})
        for raw in analysis.get('clinical_events', []):
            item = external_event(raw)
            if item['recognized_name']:
                facts.append({'id': item['id'], 'kind': 'documented mention',
                              'text': f"Report mentions {item['name']}: {item['status']}. Current use or diagnosis onset is unconfirmed."})
    if simulation:
        from .glucose_summary import measured_summary
        summary = measured_summary(simulation, daily)
        facts += [
            {'id': 'O1', 'kind': 'measured CGM', 'test': 'glucose', 'text': f"Observed average glucose: {summary['mean']:.2f} mg/dL. Basis: {summary['basis']}."},
            {'id': 'O2', 'kind': 'measured CGM', 'test': 'glucose', 'text': f"Observed readings in range (70–180 mg/dL): {summary['in_range']:.2f}%; below 70 mg/dL: {summary['low']:.2f}%; above 180 mg/dL: {summary['high']:.2f}%."},
            {'id': 'S1', 'kind': 'simulated', 'text': f"Model-generated next-60-day central average glucose: {simulation['point'].glucose_mean.mean():.2f} mg/dL. Simulated, not measured; no diet, exercise or insulin intervention is modeled."},
            {'id': 'S2', 'kind': 'simulation limitation', 'text': 'Marginal calibration intervals are separate from constrained sensitivity paths. Neither establishes personal clinical accuracy or a treatment effect.'},
        ]
    if scenario:
        from .glucose_summary import simulated_summary
        s = simulated_summary(scenario)
        facts += [
            {'id': 'S1', 'kind': 'simulated', 'test': 'glucose', 'text': f"Report-conditioned generated seven-day central average glucose: {s['mean']:.2f} mg/dL. Simulated; no measured CGM history was supplied."},
            {'id': 'S2', 'kind': 'simulation limitation', 'text': 'HbA1c-conditioned research scenarios are not measured history, individual predictions, or evidence of an exercise, diet or medication effect.'},
            {'id': 'S3', 'kind': 'simulated', 'test': 'glucose', 'text': f"Generated central scenario range percentages: in range {s['in_range']:.2f}%; below 70 mg/dL {s['low']:.2f}%; above 180 mg/dL {s['high']:.2f}%. All percentages are simulated."},
        ]
    missing = []
    if not analysis:
        missing.append('No reviewed medical report is available.')
    if not simulation and not scenario:
        missing.append('No simulation is available. Forecasting needs 30 consecutive days of adequately covered measured CGM; a laboratory report cannot supply it.')
    return {'fingerprint': fingerprint, 'facts': facts, 'missing': missing,
            'has_reports': bool(analysis), 'has_simulation': bool(simulation or scenario),
            'has_measured_history': bool(simulation), 'simulation_mode': 'report_scenarios' if scenario else 'measured_history' if simulation else None,
            'report_review_status': analysis.get('review_status', 'User-reviewed extraction') if analysis else None,
            'knowledge_version': analysis.get('knowledge_version') if analysis else None}
