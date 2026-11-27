"""Plain-language presentation of reviewed facts; no clinical inference or prediction."""
from .llm import external_finding


def report_cards(analysis):
    """Latest dated values per comparable test; undated values stay undated."""
    groups = {}
    for raw in (analysis or {}).get('findings', []):
        item = external_finding(raw)
        key = (item['test'], item['specimen'], item['measurement_context'], item['unit'], bool(raw.get('date')))
        groups.setdefault(key, []).append(raw)
    values = []
    for group in groups.values():
        latest = max(raw.get('date') or '' for raw in group)
        # Keep conflicting same-day values and undated records distinct.
        values.extend(raw for raw in group if not latest or raw.get('date') == latest)
    values.sort(key=lambda raw: (raw['test'] not in {'hba1c', 'glucose'}, raw['status'] == 'Within report range', raw['id']))
    return [{**external_finding(raw), 'date': raw.get('date')} for raw in values[:4]]


def brief_overview(context, analysis, simulation, *, reports=True):
    lines = []
    if reports and context['has_reports']:
        lines.append('**Your report**')
        cards = report_cards(analysis)
        if cards:
            lines.append('Report values are below. Lab ranges are not personal diabetes targets.')
        else:
            lines.append('No supported numeric results found. Try a report with readable laboratory values.')
        trends = (analysis or {}).get('trends', [])
        if trends:
            lines.append(trends[0]['text'].split(' This is a numeric comparison,')[0] + ' A change alone does not establish better or worse health.')
    if context['has_simulation'] and simulation:
        lines.append('**Possible glucose scenarios**\n\nSeven simulated daily averages, with multiple example paths.')
    else:
        lines.append('For a 7-day glucose outlook, use **+** to attach at least **30 consecutive days** of glucose-monitor readings (CSV). A lab report alone is not enough.')
    return '\n\n'.join(lines)


def overview(context, analysis, evidence):
    lines = ['**Your analysis**']
    reported = [fact for fact in context['facts'] if fact['kind'] == 'reported']
    if analysis and context['has_reports']:
        lines.append('Here is what I found in the reports you checked. The ranges below are the laboratory\'s ranges, not your personal diabetes targets.')
        for raw in analysis['findings'][:30]:
            item = external_finding(raw)
            unit = item['unit'] or '(unit needs checking)'
            preparation = item['measurement_context']
            label = item['name'] + (f' ({preparation})' if preparation not in {'unspecified', 'unsupported'} else '')
            date = f" · {raw['date']}" if raw.get('date') else ' · date not recorded'
            status = {'Above report range': 'above the report range', 'Below report range': 'below the report range',
                      'Within report range': 'within the report range'}.get(item['status'], 'needs checking before interpretation')
            lines.append(f"- **{label}: {item['comparator']}{item['value']:g} {unit}**{date} — {status}. [{item['id']}]")
        if len(analysis['findings']) > 30:
            lines.append('Showing the first 30 measurements here; the checked information and download contain the full set.')
        if not reported:
            lines.append('I could not identify supported numeric laboratory results. Review the extracted text; narrative findings need a clinician\'s interpretation.')
        trends = analysis.get('trends', [])
        if trends:
            lines.append('**Changes between reports**')
            lines.extend(t['text'].split(' This is a numeric comparison,')[0] for t in trends)
            lines.append('These are changes in the recorded numbers. They do not by themselves establish better or worse health.')
        lines.append('A value outside a report range does not by itself establish a diagnosis. [NLM-LAB]')
    elif reported:
        lines.extend(f"- {f['text']} [{f['id']}]" for f in reported[:30])
    else:
        lines.append('There is no reviewed laboratory report in this conversation yet. You can attach one for a report explanation.')
    explanations = [d for d in evidence if d['id'] in {'NLM-A1C', 'NLM-GLUCOSE', 'NLM-CREATININE', 'NLM-LIPIDS'}]
    if explanations:
        lines.append('**What the measurements mean**')
        lines.extend(f"{d['content']} [{d['id']}]({d['url']})" for d in explanations[:3])
    lines.append('**Future glucose trajectory**')
    if context['has_simulation']:
        lines.extend(f"{f['text']} [{f['id']}]" for f in context['facts'] if f['kind'] in {'measured CGM', 'simulated'})
        lines.append('The graphs below show your measured history followed by an experimental 60-day outlook. Read the shaded area as uncertainty, not a promise of what will happen. The model does not predict how changing walking, meals or insulin would affect you. [ADA-2026-6.1]')
    else:
        lines.append('To draw your glucose outlook, add at least 30 consecutive days of glucose-monitor readings with enough readings each day in **Attach and review your records → Glucose history**. A lab report alone cannot show your day-to-day glucose pattern, so I have not created a forecast.')
    lines.append('You can ask a follow-up about a measurement, the graphs, walking or food choices. Personal activity, meal and treatment targets need your diabetes team.')
    return '\n\n'.join(lines)
