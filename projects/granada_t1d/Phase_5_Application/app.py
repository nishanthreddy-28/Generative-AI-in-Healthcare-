"""ClinicaGen's minimal conversation surface: attach and understand."""
from pathlib import Path
import hmac
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import streamlit as st
from healthcare_app.chat_sessions import initialize, new_chat, select_chat, save_chat, delete_chat
from healthcare_app.documents import DocumentError
from healthcare_app.chat_uploads import prepare_uploads
from healthcare_app.knowledge import KnowledgeBase
from healthcare_app.patient_context import build_context
from healthcare_app.assistant import respond
from healthcare_app.charts import week_chart, range_bar, report_scenario_chart, scenario_examples
from healthcare_app.conversation_view import report_cards
from healthcare_app.chat_intake import analyze_upload
from healthcare_app.glucose_summary import measured_summary, simulated_summary

st.set_page_config(page_title='ClinicaGen', page_icon='🩺', layout='wide')
st.markdown("""<style>
:root {--cg-ink:#202c2a;--cg-teal:#176b60;--cg-muted:#596963;--cg-border:#dce4de}
[data-testid="stStatusWidget"] {display:none}
.stApp {background:#f7f8f6;color:var(--cg-ink)}
h1,h2,h3 {color:var(--cg-ink);letter-spacing:-.035em}
.stMain .block-container {max-width:900px;padding:2.5rem 2rem 5rem}
[data-testid="stSidebar"] {background:#eef2ef;border-right:1px solid var(--cg-border)}
[data-testid="stSidebar"] .block-container {padding-top:2rem}
[data-testid="stSidebar"] button {text-align:left;border-radius:10px;min-height:44px}
[data-testid="stChatMessage"] {background:transparent;padding:1.3rem 0;gap:1rem}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {background:#eaf0ed;border-radius:18px;padding:1rem 1.2rem;margin:1rem 0}
[data-testid="stChatMessageAvatarAssistant"] {background:#176b60;color:white}
[data-testid="stBottomBlockContainer"] {max-width:900px;padding-bottom:1.2rem}
[data-testid="stBottom"] > div {background:#f7f8f6}
[data-testid="stChatInput"] {border-radius:20px;background:white;border:1px solid #becdc5;box-shadow:0 5px 22px #203c3010;min-height:60px}
[data-testid="stChatInput"]:focus-within {border-color:#176b60;box-shadow:0 0 0 2px #176b6020}
[data-testid="stMetric"] {background:#fff;border:1px solid var(--cg-border);border-radius:14px;padding:16px}
[data-testid="stMetricValue"] {font-size:1.7rem}
[data-testid="stCaptionContainer"] {color:#596963}
[data-testid="stExpander"] {border-color:var(--cg-border);border-radius:12px;background:#ffffff80}
.data-badge {display:inline-block;font-size:.75rem;font-weight:600;padding:3px 9px;border-radius:20px;margin-bottom:5px}
.data-reported {color:#435d6d;background:#edf2f6}
.data-measured {color:#35648b;background:#edf4fb}
.data-simulated {color:#176b60;background:#eaf5f1}
.stButton > button[kind="primary"] {background:#176b60;border-color:#176b60;color:white}
button:focus-visible {outline:2px solid #176b60!important;outline-offset:3px}
.cg-brand {font-size:1.35rem;font-weight:650;letter-spacing:-.04em;color:#176b60;margin-bottom:.25rem}
.cg-eyebrow {font-size:.75rem;letter-spacing:.12em;text-transform:uppercase;color:#596963;margin:1.5rem 0 .5rem}
.cg-welcome {padding:4rem 0 2rem}
.cg-welcome h2 {font-size:2.5rem;font-weight:550;line-height:1.15;margin-bottom:1rem}
.cg-welcome p {color:#596963;max-width:470px;font-size:1.05rem;line-height:1.7}
@media(max-width:640px) {.stMain .block-container {padding:1.5rem 1rem 4rem}.cg-welcome {padding:2rem 0 1rem}.cg-welcome h2 {font-size:2rem}}
@media(prefers-reduced-motion:reduce) {* {scroll-behavior:auto!important;transition:none!important}}
</style>""", unsafe_allow_html=True)


def reset():
    new_chat(st.session_state)


def authenticate():
    token = os.environ.get('APP_ACCESS_TOKEN', '')
    if os.environ.get('APP_PUBLIC_DEPLOYMENT') == '1' and not token:
        st.error('Public mode requires APP_ACCESS_TOKEN.')
        st.stop()
    if token and not st.session_state.get('authenticated'):
        st.title('ClinicaGen')
        with st.form('cg_sign_in'):
            entered = st.text_input('Access token', type='password', max_chars=256)
            if st.form_submit_button('Sign in'):
                if hmac.compare_digest(entered, token):
                    st.session_state.authenticated = True
                    st.rerun()
                st.error('Access token was not accepted.')
        st.stop()


authenticate()
research_enabled = os.environ.get('APP_ENABLE_RESEARCH', '0' if os.environ.get('APP_PUBLIC_DEPLOYMENT') == '1' else '1') == '1'
initialize(st.session_state)

@st.cache_resource(max_entries=2)
def load_knowledge(model=None):
    return KnowledgeBase(semantic_model=model)


@st.cache_resource(max_entries=1)
def load_simulator():
    from healthcare_app.trajectory_v2 import CorrectedSimulator
    return CorrectedSimulator()


@st.cache_resource(max_entries=1)
def load_report_simulator():
    from healthcare_app.report_scenarios import ReportScenarioSimulator
    return ReportScenarioSimulator()


try:
    kb = load_knowledge(os.environ.get('APP_SEMANTIC_MODEL') or None)
except Exception:
    kb = load_knowledge()

# Process each sent upload once. No human-review flag is manufactured.
if st.session_state.get('cg_staged'):
    staged = st.session_state.pop('cg_staged')
    try:
        with st.spinner('Reading your files and preparing your results…'):
            extracted = analyze_upload(staged, kb)
            next_analysis = extracted if extracted else st.session_state.get('cg_analysis')
            next_simulation = st.session_state.get('cg_simulation')
            next_daily = st.session_state.get('cg_daily')
            next_scenario = None
            scenario_note = None
            if staged['sensor']:
                next_daily = staged['sensor']['daily']
                next_simulation = load_simulator().run(next_daily, 20)
            elif next_analysis and not next_simulation and research_enabled:
                try:
                    next_scenario = load_report_simulator().run(next_analysis)
                except (ValueError, OSError, RuntimeError, ImportError, KeyError) as exc:
                    scenario_note = str(exc) if isinstance(exc, ValueError) else 'Report scenarios are unavailable. Your extracted report values are shown below.'
            # Failed extraction or simulation leaves all prior results intact.
            st.session_state.cg_analysis = next_analysis
            st.session_state.cg_simulation = next_simulation
            st.session_state.cg_daily = next_daily
            st.session_state.cg_report_scenario = next_scenario
            st.session_state.cg_scenario_note = scenario_note
            st.session_state.cg_file_names = list(dict.fromkeys((st.session_state.get('cg_file_names', []) if not extracted else []) + staged['names']))
            chat = st.session_state.chat_store[st.session_state.chat_active]
            if chat['title'] == 'New conversation':
                chat['title'] = Path(staged['names'][0]).stem[:48]
            st.session_state.cg_pending = (
                st.session_state.pop('cg_upload_question', None) or 'Explain my results',
                list(staged['originals'].values()),
            )
            st.session_state.pop('cg_upload_error', None)
    except (DocumentError, ValueError, OSError, ImportError, RuntimeError, KeyError) as exc:
        st.session_state.cg_upload_error = str(exc) if isinstance(exc, ValueError) else 'These files could not be processed. Try the original report PDF and a valid glucose-monitor CSV.'
        st.session_state.pop('cg_upload_question', None)


def show_badge(label, target=st):
    target.markdown(f'<span class="data-badge data-{label.lower()}">{label}</span>', unsafe_allow_html=True)


def show_report_cards(analysis):
    cards = report_cards(analysis)
    if not cards:
        return
    show_badge('Reported')
    columns = st.columns(min(len(cards), 2))
    for index, item in enumerate(cards):
        with columns[index % len(columns)]:
            preparation = item['measurement_context']
            label = item['name'] + (f' · {preparation}' if preparation not in {'unspecified', 'unsupported'} else '')
            st.metric(label, f"{item['comparator']}{item['value']:g} {item['unit'] or '?'}")
            status = {'Above report range': 'Above lab range', 'Below report range': 'Below lab range',
                      'Within report range': 'Within lab range'}.get(item['status'], 'Needs checking')
            st.caption(f"{status} · {item['date'] or 'Date not recorded'}")


def show_snapshot(analysis, result, daily=None):
    generated = result.get('mode') == 'report_scenarios'
    measured = simulated_summary(result) if generated else measured_summary(result, daily)
    a1c, average, in_range = st.columns(3)
    findings = [f for f in report_cards(analysis) if f['test'] == 'hba1c']
    if findings:
        show_badge('Reported', a1c)
    if len(findings) == 1:
        item = findings[0]
        a1c.metric('Latest HbA1c', f"{item['comparator']}{item['value']:g} {item['unit'] or '?'}")
        a1c.caption(item['date'] or 'Date not recorded')
    else:
        a1c.metric('Latest HbA1c', 'Multiple values' if findings else 'Not provided')
    label = 'Simulated' if generated else 'Measured'
    show_badge(label, average)
    show_badge(label, in_range)
    average.metric('Average glucose', f"{measured['mean']:.0f} mg/dL")
    in_range.metric('Time in range', f"{measured['in_range']:.1f}%")
    coverage = f" · {measured['coverage']:.0f}% of 15-minute bins present" if measured['coverage'] is not None else ''
    if generated:
        st.caption(f"Based on reported HbA1c {result['condition']['a1c']:g}% · {len(result['simulations'])} generated research scenarios. No measured glucose history was supplied. Simulated cards show the model's central summary.")
    else:
        st.caption(f"Recorded {measured['start']:%d %b} – {measured['end']:%d %b %Y}{coverage}. Files in this chat are treated as one person's records.")
    return measured


def show_glucose(result, measured):
    first, last = result['point'].index[0], result['point'].index[6]
    generated = result.get('mode') == 'report_scenarios'
    examples = scenario_examples(result)
    st.vega_lite_chart(report_scenario_chart(result) if generated else week_chart(result, history_days=7), width='stretch')
    st.caption(f"{len(examples)} examples from {len(result['simulations'])} generated paths · lower, middle and higher weekly averages. Hover a point for daily details.")
    anchor = 'report date' if generated else 'measured history'
    st.caption(f"{first:%d %b} – {last:%d %b %Y}, after the {anchor}. Dotted grey line: centre. Shading: experimental 80% marginal daily interval, not a probability for each path.")
    show_badge('Simulated' if generated else 'Measured')
    st.write('**Glucose ranges**')
    st.vega_lite_chart(range_bar(measured, simulated=generated), width='stretch')
    st.caption(f"{'Central simulated summary' if generated else 'Recorded readings'} · Low {measured['low']:.1f}% · In range {measured['in_range']:.1f}% · High {measured['high']:.1f}% · Range: 70–180 mg/dL.")
    if generated:
        st.write(f"**Reported:** HbA1c {result['condition']['a1c']:g}% on {result['condition']['date']}. One lab result can fit several possible glucose patterns.")
    else:
        st.write(f"**Measured:** {measured['in_range']:.1f}% of recorded readings were in range; {measured['low']:.1f}% were below 70 mg/dL.")
    weekly_means = [sum(day['glucose'] for day in example['values'])/len(example['values']) for example in examples]
    st.write(f"**Simulated:** these example weekly averages span {min(weekly_means):.0f}–{max(weekly_means):.0f} mg/dL. Food, activity and insulin effects are not modelled.")


def show_sources(message):
    if not message.get('evidence') and not message.get('show_chart'):
        return
    with st.expander('Sources used in this answer'):
        for source in message.get('evidence', []):
            st.markdown(f"[{source['title']}]({source['url']})")
        if message.get('show_chart'):
            st.markdown('[T1DiabetesGranada dataset paper](https://www.nature.com/articles/s41597-023-02737-4)')
            st.caption('Granada supplies the training data; medical references explain measurements. Neither validates a personal forecast.')
            if message.get('scenario_mode'):
                st.markdown('[Generative modelling for a Type 1 diabetes simulator](https://www.nature.com/articles/s43856-024-00476-0)')
                st.caption('Related simulation research. ClinicaGen uses its own HbA1c-conditioned model, selected using validation patients; this is not a reproduction of that paper.')


analysis = st.session_state.get('cg_analysis')
simulation = st.session_state.get('cg_simulation')
scenario = st.session_state.get('cg_report_scenario')
active_result = simulation or scenario
context = build_context(analysis, simulation, linked=bool(analysis and simulation), daily=st.session_state.get('cg_daily'), scenario=scenario)
if st.session_state.get('cg_context_id') != context['fingerprint']:
    st.session_state.cg_context_id = context['fingerprint']
st.session_state.cg_context = context
messages = st.session_state.setdefault('cg_messages', [])
if st.session_state.get('cg_upload_error'):
    st.error(st.session_state.cg_upload_error)
save_chat(st.session_state)
with st.sidebar:
    st.markdown('<div class="cg-brand">ClinicaGen</div>', unsafe_allow_html=True)
    st.caption('A little clarity for your health.')
    st.button('New chat', on_click=reset, type='primary', icon=':material/add:', width='stretch')
    st.markdown('<div class="cg-eyebrow">Your conversations</div>', unsafe_allow_html=True)
    for chat_id, chat in reversed(list(st.session_state.chat_store.items())):
        st.button(chat['title'], key='nav_' + chat_id, width='stretch',
                  type='primary' if chat_id == st.session_state.chat_active else 'tertiary',
                  on_click=select_chat, args=(st.session_state, chat_id))
    st.divider()
    if messages:
        with st.popover('Conversation options', icon=':material/more_horiz:'):
            st.button('Delete this chat', on_click=delete_chat, args=(st.session_state,), width='stretch')
    st.caption('Session-only demo')
    st.caption('Chats are kept while this browser session is open. Refreshing or restarting may clear them.')

st.title('ClinicaGen')
st.caption(st.session_state.chat_store[st.session_state.chat_active]['title'])
if st.session_state.get('cg_file_names'):
    with st.popover('Files in current context', icon=':material/attach_file:'):
        for name in st.session_state.cg_file_names:
            st.text(name)
        st.caption('New report uploads replace the current report set. Earlier messages retain their original results.')
if not messages:
    st.markdown('<div class="cg-welcome"><h2>Make room for<br>a clearer conversation.</h2><p>Ask a question, or attach your diabetes report or glucose-monitor CSV using the + button below.</p></div>', unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown('**Start with your records**')
        st.caption('Attach a PDF, image, text report or measured glucose CSV. Up to 5 files · 10 MB each · 20 MB total.')
    st.caption('Research demonstration · Educational support for conversations with your care team.')
for message_index, message in enumerate(messages):
    with st.chat_message(message['role']):
        for attachment_index, attachment in enumerate(message.get('attachments', [])):
            if isinstance(attachment, str):
                st.text(attachment)
                continue
            st.download_button(
                label='Download ' + attachment['name'],
                data=attachment['data'],
                file_name=attachment['name'],
                mime='application/octet-stream',
                key=f"download_{st.session_state.chat_active}_{message_index}_{attachment_index}",
                icon=':material/download:',
                on_click='ignore',
            )
        saved_analysis = message.get('analysis_snapshot', analysis)
        saved_result = message.get('result_snapshot', active_result)
        if message.get('show_chart') and saved_result:
            measured = show_snapshot(saved_analysis, saved_result, message.get('daily_snapshot', st.session_state.get('cg_daily')))
            show_badge('Simulated')
            st.write('**Possible 7-day glucose scenarios**')
            show_glucose(saved_result, measured)
        else:
            before, heading, after = message['content'].partition('For a 7-day glucose outlook')
            st.markdown(before)
            if message.get('topic') == 'summary' and saved_analysis:
                show_report_cards(saved_analysis)
                st.caption('Automatically extracted from your report; not manually checked.')
            if heading:
                if message.get('scenario_note_snapshot'):
                    st.info(message['scenario_note_snapshot'])
                else:
                    st.markdown(heading + after)
        show_sources(message)

entry = st.chat_input('Ask ClinicaGen', key='cg_composer', max_chars=2000, accept_file='multiple',
                      max_upload_size=10)
question = entry if isinstance(entry, str) else entry.text if entry else None
files = entry.files if entry and not isinstance(entry, str) else []
if files:
    try:
        staged = prepare_uploads([{'name': f.name, 'data': f.getvalue()} for f in files], research_enabled=research_enabled)
        st.session_state.cg_staged = staged
        st.session_state.cg_upload_question = question
        st.rerun()
    except (DocumentError, ValueError) as exc:
        st.error(str(exc))
        st.stop()
pending = st.session_state.pop('cg_pending', None)
if question or pending:
    question = question or pending[0]
    try:
        with st.spinner('Preparing your response…'):
            result = respond(question, context, kb, analysis=analysis, history=messages, compact=True, simulation=active_result)
        messages.extend([{'role': 'user', 'content': question if not pending or question != 'Explain my results' else 'Analyze my files',
                          'attachments': pending[1] if pending else [], 'fingerprint': context['fingerprint']},
                         {'role': 'assistant', 'content': result['text'], 'scenario_mode': bool(scenario), 'analysis_snapshot': analysis, 'result_snapshot': active_result,
                          'daily_snapshot': st.session_state.get('cg_daily'), 'scenario_note_snapshot': st.session_state.get('cg_scenario_note'), **{k: result[k] for k in ('fingerprint', 'topic', 'mode', 'show_chart', 'evidence')}}])
        st.session_state.cg_messages = messages
        chat = st.session_state.chat_store[st.session_state.chat_active]
        if chat['title'] == 'New conversation':
            chat['title'] = question.strip()[:48]
        save_chat(st.session_state)
        st.rerun()
    except ValueError as exc:
        st.error(str(exc))
