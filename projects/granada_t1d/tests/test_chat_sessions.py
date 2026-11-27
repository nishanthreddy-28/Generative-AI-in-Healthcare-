"""Session navigation must preserve results without sharing patient context."""
from healthcare_app.chat_sessions import initialize, new_chat, select_chat, delete_chat
from test_clinicagen import start, stage, button


def test_navigation_preserves_context_and_delete_selects_remaining_chat():
    state = {}
    initialize(state)
    first = state['chat_active']
    state['cg_messages'] = [{'content': 'first'}]
    state['cg_analysis'] = {'fingerprint': 'first'}
    new_chat(state)
    second = state['chat_active']
    assert 'cg_analysis' not in state and 'cg_messages' not in state
    state['cg_messages'] = [{'content': 'second'}]
    select_chat(state, first)
    assert state['cg_messages'][0]['content'] == 'first'
    assert state['cg_analysis']['fingerprint'] == 'first'
    delete_chat(state)
    assert first not in state['chat_store'] and state['chat_active'] == second
    assert state['cg_messages'][0]['content'] == 'second'
    assert 'cg_analysis' not in state


def test_ui_switches_chats_and_preserves_historical_result_snapshots():
    app = start()
    september = b'Report date: 2026-09-01\nHbA1c 8.1 % 4-6'
    october = b'Report date: 2026-10-01\nHbA1c 7.4 % 4-6'
    stage(app, [{'name': 'report.txt', 'data': september}])
    first = app.session_state.chat_active
    original = app.session_state.cg_messages[-1]['result_snapshot']['condition'].copy()
    stage(app, [{'name': 'report.txt', 'data': october}])
    assert not app.exception and len(app.session_state.cg_messages) == 4
    assert app.session_state.cg_messages[1]['result_snapshot']['condition'] == original
    assert len(app.get('vega_lite_chart')) == 4
    button(app, 'New chat').click().run()
    second = app.session_state.chat_active
    assert second != first and not app.session_state.cg_context['has_reports']
    assert not app.get('vega_lite_chart')
    assert not app.get('download_button')
    app.button(key='nav_' + first).click().run()
    assert not app.exception and app.session_state.cg_analysis['findings'][0]['value'] == 7.4
    assert len(app.session_state.cg_messages) == 4 and len(app.get('vega_lite_chart')) == 4
    assert [item.label for item in app.get('download_button')] == ['Download report.txt'] * 2
    assert [app.session_state.cg_messages[i]['attachments'][0]['data'] for i in (0, 2)] == [september, october]
    app.button(key='nav_' + second).click().run()
    assert not app.exception and not app.session_state.cg_messages
    assert not app.session_state.cg_context['has_reports']
