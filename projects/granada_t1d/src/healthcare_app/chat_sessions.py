"""Session-only conversation navigation. No files or database are written."""
from uuid import uuid4

FIELDS = ('analysis', 'simulation', 'daily', 'report_scenario', 'scenario_note',
          'messages', 'context_id', 'context', 'upload_error', 'file_names')


def save_chat(state):
    chat_id = state.get('chat_active')
    if chat_id:
        state['chat_store'][chat_id]['state'] = {
            name: state['cg_' + name] for name in FIELDS if 'cg_' + name in state
        }


def select_chat(state, chat_id):
    save_chat(state)
    for key in list(state):
        if key.startswith('cg_'):
            del state[key]
    state['chat_active'] = chat_id
    for name, value in state['chat_store'][chat_id]['state'].items():
        state['cg_' + name] = value


def new_chat(state):
    save_chat(state)
    chat_id = uuid4().hex
    state.setdefault('chat_store', {})[chat_id] = {'title': 'New conversation', 'state': {}}
    select_chat(state, chat_id)


def initialize(state):
    if not state.get('chat_active'):
        new_chat(state)


def delete_chat(state):
    active = state['chat_active']
    remaining = [key for key in state['chat_store'] if key != active]
    if remaining:
        select_chat(state, remaining[-1])
    else:
        new_chat(state)
    del state['chat_store'][active]
