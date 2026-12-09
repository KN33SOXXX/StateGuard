"""Exercise the GUI teacher's raw model response through the installed native compiler."""
import base64
import importlib
import importlib.util
import json
import os
import sys
from contextvars import ContextVar
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pytest

from integrations.structagent import gui_keyboard as kb
from integrations.structagent.dagger import FusionTeacherBackend, GUI_LABEL_ACTOR_TEMPLATE
from stateguard.dagger.actions import from_mas_actions


@pytest.mark.parametrize(('step', 'expected'), [
    ({'action': 'hotkey', 'keys': ['ctrl', 's']}, ('hotkey', ('ctrl', 's'))),
    ({'action': 'hotkey', 'keys': ['enter']}, ('press', ('enter',))),
    ({'action': 'hotkey', 'key': 'Return'}, ('press', ('enter',))),
    ({'action': 'press', 'key': 'Enter'}, ('press', ('enter',))),
    ({'action': 'press', 'args': ['tab']}, ('press', ('tab',))),
    ({'action': 'hotkey', 'keys': ['escape']}, ('press', ('escape',))),
    ({'action': 'hotkey', 'keys': ['backspace']}, ('press', ('backspace',))),
])
def test_keyboard_normalization(step, expected):
    assert kb.normalize_keyboard_action(step) == expected


@pytest.mark.parametrize('step', [
    {'action': 'press'},
    {'action': 'hotkey', 'keys': []},
    {'action': 'press', 'key': 'not-a-real-key'},
    {'action': 'hotkey', 'keys': ['ctrl', None]},
])
def test_malformed_keys_cannot_become_a_partial_keystroke(step):
    with pytest.raises(ValueError):
        kb.normalize_keyboard_action(step)


def test_raw_receipt_counts_even_a_key_with_missing_arguments():
    raw = json.dumps([{'action': 'type', 'text': 'private sample'},
                      {'action': 'press'}, {'action': 'hotkey', 'keys': ['ctrl', 's']}])
    receipt = kb.actor_response_evidence(raw)
    assert receipt['raw_intents'] == [{'index': 1, 'op': 'press'}, {'index': 2, 'op': 'hotkey'}]
    assert 'private sample' not in json.dumps(receipt)


def test_truncated_reply_still_charges_each_complete_keyboard_object_and_retries(native):
    raw = '[{"action":"hotkey","keys":["ctrl","s"]}'
    evidence = kb.actor_response_evidence(raw)
    assert evidence == dict(parse_status='truncated_array', raw_intents=[dict(index=0, op='hotkey')],
                            unparsed_keyboard_marker=False)
    events = []
    with kb.gui_keyboard_overlay(native.actor, native.compiler, receipt_sink=events.append,
                                 get_call_id=lambda: 'truncated'):
        assert native.actor._parse_decomposer_response_with_diagnostics(raw) == ([], ['unparsed_keyboard_reply'])
    assert events == [dict(event='rejected', call_id='truncated', index=0,
                           raw_op='hotkey', reason='unparsed_keyboard_reply')]
    broken = kb.actor_response_evidence('[{"action":"press","keys":')
    assert broken['parse_status'] == 'unparsed' and broken['unparsed_keyboard_marker'] is True
    assert broken['raw_intents'] == []


@pytest.fixture
def native(monkeypatch):
    """Use base26's actual parser/retry/renderer/compiler, with a disconnected SDK.

    Set STRUCTAGENT_ROOT to a local StructAgent checkout when running off-host.
    The GUI and trainer regression interpreters on the experiment host share the
    native source from the official runtime profile.
    """
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    from official_shadow_guard import GUI
    import stage4_collect_guard as guard

    monkeypatch.setattr(guard, 'LAST_TEACHER_HTTP', ContextVar('test_call', default=None))
    roots = [Path(os.environ['STRUCTAGENT_ROOT'])] if 'STRUCTAGENT_ROOT' in os.environ else []
    roots.append(GUI.parent / 'agent')
    spec = importlib.util.find_spec('mm_agents')
    if spec and spec.submodule_search_locations:
        roots.extend(Path(directory).parent for directory in spec.submodule_search_locations)
    path = next((root for root in roots if
                 (root / 'mm_agents/structagent/core/actor/decomposer_actor.py').is_file()), None)
    if path is None:
        pytest.skip('external StructAgent source unavailable; set STRUCTAGENT_ROOT')

    with patch.dict(sys.modules):
        # The normal package __init__ imports the entire VM/planner stack. Load
        # the small native modules from their original files in both interpreters.
        for name in tuple(sys.modules):
            if name == 'mm_agents' or name.startswith('mm_agents.'):
                del sys.modules[name]
        for name in ('mm_agents', 'mm_agents.structagent', 'mm_agents.structagent.core',
                     'mm_agents.structagent.core.actor', 'openai', 'openai.resources',
                     'openai.resources.chat', 'openai.resources.chat.completions'):
            pkg = ModuleType(name)
            pkg.__path__ = [str(path.joinpath(*name.split('.')))] if name.startswith('mm_agents') else []
            sys.modules[name] = pkg
            parent, _, leaf = name.rpartition('.')
            if parent:
                setattr(sys.modules[parent], leaf, pkg)

        class Completions:
            def create(self, **kwargs):
                raise AssertionError('An offline keyboard test cannot dispatch a model request')

        sys.modules['openai.resources.chat.completions'].Completions = Completions
        prefix = 'mm_agents.structagent.core.actor.'
        actor = importlib.import_module(prefix + 'decomposer_actor')
        compiler = importlib.import_module(prefix + 'action_compile')

        class NativeAgent(compiler.ActionCompile):
            def _activate_app_for_domain(self, env, domain):
                raise AssertionError('The GUI-only fixture must not activate an application')

        # The production label adapter guards the intermediate wire format too.
        backend = object.__new__(FusionTeacherBackend)
        backend.gui_only = True
        label_agent = backend._make_label_agent(NativeAgent, [])()
        yield SimpleNamespace(actor=actor, compiler=compiler, guard=guard,
                              agent_type=NativeAgent, label_agent=label_agent)


def compile_wire(native, wire):
    codes = native.label_agent._pa_parse_actor_response(wire, 100, 100, 100, 100)
    return from_mas_actions(codes)['actions']


def actor_reply(native, monkeypatch, replies):
    requests = []

    def reply(**request):
        position = len(requests)
        requests.append(request)
        native.guard.LAST_TEACHER_HTTP.set(f'fixture-{position + 1}')
        return json.dumps(replies[position])
    monkeypatch.setattr(native.actor, '_call_decomposer', reply)
    png = base64.b64decode('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGNgYGAAAAAEAAEnNCcKAAAAAElFTkSuQmCC')
    wire = native.actor.call_decomposer_actor(
        'Fill the field and submit.', 'Submit the field.', png, (100, 100),
        decomposer_client=None, decomposer_model='fixture', task_domain='gimp',
        decomposer_system_template=native.label_agent._load_decomposer_system_template())
    return wire, requests


@pytest.mark.parametrize('text_input', [
    {'action': 'type', 'text': 'field'},
    {'action': 'type', 'text': 'field', 'submit': True},
    {'action': 'type', 'text': 'field\n'},
])
def test_actual_actor_burst_writes_then_presses_enter_exactly_once(native, monkeypatch, text_input):
    events = []
    with kb.gui_keyboard_overlay(native.actor, native.compiler, receipt_sink=events.append,
                                 get_call_id=lambda: 'call-one'):
        wire, requests = actor_reply(native, monkeypatch, [[text_input, {'action': 'press', 'key': 'Return'}]])
        actions = compile_wire(native, wire)
        assert compile_wire(native, wire) == actions
    assert len(requests) == 1
    assert [(a['op'], a.get('key', a.get('text'))) for a in actions if a['op'] != 'wait'] == [
        ('write', 'field'), ('press', 'enter')]
    compiled = [(e['call_id'], e['index'], e['raw_op'], e['compiled_op'])
                for e in events if e['event'] == 'compiled']
    assert compiled == [('call-one', 1, 'press', 'press')]


@pytest.mark.parametrize(('wire', 'expected'), [
    ("press('Return')", {'op': 'press', 'key': 'enter'}),
    ("hotkey('ctrl','s')", {'op': 'hotkey', 'keys': ['ctrl', 's']}),
])
def test_positional_wire_uses_the_student_schema(native, wire, expected):
    with kb.gui_keyboard_overlay(native.actor, native.compiler):
        assert compile_wire(native, 'Action: ' + wire) == [expected]


def test_bad_key_retries_entire_mixed_response_once(native, monkeypatch):
    valid_click = {'action': 'click', 'target': 'field', 'point': [500, 500]}
    events = []
    with native.guard.gui_policy(native.agent_type, keyboard_sink=events.append):
        wire, requests = actor_reply(native, monkeypatch, [
            [valid_click, {'action': 'hotkey'}], {'action': 'hotkey', 'keys': ['ctrl', 's']}])
        assert len(requests) == 2
        assert compile_wire(native, wire) == [{'op': 'hotkey', 'keys': ['ctrl', 's']}]
        assert [(r['event'], r['call_id'], r['index']) for r in events] == [
            ('rejected', 'fixture-1', 1), ('compiled', 'fixture-2', 0)]
        wire, requests = actor_reply(native, monkeypatch, [
            [{'action': 'hotkey'}], [{'action': 'press', 'key': 'not-a-real-key'}]])
        assert len(requests) == 2
        assert '<impossible>' in wire.lower()


@pytest.mark.parametrize('name', ['right_single', 'right_click'])
def test_gui_prompt_and_right_click_survive_the_production_guard(native, monkeypatch, name):
    with native.guard.gui_policy(native.agent_type):
        wire, requests = actor_reply(native, monkeypatch, [
            [{'action': name, 'target': 'field', 'point': [500, 500]}]])
        assert len(requests) == 1
        actions = compile_wire(native, wire)
        assert len(actions) == 1 and actions[0]['op'] == 'click' and actions[0]['button'] == 'right'
        prompt = native.guard.clean_prompt([{'role': 'system', 'content': GUI_LABEL_ACTOR_TEMPLATE}])[0]['content'].lower()
        assert 'press' in prompt and 'enter' in prompt
        assert 'right_single' in prompt or 'right_click' in prompt
        assert 'terminal' in prompt and 'address' in prompt and 'dialog' in prompt
        wire, requests = actor_reply(native, monkeypatch, [
            [{'action': 'open_app', 'app': 'fixture'}], [{'action': 'open_app', 'app': 'fixture'}]])
        assert len(requests) == 2 and '<impossible>' in wire.lower()
