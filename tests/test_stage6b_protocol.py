import io
import json
from types import SimpleNamespace
from unittest.mock import Mock
from urllib import request

import pytest

from stateguard.dagger import actions
from stateguard.probes import stage6b_adapter as adapter
from stateguard.probes import stage6b_protocol as wire


FINISH = '{"mode":"FINISH","actions":[]}'


def clean(text, finish='stop', **extra):
    raw = json.dumps({'choices': [{'index': 0, 'finish_reason': finish,
                                   'message': dict(content=text, **extra)}],
                      'usage': {'prompt_tokens': 5, 'completion_tokens': 12}})
    return json.loads(wire.public_response(raw.encode()))['choices'][0]


@pytest.mark.parametrize('text,method', [
    (FINISH, 'json'), ('<think>hidden</think>' + FINISH, 'json'),
    ('hidden</THINK>Here is the action: ' + FINISH, 'trailing_object'),
    ('Here:\n```json\n' + FINISH + '\n```\nEnd.', 'markdown_fence'),
    ('{"mode":"ACT","actions":[{"op":"write","text":"A } and { in a string"}]}', 'json'),
])
def test_separates_only_one_complete_public_final(text, method):
    result = clean(text, reasoning_content='SECRET')
    assert result['stage6b']['extraction'] == method
    assert result['stage6b']['separate_reasoning_nonempty']
    assert 'SECRET' not in str(result) and 'hidden' not in str(result)
    assert json.loads(result['message']['content'])['mode'] in ('FINISH', 'ACT')


@pytest.mark.parametrize('text,finish', [
    (FINISH, 'length'), ('<think>' + FINISH, 'stop'), ('<think>A</think><think>' + FINISH, 'stop'),
    ('', 'stop'), ('```json\n' + FINISH, 'stop'), (FINISH + '\n' + FINISH, 'stop'),
    ('[' + FINISH, 'stop'), ('{"candidate":' + FINISH, 'stop'), (FINISH + ' trailing text', 'stop'),
    ('{"mode":"FINISH","mode":"ACT","actions":[]}', 'stop'), ('<think>' + FINISH + '</think>', 'stop'),
    ('{"mode":"ACT","actions":[{"op":"write","text":"x","reasoning":"private"}]}', 'stop'),
    ('{"mode":"ACT","actions":[{"op":"click","x":NaN,"y":5}]}', 'stop')
])
def test_no_guess_from_truncated_private_ambiguous_or_extra_fields(text, finish):
    result = clean(text, finish, reasoning_content=FINISH)
    assert result['message']['content'] == ''
    assert result['stage6b']['status'] != 'parsed'


@pytest.mark.parametrize('proposal,expected', [
    ({'TYPE': 'Double_Click', 'arguments': {'X': 6, 'Y': 7}}, {'op': 'doubleClick', 'x': 6, 'y': 7}),
    ({'op': 'CLI_RUN', 'Cmd': 'ls .'}, {'op': 'cli_run', 'command': 'ls .'}),
    ({'action': 'open_app', 'app_name': 'LibreOffice Writer', 'Path': 'draft.odt'},
     {'op': 'open_app', 'app': 'libreoffice_writer', 'file_path': 'draft.odt'}),
    ({'op': 'office_tool', 'toolName': 'calc_new_sheet', 'args': {'sheet_name': 'Report'}},
     {'op': 'office_tool', 'name': 'calc_new_sheet', 'arguments': '{"sheet_name":"Report"}'}),
    ({'op': 'editJSON', 'filePath': 'local.json', 'operation': 'append_entry', 'data': {'key': 'a'}},
     {'op': 'edit_json', 'path': 'local.json', 'operation': 'append_entry', 'data': '{"key":"a"}'}),
])
def test_lossless_named_arguments(proposal, expected):
    assert wire.action_op(proposal) == expected


@pytest.mark.parametrize('op', [
    {'op': 'click', 'target': 'button'}, {'op': 'click', 'bbox': [5, 5, 8, 8]},
    {'op': 'click', 'x': 4, 'arguments': {'X': 4, 'y': 7}}, {'op': 'click', 'type': 'press', 'key': 'enter'},
    {'op': 'office_tool', 'name': 'one', 'toolName': 'two', 'args': {}},
])
def test_no_invented_coordinates_or_conflicting_names(op):
    with pytest.raises(wire.InvalidFinal):
        wire.action_op(op)


def group_schema():
    cfg = actions.action_schema()
    variants = cfg['properties']['actions']['items']['anyOf']
    for name, keys in {'cli_run': ['command'], 'open_app': ['app'], 'office_tool': ['name', 'arguments']}.items():
        fields = {key: {'type': 'string'} for key in keys}
        if name == 'open_app':
            fields['app']['enum'] = list(wire.APP_NAMES)
        variants.append(dict(type='object', required=['op', *keys], additionalProperties=False,
                             properties=dict(op={'const': name}, **fields)))
    return cfg


@pytest.mark.parametrize('op', [
    {'op': 'click', 'x': [20, 22], 'y': [40, 42]}, {'op': 'click', 'x': 1920, 'y': 500},
    {'op': 'click', 'x': 250, 'y': -1},
])
def test_unusable_points_are_not_transformed(op):
    value, envelope, sem, _ = adapter.classify(None, 'A', dict(mode='ACT', actions=[op]), actions.action_schema(), 'os', 'id')
    assert value is None and not envelope and not sem


@pytest.mark.parametrize('tool', [{'op': 'office_tool', 'arguments': '{}'}, {'op': 'open_app', 'app': 'gimp'}])
def test_rejection_keeps_explicit_proposal_even_in_a_mixed_burst(tool):
    answer = clean(wire.compact(dict(mode='ACT', actions=[{'op': 'click', 'arguments': {'x': 3, 'y': 5}}, tool])))
    assert [p['kind'] for p in answer['stage6b']['proposed_tools']] == [tool['op']]
    assert adapter.classify(None, 'B', json.loads(answer['message']['content']), group_schema(), 'os', 'id') == (
        None, False, True, 'invalid_tool_signature')


@pytest.mark.parametrize('err,reason', [
    ('Unsupported find expression', 'unsupported_find_expression'),
    ('Unsupported shell syntax', 'unsupported_shell_syntax'), ('Expected one local path', 'expected_one_local_path'),
    ('Path outside this task workspace', 'path_outside_workspace'),
])
def test_valid_tool_envelope_does_not_override_frozen_restriction(err, reason):
    base = SimpleNamespace(normalize_tool=Mock(side_effect=ValueError(err)))
    dec = dict(mode='ACT', actions=[{'op': 'cli_run', 'command': 'ls .'}])
    assert adapter.classify(base, 'B', dec, group_schema(), 'os', 'id') == (None, True, True, reason)
    base.normalize_tool.assert_called_once_with(dec['actions'][0], 'os', 'id')


def test_tool_proposals_do_not_require_a_valid_envelope_and_remain_private():
    out = clean('{"mode":"ACT","actions":[{"op":"cli_run","unknown":"SECRET"}]}')
    assert out['message']['content'] == ''
    assert out['stage6b']['proposed_tools'] == [{'kind': 'cli_run', 'name': 'cli_run'}]
    assert out['stage6b']['tool_semantic_rejected'] and 'SECRET' not in str(out)


def test_schema_registry_and_prompt_share_exact_names():
    available = set(wire.TOOLS)
    msg = adapter.prompt('Office actions.', '', available)
    examples = [json.loads(line) for line in msg.splitlines() if line.startswith('{')]
    assert {r['op'] for r in examples} == set(wire.GUI) | available
    for atom in examples:
        if atom['op'] in wire.GUI:
            actions.parse_action(wire.compact(dict(mode='ACT', actions=[atom])))
    gui = adapter.prompt('Office actions.', '', set())
    assert all('"op":"' + k + '"' not in gui for k in wire.TOOLS)
    assert '4 short points' in gui and '4 short points' in msg


def test_all_added_tasks_remain_bound_without_granting_editor_configuration(monkeypatch):
    tools = SimpleNamespace(scope=lambda d: (set(wire.TOOLS), set()))
    assert len(adapter.ADDED_DOMAINS) == 10
    for tid, domain in adapter.ADDED_DOMAINS.items():
        assert 'edit_json' not in adapter.task_tools(tools, domain, tid)
    assert 'edit_json' in adapter.task_tools(tools, 'vs_code', adapter.KEYBINDING_TASK)


def test_reject_unexpected_base(tmp_path):
    p = tmp_path / 'other.py'
    p.write_text('x=1')
    with pytest.raises(ValueError, match='digest'):
        adapter.tool_module(SimpleNamespace(__file__=p, normalize_tool=wire.action_op))


@pytest.mark.parametrize('observed_input', [5, 8192, 8193, 8347, 30720])
def test_shared_sampling_single_request_and_receipt(tmp_path, observed_input):
    calls = []
    def urlopen(req, timeout):
        calls.append(json.loads(req.data))
        assert timeout == 8
        return io.BytesIO(wire.public_response(json.dumps({'choices': [{'index': 0, 'finish_reason': 'stop',
            'message': {'content': FINISH, 'reasoning_content': 'SECRET'}}],
            'usage': {'prompt_tokens': observed_input, 'completion_tokens': 12}}).encode()))
    base = SimpleNamespace(request=SimpleNamespace(Request=request.Request, urlopen=urlopen),
                           WIRE_BASE='http://localhost:1234/v1', WIRE_MODEL='fake')
    client = SimpleNamespace(base_url=base.WIRE_BASE, model_name='fake', max_prompt_length=wire.MAX_PROMPT_TOKENS,
                             max_new_tokens=wire.MAX_COMPLETION_TOKENS, timeout=8)
    snap = SimpleNamespace(id='frame', data=lambda: {'domain': 'os', 'task_id': 't'})
    for group in 'AB':
        response = adapter.generate(base, lambda *a: ([], {}), actions.action_schema(), group, client, snap, tmp_path, 'native')
        assert response['valid_schema'] and response['decision']['mode'] == 'FINISH'
    assert len(calls) == 2 and calls[0] == calls[1]
    assert calls[0]['max_tokens'] == 2048 and calls[0]['chat_template_kwargs'] == dict(enable_thinking=True)
    rows = (tmp_path / 'probe_policy.jsonl').read_text()
    assert 'SECRET' not in rows
    assert all(r['policy_outcome'] == 'accepted' and not r['tool_semantic_rejected'] for r in map(json.loads, rows.splitlines()))


@pytest.mark.parametrize('outcome,marker,expected', [
    ('failed', {'app': 'os', 'ok': False, 'focus_verified': False, 'failure_type': 'no_window'}, 'no_window'),
    ('returned', {'app': 'libreoffice_calc', 'ok': True, 'focus_verified': True, 'failure_type': None}, None),
    ('unknown', None, None),
])
def test_window_receipt_separates_actual_dispatch_from_success(outcome, marker, expected):
    data = {'probe_tool': {'dispatched': True, 'outcome': outcome},
            'tool_receipt': {'return_code': 0, 'output': '__OPEN_APP__' + json.dumps(marker) if marker else ''}}
    result = adapter.open_app_evidence(data)
    assert result['dispatched'] and result['outcome'] == outcome
    assert result['failure_type'] == expected and result['marker_ok'] is (marker['ok'] if marker else None)


def test_submission_uses_enumerated_office_name_only():
    schema = group_schema()
    props = schema['properties']['actions']['items']['anyOf'][-1]['properties']
    props['name']['enum'] = ['calc_new_sheet']
    decision = dict(mode='ACT', actions=[{'op': 'office_tool', 'name': 'calc_new_sheet', 'arguments': '{}'}])
    assert adapter.proposed_tools({'proposed_tools': []}, wire.compact(decision), schema) == [
        {'kind': 'office_tool', 'name': 'calc_new_sheet'}]
    decision['actions'][0]['name'] = 'unknown'
    assert adapter.proposed_tools({'proposed_tools': []}, wire.compact(decision), schema)[0]['name'] == 'office_tool'


def test_unrepresentable_number_does_not_abort_rollout():
    out = clean('{"mode":"ACT","actions":[{"op":"click","x":1e9999,"y":5}]}')
    assert not out['message']['content'] and out['stage6b']['status'] == 'invalid_json_value'


@pytest.mark.parametrize('group', ['A', 'B'])
def test_both_groups_require_a_real_containment_checker(group):
    with pytest.raises(ValueError, match='containment'):
        with wire.install_desktop(None, group, domain='os', task_id='test', check_containment=None):
            pass


def test_complete_response_examples_are_identical_for_both_conditions():
    prompts = [adapter.prompt('', '', offered).splitlines() for offered in (set(), set(wire.TOOLS))]
    whole = [[r for r in rows if r.startswith('Whole ')] for rows in prompts]
    assert len(whole[0]) == 2 and whole[0] == whole[1]
    assert actions.parse_action(whole[0][0][whole[0][0].index('{'):])['mode'] == 'ACT'
    assert all(wire.compact(dict(mode=m, actions=[])) in whole[0][1] for m in ('PROBE', 'FINISH', 'ABSTAIN'))


@pytest.mark.parametrize('group', ['A', 'B'])
def test_same_bound_instance_is_checked_before_every_frame_and_atom(group, monkeypatch):
    from contextlib import contextmanager
    from sys import modules
    from unittest.mock import patch

    class Desktop:
        env = object()
        task_id = 't'

        def observe(self):
            return 'frame'

        def execute(self, op):
            return {'executed': True}

    @contextmanager
    def native(group, domain, checker):
        if group == 'A':
            yield
        else:
            obs, exe = Desktop.observe, Desktop.execute
            def see(self):
                checker(self.env)
                return obs(self)
            def run(self, op):
                checker(self.env)
                return exe(self, op)
            with patch.object(Desktop, 'observe', see), patch.object(Desktop, 'execute', run):
                yield

    @contextmanager
    def bound(*args):
        yield None, set()

    monkeypatch.setitem(modules, 'integrations.structagent.dagger', SimpleNamespace(DesktopAdapter=Desktop))
    monkeypatch.setattr(adapter, 'bind', bound)
    checker = Mock()
    desktop = Desktop()
    with wire.install_desktop(SimpleNamespace(install_desktop=native), group, domain='os', task_id='t', check_containment=checker):
        assert desktop.observe() == 'frame'
        assert desktop.execute({'op': 'press', 'key': 'a'}) == {'executed': True}
        assert checker.call_count == 2 and all(call.args == (desktop.env,) for call in checker.call_args_list)
        desktop.task_id = 'another'
        with pytest.raises(ValueError, match='registration'):
            desktop.observe()
    assert desktop.observe() == 'frame'


@pytest.mark.parametrize('configured,observed,expected_reason,calls', [
    (8192, 8347, 'client_budget_mismatch', 0),
    (30720, 30721, 'returned_usage_exceeds_served_budget', 1),
])
def test_client_or_service_context_error_is_technical(tmp_path, configured, observed, expected_reason, calls):
    response = wire.public_response(json.dumps({'choices': [{'finish_reason': 'stop', 'message': {'content': FINISH}}],
        'usage': {'prompt_tokens': observed}}).encode())
    req = SimpleNamespace(Request=request.Request, urlopen=Mock(return_value=io.BytesIO(response)))
    base = SimpleNamespace(request=req, WIRE_BASE='http://localhost:1234/v1', WIRE_MODEL='fixture')
    student = SimpleNamespace(base_url=base.WIRE_BASE, model_name=base.WIRE_MODEL, max_prompt_length=configured,
                              max_new_tokens=wire.MAX_COMPLETION_TOKENS, timeout=3)
    snap = SimpleNamespace(id='snap', data=lambda: {'domain': 'os', 'task_id': 't'})
    assert not issubclass(adapter.InputContextError, Exception)
    with pytest.raises(adapter.InputContextError, match=expected_reason):
        adapter.generate(base, lambda *a: ([], {}), actions.action_schema(), 'A', student, snap, tmp_path, 'native')
    assert req.urlopen.call_count == calls
    record = json.loads((tmp_path / 'prompt_context_error.json').read_bytes())
    assert record['reason'] == expected_reason and record['max_prompt_tokens'] == 32768 - 2048 == 30720
    assert record['request_dispatched'] == bool(calls)
    assert record['observed_prompt_tokens'] == (observed if calls else None)
    assert not (tmp_path / 'probe_policy.jsonl').exists()
