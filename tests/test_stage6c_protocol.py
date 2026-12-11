import io
import json
from types import SimpleNamespace
from unittest.mock import Mock
from urllib import request

import pytest

from stateguard.dagger import actions as gui
from stateguard.probes import stage6b_adapter as paired
from stateguard.probes import stage6b_protocol as atoms
from stateguard.probes import stage6c_adapter as adapter
from stateguard.probes import stage6c_protocol as protocol


def validate(action, normalized):
    if any(a['op'] == 'cli_run' for a in action['actions']):
        return None, True, True, 'native_office_policy', [{'kind': 'cli_run', 'name': 'cli_run'}]
    return (*paired.classify(None, 'A', action, gui.action_schema(), 'os', 'task'), [])


def raw(content, finish='stop', tokens=82):
    return json.dumps({'choices': [{'index': 0, 'finish_reason': finish, 'message': {
        'content': content, 'reasoning_content': 'NOT_A_PUBLIC_DESCRIPTION', 'reasoning': 'PRIVATE_TOKENS'}}],
        'usage': {'prompt_tokens': tokens, 'completion_tokens': 23, 'total_tokens': tokens+23}}).encode()


def response(content, finish='stop'):
    with protocol.validation_scope(validate):
        safe = protocol.public_response(raw(content, finish))
    assert b'NOT_A_PUBLIC_DESCRIPTION' not in safe and b'PRIVATE_TOKENS' not in safe
    return json.loads(safe)['choices'][0]


def answer(thought='A dialog is visible. I will click its button.', mode='ACT', actions=None):
    return atoms.compact(dict(thought=thought, mode=mode,
                              actions=[dict(op='click', x=100, y=200)] if actions is None else actions))


@pytest.mark.parametrize('mode', ['prompt_only', 'json_object'])
def test_payload_control_and_wire_contract(mode):
    req = adapter.make_payload('frozen', [], mode)
    assert req['chat_template_kwargs'] == {'enable_thinking': False}
    assert (req['max_tokens'], req['temperature'], req['top_p'], req['seed']) == (640, 0, 1, 0)
    assert req.get('response_format') == ({'type': 'json_object'} if mode == 'json_object' else None)
    assert protocol.MAX_PROMPT_TOKENS + req['max_tokens'] == protocol.SERVED_CONTEXT_TOKENS
    with pytest.raises(ValueError):
        adapter.make_payload('x', [], 'native')


@pytest.mark.parametrize('thought', ['A menu is visible. I will select it.', 'The font size is 12.5.',
                                      ' '.join(['word'] * 40), '两个句子。这是第二句。'])
def test_valid_public_thought_and_action_projection(thought):
    expected = json.loads(answer(thought))
    choice = response(answer(thought))
    assert json.loads(choice['message']['content']) == expected
    assert list(json.loads(choice['message']['content'])) == ['thought', 'mode', 'actions']
    assert choice['stage6c']['valid_schema']


@pytest.mark.parametrize('content,code', [
    (answer('First. Second. Third.'), 'thought_size_limit'), (answer(' '.join(['word'] * 41)), 'thought_size_limit'),
    (answer(''), 'invalid_thought'), (answer('secret\nline'), 'invalid_thought'),
    ('{"mode":"FINISH","actions":[],"thought":"A menu is visible."}', 'thought_first_contract'),
    ('{"mode":"FINISH","actions":[]}', 'thought_first_contract'), ('{}', 'thought_first_contract'),
    ('[1]', 'wrong_decision_shape'), ('{"thought":"A", "thought":"B","mode":"PROBE","actions":[]}', 'conflicting_fields'),
    (answer(mode='FINISH', actions=[{'op': 'press', 'key': 'enter'}]), 'mode_actions_mismatch'),
    (answer(actions=[{'op': 'cli_run', 'command': 'sensitive'}]), 'native_office_policy'),
    (answer(actions=[{'op': 'click', 'x': 3000, 'y': 0}]), 'action_schema'),
])
def test_any_failure_discards_thought_and_all_arguments(content, code):
    ch = response(content)
    assert ch['message']['content'] == ''
    d = ch['stage6c']
    assert not d['valid_schema'] and d['reason'] == d['json_error_msg'] == code
    assert d['raw_len'] == len(content)
    for k in ('raw_head_120', 'raw_tail_120'):
        assert len(d[k]) == min(120, len(content)) and not (set(d[k]) - set('* {}[],:"'))


@pytest.mark.parametrize('finish,text', [
    ('length', answer('A secret is visible.')),
    ('stop', '<think>private {"mode":"ACT","actions":[]} </think>' + answer()),
    ('stop', '<think>' + answer()), ('stop', '</think>' + answer()),
])
def test_never_salvages_limited_or_private_answers(finish, text):
    d = response(text, finish)
    assert d['message']['content'] == ''
    assert d['stage6c']['reason'] in ('incomplete_generation', 'private_channel_marker')
    if 'think>' in text:
        assert set(d['stage6c']['raw_head_120']) <= {'*'}


@pytest.mark.parametrize('content,err', [
    ('{"thought":"My address is alice@example.com" "mode":"FINISH","actions":[]}', 'expected_comma'),
    ('{"thought" "private/id=555555","mode":"FINISH","actions":[]}', 'expected_colon'),
    ('{"thought":"abc","mode":}', 'expected_value'), ('{supersecret:2}', 'unquoted_key'),
    (answer() + ' private', 'extra_data'), ('{"thought":"sensitive', 'unterminated_string'),
    ('{"thought":"one\nprivate"}', 'invalid_control_character')
])
def test_json_exception_only_keeps_safe_structure_and_absolute_offset(content, err):
    body = '  ```json\n' + content + '\n```'
    d = response(body)['stage6c']
    assert d['reason'] == 'invalid_json' and d['json_error_msg'] == err
    try:
        json.loads(content)
    except json.JSONDecodeError as exc:
        assert d['json_error_pos'] == body.index(content) + exc.pos
    assert d['raw_len'] == len(body)
    assert set(d['raw_head_120'] + d['raw_tail_120']) <= set('* {}[],:"')


def test_masking_quoted_punctuation_and_long_secrets():
    private = 'private punctuation[{]},: and\\\" then "quoted" abc@example.com secret123'
    text = '{"thought":' + json.dumps(private * 10) + ',"actions":['
    d = response(text)['stage6c']
    assert d['raw_len'] == len(text) and len(d['raw_head_120']) == len(d['raw_tail_120']) == 120
    assert d['raw_head_120'].startswith('{"*******":"') and set(d['raw_head_120'][12:]) == {'*'}


@pytest.mark.parametrize('ops', [
    [{'op': 'press', 'key': 'a'}] * 6,
    [{'op': 'cli_run', 'command': 'ls .'}, {'op': 'press', 'key': 'a'}],
    [{'op': 'cli_run', 'command': 'ls .'}] * 2,
])
def test_protocol_burst_rejections_are_independent_of_semantic_rejections(ops):
    d = response(answer(actions=ops))['stage6c']
    assert d['reason'] == 'v2_action_count_or_mixed_tool' and d['tool_semantic_rejected'] is False
    assert len(d['proposed_tools']) == sum(op['op'] in atoms.TOOLS for op in ops)


def test_retains_existing_gui_aliases():
    ch = response(answer(actions=[{'action': 'double_click', 'arguments': {'x': 4, 'y': 3}}]))
    assert json.loads(ch['message']['content'])['actions'] == [{'op': 'doubleClick', 'x': 4, 'y': 3}]


def test_meter_requires_bound_validation_and_rejects_without_raw_output():
    with pytest.raises(RuntimeError, match='validation scope'):
        protocol.public_response(raw(answer()))
    with protocol.validation_scope(validate):
        with pytest.raises(ValueError, match='one backend choice'):
            protocol.public_response(b'{"choices":[]}')


@pytest.mark.parametrize('accepted', [True, False])
def test_single_mocked_transport_and_private_trajectory(tmp_path, accepted):
    args = [] if accepted else [dict(op='cli_run', command='SECRET_CLI')]
    content = answer('The menu is open. I will stop.', mode='FINISH' if accepted else 'ACT', actions=args)
    request_log = []
    def endpoint(req, timeout):
        request_log.append(json.loads(req.data))
        return io.BytesIO(protocol.public_response(raw(content)))
    base = SimpleNamespace(WIRE_BASE='http://localhost:1234/v1', WIRE_MODEL='fixture',
                           request=SimpleNamespace(Request=request.Request, urlopen=endpoint))
    client = SimpleNamespace(base_url=base.WIRE_BASE, model_name=base.WIRE_MODEL, max_prompt_length=32128,
                             max_new_tokens=640, timeout=5)
    snapshot = SimpleNamespace(id='public_test_frame')
    with protocol.validation_scope(validate):
        output = adapter.generate(base, 'A', client, snapshot, tmp_path, 'json_object', lambda _: ([], {}), 1)
    assert len(request_log) == 1 and output['valid_schema'] is accepted
    policy = json.loads((tmp_path / 'probe_policy.jsonl').read_text())
    assert policy['valid_schema'] is accepted and policy['policy_call'] == 1
    thoughts = tmp_path / 'public_thoughts.jsonl'
    assert thoughts.exists() is accepted
    if accepted:
        t = json.loads(thoughts.read_bytes())
        assert t['target_json'] == output['text'] and t['thought'] == json.loads(content)['thought']
        assert output['decision'] == {'mode': 'FINISH', 'actions': []}
    else:
        assert 'SECRET_CLI' not in str(output) + str(policy)
        assert 'The menu is open' not in str(output) + str(policy)


def test_old_prompt_limit_stops_before_dispatch(tmp_path):
    client = SimpleNamespace(max_prompt_length=30720, max_new_tokens=640)
    with pytest.raises(paired.InputContextError):
        adapter.check_context(tmp_path, SimpleNamespace(id='x'), 'B', client)
    err = json.loads((tmp_path/'prompt_context_error.json').read_bytes())
    assert err['max_prompt_tokens'] == 32128 and not err['request_dispatched']


def test_prompt_keeps_examples_and_supplies_a_public_description():
    for offered in (set(), set(atoms.TOOLS)):
        msg = adapter.system_prompt('', offered)
        assert 'private reasoning' in msg and 'Keep internal reasoning' not in msg
        assert '"thought":' in msg and '40 words' in msg and 'two sentences' in msg
        for name in offered | set(atoms.GUI):
            assert '"op":"' + name + '"' in msg


def test_canonical_utf8_target_is_identical_in_vllm_receipt_and_sft():
    thought = 'The résumé is visible. I will click.'
    decision = {'actions': [{'y': 2, 'button': 'left', 'x': 1, 'op': 'click'}], 'mode': 'ACT'}
    expected = ('{"thought":"The résumé is visible. I will click.","mode":"ACT","actions":'
                '[{"op":"click","x":1,"y":2,"button":"left"}]}').encode('utf-8')
    assert protocol.canonical_target_bytes(thought, decision) == expected
    assert protocol.canonical_target(thought, decision).encode('utf-8') == expected
    assert response(answer(thought, actions=decision['actions']))['message']['content'].encode('utf-8') == expected
