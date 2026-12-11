"""Soft thought metrics and pre-/post-validation accounting. All transports are mocked."""
import io
import json
from types import SimpleNamespace
from urllib import request

import pytest

from stateguard.dagger.actions import action_schema
from stateguard.probes import stage6b_adapter as paired
from stateguard.probes import stage6b_protocol as atoms
from stateguard.probes import stage6c_adapter as adapter
from stateguard.probes import stage6c_protocol as old
from stateguard.probes import stage6c_v2_protocol as new


def document(thought, ops=None, mode='ACT'):
    if ops is None:
        ops = [{'op': 'click', 'x': 12, 'y': 14}]
    return json.dumps(dict(thought=thought, mode=mode, actions=ops), ensure_ascii=True)


def validator(action, normalized):
    proposed = [dict(kind=a['op'], name=a['op']) for a in action['actions'] if a['op'] in atoms.TOOLS]
    if proposed:
        return None, True, True, 'native_office_policy', proposed
    return (*paired.classify(None, 'A', action, action_schema(), 'os', 'test'), [])


def chat(text, finish='stop'):
    return {'choices': [{'finish_reason': finish, 'message': {'content': text, 'reasoning_content': 'PRIVATE_CHANNEL'}}],
            'usage': {'prompt_tokens': 50, 'completion_tokens': 25}}


def clean(text, finish='stop', checker=validator):
    with new.validation_scope(checker):
        result = new.public_response(json.dumps(chat(text, finish)).encode())
    assert b'PRIVATE_CHANNEL' not in result
    return json.loads(result)['choices'][0]


@pytest.mark.parametrize('thought,words,sentences,exceeded', [
    (' '.join(['word'] * 45), 45, 1, True),
    ('I see report.docx. I will open it.', 8, 3, True),
    ('report.docx', 2, 2, False),
    ('', 0, 0, False), ('  \t\n', 0, 0, False), ('...', 0, 0, False),
    ('  A good choice. \n', 3, 1, False),
    ('\ud800', 0, 1, False),
])
def test_accepts_any_public_string_and_preserves_its_characters(thought, words, sentences, exceeded):
    ch = clean(document(thought))
    d = ch['stage6c']
    accepted = json.loads(ch['message']['content'])
    assert d['valid_schema'] and accepted['thought'] == thought
    assert (d['thought_word_count'], d['thought_sentence_count'], d['thought_soft_budget_exceeded']) == (
        words, sentences, exceeded)
    assert d['thought_char_count'] == len(thought)
    assert new.canonical_target_bytes(thought, {'mode': accepted['mode'], 'actions': accepted['actions']}) == ch['message']['content'].encode()


def test_historic_schema_and_targets_remain_unchanged():
    for thought in ('', ' '.join(['w'] * 45), 'A. B. C.'):
        ch = chat(document(thought))['choices'][0]
        assert old.classify_choice(ch, validator)[0] == ''
        assert new.classify_choice(ch, validator)[0] != ''
    decision = {'mode': 'FINISH', 'actions': []}
    assert json.loads(old.canonical_target('  A.  ', decision))['thought'] == 'A.'
    assert json.loads(new.canonical_target('  A.  ', decision))['thought'] == '  A.  '


@pytest.mark.parametrize('thought', [None, 0, True, [], {'unexpected': 'private'}])
def test_non_strings_still_fail_without_exposing_content(thought):
    ch = clean(document(thought, [{'op': 'open_app', 'app': 'writer'}]))
    d = ch['stage6c']
    assert not d['valid_schema'] and d['reason'] == 'invalid_thought'
    assert d['thought_word_count'] is None and d['thought_soft_budget_exceeded'] is None
    assert d['proposed_ops'] == [dict(index=0, op='open_app', kind='open_app')]
    assert not d['semantic_rejected_ops'] and not d['tool_semantic_rejected']
    assert not ch['message']['content']


@pytest.mark.parametrize('text,finish', [('{"thought":"secret', 'stop'), (document('secret'), 'length'),
                                          ('<think>secret</think>' + document('x'), 'stop')])
def test_unknown_diagnostics_remain_unknown_without_free_text(text, finish):
    ch = clean(text, finish)
    d = ch['stage6c']
    assert d['proposal_evidence'] == 'unavailable' and not d['proposed_ops'] and not d['semantic_rejected_ops']
    assert not ch['message']['content'] and d['thought_char_count'] is None
    assert 'secret' not in str(ch)


def test_mixed_burst_does_not_imply_any_tool_rejected_by_its_own_policy():
    ch = clean(document('See the window.', [{'op': 'click','x': 2,'y': 2},{'op': 'open_app','app':'writer'}]))
    d = ch['stage6c']
    assert d['reason'] == 'v2_action_count_or_mixed_tool' and not d['tool_semantic_rejected']
    assert d['proposal_evidence'] == 'complete' and [r['kind'] for r in d['proposed_ops']] == ['gui','open_app']
    assert not d['semantic_rejected_ops']


def test_unknown_op_preserves_recognizable_later_proposals():
    d = clean(document('', [{'op': 'unknown'}, {'op':'open_app','app':'writer'}]))['stage6c']
    assert d['proposal_evidence'] == 'partial' and d['proposed_ops'] == [dict(index=1,op='open_app',kind='open_app')]
    assert d['proposed_tools'] == [dict(kind='open_app',name='open_app')] and not d['semantic_rejected_ops']


def test_single_tool_rejection_survives_validator_without_proposal_names():
    def rejects(action, normalized):
        return None, True, True, 'native_office_policy', []
    ch = clean(document('  private  ', [{'op':'cli_run','command':'PRIVATE_CMD'}]), checker=rejects)
    d = ch['stage6c']
    assert not d['valid_schema'] and d['semantic_rejected_ops'] == d['proposed_ops'] == [
        dict(index=0,op='cli_run',kind='cli_run')]
    assert d['tool_semantic_rejected'] and d['proposed_tools'][0]['kind'] == 'cli_run'
    assert not ch['message']['content'] and 'PRIVATE_CMD' not in str(ch)
    assert d['thought_char_count'] == 11


def test_proposal_and_semantic_counts_can_locate_one_of_several_gui_atoms():
    ops = [{'op':'click','x':0,'y':0}, {'op':'click','x':1920,'y':0}, {'op':'press','key':'a'}]
    d = clean(document('',ops))['stage6c']
    assert len(d['proposed_ops']) == 3 and d['proposal_evidence'] == 'complete'
    assert d['semantic_rejected_ops'] == [dict(index=1,op='click',kind='gui')] and not d['tool_semantic_rejected']


def test_measurement_does_not_weaken_any_action_restrictions():
    d = clean(document(' '.join(['word']*45),[{'op':'cli_run','unknown':'PRIVATE'}]))['stage6c']
    assert d['thought_soft_budget_exceeded'] and not d['valid_schema']
    assert d['semantic_rejected_ops'] == [dict(index=0,op='cli_run',kind='cli_run')]
    assert 'PRIVATE' not in str(d)


def test_opt_in_is_bound_to_frozen_capability_and_sampling():
    assert new.sampling('json_object') == old.sampling('json_object')
    assert new.response_format('json_object') == {'type':'json_object'}
    with pytest.raises(ValueError):
        new.sampling('prompt_only')


def test_success_and_failure_metrics_reach_policy_ledger(tmp_path):
    thought = '  ' + ' '.join(['word'] * 42) + '\t'
    for i,ops in enumerate(([{'op':'press','key':'a'}], [{'op':'cli_run','command':'PRIVATE_CMD'}]),1):
        def respond(req, timeout):
            body = json.loads(req.data)
            assert body['response_format'] == {'type':'json_object'} and body['max_tokens'] == 640
            return io.BytesIO(new.public_response(json.dumps(chat(document(thought,ops))).encode()))
        base = SimpleNamespace(WIRE_BASE='http://localhost:1234/v1',WIRE_MODEL='fixture',
                               request=SimpleNamespace(Request=request.Request,urlopen=respond))
        client = SimpleNamespace(base_url=base.WIRE_BASE,model_name=base.WIRE_MODEL,max_prompt_length=32128,
                                 max_new_tokens=640,timeout=1)
        with new.validation_scope(validator):
            adapter.generate(base,'B',client,SimpleNamespace(id='snapshot'),tmp_path,'json_object',lambda _: ([],{}),i,soft=True)
    rows = [json.loads(s) for s in (tmp_path/'probe_policy.jsonl').read_text().splitlines()]
    thoughts = [json.loads(s) for s in (tmp_path/'public_thoughts.jsonl').read_text().splitlines()]
    assert [r['valid_schema'] for r in rows] == [True,False]
    assert all(r['thought_char_count'] == len(thought) and r['thought_word_count'] == 42 for r in rows)
    assert all(r['thought_soft_budget_exceeded'] is True for r in rows)
    assert [r['proposed_ops'][0]['kind'] for r in rows] == ['gui','cli_run']
    assert len(thoughts) == 1 and thoughts[0]['thought'] == thought
    assert 'PRIVATE_CMD' not in str(rows) + str(thoughts)


@pytest.mark.parametrize('value', ['  Literal <think> label.  ', '  literal </think> tag', '\x00\b\t\n\f\r\\\"  '])
def test_literal_markup_and_control_characters_round_trip_inside_valid_public_json(value):
    result = clean(document(value))
    assert result['stage6c']['valid_schema']
    text = result['message']['content']
    assert json.loads(text) == {'thought':value,'mode':'ACT','actions':[{'op':'click','x':12,'y':14}]}
    assert not any(ord(c)<32 for c in text)
    assert result['stage6c']['thought_char_count'] == len(value)


@pytest.mark.parametrize('text', ['<think>private</think>' + document('Visible.'),
                                  '<think>' + document('Visible.'), document('Visible.') + '</think>'])
def test_a_real_private_block_never_becomes_a_v2_action(text):
    choice = clean(text)
    assert choice['message']['content'] == ''
    assert choice['stage6c']['reason'] == 'private_channel_marker'
    assert set(choice['stage6c']['raw_head_120']) <= {'*'}
