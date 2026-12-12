"""Exercise escalation through the student context and its serialized request, without a service."""
from contextlib import nullcontext
import io
import json
from types import SimpleNamespace
from urllib.request import Request

from stateguard.dagger import policy
from stateguard.probes import stage6c_adapter as adapter, stage6c_protocol as wire
from stateguard.probes import stage7a_protocol as v2
from stateguard.probes.stage7av4_feedback import EscalatingHistory, example_action
from tests.test_stage7av3_feedback import snap, history_text


def test_two_rejections_append_warning_to_end_of_real_next_user_message(tmp_path, monkeypatch):
    prompts, replies = [], []
    def respond(request, timeout):
        body = json.loads(request.data)
        assert body['temperature'] == 0 and body['messages'][-1]['role'] == 'user'
        prompt = body['messages'][-1]['content']
        assert prompt[-1]['type'] == 'text'
        prompts.append(prompt[-1]['text'])
        atom, description = replies.pop(0)
        raw = json.dumps(dict(choices=[dict(finish_reason='stop', message={'content': json.dumps(
            dict(thought=description, mode='ACT', actions=[atom]))})], usage=dict(prompt_tokens=42,completion_tokens=15)))
        return io.BytesIO(wire.public_response(raw, soft=True, fingerprint_actions=True))

    def messages(group, snapshot, mode):
        convo = policy.student_messages(snapshot, history_limit=8)
        convo[-1]['content'] = [dict(type='image_url', image_url={'url':'fixture'}),
            dict(type='text', text=convo[-1]['content']+'\nPrior guest tool results: []')]
        return convo, {}

    base = SimpleNamespace(WIRE_BASE='http://fixture.invalid', WIRE_MODEL='fixture',
        request=SimpleNamespace(Request=Request, urlopen=respond), normalize_tool=lambda *a: None,
        messages=messages, schema=lambda *a: {}, domain_tool_prompt=lambda d:'', generation=None,
        install_student=lambda *a, **kw: nullcontext(), tool_feedback=lambda d: [])
    monkeypatch.setattr(adapter.paired, 'bind', lambda *a: nullcontext((None,set())))
    monkeypatch.setattr(adapter.paired, 'schemas', lambda *a: {})
    monkeypatch.setattr(adapter.paired, 'proposed_tools', lambda *a: [])
    def classify(base, group, action, cfg, domain, tid):
        if action['actions'][0]['op']=='open_app':
            return None, False, True, 'invalid_tool_signature'
        return action, True, False, None
    monkeypatch.setattr(adapter.paired, 'classify', classify)
    ss = snap(tmp_path)
    immutable = ss.payload
    denied = dict(op='open_app',app='PRIVATE_FIXTURE')
    gui = dict(op='click',x=200,y=350)
    client = SimpleNamespace(base_url=base.WIRE_BASE,model_name=base.WIRE_MODEL,
                             max_prompt_length=31744,max_new_tokens=1024,timeout=1)
    for attempt, sequence in [('one',[denied,denied,denied,gui,gui]),('retry',[gui])]:
        path = tmp_path/attempt
        path.mkdir()
        (path/'attempt.json').write_text(json.dumps(dict(task_id='office-fixture',domain='os')))
        replies.extend((atom, f'A visible document {i}.') for i,atom in enumerate(sequence))
        with adapter.student_context(base,'B',path,'json_object','os','office-fixture',soft=True,protocol=v2,
                                     prompt_builder=lambda *args:'Office fixture',feedback_factory=EscalatingHistory):
            for _ in sequence:
                base.generation('B',client,ss,path,'native')
    assert len(prompts) == 6 and not replies and ss.payload == immutable
    assert all('PRIVATE_FIXTURE' not in prompt for prompt in prompts)
    hint = history_text(prompts[1])[0]['feedback']
    assert 'REJECTED (invalid_tool_signature)' in hint
    assert json.loads(hint.split('syntax example only: ')[1]) == dict(op='open_app',app='libreoffice_writer')
    for idx in (0,1,4,5):
        assert 'BLOCKED:' not in prompts[idx]
    for idx,n in ((2,2),(3,3)):
        history,warning = prompts[idx].rsplit('\n',1)
        assert history.endswith('Prior guest tool results: []')
        assert warning.startswith('BLOCKED:') and f'rejected {n} consecutive times' in warning
        assert 'Do not call open_app again.' in warning and 'or office_tool if offered' in warning
        assert 'same task permissions' in warning
    rows = [json.loads(l) for l in (tmp_path/'one'/'stage7av3_feedback.jsonl').read_text().splitlines()]
    assert [r['rejected_streak'] for r in rows] == [1,2,3,0,0]
    assert [r['escalation_for_policy_call'] for r in rows] == [None,None,2,3,None]
    assert [r['escalation_repeats'] for r in rows] == [0,0,2,3,0]
    assert [r['escalation_tool'] for r in rows] == [None,None,'open_app','open_app',None]
    assert rows[2]['presented_rejection_calls'] == [1,2]


def test_consecutive_hash_and_reason_are_both_required(tmp_path):
    state = EscalatingHistory()
    ss = snap(tmp_path)
    def record(call,digest,reason):
        return state.record(call,ss,dict(reason=reason,action_sha256=digest,valid_schema=False,
            semantic_rejected_ops=[dict(kind='cli_run')]))['rejected_streak']
    a,b = 'a'*64,'b'*64
    assert record(1,a,'invalid_tool_signature') == 1
    assert record(2,b,'invalid_tool_signature') == 1
    assert record(3,b,'path_outside_workspace') == 1
    assert record(4,b,'path_outside_workspace') == 2
    assert record(5,None,'path_outside_workspace') == 0
    assert record(6,b,'path_outside_workspace') == 1
    assert record(8,b,'path_outside_workspace') == 1


def test_office_example_uses_a_registered_name_and_public_fixture_values():
    exact = dict(proposed_tools=[dict(kind='office_tool', name='calc_split_text')])
    atom = example_action('office_tool',exact,'libreoffice_calc')
    assert atom['name'] == 'calc_split_text' and atom['arguments']['src_col'] == 'A'
    unknown = dict(proposed_tools=[dict(kind='office_tool',name='PRIVATE')])
    fallback = example_action('office_tool',unknown,'libreoffice_impress')
    assert fallback['name'] == 'impress_set_notes' and 'PRIVATE' not in json.dumps(fallback)
