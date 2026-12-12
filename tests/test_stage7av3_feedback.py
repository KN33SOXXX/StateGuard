"""Public rejection feedback through the normal student context and serialized request body."""
from contextlib import nullcontext
import hashlib
import io
import json
from types import SimpleNamespace
from urllib.request import Request

import pytest
from stateguard.dagger import policy
from stateguard.dagger.contracts import Observation, Scope, Snapshot
from stateguard.probes import stage6c_adapter as adapter, stage6c_protocol as wire
from stateguard.probes import stage7a_protocol as v2
from stateguard.probes.stage7av3_feedback import RejectionHistory, rejection


def snap(directory, history=()):
    image = directory/'fixture.png'
    image.write_bytes(b'public test frame')
    return Snapshot.build(task_id='office-fixture', instruction='Edit a file', domain='os',
        scope=Scope('fixture'), observation=Observation(10, str(image), hashlib.sha256(image.read_bytes()).hexdigest(), ''),
        history=list(history), memory={}, progress_alert=None, round_id=0, student_version='S0', split='test')


def history_text(prompt):
    return json.loads(prompt.rsplit('\nActual history:\n',1)[1].split('\nOwn memory:\n',1)[0])


def diag(valid, why=None):
    return dict(valid_schema=valid, reason=why, semantic_rejected_ops=[], action_sha256=None)


def test_previous_rejection_at_next_http_call_and_attempt_isolation(tmp_path, monkeypatch):
    seen = []
    responses = []
    denied = dict(op='cli_run', command='PRIVATE FIXTURE PATH')
    def respond(request, timeout):
        seen.append(json.loads(request.data)['messages'])
        op, word = responses.pop(0)
        choice = dict(message=dict(content=json.dumps(dict(thought=word, mode='ACT', actions=[op]))), finish_reason='stop')
        raw = json.dumps(dict(choices=[choice],usage=dict(prompt_tokens=125, completion_tokens=20))).encode()
        return io.BytesIO(wire.public_response(raw, soft=True, fingerprint_actions=True))
    base = SimpleNamespace(WIRE_BASE='http://fixture.invalid', WIRE_MODEL='fixture',
        request=SimpleNamespace(Request=Request, urlopen=respond), normalize_tool=lambda *a: None,
        schema=lambda *a: {}, domain_tool_prompt=lambda d:'', generation=None,
        install_student=lambda *a, **kw: nullcontext(), tool_feedback=lambda d: [])
    def base_messages(group, snapshot, mode):
        convo = policy.student_messages(snapshot, history_limit=8)
        convo[-1]['content'] = [dict(type='text',text=convo[-1]['content'])]
        return convo, {}
    base.messages = base_messages
    client = SimpleNamespace(base_url=base.WIRE_BASE, model_name=base.WIRE_MODEL,
                             max_prompt_length=31744, max_new_tokens=1024, timeout=1)
    monkeypatch.setattr(adapter.paired, 'bind', lambda *a: nullcontext((None, set())))
    monkeypatch.setattr(adapter.paired, 'schemas', lambda *a: {})
    monkeypatch.setattr(adapter.paired, 'proposed_tools', lambda *a: [])
    def classify(base, group, action, cfg, domain, tid):
        if action['actions'][0]['op']=='cli_run':
            return None, True, True, 'path_outside_workspace'
        return action, True, False, None
    monkeypatch.setattr(adapter.paired, 'classify', classify)
    gui = dict(op='click',x=200,y=350)
    ss = snap(tmp_path)
    unchanged = ss.payload
    for attempt, sequence in [('initial', [(denied,'A file.'),(denied,'A different description.'),(gui,'A button.')]),
                              ('retry', [(gui,'A button.')])]:
        path = tmp_path/attempt
        path.mkdir()
        (path/'attempt.json').write_text(json.dumps(dict(task_id='office-fixture',domain='os')))
        responses.extend(sequence)
        with adapter.student_context(base,'B',path,'json_object','os','office-fixture',soft=True,protocol=v2,
                                     prompt_builder=lambda *args:'Office fixture',feedback_factory=RejectionHistory):
            for _ in sequence:
                base.generation('B',client,ss,path,'native')
    prompts = [history_text(x[-1]['content'][0]['text']) for x in seen]
    assert prompts[0]==[] and prompts[3]==[]
    assert [r['policy_call'] for r in prompts[2]]==[1,2]
    assert 'REJECTED (path_outside_workspace)' in prompts[1][0]['feedback']
    assert 'file chooser' in prompts[1][0]['feedback'] and 'PRIVATE' not in json.dumps(seen)
    receipt = [json.loads(r) for r in (tmp_path/'initial/stage7av3_feedback.jsonl').read_text().splitlines()]
    assert [r['feedback_for_policy_call'] for r in receipt]==[None,1,2]
    assert receipt[0]['action_sha256']==receipt[1]['action_sha256']!=receipt[2]['action_sha256']
    assert receipt[2]['valid_schema'] and receipt[2]['reason_code'] is None
    assert ss.payload==unchanged and history_text(policy.student_messages(ss)[-1]['content'])==[]


def test_rejections_and_executions_share_eight_chronological_slots(tmp_path):
    base = SimpleNamespace(tool_feedback=lambda data: [r['event'] for r in data['actual_history']])
    state = RejectionHistory()
    history = [dict(event='e'+str(i), decision={'mode':'ACT','actions':[]},executed_by='student',
                    status='returned',after_ref='public',observation_sequence=i) for i in range(10)]
    ss = snap(tmp_path,history[:5])
    for call in range(1,9):
        state.record(call,ss,diag(False,'invalid_json'))
    ss = snap(tmp_path,history)
    with state.for_prompt(base,ss):
        entries = history_text(policy.student_messages(ss)[-1]['content'])
        assert [row['policy_call'] for row in entries[:3]]==[6,7,8]
        assert [row['event'] for row in entries[3:]]==['e5','e6','e7','e8','e9']
        assert base.tool_feedback(ss.data())==['e5','e6','e7','e8','e9']
        with pytest.raises(adapter.paired.InputContextError, match='missing_from_request'):
            state.confirm_prompt([dict(role='user',content=[dict(type='text',text='missing feedback')])])
    assert len(policy.student_messages(ss))==2 and len(base.tool_feedback(ss.data()))==10


@pytest.mark.parametrize('reason,kind,marker', [
    ('native_office_policy','office_tool','exact office function'),
    ('invalid_tool_signature','office_tool','required arguments'),
    ('unexpected PRIVATE /host/path','cli_run','documented JSON keys'),
    ('incomplete_generation','gui','short complete JSON'),
])
def test_hints_use_only_frozen_public_labels(reason,kind,marker):
    code,hint = rejection(dict(reason=reason,semantic_rejected_ops=[dict(kind=kind)]))
    assert marker in hint and code in hint and 'PRIVATE' not in hint and '/host' not in hint
