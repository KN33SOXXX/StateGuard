"""Offline 6C gate, registration and worker-boundary tests."""
from collections import Counter
from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import stage6c_queue as q
from stateguard.probes import stage6c_protocol as wire


def counters(**overrides):
    base=dict(started=100,schema_valid=90,returned=100,length=5,tool_proposal_decisions=10,tool_semantic_rejected=1)
    return Counter({**base,**overrides})


@pytest.mark.parametrize('over,status',[
    ({},'pass'),({'length':6},'hold'),({'schema_valid':80,'length':0},'pass'),
    ({'schema_valid':89,'length':1},'hold'),({'schema_valid':79,'length':0},'stop'),
    ({'schema_valid':85,'length':0,'json_syntax_expected_comma':2},'hold'),
    ({'schema_valid':85,'length':0,'json_syntax_expected_comma':1,'json_syntax_expected_value':1},'pass'),
    ({'schema_valid':90,'json_syntax_expected_comma':2},'pass'),
    ({'tool_proposal_decisions':9},'hold'),({'tool_proposal_decisions':0,'tool_semantic_rejected':0},'hold'),
    ({'unclassified_returns':1},'hold')])
def test_strong_gate_exact_unrounded_denominators(over,status):
    result=q.gate_math(counters(**over))
    assert result['status']==status and result['passed']==(status=='pass')
    if over.get('tool_proposal_decisions')==0: assert result['tool_semantic_rejection_rate']['rate'] is None


@pytest.mark.parametrize('mode',['json_object','prompt_only'])
def test_selected_format_applies_to_actual_wire_and_runtime_client(mode):
    from stateguard.probes.stage6c_adapter import make_payload
    from stateguard.dagger.live import LiveRuntime
    from types import SimpleNamespace
    payload=make_payload('Qwen/Qwen3.5-9B',[],mode)
    q.check_wire(payload,mode)
    with pytest.raises(ValueError):q.check_wire(payload,'prompt_only' if mode=='json_object' else 'json_object')
    with pytest.raises(ValueError):q.check_wire(dict(payload,max_tokens=2048),mode)
    with pytest.raises(ValueError):q.check_wire(dict(payload,chat_template_kwargs={'enable_thinking':True}),mode)
    c=dict(max_prompt_tokens=32128,served_context_tokens=32768,sampling=wire.sampling(mode))
    result=q.previous.runtime_context(c,lambda _:dict(training={'max_prompt_length':8192}),wire)
    r=object.__new__(LiveRuntime)
    r.config=dict(student_backend='vllm',**result)
    r.budget=SimpleNamespace(check_time=lambda:None,remaining=lambda _:1)
    r.student=r.adapter=None
    actual=r.load_student(None).student
    assert (actual.max_prompt_length,actual.max_new_tokens)==(32128,640)


def test_micro_cost_never_enters_student_allowance():
    good=dict(status='complete',base_commit=q.BASE,selected_mode='json_object',http_8110=5,http_8114=0,
              vm_episodes=0,teacher_http_calls=0,probes=[{}]*5)
    assert q.micro_mode(good)=='json_object'
    for changes in ({'http_8110':6},{'status':'running'},{'teacher_http_calls':1},{'selected_mode':None}):
        with pytest.raises(ValueError):q.micro_mode({**good,**changes})
    assert tuple(q.GROUPS)==('B','A')
    assert q.batch_limits('B')==(2,10,20) and q.batch_limits('A')==(10,)


def test_cohort_and_original_first_pair():
    from types import SimpleNamespace
    orig=['8472fece-a','510f64c8-a',*range(8)]
    added=list(range(8,18))
    doc=dict(original_ids=orig,added_ids=added,task_ids=orig+added)
    reader=SimpleNamespace(task_ids=lambda d,g:d['original_ids' if g=='B' else 'added_ids'])
    assert q.cohort(reader,doc,'B')==orig+added
    assert q.cohort(reader,doc,'A')==added
    orig[:2]=orig[1::-1]
    with pytest.raises(ValueError):q.cohort(reader,doc,'B')


def test_same_syntax_code_counts_distinct_registered_responses(monkeypatch,tmp_path):
    from types import SimpleNamespace
    items=[dict(parse_diagnostic='invalid_json',json_error_msg='expected_comma'),
           dict(parse_diagnostic='invalid_json',json_error_msg='expected_comma'),
           dict(parse_diagnostic='parsed')]
    monkeypatch.setattr(q.previous,'gate_counts',lambda *args:counters(schema_valid=85,length=0))
    total=q.counts(SimpleNamespace(rows=lambda _:items),tmp_path,dict(attempt_dir='t'))
    assert q.gate_math(total)['systematic_syntax_codes']==['expected_comma']


@pytest.mark.parametrize('group,count',[('B',20),('A',10)])
def test_durable_batch_sequence_gate_resume_and_no_extra_a_gate(monkeypatch,tmp_path,group,count):
    from types import SimpleNamespace
    import json
    ids=[str(i) for i in range(count)]
    root=tmp_path/q.GROUPS[group]
    hist={t:[] for t in ids}
    log=[]
    def reindex(folder,c):
        finished=[k for k,v in hist.items() if v and v[-1]['status']=='scored']
        return hist,dict(finished_task_ids=finished)
    def save(path,data):
        path.write_text(json.dumps(data))
    def wave(folder,c,tasks,client):
        for t in [r['id'] for r in tasks]:
            d=folder/('d'+t);d.mkdir()
            meta=dict(status='scored',attempt_id=t,attempt_dir=d.name,episode_dir='e',native_score=0,run_commit='head')
            save(d/'attempt.json',meta)
            hist[t].append(meta)
            log.append(t)
    c=dict(task_ids=ids,group=group,run_commit='head')
    gui=SimpleNamespace(SCRIPT='unregistered',wave=wave)
    engine=SimpleNamespace(save=save,append=lambda *a:None,reindex=reindex,policy_accounting=lambda *a:None,
                           recover=lambda *a:{},boundary=lambda *a:{},pending=lambda h,tt:[t for t in tt if not h[t]])
    monkeypatch.setattr(q,'ROOT',tmp_path)
    monkeypatch.setattr(q,'configuration',lambda *a:(c,[dict(id=t) for t in ids]))
    monkeypatch.setattr(q,'counts',lambda *a:counters())
    monkeypatch.setattr(q.previous,'check_inputs',lambda *a:None)
    monkeypatch.setattr(q,'group_report',lambda *a:dict(status='complete'))
    assert q.run_group(engine,gui,None,'head',group,None)['status']=='complete'
    assert log==ids and len({*log})==count
    assert (root/'gate_02.json').is_file()==(group=='B')
    assert {p.name for p in root.glob('checkpoint_*.json')}=={f'checkpoint_{n:02d}.json' for n in q.batch_limits(group)}
    (root/'report.json').unlink()
    assert q.run_group(engine,gui,None,'head',group,None)['status']=='complete'
    assert log==ids
