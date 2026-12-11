"""CPU-only checks for gate arithmetic, native receipt scope and paired scheduling."""
from collections import Counter
from contextlib import nullcontext
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

private=Path(__file__).with_name('queue6b.py')
if private.is_file():
    spec=importlib.util.spec_from_file_location('stage6b_queue',private)
    q=importlib.util.module_from_spec(spec);spec.loader.exec_module(q)
else:
    from scripts import stage6b_queue as q


def numbers(**change):
    v=dict(started=10,schema_valid=8,returned=10,length=2,envelope_valid=9,
           tool_proposal_decisions=10,tool_semantic_rejected=1,tool_rejected_valid_envelope=1)
    return Counter(dict(v,**change))


@pytest.mark.parametrize('group,delta,want',[
    ('A',{},'pass'),('B',{},'pass'),('A',{'schema_valid':7},'hold'),
    ('A',{'schema_valid':6},'stop'),('B',{'schema_valid':6},'stop'),
    ('A',{'length':3},'hold'),('B',{'length':3},'hold'),
    ('B',{'tool_proposal_decisions':8},'hold'),('B',{'tool_semantic_rejected':0,'tool_proposal_decisions':0},'hold'),
    ('A',{'tool_semantic_rejected':0,'tool_proposal_decisions':0},'pass'),
    ('A',{'unclassified_returns':1},'hold')])
def test_preregistered_gate_boundaries(group,delta,want):
    result=q.gate_math(group,numbers(**delta))
    assert result['status']==want and result['passed']==(want=='pass')


def test_none_is_not_measured_zero():
    result=q.gate_math('B',Counter())
    assert result['status']=='hold' and result['length_rate']['rate'] is None
    assert result['tool_semantic_rejection_rate']['rate'] is None
    assert result['schema_valid_rate']['denominator']==0


def test_no_rounding_dilution_or_duplicate_tool_counts():
    out=q.gate_math('B',numbers(started=100,returned=100,schema_valid=94,tool_proposal_decisions=9))
    assert out['status']=='hold' and out['tool_rejections_per_returned']['rate']==0.01
    assert out['tool_semantic_rejection_rate']['rate']==1/9
    assert q.gate_math('A',numbers(started=101,returned=101,schema_valid=80))['status']=='hold'


def test_first_attempts_enter_the_official_order_without_reset():
    ids=list(range(20));h={i:[] for i in ids}
    while True:
        todo=q.next_wave(ids,h,2)
        if not todo:break
        for k in todo:h[k].append({'status':'unscored' if k==0 else 'scored'})
    assert len(h[0])==len(h[1])==1
    assert q.next_wave(ids,h,2)==[]
    steps=[]
    for limit in (10,20):
        while True:
            next_ids=q.next_wave(ids,h,limit)
            if not next_ids:break
            steps+=next_ids
            for k in next_ids:
                # Both tries for task 0 are unscored; neither gets a third attempt.
                h[k].append({'status':'unscored' if k==0 else 'scored'})
    assert steps==[*range(2,10),0,*range(10,20)]
    assert len(h[0])==2 and all(len(h[i])==1 for i in ids[1:])


def test_resume_mid_gate_only_visits_missing_attempt():
    ids=list(range(20));h={i:[] for i in ids}
    h[0]=[{'status':'scored'}]
    assert q.next_wave(ids,h,2)==[1]
    h[1]=[{'status':'unscored'}]
    assert q.next_wave(ids,h,2)==[] and q.next_wave(ids,h,10)==[2,3]


def test_first_fraction_bound_to_public_wire_and_proposed_tool(tmp_path):
    td=tmp_path/'attempts'/'aa';ep=td/'episode';ep.mkdir(parents=True)
    p=dict(valid_schema=False,envelope_valid=False,finish_reason='length',
           proposed_tools=[{'kind':'open_app'},{'kind':'office_tool'}],tool_semantic_rejected=False)
    valid=dict(valid_schema=True,envelope_valid=True,finish_reason='stop',proposed_tools=[],tool_semantic_rejected=False)
    rejected=dict(valid_schema=False,envelope_valid=True,finish_reason='stop',proposed_tools=[{'kind':'cli_run'}],
                  tool_semantic_rejected=True)
    attempts=[p,valid,rejected];http=[]
    for i,row in enumerate(attempts):
        data=json.dumps(dict(choices=[dict(finish_reason=row['finish_reason'])])).encode()
        path=td/f'{i}.gz'
        with gzip.open(path,'wb') as f:f.write(data)
        http.extend([dict(event='dispatch',decision_id=i,endpoint=8110,unix=3+i),dict(event='returned',response_path=path.name,
                     response_sha256=hashlib.sha256(data).hexdigest(),prompt_tokens=8,completion_tokens=10,endpoint=8110)])
    (td/'guest_containment.json').write_text(json.dumps(dict(attempt_id='aa',run_commit='head',container_id='cid',
                passed=True,verified_unix=2,guest_probe_drop_delta={'4':1})))
    journals={'probe_policy.jsonl':attempts,'student_http.jsonl':http,
              'vm_lifecycle.jsonl':[dict(event='start',container_id='cid',unix=1)],
              'student_calls.jsonl':[{'response':{'valid_schema':r['valid_schema']}} for r in attempts]}
    evidence=SimpleNamespace(rows=lambda path:journals.get(path.name,[]),
         decision_evidence=lambda d,e:Counter(started_decisions=3),policy_accounting=lambda d,e,g:None)
    a=dict(native_status='budget_stop',group='A',run_commit='head',attempt_dir='attempts/aa',episode_dir='attempts/aa/episode')
    result=q.gate_counts(evidence,tmp_path,a)
    assert result['length']==1 and result['tool_proposal_decisions']==2 and result['tool_semantic_rejected']==1
    assert result['completion_tokens_observed']==30 and result['finish_reason_stop']==2
    p['finish_reason']='stop'
    with pytest.raises(ValueError,match='stop reasons'):q.gate_counts(evidence,tmp_path,a)


def test_recorded_sources_and_only_published_formats():
    assert len(q.SOURCES)==5 and all(len(v)==64 for v in q.SOURCES.values())
    assert q.SCRIPT=='scripts/stage6b_queue.py'
    assert list(q.GROUP.values())==['probe_a_plus_20','probe_b_plus_20']


@pytest.mark.parametrize('group',['A','B'])
def test_both_desktop_workers_bind_the_same_frozen_guest_checker(group,monkeypatch,tmp_path):
    attempt=tmp_path/'test';attempt.mkdir()
    cfg={'group':group};meta=dict(task_id='task',domain='office')
    firewall=Mock(); checker=Mock(); wrapped=Mock(return_value=nullcontext())
    monkeypatch.setitem(q.sys.modules,'probe_guest_net',SimpleNamespace(checker=checker))
    monkeypatch.setattr(q.sys,'addaudithook',Mock())
    gui=SimpleNamespace(direction=lambda d:(q.ROOT/q.GROUP[group],cfg,meta),RoleFirewall=Mock(return_value=firewall),
                        worker=Mock(return_value='finished'))
    queue=SimpleNamespace(config=lambda gui,g:(cfg,[]))
    assert q.desktop_worker(queue,gui,'base',SimpleNamespace(install_desktop=wrapped),'head',attempt)=='finished'
    checker.assert_called_once_with(attempt,'head',firewall.deny)
    wrapped.assert_called_once_with('base',group,domain='office',task_id='task',check_containment=checker.return_value)
    assert firewall.violation==attempt/'boundary.json'
    gui.worker.assert_called_once_with('desktop',attempt,firewall)


def test_all_dispatches_require_prior_containment_on_the_specific_vm(tmp_path):
    start={'event':'start','unix':1,'container_id':'own'}
    queue=SimpleNamespace(rows=lambda p:[start])
    proof=dict(passed=True,run_commit='abc',attempt_id=tmp_path.name,container_id='own',verified_unix=2,
               guest_probe_drop_delta={'4':1})
    q.require_containment(queue,tmp_path,'abc',[])
    with pytest.raises(ValueError,match='No guest isolation'):
        q.require_containment(queue,tmp_path,'abc',[3])
    (tmp_path/'guest_containment.json').write_text(json.dumps(proof))
    q.require_containment(queue,tmp_path,'abc',[3,4])
    with pytest.raises(ValueError,match='prior isolation'):
        q.require_containment(queue,tmp_path,'abc',[3,1.9])
    start['container_id']='peer'
    with pytest.raises(ValueError,match='running VM'):
        q.require_containment(queue,tmp_path,'abc',[3])


@pytest.mark.parametrize('group',['A','B'])
def test_real_student_constructor_fields_bind_served_context_both_groups(group):
    from stateguard.dagger.live import LiveRuntime
    from stateguard.probes import stage6b_protocol as api
    cfg=dict(group=group,served_context_tokens=32768,max_prompt_tokens=30720,sampling={'max_tokens':2048})
    def inherited(c):
        return dict(training=dict(max_prompt_length=8192,max_completion_length=512,another_setting=123))
    actual=q.runtime_context(cfg,inherited,api)['training']
    assert actual==dict(max_prompt_length=30720,max_completion_length=2048,another_setting=123)
    runtime=object.__new__(LiveRuntime)
    runtime.config=dict(student_backend='vllm',training=actual)
    runtime.student=runtime.adapter=None
    runtime.budget=SimpleNamespace(check_time=lambda:None,remaining=lambda _:1)
    client=runtime.load_student(None).student
    assert (client.max_prompt_length,client.max_new_tokens)==(30720,2048)
    cfg['max_prompt_tokens']=8192
    with pytest.raises(ValueError,match='registered service context'):
        q.runtime_context(cfg,inherited,api)
