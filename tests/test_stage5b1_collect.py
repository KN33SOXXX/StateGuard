"""Offline coverage of the real episode/transport quota wiring and immutable pilot order."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import stage4_collect as runner
import stage5b1_collect as queue
from official_shadow_guard import Stop
from stage4_collect_guard import GuidedQuota, remaining_reservations
from stateguard.dagger.teacher import TeacherOracle


def settings(tmp_path, ids=None):
    return dict(guided_collection=True,task_ids=ids or ['a','b'],limits=dict(teacher_queries=6,decisions=20),
                early_step_query_cap=3,teacher_queries_total=324,teacher_http_per_task=30,teacher_http_total=1300,
                teacher_http_fair_floor=24,ledger=str(tmp_path/'teacher_http_ledger.jsonl'),run_commit='a'*40)


def test_guided_real_oracle_reserves_once_per_label_with_multiple_http_and_caps_retry(tmp_path):
    c = settings(tmp_path)
    root = tmp_path/'attempts/a'
    backend = SimpleNamespace(budget=SimpleNamespace(remaining=lambda key: 6 if key=='teacher_queries' else 30))
    oracle = TeacherOracle(backend,mode='train')
    for attempt,steps in [('first',[0,1,2]),('retry',[5,10,15])]:
        directory = root/attempt
        physical = GuidedQuota(c,directory)
        def transport(snapshot):
            for _ in range(4):
                physical.reserve_http(snapshot.id)
            return object()
        # An implementation-specific label type is not needed to exercise the IPC accounting.
        backend.label = transport
        with runner.query_accounting(c,directory,TeacherOracle,type(backend)):
            for step in steps:
                assert oracle.remaining_queries_at_step(step) > 0
                with pytest.raises(TypeError,match='TeacherLabel'):
                    oracle.label_at_step(SimpleNamespace(id=f'snapshot-{step}'),step)
            assert oracle.remaining_queries_at_step(4)==0
    q = list(runner.lines(tmp_path/'teacher_query_ledger.jsonl'))
    wire = list(runner.lines(Path(c['ledger'])))
    assert [r['step'] for r in q]==[0,1,2,5,10,15] and len(wire)==24
    assert {r['snapshot_id'] for r in q}=={r['snapshot_id'] for r in wire}
    assert GuidedQuota(c,root/'again').available(19,6)==0


def test_concurrent_http_hard_limit_across_retries(tmp_path):
    c=settings(tmp_path)
    def try_http(i):
        allocator=GuidedQuota(c,tmp_path/'attempts/a'/f'try{i%2}')
        try:
            allocator.reserve_http('snap')
            return True
        except ValueError:
            return False
    with ThreadPoolExecutor(max_workers=8) as workers:
        assert sum(workers.map(try_http,range(40)))==30
    assert GuidedQuota(c,tmp_path/'attempts/a/retry').available(10,6)==0
    assert GuidedQuota(c,tmp_path/'attempts/b/first').available(10,6)==6
    assert not (tmp_path/'teacher_query_ledger.jsonl').exists()


def test_global_safety_ceiling_and_reserved_opportunity_for_later_tasks():
    ids=[str(i) for i in range(54)]
    # Four elastic requests above the reserved 24 per still-open task.
    rows=[dict(task_id=ids[0]) for _ in range(28)]
    opts=dict(task_ids=ids,task_limit=30,total_limit=1300,fair_floor=24)
    assert remaining_reservations(rows,ids[0],**opts)==0
    assert remaining_reservations(rows,ids[-1],**opts)==24
    # One finished task used no calls. The current task can use its full physical allowance.
    assert remaining_reservations(rows,ids[0],completed=[ids[1]],**opts)==2
    rows=[dict(task_id=t) for t in ids for _ in range(24)]+[dict(task_id=ids[0])]*4
    assert len(rows)==1300 and remaining_reservations(rows,ids[-1],completed=ids[:-1],**opts)==0


def test_registered_configuration_preserves_legacy_and_forbids_guided_evaluation(tmp_path):
    manifest=runner.MAN/'train_manifest.json'
    rows=runner.read(manifest)['tasks']
    a=SimpleNamespace(command='collect',smoke=False,teacher_takeover=True,guided_collection=True,round=0,
                      manifest=manifest,training_universe=None,published_commit='a'*40)
    c=runner.published_config(a,rows,tmp_path)
    assert c['limits']['teacher_queries']==6 and c['limits']['takeover_actions']==6
    assert c['teacher_http_per_task']==30 and c['teacher_http_total']==1300 and c['teacher_queries_total']==324
    assert runner.caps(c)['teacher_queries']==6 and runner.caps(c)['teacher_http_calls']==30
    with pytest.raises(Stop):
        runner.runtime_config(dict(c,mode='eval'))
    a.guided_collection=False
    old=runner.published_config(a,rows,tmp_path)
    assert old['limits']['teacher_queries']==4 and old['limits']['takeover_actions']==2
    assert 'early_step_query_cap' not in old and old['teacher_http_per_task']==4
    groups=queue.schedule(rows)
    assert list(map(len,groups))==[6,10,10,10,10,8]
    assert [r['id'] for r in groups[0]]==list(queue.PILOT_IDS)
    assert [r for g in groups[1:] for r in g]==[r for r in rows if r['id'] not in queue.PILOT_IDS]
    assert queue.schedule([r for g in groups for r in g])==groups


def test_early_query_race_is_charged_before_work_and_never_double_spends(tmp_path):
    c=settings(tmp_path)
    def charge(i):
        quota=GuidedQuota(c,tmp_path/'attempts/a'/f'try{i%2}')
        try:
            return quota.reserve_query(i%5,'snapshot')
        except ValueError:
            return None
    with ThreadPoolExecutor(max_workers=8) as workers:
        assert sum(x is not None for x in workers.map(charge,range(16)))==3
    assert GuidedQuota(c,tmp_path/'attempts/a/next').available(5,6)==3


def test_failed_or_absent_pilot_prevents_expansion_on_resume(tmp_path,monkeypatch):
    monkeypatch.setattr(queue,'ROOT',tmp_path)
    monkeypatch.setattr(queue,'HEAD','c'*40)
    batches=[['pilot'],['expansion'],['last']]
    c=dict(batches=batches)
    assert queue.permitted_tasks(c)=={'pilot'}
    directory=tmp_path/'batches'
    directory.mkdir()
    path=directory/'batch_00_gate.json'
    gate=dict(batch=0,task_ids=batches[0],run_commit=queue.HEAD,passed=False,reason_codes=['insufficient_late_samples'])
    path.write_text(json.dumps(gate))
    with pytest.raises(SystemExit) as stop:
        queue.permitted_tasks(c)
    assert stop.value.code==42
    path.write_text(json.dumps(dict(gate,passed=True,reason_codes=[])))
    assert queue.permitted_tasks(c)=={'pilot','expansion'}


def test_native_sdk_send_is_charged_for_every_role_inside_one_logic_label(tmp_path,monkeypatch):
    from contextlib import nullcontext
    from types import ModuleType
    import time
    from integrations.structagent import dagger
    import stage4_collect_guard as guard

    class Client:
        count=0
        def _send_request(self,request,*,stream):
            assert guard.SCOPE.get()
            self.count+=1
            return SimpleNamespace(is_success=True,status_code=200,json=lambda:dict(usage=dict(prompt_tokens=8,completion_tokens=2)))
    modules = {'openai._base_client':dict(SyncAPIClient=Client),'mm_agents':dict(model_endpoints=SimpleNamespace(_REGISTRY={})),
               'mm_agents.structagent.loop':dict(StructAgent=object)}
    for name, attrs in modules.items():
        module=ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules,name,module)
    monkeypatch.setattr(guard,'gui_policy',lambda *a,**kw:nullcontext())
    for key in ('VLLM_QWEN35_VL_URL','VLLM_QWEN35_27B_URL'):
        monkeypatch.setenv(key,'test-only')
    cfg=settings(tmp_path)
    d=tmp_path/'attempts/a/attempt'
    d.mkdir(parents=True)
    req=SimpleNamespace(content=json.dumps(dict(model=guard.MODEL)).encode(),method='POST',
                        url='http://127.0.0.1:8112/v1/chat/completions')
    calls=[]
    budget=SimpleNamespace(remaining=lambda key:30-len(calls),consume=lambda key:calls.append(key))
    snap=SimpleNamespace(id='post-snapshot')
    quota=GuidedQuota(cfg,d)
    quota.reserve_query(6,snap.id)
    with guard.teacher_transport(SimpleNamespace(deadline=time.monotonic()+60),d,cfg):
        meter=dagger.TeacherMeter(d/'meter',30,time.time()+60,budget)
        token=guard.SNAPSHOT.set(snap)
        try:
            with meter.installed():
                client=Client()
                for _ in range(30):
                    client._send_request(req,stream=False)
                with pytest.raises(dagger.TeacherAccessError):
                    client._send_request(req,stream=False)
        finally:
            guard.SNAPSHOT.reset(token)
    journal=list(runner.lines(d/'teacher_http.jsonl'))
    sent=[r for r in journal if r['event']=='dispatch']
    done=[r for r in journal if r['event']=='terminal']
    assert len(list(runner.lines(tmp_path/'teacher_query_ledger.jsonl')))==1
    assert client.count==len(done)==len(sent)==len(calls)==30
    assert [r['call_id'] for r in sent]==[r['call_id'] for r in done]
    assert all(r['snapshot_id']==snap.id and r['usage']['completion_tokens']==2 for r in done)
