"""Offline regression tests. Run with the pinned StateGuard checkout on PYTHONPATH."""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import official_shadow as runner
from official_shadow_guard import Firewall, Stop, LABEL, STUDENT, record_controller, split_inventory
from stateguard.dagger.collector import Collector, Limits
from stateguard.dagger.contracts import Journal
from stateguard.dagger.stagnation import Controller, DetectorConfig
from tests.test_dagger import CLICK, TASK, Env, Scorer, Student


def test_scope_firewall_never_sends_test_packets(tmp_path):
    fw = Firewall()
    fw.violation = tmp_path/'boundary.json'
    for hostname,port in [('127.0.0.1',8112),('::1',8112),('localhost',8112),('127.0.0.1',8110),('outside',80)]:
        with pytest.raises(Stop):
            fw.audit('socket.connect',(None,(hostname,port)))
    assert fw.calls==0 and fw.violation.exists()
    fw.require_destination('localhost',5100)
    fw.audit('socket.connect',(None,'/var/run/docker.sock'))
    from urllib import request
    with patch.object(request,'urlopen',return_value='fixture'), patch('time.monotonic',return_value=100):
        fw.receipt,fw.deadline = tmp_path/'http.jsonl',101
        req = request.Request(STUDENT,data=json.dumps(dict(model='Qwen/Qwen3.5-9B')).encode(), method='POST')
        with fw.student():
            assert request.urlopen(req,timeout=60)=='fixture'
            fw.deadline=100
            with pytest.raises(TimeoutError):
                request.urlopen(req)
    assert fw.calls==1
    assert json.loads(fw.receipt.read_text())['endpoint']==8110


def test_shared_containers_must_remain_exact():
    base = [SimpleNamespace(id=str(i),status='running' if i<37 else 'exited',labels={}) for i in range(40)]
    ids = ({c.id for c in base},{c.id for c in base if c.status=='running'})
    one = SimpleNamespace(id='new1',status='running',labels={LABEL:'attempt1'})
    two = SimpleNamespace(id='new2',status='running',labels={LABEL:'attempt2'})
    assert split_inventory(base+[one,two],ids,{'attempt1','attempt2'})==[one,two]
    for current in (base[:-1],base+[one,two,one],base+[one,SimpleNamespace(id='extra',status='exited',labels={})]):
        with pytest.raises(Stop):
            split_inventory(current,ids,{'attempt1','attempt2'})
    with pytest.raises(Stop):
        split_inventory(base+[one],ids,set())


def test_real_controller_preserves_action_probe_reset_and_native_result(tmp_path):
    class Policy(Student):
        def generate(self,snapshot):
            value = super().generate(snapshot)
            if len(self.inputs)>1:
                value['decision'] = dict(mode='PROBE',actions=[])
            return value
    class Desktop(Env):
        def final_audit(self):
            return dict(native_score=0,task_success=False)
    class RecordingScorer(Scorer):
        version = 'offline_fixture'
    env = Desktop(tmp_path/'frames',lose_after=True,recover=True)
    model = Policy([CLICK]*7)
    trace = tmp_path/'replay.jsonl'
    with record_controller(Controller,Journal,trace):
        controller = Controller(DetectorConfig(**runner.DETECTOR),RecordingScorer())
        records, result = Collector(model,env,controller,Limits(**dict(runner.LIMITS,decisions=3)),
                                   tmp_path/'episode',mode='eval').run(
                                       dict(TASK,split='calibration'),episode_id='fixture')
    rows = [json.loads(s) for s in trace.read_text().splitlines()]
    assert [r['record_index'] for r in rows] == list(range(len(rows)))
    assert [r['kind'] for r in rows].count('reset_counts')==3  # initial, reobservation error, scope initialization
    assert [r['kind'] for r in rows if r['kind']!='reset_counts']==['update','update','probe','probe']
    for r in rows:
        if r['kind']=='reset_counts':
            continue
        signal, = [s for rec in records for s in rec['post_action_signal'] if s['window_id']==r['window_id']]
        assert r['action']==(CLICK if r['kind']=='update' else None)
        assert r['decision_id'].endswith(':'+str(r['decision_index']))
        assert r['scope']==signal['scope'] and r['progress']==json.loads(json.dumps(signal['progress']))
        assert r['model_score_seconds']==signal['model_score_seconds']
    assert records[0]['burst_truncated_count']==2 and records[0]['burst_interrupted_reason']=='consecutive_no_effect'
    assert result['native_score']==0 and result['cost']['teacher_http_calls']==0


def test_retry_handles_unscored_without_resampling_scored_zero(tmp_path):
    one,two = dict(id='one'),dict(id='two')
    assert runner.scored(False) and runner.scored(.25) and not runner.scored(-1) and not runner.scored(None)
    assert not runner.scored(float('nan'))
    def history(k):
        return [dict(status='scored',native_score=0)] if k=='one' else [dict(status='unscored',native_score=None)]
    with patch.object(runner,'prior',history):
        assert runner.pending([one,two])==[two]
    with patch.object(runner,'prior',return_value=[dict(status='boundary_stop')]):
        with pytest.raises(Stop):
            runner.pending([one])


def test_each_attempt_has_its_own_cpu_only_native_budget(tmp_path,monkeypatch):
    import time
    from stateguard.dagger import live
    from stateguard.dagger.budget import ResourceLimit
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','')
    budgets=[]
    for name in ('one','two'):
        path = tmp_path/(name+'.json')
        runner.write(path,dict(authorization_ref='official_stage2_calibration',gpu_ids=[],
                               limits=runner.CAPS, deadline_unix=time.time()+60))
        budgets.append(runner.cpu_budget(live)(path))
    budgets[0].consume('environment_attempts',25)
    with pytest.raises(ResourceLimit):
        budgets[0].consume('environment_attempts')
    assert budgets[1].remaining('environment_attempts')==25
    for k in ('teacher_http_calls','teacher_queries','updates'):
        with pytest.raises(ResourceLimit):
            budgets[1].consume(k)
    budgets[1].consume('student_calls',20)
    with pytest.raises(ResourceLimit):
        budgets[1].consume('student_calls')
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','0')
    with pytest.raises(Stop):
        runner.cpu_budget(live)(path)


def test_paths_and_fixed_calibration_assets(tmp_path):
    from osworld_assets import stage_task
    root=tmp_path/'assets'; root.mkdir()
    file=root/'gold.txt'; file.write_bytes(b'expected')
    manifest=tmp_path/'manifest.json'
    row=dict(id='abc',offline_assets=[dict(asset_path='gold.txt',cache_name='reference.txt',sha256=runner.sha(file))])
    runner.write(manifest,dict(tasks=[row]))
    cache=tmp_path/'new-cache'
    stage_task(manifest,'abc',root,cache)
    assert (cache/'abc/reference.txt').read_bytes()==b'expected'
    (cache/'abc/old-output.txt').touch()
    with pytest.raises(ValueError):
        stage_task(manifest,'abc',root,cache)
    with pytest.raises(Stop):
        runner.checked_path(root,'../other')
    with pytest.raises(Stop):
        runner.checked_path(root,str(file))
