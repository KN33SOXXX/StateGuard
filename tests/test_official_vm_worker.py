"""Offline checks of the shared real-VM runner. No Docker or model/network calls."""
import gzip
from io import BytesIO
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace as Bag
from unittest.mock import patch
from urllib import request

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import official_test_receipts as receipts
import official_test_runner as runner


def lines(path):
    return [json.loads(x) for x in path.read_text().splitlines()]


def test_isolation_preserves_native_default_and_opt_in(monkeypatch):
    with patch.object(runner,'isolate') as isolate:
        monkeypatch.setenv('OMP_NUM_THREADS','1')
        monkeypatch.setenv('SG_DETECTOR_CPU_PROFILE','official-osworld-4x2')
        runner.activate_cpu_profile('16')
        assert os.environ['SG_DETECTOR_TORCH_THREADS']=='16'
        assert os.environ['OPENBLAS_NUM_THREADS']=='16'
        runner.activate_cpu_profile('default')
        assert all(k not in os.environ for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS',
                    'SG_DETECTOR_TORCH_THREADS','SG_DETECTOR_TORCH_INTEROP_THREADS','SG_DETECTOR_CPU_PROFILE'))
        assert os.environ['TOKENIZERS_PARALLELISM']=='false'
        assert isolate.call_args.kwargs=={'calibration_threads':False}


def test_three_vm_branches_and_budgets(tmp_path,monkeypatch):
    monkeypatch.setattr(runner,'PROBE',tmp_path)
    assert runner.settings('config1','fixture')==(1,'default')
    assert runner.settings('config2','fixture')==(2,'16')
    for branch,n,threads in ((1,2,16),(2,1,'default'),(3,0,None)):
        runner.write(tmp_path/'vm_probe_report.json',dict(branch=branch,concurrency=n,threads=threads,run_commit='fixture'))
        if branch!=3:
            assert runner.settings('B','fixture')==(n,str(threads))
        else:
            with pytest.raises(runner.Stop):
                runner.settings('A','fixture')
    assert [runner.PROBE_LIMITS[k] for k in ('decisions','environment_attempts','seconds')]==[10,12,600]
    assert [runner.LIMITS[k] for k in ('decisions','environment_attempts','seconds')]==[25,30,1200]


def test_real_transport_encodes_sampling_and_archives_exact_output(tmp_path):
    wire=receipts.MeteredStudent(tmp_path/'student_http.jsonl',time.monotonic()+60)
    observed=[]
    payload=dict(model='Qwen/Qwen3.5-9B',max_tokens=512,temperature=0.0,chat_template_kwargs={'enable_thinking':False})
    raw=b'{"usage":{"prompt_tokens":4,"completion_tokens":2},"choices":[]}'
    def fake(req,**kwargs):
        observed.append(req.data); resp=BytesIO(raw);resp.status=200;return resp
    with patch.object(request,'urlopen',fake),wire.student():
        with request.urlopen(request.Request(receipts.STUDENT,data=json.dumps(payload).encode())) as r:
            assert r.read()==raw
    call,end=lines(wire.receipt)
    assert end['request_id']==call['request_id'] and end['prompt_tokens']==4 and end['completion_tokens']==2
    assert json.loads(observed[0])==dict(payload,top_p=1.0,seed=0)
    assert gzip.decompress((tmp_path/call['request_path']).read_bytes())==observed[0]
    assert gzip.decompress((tmp_path/end['response_path']).read_bytes())==raw
    with pytest.raises(runner.Stop):
        wire.require_destination('127.0.0.1',8112)


def test_native_provider_stop_and_remove_force_exact_volumes(tmp_path):
    head='a'*40
    directory=tmp_path/('d'*32);directory.mkdir()
    cid='e'*64
    class Container:
        def __init__(self,name,labels):
            self.name=name;self.labels=labels;self.id=cid
            self.attrs={'Created':'2026-01-01T00:00:00Z','State':{'StartedAt':'0001-01-01T00:00:00Z'},
                        'HostConfig':{'Devices':[{'PathOnHost':'/dev/kvm','PathInContainer':'/dev/kvm'}]},
                        'Config':{'Image':'osworld'},'Image':'sha256:123'}
        def reload(self): pass
        def start(self): self.attrs['State']['StartedAt']='2026-01-01T00:00:01Z'
        def stop(self): raise AssertionError('unowned/native stop')
        def remove(self): raise AssertionError('unowned/native remove')
    class Collection:
        def create(self,**kwargs): return Container(kwargs['name'],kwargs['labels'])
    with (patch.object(receipts,'baseline',return_value=({'f'*64},set())),
          patch.object(receipts.subprocess,'run',return_value=Bag(stdout=cid,args=['docker','rm','-f','-v',cid])) as cli,
          receipts.own_provider_lifecycle(directory,head,Collection,Container)):
        c=Collection().create(labels={receipts.LABEL:directory.name})
        c.start();c.stop();c.remove()
        assert cli.call_count==1 and cli.call_args.args[0]==['docker','rm','-f','-v',cid]
        foreign=Container('original',{}); foreign.id='f'*64
        with pytest.raises(runner.Stop): foreign.stop()
        assert cli.call_count==1
    rows=lines(directory/'vm_lifecycle.jsonl')
    assert [r['event'] for r in rows]==['create_requested','created','start','removed']
    assert rows[1]['kvm'] and rows[1]['image_id']=='sha256:123' and rows[-1]['container_id']==cid


def test_probe_active_uses_only_cal_artifact(monkeypatch):
    checkout=Path(os.environ.get('SG_TEST_FIXTURE_CHECKOUT',Path(__file__).resolve().parents[1]))
    folder=checkout/'manifests/osworld_v1'
    monkeypatch.setattr(runner,'CAL',folder/'cal_manifest.json')
    monkeypatch.setattr(runner,'FROZEN',folder/'calibration_v3_official.json')
    monkeypatch.setattr(runner,'MANIFEST',Path('/unavailable_test_manifest.json'))
    with patch.object(runner.shadow,'configure',return_value={'training':{},'splits':{}}):
        cfg=runner.group_config('config2')
    assert cfg['episode_limits']==runner.PROBE_LIMITS
    assert cfg['detector']['threshold']==.65 and cfg['detector']['mode']=='active'
    assert 'test' not in cfg['splits'] and len(cfg['splits']['calibration'])==15


@pytest.mark.parametrize('timestamp,expected',[
    ('1970-01-01T00:00:00.123456789Z',.123456789),('1970-01-01T00:00:00Z',0.0),
    ('1970-01-01T02:00:00.5+02:00',.5),('1970-01-01T00:30:00.0229+00:30',.0229),
    ('0001-01-01T00:00:00Z',None)])
def test_docker_rfc3339nano_timestamps(timestamp,expected):
    assert receipts.docker_time(timestamp)==expected


def test_interrupted_dispatch_count_is_restored_from_real_receipts(tmp_path):
    row=dict(http_8110=0,http_8112=0)
    receipts.append(tmp_path/'student_http.jsonl',dict(endpoint=8110,call=1,event='dispatch'))
    runner.recover_http(tmp_path,row)
    assert row=={'http_8110':1,'http_8112':0}


def test_scoring_receipt_uses_actual_encoded_input_and_native_model_timer(tmp_path,monkeypatch):
    from stateguard.dagger import frozen_detector
    from stateguard.dagger.collector import Collector,Limits
    from stateguard.dagger.contracts import Journal
    from stateguard.dagger.stagnation import Controller,DetectorConfig,FrozenScorer
    from tests.test_dagger import TASK,Env,Student
    from official_shadow_guard import record_controller
    monkeypatch.setattr(runner.shadow,'process_identity',lambda:dict(pid=os.getpid(),start='test-start'))
    class Model:
        torch=Bag(get_num_threads=lambda:16,get_num_interop_threads=lambda:8)
        def score(self,*args,proposal=None):
            tokenizer=Bag(encode=lambda s,add_special_tokens: [9]*len(s),build_inputs_with_special_tokens=lambda ids:ids+[3])
            ids=frozen_detector.encode_window(tokenizer,*args,proposal=proposal)
            used.append(len(ids))
            return .5
    used=[]
    scorer=FrozenScorer.__new__(FrozenScorer);scorer._model=Model();scorer.version='fake';scorer.runtime_versions={}
    d=tmp_path/'task-id'/'attempt-id';d.mkdir(parents=True)
    with (receipts.score_meter(d,'16','a'*40),
          record_controller(Controller,Journal,d/'replay_events.jsonl')):
        engine=Controller(DetectorConfig(mode='shadow'),scorer)
        records,_=Collector(Student(),Env(d/'frames'),engine,Limits(2,2,0,60),d/'episode',mode='eval').run(
            dict(TASK,split='calibration'),episode_id='test-episode')
    scores=lines(d/'score_samples.jsonl')
    signals=[s for row in records for s in row['post_action_signal']]
    assert [s['tokens'] for s in scores]==used and len(used)==2
    assert [s['model_score_seconds'] for s in scores]==[s['model_score_seconds'] for s in signals]
    assert [s['first_in_process'] for s in scores]==[True,False]
    assert all(s['start_unix']<=s['end_unix'] and s['torch_threads']==16 for s in scores)
