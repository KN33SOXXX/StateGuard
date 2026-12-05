import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import stage4_collect as runner
from stage4_collect_guard import MODEL,RoleFirewall,SCOPE,clean_prompt,reserve
from official_shadow_guard import Stop
from stateguard.dagger.collector import Collector,Limits
from stateguard.dagger.live import LiveRuntime,training_rescue
from stateguard.dagger.teacher import TeacherFirewallError,TeacherOracle
from tests.test_dagger import Backend,Env,Student,TASK,active


def test_teacher_reservations_across_concurrent_attempts(tmp_path):
    ledger=tmp_path/'teacher.jsonl'
    ids=['writer','os','vlc']
    def try_one(i):
        try:
            return reserve(ledger,ids[i%3],str(i),ids,4,12)
        except ValueError:
            return None
    with ThreadPoolExecutor(max_workers=5) as pool:
        results=list(pool.map(try_one,range(42)))
    assert sum(bool(r) for r in results)==12
    rows=list(runner.lines(ledger))
    assert len({r['call_id'] for r in rows})==12
    assert [sum(r['task_id']==t for r in rows) for t in ids]==[4,4,4]
    with pytest.raises(Stop):
        reserve(ledger,'unregistered','another',ids,4,12)


def test_eval_and_desktop_endpoint_firewalls_and_cutoff():
    for role,port in [('desktop',8114),('episode',8114),('episode',8110),('teacher',8110)]:
        guard=RoleFirewall(role,port)
        guard.deadline=time.monotonic()+60
        for dest in (8110,8112,8114):
            with pytest.raises(Stop):
                guard.require_destination('127.0.0.1',dest)
        if role=='episode':
            guard.student_dispatch=True
            guard.require_destination('127.0.0.1',port)
            with pytest.raises(Stop):
                guard.require_destination('127.0.0.1',8112)
            with pytest.raises(Stop):
                guard.require_destination('127.0.0.1',8012)
            guard.deadline=0
            with pytest.raises(TimeoutError):
                guard.require_destination('127.0.0.1',port)
        if role=='teacher':
            token=SCOPE.set(True)
            try:
                guard.require_destination('127.0.0.1',8112)
                with pytest.raises(Stop):
                    guard.require_destination('127.0.0.1',8110)
            finally:
                SCOPE.reset(token)


def test_gui_prompt_preserves_frozen_task_image_and_visible_switch():
    task='Write open_app in this cell.'
    parts=[{'type':'image_url','image_url':{'url':'data:image/png;base64,abc'}},
           {'type':'text','text':task+'\nselect open_app(app=foo) to focus\nclick the window'}]
    src=[{'role':'system','content':'native catalogue\n{"action":"cli_run"}\nclick with point'},
         {'role':'user','content':parts}]
    out=clean_prompt(src,task)
    assert 'cli_run' not in json.dumps(out)
    assert out[1]['content'][0]==parts[0]
    assert out[1]['content'][1]['text']==task+'\nclick the window'
    assert 'dock/menu' in out[0]['content'] and 'click with point' in out[0]['content']


def test_teacher_takeover_train_only_single_event_and_two_action_bound(tmp_path):
    rt=object.__new__(LiveRuntime)
    rt.config={'teacher_takeover':True}
    with pytest.raises(TeacherFirewallError):
        rt.collect(TASK,None,'S0',0,tmp_path,mode='eval',detector_mode='active')
    rt.config['episode_limits']={'takeover_events':1,'takeover_actions':3}
    with pytest.raises(TeacherFirewallError):
        rt.collect(TASK,None,'S0',0,tmp_path,mode='train',detector_mode='active')
    class Bad(Student):
        def generate(self,snapshot):
            return {'valid_schema':False,'schema_error':'mock syntax failure'}
    teacher=TeacherOracle(Backend(),mode='train')
    collector=Collector(Bad(),Env(tmp_path/'imgs'),active(),Limits(3,5,3,60,takeover_events=1,takeover_actions=2),
                        tmp_path/'journal',mode='train',teacher=teacher,takeover=training_rescue)
    records,result=collector.run(TASK,episode_id='ep')
    actions=[a for r in records for a in r['execution']]
    assert result['cost']['takeover_events']==1 and result['cost']['takeover_actions']==1
    assert actions[0]['executed_by']=='teacher_takeover'
    assert records[0]['student_proposal']['valid_schema'] is False


def test_smoke_selection_read_only_train_and_fixed_budget():
    manifest=runner.MAN/'train_manifest.json'
    rows=runner.read(manifest)['tasks']
    ids=[next(r['id'] for r in rows if r['domain']==d) for d in ('libreoffice_writer','vs_code','vlc')]
    args=SimpleNamespace(command='collect',smoke=True,manifest=manifest,task_id=ids,round=0)
    assert [r['id'] for r in runner.registered(args)]==ids
    args.task_id=[ids[0],ids[0],ids[1]]
    with pytest.raises(Stop):
        runner.registered(args)
    assert runner.settings('collect',True,False)['teacher_queries']==4
    assert runner.settings('eval',True,False)['seconds']==300
    with pytest.raises(Stop):
        runner.settings('eval',True,True)


def test_reloaded_student_real_payload_and_receipts(monkeypatch,tmp_path):
    from urllib import request
    import io
    guard=RoleFirewall('episode',8114)
    guard.deadline=time.monotonic()+15
    guard.receipt=tmp_path/'student_http.jsonl'
    class Response(io.BytesIO):
        status=200
    def local_transport(req,**kw):
        assert guard.student_dispatch and json.loads(req.data)['seed']==0
        assert json.loads(req.data)['top_p']==1.0
        return Response(json.dumps({'usage':{'prompt_tokens':12,'completion_tokens':4}}).encode())
    monkeypatch.setattr(request,'urlopen',local_transport)
    with guard.student():
        body=dict(model='stage4-student',temperature=0,max_tokens=512,chat_template_kwargs={'enable_thinking':False})
        req=request.Request(guard.student_url,data=json.dumps(body).encode(),method='POST')
        with request.urlopen(req) as resp:
            assert json.load(resp)['usage']['prompt_tokens']==12
    events=list(runner.lines(guard.receipt))
    assert [(r['event'],r['endpoint']) for r in events]==[('dispatch',8114),('returned',8114)]
    assert events[1]['completion_tokens']==4
