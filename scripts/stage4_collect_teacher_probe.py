"""Replay three historical B1 Writer responses through the deployed teacher with all network disabled."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

from official_shadow_guard import GUI,PAPER,Stop,read,write
from official_test_runner import activate_cpu_profile
from stage4_collect_guard import MODEL,RoleFirewall,teacher_transport


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    out=parser.parse_args().output.resolve()
    if not out.is_relative_to(PAPER/'stage4_pipeline'):
        raise ValueError('Replay output must stay in Stage 4A')
    activate_cpu_profile('16')
    import stage4_runtime
    stage4_runtime.isolate(GUI,'')
    def zero_network(event,args):
        if event in ('socket.connect','socket.sendto','socket.getaddrinfo'):
            raise Stop('Network forbidden during 4A CPU replay')
    sys.addaudithook(zero_network)
    code=Path(__file__).resolve().parents[1]
    cfg=read(PAPER.parents[1]/'dagger_runs/step_b_gate/b3_calibration/b3_config.json')['runtime']
    sys.path[:0]=[cfg['agent_path']+'/vendor',str(code),cfg['agent_path'],cfg['harness_path']]
    os.environ.update(cfg['teacher_environment'])
    os.environ.update(PERCEIVER_ENABLED='0',DOMAIN_CODING_GATE='1')
    from integrations.structagent import dagger_worker
    from stateguard.dagger.contracts import Snapshot,canonical
    from openai._base_client import SyncAPIClient
    orig=Path(cfg['agent_path'])
    import mm_agents.structagent.loop as loop
    if not Path(loop.__file__).resolve().is_relative_to(orig):
        raise Stop('Replay did not import real native MAS')
    old=PAPER.parents[1]/'dagger_runs/step_b_gate/b1_teacher_spotcheck/ep_0_libreoffice_writer_0b17a146'
    records=[json.loads(s) for s in (old/'episode/decisions.jsonl').read_text().splitlines()]
    meter=old/'teacher/labels/transport_meter'
    chronological=sorted(meter.glob('*.request.json'),key=lambda p:p.stat().st_mtime_ns)
    bodies=[read(p.with_name(p.name.replace('request.json','response.json')))['raw'] for p in chronological[:4]]
    if records[0]['teacher_target']['query_cost']['http_calls']!=3:
        raise Stop('Historical Step 0 receipt changed')
    task=records[0]['student_input']['task_id']
    directory=out/task/'cpu-replay'
    directory.mkdir(parents=True,exist_ok=False)
    calls=[]
    class Budget:
        def remaining(self,key):
            return 4-len(calls)
        def consume(self,key):
            assert key=='teacher_http_calls' and self.remaining(key)>0
    def mocked(client,req,*,stream,**kwargs):
        if len(calls)>=4:
            raise Stop('Mock transport dispatched a fifth teacher call')
        # OpenAI 3.x uses httpx2 models for its native _send_request boundary.
        module=__import__(type(req).__module__.split('.')[0])
        data=json.loads(req.content)
        calls.append(dict(model=data['model'],url=str(req.url)))
        return module.Response(200,json=bodies[len(calls)-1],request=req)
    c=dict(ledger=str(out/'mock_reservations.jsonl'),teacher_http_per_task=4,teacher_http_total=4,task_ids=[task])
    fw=RoleFirewall('teacher',8110)
    fw.deadline=time.monotonic()+120
    with patch.object(SyncAPIClient,'_send_request',mocked),teacher_transport(fw,directory,c):
        backend=dagger_worker.FusionTeacherBackend(directory/'labels',max_http_calls=4,deadline=time.time()+120,budget=Budget())
        labels=[backend.label(Snapshot(canonical(r['student_input']))) for r in records[:2]]
    passed=(len(calls)==4 and all(x==dict(model=MODEL,url='http://127.0.0.1:8112/v1/chat/completions') for x in calls)
            and labels[0].action==records[0]['teacher_target']['action'] and labels[0].query_cost['http_calls']==3)
    write(out/'teacher_probe.json',dict(passed=passed,fixture=str(old),actual_network_calls=0,
        native_module=loop.__file__,mocked_http=calls,labels=[r.to_dict() for r in labels]))
    if not passed:
        raise Stop('CPU replay did not reproduce the registered native role chain')


if __name__=='__main__':
    main()
