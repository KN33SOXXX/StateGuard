"""9A only. Test-time model routing, distinct from DAgger labels and student-only eval."""
from contextlib import ExitStack
from pathlib import Path
import json
import os
import signal
import sys
import time
from unittest.mock import patch

from stage6b_queue import read, require, sha
import stage7av4_baseline as baseline

paired=baseline.v2.paired
structured=baseline.v2.structured
SELF=Path(__file__).resolve()
ARMS=("Active-0T","StateGuard-Route","Periodic-Route")
FROZEN="c4449436c9dc99a17110d72769f4215bef75bf59"
REFERENCE="0758ae937ef772a30910f28039a21c123ec91f9efaf133c8c3184b0789f5d70c"
ROOT=paired.PAPER/"stage9a_route_a_probe"
CODE=ROOT/"code"
GROUPS={"B":""}


def gate(active, route, periodic):
    """Compare integer cross-products. Missing usage never wins an efficiency tie."""
    def totals(rows):
        require(len(rows)==10,"Need ten settled tasks")
        return sum(x['true_full']==1 for x in rows.values()),sum(x['tokens_8112'] for x in rows.values())
    a,zero=totals(active)
    s,sc=totals(route)
    p,pc=totals(periodic)
    require(not zero and set(active)==set(route)==set(periodic),"Unpaired gate or teacher in Active-0T")
    efficient=bool(sc>0 and pc>0 and s*pc>p*sc)
    if sc==0 and s and pc>0:
        efficient=True
    success=s>p
    passed=s>=5 and (success or efficient)
    return dict(added_full=dict(zip(ARMS,(a,s,p))), route_tokens=sc, periodic_tokens=pc,
                beats_score=success, beats_efficiency=efficient, passed=passed, run_active=passed and a>=4)


def configuration(q,gui,api,head,group):
    old,tasks=baseline.configuration(q,gui,api,head,group)
    ref=ROOT/"s0_v2_canary_20/run_config.json"
    require(sha(ref)==REFERENCE,"S0 reference changed")
    frozen=read(ref)
    for field in ("manifest","ledger"):
        frozen[field]=str(ROOT/Path(frozen[field]).relative_to(paired.PAPER/"stage7a_v4_protocol_v2_sft"))
    require(frozen["run_commit"]==FROZEN,"Protocol mismatch")
    frozen.update(run_commit=head,regression_sha256=sha(ROOT/"regression.json"))
    require(frozen==old and old['sampling']['temperature']==0 and old['limits']==structured.LIMITS,
            "Student runtime drift")
    cal=CODE/"manifests/osworld_v1/calibration_v3_official.json"
    require(sha(cal)==old["calibration_sha256"] and read(cal)["threshold"]==.65
            and read(cal)["controller_version"]=="post-action-policy-v3-active","Calibration drift")
    cohort,arm=GROUPS[group].split("_",1)
    require(cohort in ('added','original') and arm in ARMS,"Unknown group")
    active=arm!=ARMS[2]
    selected=tasks[10:] if cohort=='added' else tasks[:10]
    ids=[x['id'] for x in selected]
    require(ids==read(paired.SELECTION)[cohort+'_ids'] and len(ids)==10,"Cohort drift")
    # The embedded S0 client still has no labeling channel. System 2 is an
    # explicitly separate native actor scoped to a live rescue decision.
    return dict(old,stage='9A',arm=arm,cohort=cohort,task_ids=ids,schedule=ids,
                frozen_protocol_commit=FROZEN,student_only=arm==ARMS[0],native_route_enabled=arm!=ARMS[0],
                native_bursts=0 if arm==ARMS[0] else 2,native_decisions_per_burst=3,cooldown=2,
                detector_mode="active" if active else "off",threshold=.65 if active else None,
                ledger=str(ROOT/GROUPS[group]/'teacher_http_ledger.jsonl'),
                route_ledger=str(ROOT/'teacher_reservations.jsonl')),selected


def desktop(q,gui,base,api,head,d,session):
    from probe_guest_net import checker
    from integrations.structagent import dagger_worker
    from stage9a_runtime import rescue_bridge
    root,c,meta=gui.direction(d)
    require(root==ROOT/GROUPS["B"] and d.resolve()==d and c==q.config(gui,"B")[0],"Desktop mismatch")
    fw=gui.RoleFirewall("desktop",8110)
    fw.violation=d/'boundary.json'
    sys.addaudithook(fw.audit)
    with api.install_desktop(base,"B",domain=meta['domain'],task_id=meta['task_id'],
                             check_containment=checker(d,head,fw.deny)),ExitStack() as stack:
        if session.arm!=ARMS[0]:
            stack.enter_context(patch.object(dagger_worker,"main",rescue_bridge(dagger_worker.main,session,fw)))
        return gui.worker("desktop",d,fw)


def settled(q,root,meta,c):
    from stage9a_meter import Meter
    d=root/meta['attempt_dir']
    require(not (d/'boundary.json').exists() and not (d/'model_service_error.json').exists(),"Dispatch fault")
    require(meta['native_score'] is None or 0<=meta['native_score']<=1,"Invalid native score")
    meter=Meter(ROOT,d,c["arm"],c["cohort"],meta["task_id"])
    cost=meter.summary()
    require(cost["student_calls"]==meta["http_8110"] and meta["http_8114"]==0,"S0 accounting")
    paired.require_containment(q,d,c["run_commit"],[x["unix"] for x in cost["requests"]])
    ev=q.rows(d/"route.jsonl")
    require([e["step"] for e in ev]==list(range(1,len(ev)+1)) and len(ev)<=25,"Decision journal drift")
    counts=[e for e in ev if e["system"]==2]
    spent=sum(e['result']['attempts'] for e in counts)
    require(len(counts)<=6 and spent<=30 and meta.get('cost',{}).get('environment_attempts',0)<=30,"Budget drift")
    if c["arm"]==ARMS[0]:
        require(not counts and cost["8112"]["calls"]==cost["native_calls"]==0,"Active touched teacher")
    if c["arm"]==ARMS[2]:
        require(not any(e.get("alert") for e in ev),"Detector in periodic arm")
    if meta["status"]=="scored":
        require(sum(e["sampling"]["requests"] for e in ev if e["system"]==1)==cost["student_calls"],
                "Scored attempt has incomplete sampling")
    ids={r["container_id"] for r in q.rows(d/"vm_lifecycle.jsonl") if r["event"]=="created"}
    removed={r["container_id"] for r in q.rows(d/"vm_lifecycle.jsonl") if r["event"]=="removed"}
    require(ids==removed and len(ids)<=1,"Leaked attempt container")
    require(meta["status"]=="unscored" or len(ids)==1,"No VM for score")
    q.save(d/"accounting.json",cost)
    return dict(score=meta["native_score"], status=meta["status"], end=meta.get("native_status"),
                wall_seconds=meta['ended_unix']-meta['started_unix'], student_steps=len(ev)-len(counts),
                teacher_steps=len(counts), bursts=sum(bool(e.get('triggered')) for e in ev),
                env_attempts=meta.get('cost',{}).get('environment_attempts',0), events=ev, containers=len(ids),
                requests=cost, failure=(meta.get('error') or '').split('(')[0][:40] if meta["status"]=="unscored" else None)


def summarize(q,root,h,c):
    attempts=[settled(q,root,a,c) for a in h]
    meta=h[-1]
    t=meta["task_id"]
    score=meta['native_score']
    out=dict(native=score,true_full=None if score is None else int(score==1 and not t.startswith("8472fece-")),
             domain=meta['domain'], attempts=len(h), details=attempts)
    for field in ('bursts','teacher_steps','student_steps','wall_seconds','containers'):
        out[field]=sum(x[field] for x in attempts)
    for port in ('8110','8112'):
        costs=[x['requests'][port] for x in attempts]
        out['http_'+port]=sum(x['calls'] for x in costs)
        out['tokens_'+port]=sum(x['prompt_tokens']+x['completion_tokens'] for x in costs)
    out["total_tokens"]=out["tokens_8110"]+out["tokens_8112"]
    require(out['bursts']<=2 and out['teacher_steps']<=6,"Retry increased rescue allowance")
    return out


def run(q,gui,api,head,client):
    from stage9a_meter import audit_ledger
    root=ROOT/GROUPS["B"]
    c,tasks=configuration(q,gui,api,head,"B")
    paired.check_inputs(q,gui,tasks)
    root.mkdir(exist_ok=True)
    if (root/'run_config.json').exists():
        require(read(root/'run_config.json')==c,"Stored config changed")
    else:
        q.save(root/'run_config.json',c)
    ids=c['task_ids']
    start=q.boundary(gui)
    q.save(root/"batch_start.json", start)
    if (root/'summary.json').is_file():
        old=read(root/'summary.json')
        require(old['head']==head and old['inventory']==start['inventory'] and list(old['per_task'])==ids,"Changed batch")
        return old["per_task"]
    original=gui.new_attempt
    indexed={x["id"]:x for x in tasks}
    while True:
        hist=q.histories(root,ids)
        for h in hist.values():
            require(all(a['status'] in ('scored','unscored') for a in h),"Incomplete existing attempt")
        due=[]
        for n in (0,1):
            due=[t for t,h in hist.items() if len(h)==n and (not n or h[-1]['status']=='unscored')]
            if due:
                break
        if not due:
            break
        def registered(parent,cfg,row):
            spent=sum(bool(e.get('triggered')) for a in hist[row['id']]
                      for e in q.rows(root/a['attempt_dir']/"route.jsonl"))
            d=original(parent,cfg,row)
            q.save(d/'attempt.json',dict(read(d/'attempt.json'),spent_bursts=spent))
            return d
        q.append(root/"before_wave.jsonl",dict(before=q.boundary(gui),tasks=due[:2]))
        with patch.multiple(gui,SCRIPT=SELF,new_attempt=registered):
            gui.wave(root,c,[indexed[t] for t in due[:2]],client)
        hist=q.histories(root,ids)
        for t in due[:2]:
            settled(q,root,hist[t][-1],c)
        q.save(root/'progress.json',dict(completed=sum(bool(h) for h in hist.values()),
            scores={t:h[-1]['native_score'] for t,h in hist.items() if h},usage=audit_ledger(ROOT)))
    result={t:summarize(q,root,hist[t],c) for t in ids}
    release=q.boundary(gui)
    require(start['inventory']==release['inventory'],"Inventory mismatch")
    q.save(root/"summary.json",dict(per_task=result,head=head,inventory=release['inventory'],end=release,usage=audit_ledger(ROOT)))
    return result


def main():
    command=sys.argv[1]
    require(command in ("run","preflight","episode","worker"),"Unknown entry")
    child=command in ("episode","worker")
    worker=command=="worker"
    d=Path(sys.argv[3 if worker else 2]) if child else None
    if worker:
        require(sys.argv[2]=="desktop","Only a desktop worker is permitted")
    head=read(ROOT/'verified9.json')['run_commit']
    require(SELF==CODE/'scripts/stage9a_probe.py' and ROOT.resolve()==ROOT and str(ROOT)==os.environ["R9A_ROOT"]
            and sys.version_info[:3]==(3,10,22) and os.environ['CUDA_VISIBLE_DEVICES']=='',"Wrong host")
    os.environ.update(STAGE6C_PUBLISHED_COMMIT=head, PROBE_ROOT=str(ROOT),PROBE6C_ROOT=str(ROOT),R7AV4_ROOT=str(ROOT))
    def stop(*unused):
        raise SystemExit(143)
    signal.signal(signal.SIGTERM,stop)
    if not worker:
        sys.path.insert(0,str(CODE))
    manifest=CODE/'manifests/osworld_v1/test_manifest.json'
    with patch.multiple(baseline,ROOT=ROOT,CODE=CODE),baseline.installation(),patch.multiple(
            structured,BASE=baseline.BASE,ROOT=ROOT,CODE=CODE,SELF=baseline.SELF,SCRIPT=baseline.SCRIPT,MAN=manifest),patch.multiple(
            paired,ROOT=ROOT,CODE=CODE,MAN=manifest,SELF=SELF,GROUP=GROUPS,configuration=configuration):
        q,gui,base,api=baseline.initialize(worker,head)
        sys.path.append(str(paired.PAPER/'m2_tools'))
        import stage9a_runtime as rt
        from stage9a_meter import audit_ledger
        if child:
            GROUPS["B"]=d.parents[2].name
        with patch.object(q,'check_wire',baseline.v2.check_wire),paired.binding(q,gui,base,api,head,d):
            if child:
                _,cfg,meta=gui.direction(d)
                session=rt.Session(q,ROOT,d,cfg,meta)
                if worker:
                    return desktop(q,gui,base,api,head,d,session)
                with rt.episode_binding(session,gui):
                    return q.private_process(gui,'episode',d,json.loads(sys.argv[3]))
            sys.addaudithook(gui.RoleFirewall("eval",8110).audit)
            if command=="preflight":
                from stateguard.dagger.collector import Collector
                for arm in ARMS:
                    GROUPS['B']='added_'+arm
                    cfg,tasks=configuration(q,gui,api,head,"B")
                    paired.check_inputs(q,gui,tasks)
                    rt.routed_run(Collector.run,None)
                    rt.routing_meter(q,None)
                q.boundary(gui)
                q.save(ROOT/'preflight9.json',dict(head=head,arms=ARMS,fp=FROZEN,passed=True,requests=0))
                return
            import docker
            with q.exclusive(paired.PAPER/'stage4_pipeline/collect.lock'),q.exclusive(ROOT/'queue.lock'):
                client=docker.from_env()
                try:
                    all_rows={}
                    for group in ('added','original'):
                        if group=='original' and not verdict['passed']:
                            break
                        keys=ARMS if group=='added' else (*ARMS[1:], *((ARMS[0],) if verdict['run_active'] else ()))
                        all_rows[group]={}
                        for arm in keys:
                            GROUPS['B']=group+'_'+arm
                            q.save(ROOT/'phase9.json',dict(group=group,arm=arm,started=time.time()))
                            all_rows[group][arm]=run(q,gui,api,head,client)
                            require(sum(x['http_8112'] for g in all_rows.values() for rows in g.values() for x in rows.values())
                                    ==audit_ledger(ROOT)['total'],"Teacher receipts do not match tickets")
                        if group=='added':
                            verdict=gate(*(all_rows[group][k] for k in ARMS))
                            q.save(ROOT/'added_gate.json',verdict)
                    q.save(ROOT/'run_complete.json',dict(head=head,gate=verdict,usage=audit_ledger(ROOT),
                                                         release=q.boundary(gui),finished=time.time()))
                finally:
                    client.close()


if __name__=='__main__':
    main()
