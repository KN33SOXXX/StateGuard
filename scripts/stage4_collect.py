"""Explicit Stage 4 DAgger collection or isolated student evaluation on the native GUI VM."""
import argparse
from collections import Counter
import contextlib
from dataclasses import replace
import fcntl
import json
import os
import re
from pathlib import Path
import signal
import subprocess
import sys
import time
from unittest.mock import patch
from uuid import uuid4

import official_shadow as shadow
import official_test_runner as native
import stage4_runtime as host
from official_provider_lock import SHARED_LOCK, read_only_flock
from official_shadow_guard import GUI, PAPER, Stop, append, baseline, inventory, read, record_controller, sha, write
from official_test_receipts import SAMPLING, cleanup_attempt, own_provider_lifecycle, score_meter
from stage4_collect_guard import GuidedQuota, RoleFirewall, reserve, teacher_transport

SCRIPT=Path(__file__).resolve()
CODE=SCRIPT.parents[1]
MAN=CODE/'manifests/osworld_v1'
SMOKE=PAPER/'stage4b_smoke_3tasks'
PIPE=PAPER/'stage4_pipeline'
MODES={'C':'off','D':'active','E':'rules','Offline':'off'}
AUTH='stage4_cpu_gui'
TEACHER=dict(gui_only=True,cache_ledger=True,perceiver_enabled=False)


def require(ok, message):
    if not ok:
        raise Stop(message)


def lines(path):
    if Path(path).is_file():
        with Path(path).open() as f:
            yield from (json.loads(s) for s in f)


def pin(head):
    require(CODE==PIPE/'code' and len(head)==40,'Unexpected published checkout')
    def git(*args):
        return subprocess.check_output(['git','-C',str(CODE),*args],text=True).strip()
    base='9d14f8d2536e5a25e32382d6ec57c46a17712136'
    git('ls-files','--error-unmatch','scripts/stage4_collect.py','scripts/stage4_collect_guard.py','scripts/stage4_runtime.py')
    git('merge-base','--is-ancestor',base,head)
    require(head!=base and git('rev-parse','HEAD')==head and not git('status','--porcelain','--untracked-files=no'),
            'Stage 4 checkout differs from published HEAD')


def settings(mode,smoke,takeover):
    require(mode=='collect' or not takeover,'Teacher takeover forbidden in evaluation')
    train=mode=='collect'
    decisions,attempts,seconds=(10,12,600) if train and smoke else (3,5,300) if smoke else (20,25,1200) if train else (25,30,1200)
    return dict(decisions=decisions,environment_attempts=attempts,seconds=seconds,teacher_queries=4 if train else 0,
                takeover_events=int(takeover),takeover_actions=2*int(takeover),reobservations=1,max_actions_per_burst=5)


def registered(args):
    from stage4_offline import train_rows,OFFICIAL_TRAIN
    manifest=args.manifest.resolve()
    if args.command=='collect' or args.smoke:
        require(manifest.name!='test_manifest.json','Collection and smoke must never read test_manifest.json')
        universe=Path(getattr(args,'training_universe',None) or OFFICIAL_TRAIN).resolve()
        require(universe.name!='test_manifest.json','Held-out manifest is never a training universe')
        require(not args.smoke or universe==OFFICIAL_TRAIN.resolve(),'Smoke is bound to the official 54-task universe')
        rows=train_rows(manifest,official_train=universe)
        proof=read(MAN/'split_verification.json')
        require(proof['manifest_sha256']['train']==sha(OFFICIAL_TRAIN) and proof['assertions']['test_train_disjoint'] is True,
                'Train/test disjointness proof mismatch')
    else:
        test=MAN/'test_manifest.json'
        require(sha(manifest)==sha(test)==read(MAN/'split_verification.json')['manifest_sha256']['test'],'Frozen evaluation test split required')
        rows=read(test)['tasks']
    pool={r['id']:r for r in rows}
    ids=args.task_id or [r['id'] for r in rows]
    require(len(ids)==len(set(ids)) and ids and set(ids)<=set(pool),'Unregistered or duplicate task IDs')
    if args.smoke and args.command=='collect':
        domains={pool[t]['domain'] for t in ids}
        require(len(ids)==3 and args.round==0 and domains & {'libreoffice_calc','libreoffice_writer','libreoffice_impress'}
                and domains & {'os','vs_code'} and domains & {'vlc','chrome','thunderbird','gimp'},
                'Register exactly three diverse official training tasks')
    if args.smoke and args.command=='eval':
        require(len(ids)==1 and args.group=='D' and args.selection is not None,'Smoke evaluation requires one registered train task and active detector')
        selection=read(args.selection)
        require(selection['run_commit']==args.published_commit and selection['mode']=='collect' and selection['smoke']
                and len(selection['task_ids'])==3 and set(ids)<=set(selection['task_ids'])
                and selection['manifest_sha256']==sha(manifest),'Evaluation task was not in the same training smoke')
    return [pool[t] for t in ids]


def published_config(args,rows,root):
    train=args.command=='collect'
    limits=settings(args.command,args.smoke,args.teacher_takeover)
    ledger=SMOKE/'teacher_http_ledger.jsonl' if args.smoke else root/'teacher_http_ledger.jsonl'
    launch_binding=None
    isolated_student=not train or args.round>0
    if isolated_student:
        path=host.output_path(args.eval_launch or Path.cwd()/'eval_launch.json')
        launch=read(path)
        require(launch.get('gpu')==4 and launch.get('port')==8114 and launch.get('teacher_enabled') is False
                and launch.get('mode') in ('native','merged') and launch.get('model_card',{}).get('id')=='stage4-student'
                and re.fullmatch('[0-9a-f]{64}',launch.get('loaded_weights_sha256',''))
                and re.fullmatch('[0-9a-f]{64}',launch.get('adapter_sha256','')),'Isolated 8114 weight proof missing')
        require(type(launch.get('server_pid')) is int and launch['server_pid']>1,'Invalid 8114 PID')
        os.kill(launch['server_pid'],0)
        launch_binding={k:launch[k] for k in ('mode','adapter_sha256','loaded_weights_sha256','model_card')}
    cfg = dict(eval_launch=launch_binding,mode=args.command,smoke=args.smoke,round_id=args.round,group=None if train else args.group,
                task_ids=[r['id'] for r in rows],manifest=str(args.manifest.resolve()),manifest_sha256=sha(args.manifest),
                training_universe_sha256=sha(getattr(args,'training_universe',None) or MAN/'train_manifest.json') if train or args.smoke else None,
                run_commit=args.published_commit,thread_profile='16',teacher_enabled=train,
                teacher_takeover=args.teacher_takeover,teacher_config=TEACHER if train else None,
                detector_mode='active' if train else MODES[args.group],threshold=0.65 if train or args.group=='D' else None,
                teacher_http_per_task=4 if train else 0,teacher_http_total=4*len(rows) if train else 0,
                student_port=8114 if isolated_student else 8110,model='stage4-student' if isolated_student else 'Qwen/Qwen3.5-9B',
                endpoint=f"http://127.0.0.1:{8114 if isolated_student else 8110}/v1",ledger=str(ledger),
                sampling=SAMPLING,limits=limits,calibration_sha256=sha(MAN/'calibration_v3_official.json'))
    if getattr(args,'guided_collection',False):
        require(train and not args.smoke and args.round==0 and args.teacher_takeover,
                'Guided collection requires online round-zero training with teacher takeover')
        cfg['limits'].update(teacher_queries=6,takeover_events=6,takeover_actions=6)
        cfg.update(guided_collection=True,teacher_queries_total=min(324,6*len(rows)),
                   teacher_http_per_task=30,teacher_http_total=min(1300,30*len(rows)),
                   teacher_http_fair_floor=min(30,1300//len(rows)),early_step_query_cap=3,
                   max_takeover_actions_per_episode=6,score_training_at_end=True)
    return cfg


def runtime_config(c):
    verified = c.get('verified_teacher_progress', False)
    version = c.get('verified_progress_version', 1)
    require(type(version) is int and version in (1, 2), 'Unsupported verified-progress version')
    if version == 2:
        require(verified is True and c.get('max_takeover_decisions_per_episode') == 6
                and 'max_takeover_actions_per_episode' not in c and c['limits']['takeover_events'] == 6
                and c['limits']['takeover_actions'] == 0 and c['limits']['max_actions_per_burst'] == 5,
                '5C-v2 requires six takeover decisions, a five-action burst and no episode atom quota')
    else:
        require('max_takeover_decisions_per_episode' not in c, 'Decision quota requires the 5C-v2 profile')
    if verified or c.get('run_stage') == '5C':
        require(c.get('run_stage')=='5C' and verified is True and c['mode']=='collect'
                and c.get('guided_collection') and c['teacher_enabled'] and c['teacher_takeover']
                and c['teacher_config']==dict(gui_only=True,cache_ledger=True,perceiver_enabled=True),
                '5C requires verified online GUI-only guided collection with the native perceiver')
    if c['mode']!='collect':
        require(not c['teacher_enabled'] and not c['teacher_takeover'] and not c.get('guided_collection'),
                'Teacher access and takeover forbidden during evaluation')
    cfg=native.group_config('config2')  # Probe branch validates official calibration and never opens test manifest.
    frozen=MAN/'calibration_v3_official.json'
    require(sha(frozen)==sha(native.FROZEN)==c['calibration_sha256'],'Stage 3 active calibration hash differs')
    mode=c['detector_mode']
    cfg.update(episode_limits=c['limits'],teacher_takeover=c['teacher_takeover'],
               teacher=TEACHER,calibration_path=str(frozen) if mode=='active' else None)
    if c.get('guided_collection'):
        cfg.update(teacher=c['teacher_config'],early_step_query_cap=c['early_step_query_cap'],
                   score_training_at_end=c['score_training_at_end'])
        if version == 2:
            cfg.update(max_takeover_decisions_per_episode=c['max_takeover_decisions_per_episode'],
                       verified_progress_version=version)
        else:
            cfg['max_takeover_actions_per_episode']=c['max_takeover_actions_per_episode']
    if verified:
        cfg['verified_teacher_progress'] = True
    cfg['detector'].update(mode=mode,threshold=c['threshold'],threshold_provenance=read(frozen)['threshold_provenance'] if mode=='active' else None)
    cfg['vllm_student']=dict(base_url=c['endpoint'],base_model=c['model'])
    cfg['evaluation']['teacher_enabled']=False
    cfg['runtime']['request_timeout_seconds']=min(c['limits']['seconds'],600)
    if c['teacher_enabled']:
        cfg['runtime']['teacher_environment']=dict(read(shadow.REFERENCE)['runtime']['teacher_environment'],
            VLLM_QWEN35_VL_URL='http://127.0.0.1:8112/v1',VLLM_QWEN35_27B_URL='http://127.0.0.1:8112/v1',
            PERCEIVER_ENABLED='1' if cfg['teacher']['perceiver_enabled'] else '0',DOMAIN_CODING_GATE='1')
    return cfg


def caps(c):
    l=c['limits']
    return dict(shadow.CAPS,student_calls=l['decisions'],observations=l['decisions']+3*l['environment_attempts']+6,
                environment_attempts=l['environment_attempts'],teacher_queries=l['teacher_queries'],
                teacher_http_calls=c['teacher_http_per_task'])


def direction(directory):
    root=directory.parents[2]
    c=read(root/'run_config.json')
    meta=read(directory/'attempt.json')
    require(directory==root/'attempts'/meta['task_id']/meta['attempt_id'] and meta['task_id'] in c['task_ids']
            and meta['run_commit']==c['run_commit'] and meta['mode']==c['mode'],'Inconsistent private attempt scope')
    return root,c,meta


@contextlib.contextmanager
def query_accounting(c, directory, oracle_type, remote_type):
    """Register a logical label once; the GUI worker meters each real transport separately."""
    if c.get('guided_collection'):
        quota = GuidedQuota(c,directory)
        label = oracle_type.label_at_step
        def remaining_at_step(oracle, step):
            return quota.available(step,oracle.remaining_queries)
        def registered_at_step(oracle, snapshot, decision_index):
            quota.reserve_query(decision_index,snapshot.id)
            return label(oracle,snapshot,decision_index)
        with (patch.object(oracle_type,'remaining_queries_at_step',remaining_at_step),
              patch.object(oracle_type,'label_at_step',registered_at_step)):
            yield
        return
    original_remaining = oracle_type.remaining_queries
    native_label = remote_type.label
    ledger = Path(c['ledger']).with_name('teacher_query_ledger.jsonl')
    task = directory.parent.name
    def remaining(oracle):
        allowance = original_remaining.fget(oracle)
        if allowance is None:
            return None
        used = sum(r['task_id']==task for r in lines(ledger))
        physical = sum(r['task_id']==task for r in lines(c['ledger']))
        return min(allowance,c['limits']['teacher_queries']-used,c['teacher_http_per_task']-physical)
    def registered_label(teacher,snapshot):
        reserve(ledger,task,directory.name,c['task_ids'],c['limits']['teacher_queries'],
                len(c['task_ids'])*c['limits']['teacher_queries'])
        return native_label(teacher,snapshot)
    with (patch.object(oracle_type,'remaining_queries',property(remaining)),
          patch.object(remote_type,'label',registered_label)):
        yield


def episode(directory,peers,fw):
    from stateguard.dagger import live,runtime as workers
    from stateguard.dagger.collector import Collector
    from stateguard.dagger.contracts import Journal
    from stateguard.dagger.stagnation import Controller
    root,c,meta=direction(directory)
    require(directory.name in peers and 1<=len(peers)<=2,'Invalid wave')
    pin(c['run_commit'])
    raw,=(r for r in read(Path(c['manifest']))['tasks'] if r['id']==meta['task_id'])
    task=shadow.checked_task(raw,split=raw['split'])
    cfg=runtime_config(c)
    limits=c['limits']
    started=time.time()
    fw.violation=directory/'boundary.json'
    fw.receipt=directory/'student_http.jsonl'
    fw.receipt.touch(exist_ok=False)
    fw.deadline=time.monotonic()+limits['seconds']
    write(directory/'episode_pid.json',shadow.process_identity())
    write(directory/'allowance.json',dict(authorization_ref=AUTH,gpu_ids=[],limits=caps(c),
        budget_started_unix=started,rollout_cutoff_unix=started+limits['seconds'],deadline_unix=started+limits['seconds']+120))
    cfg['authorized_budget_path']=str(directory/'allowance.json')
    write(directory/'config.json',cfg)
    os.environ.update(SG_CAL_TASK=task['id'],SG_CAL_ATTEMPT=directory.name,SG_CAL_PEERS=json.dumps(peers),
                      SG_CAL_ASSETS=str(native.ASSETS))
    launch=workers.worker_launch
    def launch_gui(*args,**kwargs):
        spec=launch(*args,**kwargs)
        role='teacher' if kwargs.get('teacher') else 'desktop'
        require(role!='teacher' or c['teacher_enabled'],'Teacher worker forbidden')
        spec['args']=[str(GUI/'bin/python'),'-B',str(SCRIPT),'worker',role,str(directory)]
        return spec
    old_run=Collector.run
    def run_until_cutoff(self,*a,**kw):
        self.limits=replace(self.limits,seconds=max(1e-6,fw.deadline-time.monotonic()))
        return old_run(self,*a,**kw)
    rollout=directory/('rollout_'+directory.name)
    meta.update(status='running',started_unix=started)
    write(directory/'attempt.json',meta)
    runtime=None
    try:
        with (patch.object(live,'Budget',shadow.cpu_budget(live,caps(c),AUTH)),
              patch.object(workers,'worker_launch',launch_gui),patch.object(Collector,'run',run_until_cutoff),
              query_accounting(c,directory,live.TeacherOracle,workers.RemoteTeacher),
              score_meter(directory,'16',c['run_commit']),record_controller(Controller,Journal,directory/'replay_events.jsonl'),
              fw.student()):
            runtime=live.LiveRuntime(cfg)
            runtime.collect(task,None,'S0' if c['student_port']==8110 else 'stage4-student',c['round_id'],rollout,
                            mode='train' if c['mode']=='collect' else 'eval',detector_mode=c['detector_mode'])
    except BaseException as exc:
        meta.update(status='interrupted' if isinstance(exc,(KeyboardInterrupt,SystemExit)) else 'failed',error=repr(exc))
        raise
    finally:
        if runtime:
            runtime.close()
        result=read(rollout/'result.json') if (rollout/'result.json').is_file() else {}
        if meta['status']=='running':
            meta['status']='complete' if c['mode']=='collect' else ('scored' if shadow.scored(result.get('native_score')) else 'unscored')
        meta.update(native_score=result.get('native_score'),native_status=result.get('status'),ended_unix=time.time(),cost=result.get('cost',{}))
        meta['http_8110']=sum(1 for r in lines(fw.receipt) if r['event']=='dispatch' and r['endpoint']==8110)
        meta['http_8114']=sum(1 for r in lines(fw.receipt) if r['event']=='dispatch' and r['endpoint']==8114)
        meta['http_8112']=meta['teacher_http_calls']=sum(1 for r in lines(directory/'teacher_http.jsonl') if r['event']=='dispatch')
        if fw.violation.exists():
            meta.update(status='boundary_stop',error=read(fw.violation)['reason'])
        write(directory/'attempt.json',meta)


def worker(role,directory,fw):
    root,c,meta=direction(directory)
    require(Path.cwd().parent.parent==directory and Path.cwd().name==role,'Unregistered GUI worker')
    fw.violation=directory/'boundary.json'
    fw.deadline=time.monotonic()+max(0,read(directory/'allowance.json')['rollout_cutoff_unix']-time.time())
    with contextlib.redirect_stdout(sys.stderr):
        from integrations.structagent import dagger_worker
    if role=='teacher':
        require(c['mode']=='collect' and c['teacher_enabled'] and not c['group'],'Cannot launch teacher in evaluation')
        write(directory/'teacher_pid.json',shadow.process_identity())
        from stateguard.dagger import live
        os.environ.update(read(directory/'config.json')['runtime']['teacher_environment'])
        with contextlib.ExitStack() as stack:
            with contextlib.redirect_stdout(sys.stderr):
                stack.enter_context(patch.object(dagger_worker,'Budget',shadow.cpu_budget(live,caps(c),AUTH)))
                stack.enter_context(teacher_transport(fw,directory,c))
            dagger_worker.main()
    else:
        write(directory/'gui_pid.json',shadow.process_identity())
        with contextlib.redirect_stdout(sys.stderr):
            from docker.models.containers import Container,ContainerCollection
            from desktop_env.providers.docker.provider import DockerProvider
        ports=DockerProvider._get_used_ports
        def reserved(provider):
            return ports(provider)|{8114}
        with (own_provider_lifecycle(directory,c['run_commit'],ContainerCollection,Container),
              patch.object(DockerProvider,'_get_used_ports',reserved)):
            shadow.worker(stage=root,manifest=Path(c['manifest']))


def new_attempt(root,c,row):
    aid=uuid4().hex
    d=root/'attempts'/row['id']/aid
    d.mkdir(parents=True)
    rel=d.relative_to(root)
    roll=rel/('rollout_'+aid)
    meta=dict(task_id=row['id'],domain=row['domain'],attempt_id=aid,mode=c['mode'],run_commit=c['run_commit'],
              status='queued',created_unix=time.time(),native_score=None,teacher_enabled=c['teacher_enabled'],
              teacher_http_calls=0,http_8110=0,http_8112=0,http_8114=0,attempt_dir=str(rel),
              episode_dir=str(roll/'episode'),observations_dir=str(roll/'desktop/observations'),
              replay_events=str(rel/'replay_events.jsonl'))
    write(d/'attempt.json',meta)
    return d


def stop_worker(directory,role):
    pid=directory/(role+'_pid.json')
    if not pid.exists():
        return
    identity=read(pid)
    if shadow.alive(identity):
        os.kill(identity['pid'],signal.SIGTERM)
        end=time.monotonic()+25
        while shadow.alive(identity) and time.monotonic()<end:
            time.sleep(.2)
        if shadow.alive(identity):
            os.kill(identity['pid'],signal.SIGKILL)


def cleanup_wave(client,directories,head):
    for d in directories:
        native.stop_gui(d)
        stop_worker(d,'teacher')
    with read_only_flock(SHARED_LOCK,180):
        for d in directories:
            cleanup_attempt(client,d,head)
        inventory(client,[])


def wave(root,c,rows,client):
    allowed=(4,) if c['student_port']==8114 else ()
    host.check_resources(host.host_sample(),allowed)
    inventory(client,[])
    ds=[new_attempt(root,c,row) for row in rows]
    peers=json.dumps([d.name for d in ds])
    children=[]
    with contextlib.ExitStack() as stack:
        try:
            for d in ds:
                log=stack.enter_context((d/'runner.log').open('x'))
                children.append(subprocess.Popen([str(GUI/'bin/python'),'-B',str(SCRIPT),'episode',str(d),peers],
                                cwd=d,stdout=log,stderr=subprocess.STDOUT))
            end=time.monotonic()+c['limits']['seconds']+210
            while any(p.poll() is None for p in children):
                require(not any(p.poll() not in (0,None) for p in children),'A Stage 4 episode worker failed')
                require(time.monotonic()<end,'Native evaluation/cleanup watchdog expired')
                time.sleep(1)
            require(all(p.returncode==0 for p in children),'A Stage 4 episode worker failed')
        finally:
            shadow.stop_processes(children)
            cleanup_wave(client,ds,c['run_commit'])
            snapshot=host.host_sample()
            append(root/'waves.jsonl',dict(attempt_ids=[d.name for d in ds],host=snapshot,inventory=host.clean_inventory()))
            host.check_resources(snapshot,allowed)
    require(all(read(d/'attempt.json')['status'] in ('complete','scored','unscored') for d in ds),'Boundary or worker failure')


def summarize(root,c):
    from stateguard.dagger.contracts import digest
    from stateguard.dagger.frozen_detector import control_rows
    from stage4_collect_guard import FORBIDDEN
    import osworld_test_metrics as metrics
    from collections import defaultdict
    counts=Counter()
    reasons=Counter()
    metrics_total=Counter()
    transport=defaultdict(list)
    examples_tmp=root/'export_input.new'
    cache=[]
    costs=[]
    attempts=[]
    with examples_tmp.open('w') as examples:
        for tid in c['task_ids']:
            paths=sorted((root/'attempts'/tid).glob('*/attempt.json'),key=lambda p:read(p)['created_unix'])
            for path in paths:
                a=read(path)
                d=path.parent
                decisions=list(lines(root/a['episode_dir']/'decisions.jsonl'))
                rejected_ops={}
                for rejected in lines(d/'teacher_action_rejections.jsonl'):
                    rejected_ops.setdefault(rejected['snapshot_id'],[]).extend(rejected['actions'])
                tx=list(lines(d/'teacher_http.jsonl'))
                for row in tx:
                    transport[row['call_id']].append(row)
                attempts.append(dict(a,canonical=(path==paths[-1])))
                if c['mode']=='eval':
                    if path==paths[-1]:
                        metrics_total.update(metrics.attempt_counts(root,a,metrics.native_functions(CODE),student_port=8114))
                    continue
                for r in decisions:
                    q=r['teacher_query']
                    if path==paths[-1]:
                        inp=r['student_input']
                        control_set=control_rows(inp['observation']['controls'])
                        control_hash=digest(sorted(control_set)) if control_set else inp['observation']['image_sha256']
                        output=dict(r,task_id=tid,source='dagger',attempt_id=d.name,
                                    clock_stripped_control_hash=control_hash,
                                    executed_by=[e['executed_by'] for e in r['execution']])
                        examples.write(json.dumps(output,ensure_ascii=False)+'\n')
                    if not q['queried']:
                        continue
                    target=r['teacher_target'] or {}
                    counts['queries']+=1
                    step0=r['decision_id'].rsplit(':',1)[1]=='0'
                    counts['step0_queries']+=int(step0)
                    accepted=r['training']['accepted']
                    rejection=target.get('reason') or q.get('error') or r['training']['rejection_reason']
                    counts['usable']+=int(accepted)
                    raw_rejected=rejected_ops.get(r['snapshot_id'],[])
                    script_attempt='Unsupported MAS statement' in str(rejection) or bool(FORBIDDEN.search(str(rejection))) or any(FORBIDDEN.fullmatch(op) for op in raw_rejected)
                    if not accepted:
                        reasons[str(rejection)]+=1
                    counts['step0_script_rejections']+=int(step0 and not accepted and script_attempt)
                    counts['step0_script_attempts']+=int(step0 and script_attempt)
                    query_cost=target.get('query_cost',{})
                    if type(query_cost.get('ledger_cache_hit')) is bool:
                        cache.append(query_cost['ledger_cache_hit'])
                    costs.append(dict(task_id=tid,snapshot_id=r['snapshot_id'],decision_id=r['decision_id'],accepted=accepted,raw_rejected_operations=raw_rejected,**query_cost))
    examples_tmp.replace(root/'export_input.jsonl')
    write(root/'canonical_attempts.json',dict(attempts=attempts,run_commit=c['run_commit']))
    if c['mode']=='eval':
        result=dict(metrics.metrics(metrics_total),teacher_http_calls=sum(a['http_8112'] for a in attempts),
                    http_8110=sum(a['http_8110'] for a in attempts),http_8114=sum(a['http_8114'] for a in attempts),
                    native_scores={a['task_id']:a['native_score'] for a in attempts if a['canonical']})
        proposals=[r['response'] for a in attempts if a['canonical']
                   for r in lines(root/a['episode_dir']/'student_calls.jsonl')]
        actions=[p.get('decision') for p in proposals if p.get('valid_schema')]
        result.update(actual_decisions=len(proposals),schema_valid=len(actions),distinct_decisions=len({json.dumps(a,sort_keys=True) for a in actions}),
                      decisions=actions)
        unfinished=len(actions)<c['limits']['decisions'] and not any(v is not None for v in result['native_scores'].values())
        repeated_stall=bool(len(actions)>=3 and result['distinct_decisions']==1 and metrics_total['observed_progress_actions']==0)
        result.update(repeat_collapse_observed=repeated_stall, observed_progress_actions=metrics_total['observed_progress_actions'],
                      actual_executed_gui_actions=metrics_total['executed_actions'], early_stop=len(actions)<c['limits']['decisions'])
        checks=dict(schema_all=bool(proposals) and len(actions)==len(proposals),had_gui_action=metrics_total['executed_actions']>=1,
                    inference_receipts=result['http_8114']==len(proposals),no_repeat_collapse=not repeated_stall,
                    teacher_firewall=not result['teacher_http_calls'] and not result['http_8110'],
                    resolved_early_stop=not unfinished)
        if c['smoke']:
            result.update(smoke_checks=checks,passed=all(checks.values()))
        write(root/'eval_report.json',result)
        require(not result['teacher_http_calls'] and not result['http_8110'],'Evaluation called a forbidden model')
        if c['smoke']:
            require(result['passed'],'8114 schema, GUI execution, repeated-state or early-stop evidence failed; see eval_report.json')
        return
    central=[r for r in lines(c['ledger']) if r['task_id'] in c['task_ids']]
    counts['teacher_http_reservations']=len(central)
    counts['teacher_http_dispatched']=len(transport)
    counts['interrupted_or_unknown']=sum(not any(r['event']=='terminal' and r['status']=='returned' for r in events) for events in transport.values())
    counts['reserves_without_dispatch_receipt']=sum(r['call_id'] not in transport for r in central)
    require(len(central)<=c['teacher_http_total'] and all(n<=c['teacher_http_per_task'] for n in Counter(r['task_id'] for r in central).values()),'Spent teacher allowance exceeded')
    for sample in costs:
        pairs=[entries for entries in transport.values() if entries[0].get('snapshot_id')==sample['snapshot_id']]
        terminal=[r for entries in pairs for r in entries if r['event']=='terminal']
        sample['reserved_http_with_receipt']=len(pairs)
        for field in ('prompt_tokens','completion_tokens'):
            known=[(r.get('usage') or {}).get(field) for r in terminal]
            sample[field+'_known']=sum(v for v in known if type(v) is int)
            counts[field+'_known']+=sample[field+'_known']
        sample['incomplete_usage_calls']=len(pairs)-sum(r['status']=='returned' and all(type((r.get('usage') or {}).get(k)) is int for k in ('prompt_tokens','completion_tokens')) for r in terminal)
    report=dict(counts=dict(counts),reject_reasons=dict(reasons),query_costs=costs,ledger_cache_hits=sum(cache),ledger_cache_denominator=len(cache),
                step0_script_rejection_rate=counts['step0_script_rejections']/counts['step0_queries'] if counts['step0_queries'] else None)
    write(root/'collection_report.json',report)
    if c['smoke']:
        require(counts['usable']>0 and counts['step0_queries']>0 and counts['step0_script_rejections']==0 ,'4B GUI label acceptance gate did not pass')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    for name in ('collect','eval'):
        p=sub.add_parser(name)
        p.add_argument('--manifest',type=Path)
        p.add_argument('--round',type=int,default=0)
        p.add_argument('--output',type=Path,required=True)
        p.add_argument('--task-id',action='append')
        p.add_argument('--published-commit',required=True)
        p.add_argument('--teacher-takeover',action='store_true')
        p.add_argument('--smoke',action='store_true')
        p.add_argument('--concurrency',type=int,choices=(1,2),default=2)
        p.add_argument('--eval-launch',type=Path)
        if name=='collect':
            p.add_argument('--training-universe',type=Path)
        if name=='eval':
            p.add_argument('--group',choices=MODES,required=True)
            p.add_argument('--selection',type=Path)
    e=sub.add_parser('episode')
    e.add_argument('directory',type=Path)
    e.add_argument('peers')
    w=sub.add_parser('worker')
    w.add_argument('role',choices=('teacher','desktop'))
    w.add_argument('directory',type=Path)
    a=parser.parse_args()
    native.activate_cpu_profile('16')
    host.isolate(GUI,'')
    role=a.role if a.command=='worker' else a.command
    if a.command!='worker':
        sys.path.insert(0,str(CODE))
    c=direction(a.directory)[1] if a.command in ('worker','episode') else None
    fw=RoleFirewall(role,c['student_port'] if c else 8110)
    sys.addaudithook(fw.audit)
    def terminate(*args):
        raise SystemExit(143)
    signal.signal(signal.SIGTERM,terminate)
    if a.command=='worker':
        return worker(a.role,a.directory,fw)
    if a.command=='episode':
        return episode(a.directory,json.loads(a.peers),fw)
    a.manifest=a.manifest or MAN/('train_manifest.json' if a.command=='collect' or a.smoke else 'test_manifest.json')
    settings(a.command,a.smoke,a.teacher_takeover)
    require(a.round>=0,'Round must be nonnegative')
    pin(a.published_commit)
    root=host.output_path(a.output)
    base=SMOKE if a.smoke else PIPE
    require(root.is_relative_to(base) and root!=base and not root.is_relative_to(CODE),'Use a private data subdirectory for the requested run')
    rows=registered(a)
    c=published_config(a,rows,root)
    root.mkdir(exist_ok=True,parents=True)
    # One native wave across all Stage 4 collectors on this host.
    with (PAPER/'stage4_pipeline/collect.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if c['mode']=='collect' and c['smoke']:
            registered_set=SMOKE/'registered_teacher_tasks.json'
            identity={k:c[k] for k in ('task_ids','run_commit','manifest_sha256','round_id')}
            if registered_set.exists():
                require(read(registered_set)==identity,'Smoke training tasks already registered under another scope')
            else:
                write(registered_set,identity)
        for name in ('run_config.json','selection.json'):
            p=root/name
            if p.exists():
                require(read(p)==c,'Resume settings or selection changed')
            else:
                write(p,c)
        import docker
        client=docker.from_env()
        require(not native.docker_mount()['shares_root_partition'],'Docker data must live on /data')
        runtime_config(c)
        for row in rows:
            shadow.checked_task(row,split=row['split'])
        prior=[read(p) for p in root.glob('attempts/*/*/attempt.json')]
        for a0 in prior:
            d=root/a0['attempt_dir']
            if a0['status'] in ('queued','running','failed','interrupted') and (d/'episode_pid.json').exists():
                require(not shadow.alive(read(d/'episode_pid.json')),'Another episode is active')
        for a0 in prior:
            d=root/a0['attempt_dir']
            if a0['status'] in ('queued','running','failed','interrupted'):
                require(not (d/'boundary.json').exists(),'Prior boundary violation requires review')
                native.stop_gui(d)
                stop_worker(d,'teacher')
                with read_only_flock(SHARED_LOCK,180):
                    cleanup_attempt(client,d,c['run_commit'])
        require(not any(a0['status']=='boundary_stop' for a0 in prior),'Prior boundary violation requires review')
        inventory(client,[])
        done={a0['task_id'] for a0 in prior if a0['status'] in ('complete','scored','unscored')}
        remaining=[r for r in rows if r['id'] not in done]
        with host.ResourceMonitor(root,(4,) if c['student_port']==8114 else ()):
            for i in range(0,len(remaining),a.concurrency):
                wave(root,c,remaining[i:i+a.concurrency],client)
        summarize(root,c)


if __name__=='__main__':
    main()
