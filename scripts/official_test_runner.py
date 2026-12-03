"""Run the official 80-task S0 off/active queues in order, stopping at the Stage 3A gate."""
import argparse
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
from uuid import uuid4

import official_shadow as shadow
from official_ab_queue import probe_receipt
from official_provider_lock import read_only_flock, SHARED_LOCK
from official_shadow_guard import CODE, GUI, PAPER, LABEL, VERSION, Stop, Firewall, append, baseline, inventory, isolate, read, resource_check, sha, write
from official_test_receipts import MeteredStudent, SAMPLING, own_provider_lifecycle, cleanup_attempt

ROOT=PAPER/'official_test'
MANIFEST=CODE/'manifests/osworld_v1/test_manifest.json'
CAL=MANIFEST.with_name('cal_manifest.json')
FROZEN=MANIFEST.with_name('calibration_v3_official.json')
BASE='fcf58d710ceff5f6f3df49ddf0de12437226336f'
PROBE=PAPER/'stage3a_vm_latency_probe'
PROBE_LIMITS=dict(shadow.LIMITS,decisions=10,environment_attempts=12,seconds=600)
PROBE_CAPS=dict(shadow.CAPS,student_calls=10,environment_attempts=12)
LIMITS=dict(shadow.LIMITS,decisions=25,environment_attempts=30)
CAPS=dict(shadow.CAPS,student_calls=25,environment_attempts=30)
SCRIPT=Path(__file__).resolve()
ASSETS=PAPER/'stage1_resources/files'


def activate_cpu_profile(profile):
    # Config 1 means genuinely native defaults, including in a shell inherited from a prior run.
    isolate(calibration_threads=False)
    if profile not in ('default','16'):
        raise Stop('Unknown thread profile')
    keys=('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','SG_DETECTOR_TORCH_THREADS')
    for key in (*keys,'SG_DETECTOR_TORCH_INTEROP_THREADS','SG_DETECTOR_CPU_PROFILE','NUMEXPR_NUM_THREADS'):
        os.environ.pop(key,None)
    if profile=='16':
        os.environ.update(dict.fromkeys(keys,'16'))
    os.environ['TOKENIZERS_PARALLELISM']='false'


def probe(group):
    return group in ('config1','config2')


def manifest_for(group):
    return CAL if probe(group) else MANIFEST


def settings(group,head,receipt=None):
    if probe(group):
        return (1,'default') if group=='config1' else (2,'16')
    decision,_=receipt if receipt is not None else probe_receipt(PROBE/'vm_probe_report.json',CODE,head)
    branch=decision.get('branch')
    if branch not in (1,2):
        raise Stop('This VM probe result did not authorize the two official test queues')
    pair=(2,'16') if branch==1 else (1,'default')
    if pair!=(decision['concurrency'],str(decision['threads'])):
        raise Stop('Inconsistent published VM branch and CPU settings')
    return pair


def task_rows(group):
    if not probe(group):
        return frozen_rows()
    selected=read(PROBE/'selected_tasks.json')['task_ids']
    rows={r['id']:r for r in read(CAL)['tasks']}
    if len(selected)!=2 or len(set(selected))!=2 or not set(selected)<=set(rows):
        raise Stop('Short probe must contain the two distinct selected calibration tasks')
    return [rows[k] for k in selected]


def frozen_rows():
    data=read(MANIFEST)
    rows=data['tasks']
    if (sha(MANIFEST)!='dc734dce1fadb5f8aefe90e73c04d7b3b7dfd3c0967da89e08784260a8a876bd'
            or data['task_ids']!=[r['id'] for r in rows] or len(set(data['task_ids']))!=80
            or any(r['split']!='test' for r in rows)):
        raise Stop('Official test manifest or immutable order changed')
    return rows


def group_config(group):
    cfg=shadow.configure()
    artifact=read(FROZEN)
    if (group not in ('A','B','config1','config2') or sha(FROZEN)!='9b0288e7a37e768572835b4782ab98d2ae21482105380da7beda3262d419a4af'
            or artifact['threshold']!=.65 or artifact['controller_version']!=VERSION
            or artifact['cal_manifest_sha256']!=sha(CAL) or artifact['task_ids']!=sorted(read(CAL)['task_ids'])):
        raise Stop('Expected published v3 official calibration and exact task provenance')
    mode='off' if group=='A' else 'active'
    cfg.update(episode_limits=PROBE_LIMITS if probe(group) else LIMITS,calibration_path=str(FROZEN) if mode=='active' else None)
    cfg['detector']=dict(shadow.DETECTOR,mode=mode,
                         threshold=artifact['threshold'] if mode=='active' else None,
                         threshold_provenance=artifact['threshold_provenance'] if mode=='active' else None)
    cfg['splits']={} if probe(group) else {'test':read(MANIFEST)['task_ids']}
    cfg['splits']['calibration']=read(CAL)['task_ids']
    cfg['training']['max_completion_length']=SAMPLING['max_tokens']
    return cfg


def group_root(group):
    if probe(group):
        return PROBE/group
    if group not in {'A','B'}:
        raise Stop('Only the two authorized student queues may run here')
    return ROOT/('group_'+group.lower())


def pinned(head):
    if not re.fullmatch('[0-9a-f]{40}',head) or shadow.git('rev-parse','HEAD').decode().strip()!=head:
        raise Stop('Runtime checkout does not match the published stage-3A run commit')
    shadow.git('merge-base','--is-ancestor',BASE,head)
    if shadow.git('diff','HEAD','--','scripts','stateguard','integrations','manifests/osworld_v1'):
        raise Stop('Runtime checkout contains changes since its run commit')
    if SCRIPT.parent.parent!=CODE:
        raise Stop('Use the runner from the pinned server checkout')


def run_config(group,head):
    cfg=group_config(group)
    receipt=None if probe(group) else probe_receipt(PROBE/'vm_probe_report.json',CODE,head)
    n,profile=settings(group,head,receipt)
    provenance={}
    if receipt is not None and receipt[0]['run_commit']!=head:
        provenance=dict(vm_probe_run_commit=receipt[0]['run_commit'],vm_probe_report_sha256=receipt[1])
    return dict(group=group,run_commit=head,thread_profile=profile,concurrency=n,
                manifest_sha256=sha(manifest_for(group)),
                test_manifest_sha256=None if probe(group) else sha(MANIFEST),calibration_sha256=sha(FROZEN),
                episode_limits=cfg['episode_limits'],evaluation={'teacher_enabled':False},
                service_sampling={'8110':dict(SAMPLING,enabled=True,model='Qwen/Qwen3.5-9B'),
                                  '8112':dict(SAMPLING,enabled=False,model='Qwen/Qwen3.5-27B')},
                detector_mode=cfg['detector']['mode'],threshold=cfg['detector']['threshold'],
                detector_controller_version=VERSION,logical_batch_size=2 if probe(group) else 10,
                max_concurrent=n,max_attempts_per_task=3,**provenance)


def docker_mount():
    root=subprocess.check_output(['docker','info','--format','{{.DockerRootDir}}'],text=True).strip()
    mount=json.loads(subprocess.check_output(['findmnt','-J','-T',root,'-o','TARGET,SOURCE,FSTYPE'],text=True))
    return dict(docker_root=root,mount=mount['filesystems'][0],
                shares_root_partition=Path(root).stat().st_dev==Path('/').stat().st_dev)


def host_boundary(client):
    inventory(client,[])
    from watch_calibration_host import sample,violations
    host=sample(*baseline())
    errors=violations(host,True)
    if errors:
        raise Stop('Host boundary check: '+', '.join(errors))
    return dict(unix=time.time(),host=host,resources=resource_check())


def preflight(client,head,group,rows):
    pinned(head)
    mount=docker_mount()
    initial=host_boundary(client)
    if not SHARED_LOCK.is_file():
        raise Stop('Native provider shared port lock missing')
    for row in rows:
        shadow.checked_task(row,split='calibration' if probe(group) else 'test')
        for asset in row['offline_assets']:
            p=shadow.checked_path(ASSETS,asset['asset_path'])
            if not p.is_file() or p.stat().st_size!=asset['size'] or sha(p)!=asset['sha256']:
                raise Stop('Unavailable input or evaluator asset: '+str(p))
    return dict(check=initial,docker=mount,run_commit=head,group=group)


def histories(root,task):
    return sorted((read(p) for p in (root/'attempts'/task).glob('*/attempt.json')),
                  key=lambda x:x['attempt_number'])


def eligible(a):
    return a['status']=='scored' and shadow.scored(a.get('native_score'))


def terminal(history):
    return any(eligible(a) for a in history) or bool(history and history[-1]['status'] in {'env_unrecoverable','unscored_exhausted'})


def build_index(group,rows,head):
    root=group_root(group)
    attempts=[]
    for row in rows:
        past=histories(root,row['id'])
        if not past:
            continue
        good=[a for a in past if eligible(a)]
        if (len(good)>1 or len(past)>3 or [a['attempt_number'] for a in past]!=list(range(1,len(past)+1))
                or any(a['run_commit']!=head or a['manifest_sha256']!=sha(manifest_for(group)) for a in past)):
            raise Stop('Attempt ownership, unique result or bounded retry history differs')
        if len(past)==3 and not terminal(past) and past[-1]['status'] not in ('boundary_stop','running','queued'):
            same=len({a.get('error_fingerprint') for a in past})==1 and bool(past[-1].get('error_fingerprint'))
            past[-1]['status']='env_unrecoverable'
            past[-1]['same_failure_all_attempts']=same
            write(root/past[-1]['attempt_dir']/'attempt.json',past[-1])
        winner=good[0] if good else past[-1]
        attempts.extend(dict(a,canonical=a['attempt_id']==winner['attempt_id']) for a in past)
    index=dict(group=group,run_commit=head,test_manifest_sha256=None if probe(group) else sha(MANIFEST),
               manifest_sha256=sha(manifest_for(group)),teacher_enabled=False,
               controller_version=VERSION,attempts=attempts)
    write(root/'canonical_attempts.json',index)
    return index


def error_evidence(directory,meta):
    """Record the lowest available native traceback, retaining the entire source list."""
    candidates=[directory/'exception.txt',*directory.glob('rollout_*/first_failure.txt'),
                *directory.glob('rollout_*/desktop/first_failure.json'),*directory.glob('rollout_*/desktop/worker.log')]
    paths=[p for p in candidates if p.is_file()]
    message=meta.get('error') or meta.get('native_status') or meta['status']
    for p in paths:
        text=p.read_text(errors='replace')
        endings=re.findall(r'(?m)^([\w.]+(?:Error|Exception|Timeout|Failure):[^\n]{1,1000})$',text)
        if endings:
            message=endings[-1]
    normalized=re.sub(r'\b[0-9a-f]{8,}\b|\b\d+\b|/[^\s]*','<value>',str(message))
    return dict(error_fingerprint=hashlib.sha256(normalized.encode()).hexdigest(),error_key=normalized,
                error_evidence_paths=[str(p.relative_to(directory)) for p in paths])


def run_episode(group,directory,peers,head,firewall):
    pinned(head)
    root=group_root(group)
    meta=read(directory/'attempt.json')
    if (directory!=root/'attempts'/meta['task_id']/meta['attempt_id'] or meta['attempt_id'] not in peers
            or not 1<=len(peers)<=settings(group,head)[0] or read(root/'run_config.json')!=run_config(group,head)):
        raise Stop('Episode scope differs from published run_config')
    write(directory/'episode_pid.json',shadow.process_identity())
    firewall.violation=directory/'boundary.json'
    row,=(r for r in task_rows(group) if r['id']==meta['task_id'])
    task=shadow.checked_task(row,split='calibration' if probe(group) else 'test')
    cfg=group_config(group)
    os.environ['SG_TEST_RUN_COMMIT']=head
    from official_test_receipts import score_meter
    with score_meter(directory,settings(group,head)[1],head):
        shadow.run_episode(directory,peers,ASSETS,firewall,task=task,cfg=cfg,caps=PROBE_CAPS if probe(group) else CAPS,
                           authorization='official_vm_probe' if probe(group) else 'official_stage3a_test',
                           detector_mode=cfg['detector']['mode'],worker_args=[str(SCRIPT),'worker',group],
                           retry_detector_errors=False)
    meta=read(directory/'attempt.json')
    if not eligible(meta):
        meta.update(error_evidence(directory,meta))
        write(directory/'attempt.json',meta)
    if meta['status']=='boundary_stop':
        raise Stop(meta.get('error','Boundary stop'))


def run_worker(group,firewall):
    root=group_root(group)
    directory=Path.cwd().parent.parent
    head=os.environ['SG_TEST_RUN_COMMIT']
    firewall.violation=directory/'boundary.json'
    try:
        if (directory!=root/'attempts'/os.environ['SG_CAL_TASK']/os.environ['SG_CAL_ATTEMPT']
                or read(directory/'attempt.json')['run_commit']!=head):
            raise Stop('Unexpected worker attempt directory')
        write(directory/'gui_pid.json',shadow.process_identity())
        # Never emit import-time vendor logs on the native JSON-lines stdout protocol.
        with contextlib.redirect_stdout(sys.stderr):
            from docker.models.containers import ContainerCollection,Container
        with own_provider_lifecycle(directory,head,ContainerCollection,Container):
            shadow.worker(stage=root,manifest=manifest_for(group))
    except Stop as exc:
        write(firewall.violation,dict(reason=str(exc),unix=time.time()))
        raise


def stop_gui(directory):
    pidpath=directory/'gui_pid.json'
    if not pidpath.exists():
        return
    ident=read(pidpath)
    if shadow.alive(ident):
        os.kill(ident['pid'],signal.SIGTERM)
        end=time.monotonic()+25
        while shadow.alive(ident) and time.monotonic()<end:
            time.sleep(.25)
        if shadow.alive(ident):
            os.kill(ident['pid'],signal.SIGKILL)


def attempt_dir(group,row,attempt,head,batch):
    root=group_root(group)
    directory=root/'attempts'/row['id']/attempt
    prior=histories(root,row['id'])
    if terminal(prior) or len(prior)>=3:
        raise Stop('Episode is already terminal or its retries are exhausted')
    directory.mkdir(parents=True,exist_ok=False)
    rollout=directory/('rollout_'+attempt)
    write(directory/'attempt.json',dict(task_id=row['id'],domain=row['domain'],macro_category=row['macro_category'],
          group=group,thread_profile=settings(group,head)[1],attempt_id=attempt,attempt_number=len(prior)+1,logical_batch=batch,status='queued',
          native_score=None,attempt_dir=str(directory.relative_to(root)),episode_dir=str((rollout/'episode').relative_to(root)),
          observations_dir=str((rollout/'desktop/observations').relative_to(root)),
          replay_events=str((directory/'replay_events.jsonl').relative_to(root)),created_unix=time.time(),
          run_commit=head,manifest_sha256=sha(manifest_for(group)),test_manifest_sha256=None if probe(group) else sha(MANIFEST),controller_version=VERSION,
          teacher_enabled=False,teacher_http_calls=0,http_8112=0,http_8110=0))
    return directory


def recover_http(directory,meta):
    path=directory/'student_http.jsonl'
    events=[json.loads(s) for s in path.read_text().splitlines()] if path.is_file() else []
    calls=[e for e in events if e['event']=='dispatch']
    meta['http_8110']=sum(e['endpoint']==8110 for e in calls)
    meta['http_8112']=sum(e['endpoint']==8112 for e in calls)
    if meta['http_8112']:
        raise Stop('A recovered receipt indicates a forbidden teacher request')


def run_pair(group,rows,client,head,batch):
    root=group_root(group)
    resource_check()
    inventory(client,[])
    peers=[uuid4().hex for _ in rows]
    children=[]; directories=[]; logs=[]
    try:
        for row,attempt in zip(rows,peers):
            directory=attempt_dir(group,row,attempt,head,batch)
            directories.append(directory)
            log=(directory/'runner.log').open('x')
            logs.append(log)
            command=[str(GUI/'bin/python'),'-B',str(SCRIPT),'episode',group,str(directory),json.dumps(peers),head]
            children.append(subprocess.Popen(command,cwd=directory,stdout=log,stderr=subprocess.STDOUT))
        deadline=time.monotonic()+(PROBE_LIMITS if probe(group) else LIMITS)['seconds']+210
        while any(p.poll() is None for p in children):
            if any(p.poll() not in (0,None) for p in children):
                raise Stop('Episode subprocess failed; inspect retained attempt evidence')
            if time.monotonic()>=deadline:
                for p,d in zip(children,directories):
                    if p.poll() is None:
                        write(d/'watchdog.json',dict(status='timeout',unix=time.time(),reason='native_cleanup_timeout'))
                break
            time.sleep(1)
        if any(p.poll() not in (0,None) for p in children):
            raise Stop('Episode subprocess failed; inspect retained attempt evidence')
    finally:
        shadow.stop_processes(children)
        for d in directories:
            stop_gui(d)
        with read_only_flock(SHARED_LOCK,180):
            for d in directories:
                cleanup_attempt(client,d,head)
            inventory(client,[])
        for d in directories:
            meta=read(d/'attempt.json')
            if (d/'watchdog.json').is_file() and not eligible(meta) and meta['status']!='boundary_stop':
                meta.update(status='unscored',ended_unix=time.time(),error='Native cleanup timeout')
                recover_http(d,meta)
                meta.update(error_evidence(d,meta))
                write(d/'attempt.json',meta)
        for log in logs:
            log.close()


def private_config(group,head):
    root=group_root(group)
    root.mkdir(parents=True,exist_ok=True)
    path=root/'run_config.json'
    current=run_config(group,head)
    if path.exists():
        if read(path)!=current:
            raise Stop('Existing attempts belong to a different commit/configuration')
    else:
        write(path,current)
    return root


def recover(client,group,head,rows):
    root=private_config(group,head)
    for row in rows:
        for meta in histories(root,row['id']):
            d=root/meta['attempt_dir']
            if (d!=root/'attempts'/row['id']/meta['attempt_id'] or meta['run_commit']!=head):
                raise Stop('Refusing cleanup without verified historical attempt ownership')
            if meta['status']=='boundary_stop' or (d/'boundary.json').is_file():
                raise Stop('A previous hard boundary requires review')
            for name in ('episode_pid.json','gui_pid.json'):
                p=d/name
                if p.exists() and shadow.alive(read(p)):
                    raise Stop('A previous owned worker is still running; refusing concurrent recovery')
            with read_only_flock(SHARED_LOCK,180):
                cleanup_attempt(client,d,head)
            if meta['status'] in ('running','queued','interrupted'):
                start=meta.get('started_unix',meta.get('created_unix'))
                meta.update(status='unscored_interrupted',ended_unix=time.time(),started_unix=start,
                            native_score=None,error='Prior process was interrupted')
                recover_http(d,meta)
                meta.update(error_evidence(d,meta))
                write(d/'attempt.json',meta)
    inventory(client,[])
    return build_index(group,rows,head)


def wave(client,group,ids,head,batch):
    root=private_config(group,head)
    allowed=task_rows(group)
    selected={r['id']:r for r in allowed}
    n,profile=settings(group,head)
    if not 1<=len(ids)<=n or len(set(ids))!=len(ids) or any(k not in selected for k in ids):
        raise Stop('Task selection outside authorized manifest or profile concurrency')
    if not probe(group):
        if group=='B':
            completed=group_root('A')/'report.json'
            report=read(completed) if completed.is_file() else {}
            if report.get('status')!='complete' or report.get('run_commit')!=head or report.get('task_count')!=80:
                raise Stop('Group B requires the completed 80-task Group A report at the same run commit')
        if batch>1:
            canary=root/'canary.json'
            if not canary.is_file() or read(canary).get('passed') is not True:
                raise Stop('The first ten tasks have not passed the quantitative canary')
        if not 1<=batch<=8 or not set(ids)<=set(r['id'] for r in allowed[(batch-1)*10:batch*10]):
            raise Stop('Requested task IDs do not belong to this logical 10-task batch')
    elif group=='config2':
        if ids!=[r['id'] for r in allowed]:
            raise Stop('Config 2 must run exactly the two selected calibration tasks at once')
        one=group_root('config1')/'waves.jsonl'
        waves=[json.loads(s) for s in one.read_text().splitlines()] if one.is_file() else []
        completed={t for w in waves if w['run_commit']==head and w['after']['host']['additional_containers']==0
                   for t in w['task_ids']}
        if not set(ids)<=completed:
            raise Stop('Both serial calibration tasks must finish and release their containers before Config 2')
    # Pair-level retries retain each independent attempt. No terminal task can silently be resampled.
    for k in ids:
        prior=histories(root,k)
        if any(a['status'] in {'running','queued','interrupted','boundary_stop'} for a in prior):
            raise Stop('Previous attempt is incomplete or hit a hard boundary; inspect/recover before retry')
        if terminal(prior) or len(prior)>=3:
            raise Stop('Requested episode already reached a terminal disposition')
    before=preflight(client,head,group,[selected[k] for k in ids])
    started=time.time()
    try:
        run_pair(group,[selected[k] for k in ids],client,head,batch)
    finally:
        build_index(group,allowed,head)
    after=host_boundary(client)
    append(root/'waves.jsonl',dict(group=group,batch=batch,task_ids=ids,run_commit=head,
           thread_profile=profile,concurrency=n,start_unix=started,end_unix=time.time(),
           before=before['check'],after=after,docker=before['docker'],
           host_root_bytes_used_change=before['check']['host']['root_free_bytes']-after['host']['root_free_bytes']))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    subs=parser.add_subparsers(dest='command',required=True)
    for name in ('check','recover','probe-wave','test-wave'):
        sub=subs.add_parser(name)
        sub.add_argument('--published-commit',required=True)
        if name in ('recover','test-wave'):
            sub.add_argument('--group',choices=('A','B') if name=='test-wave' else ('A','B','config1','config2'),required=True)
        if name.endswith('-wave'):
            sub.add_argument('--task-id',action='append',required=True)
        if name=='test-wave':
            sub.add_argument('--batch',type=int,required=True)
        if name=='probe-wave':
            sub.add_argument('--profile',choices=('default','16'),required=True)
    sub=subs.add_parser('episode')
    for name in ('group','directory','peers','head'):
        sub.add_argument(name)
    sub=subs.add_parser('worker')
    sub.add_argument('group')
    args=parser.parse_args()
    if args.command=='probe-wave':
        group='config1' if args.profile=='default' else 'config2'
    else:
        group=getattr(args,'group','A')
    head=getattr(args,'published_commit',None) or getattr(args,'head',None) or os.environ.get('SG_TEST_RUN_COMMIT')
    # Workload settings are chosen by the measured VM gate; the probe itself runs without a test-set dependency.
    _,profile=settings(group,head)
    activate_cpu_profile(profile)
    if args.command!='worker':
        sys.path.insert(0,str(CODE))
    firewall=MeteredStudent() if args.command=='episode' else Firewall()
    sys.addaudithook(firewall.audit)
    def terminate(*_):
        raise SystemExit(143)
    signal.signal(signal.SIGTERM,terminate)
    if args.command=='worker':
        run_worker(group,firewall)
        return
    if args.command=='episode':
        run_episode(group,Path(args.directory),json.loads(args.peers),head,firewall)
        return
    pinned(head)
    import docker
    client=docker.from_env()
    ROOT.mkdir(exist_ok=True)
    with (ROOT/'wave.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.command=='check':
            for g in ('A','B'):
                directory=private_config(g,head)
                checked=preflight(client,head,g,task_rows(g))
                write(directory/'preflight.json',checked)
                build_index(g,task_rows(g),head)
        elif args.command=='recover':
            recover(client,group,head,task_rows(group))
        else:
            wave(client,group,args.task_id,head,getattr(args,'batch',1))


if __name__=='__main__':
    main()
