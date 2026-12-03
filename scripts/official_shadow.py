"""Official S0 calibration only. Start with the GUI interpreter, -B and CUDA hidden."""
import argparse
import contextlib
from dataclasses import replace
import fcntl
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import traceback
from unittest.mock import patch
from uuid import UUID, uuid4

from official_shadow_guard import (CODE, GUI, LABEL, PAPER, STAGE, VERSION, Firewall, Stop,
    baseline, cleanup, inventory, isolate, read, record_controller, resource_check, sha, write)
from official_provider_lock import native_provider_lock

BASE = '036f90ba9c07c3c5a1c4aeb00d115b945d5cde6c'
MANIFESTS = CODE/'manifests/osworld_v1'
CAL = MANIFESTS/'cal_manifest.json'
REFERENCE = PAPER.parents[1]/'dagger_runs/step_b_gate/b3_calibration/b3_config.json'
AGENT = GUI.parent/'agent'
SCRIPT = Path(__file__).resolve()
LIMITS = dict(decisions=20, environment_attempts=25, seconds=1200, teacher_queries=0,
              takeover_actions=0, takeover_events=0, reobservations=1, max_actions_per_burst=5)
CAPS = dict(episodes=1, student_calls=20, observations=100, environment_attempts=25,
            teacher_queries=0, teacher_http_calls=0, native_evaluations=1, updates=0)
DETECTOR = dict(mode='shadow', version=VERSION, threshold=None, threshold_provenance=None,
                patience=2, cooldown=2, recovery_grace=3)


def git(*argv):
    return subprocess.check_output(['git','-C',str(CODE),*argv])


def cal_rows():
    rows = read(CAL)['tasks']
    if not 12 <= len(rows) <= 15 or len({r['id'] for r in rows}) != len(rows):
        raise Stop('Published calibration set count or unique IDs invalid')
    for r in rows:
        if str(UUID(r['id'])) != r['id'] or r['split'] not in ('cal','calibration'):
            raise Stop('Unexpected calibration row')
    return rows


def checked_path(root, relative):
    path = (root/relative).resolve()
    if Path(relative).is_absolute() or not path.is_relative_to(root.resolve()):
        raise Stop('Frozen path escaped the source tree')
    return path


def checked_task(row, *, split="calibration"):
    path = checked_path(AGENT, row['task_path'])
    data = read(path)
    if (sha(path) != row['task_sha256'] or data['id'] != row['id'] or
            data['instruction'] != row['instruction']):
        raise Stop('Native task, instruction or digest changed')
    return dict(row, task_path=str(path), split=split)


def configure():
    if sha(REFERENCE) != '79e09869cc6b5ce78349688cafa012aa823b622d5d5bf508f57f5787d449bfd6':
        raise Stop('Server B3 reference config has changed')
    cfg = read(REFERENCE)
    if (cfg['vllm_student'] != dict(base_url='http://127.0.0.1:8110/v1',base_model='Qwen/Qwen3.5-9B')
            or cfg['student_backend'] != 'vllm' or cfg['evaluation']['teacher_enabled'] is not False
            or Path(cfg['runtime']['gui_python']) != GUI/'bin/python'
            or Path(cfg['runtime']['agent_path']) != AGENT
            or not Path(cfg['runtime']['vm_image']).is_file()
            or sha(cfg['detector_assets']['head_path']) != read(MANIFESTS/'detector_train_exclude.json')['head']['sha256']
            or not Path(cfg['detector_assets']['model_dir']).is_dir()):
        raise Stop('Frozen S0, classifier or GUI settings do not match server A')
    cfg['runtime'].pop('teacher_environment', None)
    cfg.update(detector=DETECTOR, episode_limits=LIMITS, initial_adapter=None, calibration_path=None)
    return cfg


def cpu_budget(live, caps=CAPS, authorization='official_stage2_calibration'):
    from stateguard.dagger.contracts import digest
    class CpuBudget(live.Budget):
        def __init__(self, path):
            self.path = Path(path)
            self.allowance = read(self.path)
            if (self.allowance.get('authorization_ref') != authorization
                    or self.allowance['gpu_ids'] != [] or os.environ['CUDA_VISIBLE_DEVICES'] != ''
                    or self.allowance['limits'] != caps):
                raise Stop('Invalid CPU-only calibration allowance')
            self.signature = digest(self.allowance)
            self.carried = self._carryover()
            self.check_time()
    return CpuBudget


def preflight(head, assets):
    if not re.fullmatch('[0-9a-f]{40}',head) or git('rev-parse','HEAD').decode().strip() != head:
        raise Stop('Checkout must match the published stage-1 commit')
    git('merge-base','--is-ancestor',BASE,head)
    if git('diff','HEAD','--','stateguard','integrations','scripts','manifests/osworld_v1'):
        raise Stop('Modified checkout in frozen runtime, manifests or scripts')
    for file in ('train_manifest.json','cal_manifest.json','test_manifest.json','detector_train_exclude.json',
                 'split_verification.json','detector_provenance.md'):
        path = MANIFESTS/file
        if path.read_bytes() != git('show',head+':manifests/osworld_v1/'+file):
            raise Stop(f'Uncommitted manifest or audit evidence: {file}')
    report = read(MANIFESTS/'split_verification.json')
    if not report.get('assertions') or not all(v is True for v in report['assertions'].values()):
        raise Stop('Stage-1 assertions did not pass')
    hashes = {k:sha(MANIFESTS/f'{k}_manifest.json') for k in ('train','cal','test')}
    if any(report['manifest_sha256'].get(k) != v for k,v in hashes.items()):
        raise Stop('Stage-1 verification mismatches manifest SHA256')
    from stateguard.dagger.collector import Limits
    if Limits(1,1,0,1).max_actions_per_burst != 5:
        raise Stop('Wrong student burst implementation')
    for relative in ('stateguard/dagger/collector.py','stateguard/dagger/stagnation.py'):
        if (CODE/relative).read_bytes() != git('show',BASE+':'+relative):
            raise Stop('Calibration runtime changed since the specified v3 baseline')
    cfg = configure()
    for row in cal_rows():
        checked_task(row)
        for asset in row['offline_assets']:
            path = checked_path(assets,asset['asset_path'])
            if not path.is_file() or path.stat().st_size != asset['size'] or sha(path) != asset['sha256']:
                raise Stop(f"Offline asset mismatch for {row['id']}: {path}")
    import docker
    from official_provider_lock import SHARED_LOCK
    client = docker.from_env()
    if (not SHARED_LOCK.is_file() or
            not Path(client.info()['DockerRootDir']).resolve().is_relative_to(Path('/data'))):
        raise Stop('Native Docker lock or data root is unsafe')
    inventory(client,[])
    return dict(published_commit=head, manifest_sha256=hashes, limits=LIMITS, detector=DETECTOR,
                detector_assets=cfg['detector_assets'], teacher_enabled=False, gpu_ids=[],
                resources=resource_check(), baseline=[sorted(ids) for ids in baseline()])


def worker(*, stage=STAGE, manifest=CAL):
    from osworld_assets import stage_task
    task = os.environ['SG_CAL_TASK']
    attempt = os.environ['SG_CAL_ATTEMPT']
    peers = json.loads(os.environ['SG_CAL_PEERS'])
    if (attempt not in peers or len(peers)>2 or Path.cwd().parent.parent !=
            stage/'attempts'/task/attempt):
        raise Stop('Unexpected private GUI working directory or batch ownership')
    # Cache must be private to this worker and contain only officially declared inputs/gold.
    stage_task(manifest, task, Path(os.environ['SG_CAL_ASSETS']), Path.cwd()/'cache')
    with contextlib.redirect_stdout(sys.stderr):
        import docker
        from docker.models.containers import ContainerCollection
        from desktop_env.providers.docker.provider import DockerProvider
        used_ports = DockerProvider._get_used_ports
        def reserve_model_ports(self):
            return used_ports(self) | {8110,8112}
        from integrations.structagent import dagger_worker
        DesktopAdapter = dagger_worker.DesktopAdapter
        native_execute = DesktopAdapter.execute
        deadline = read(Path.cwd().parent.parent/'allowance.json')['rollout_cutoff_unix']
        def bounded_action(self, operation):
            if time.time() >= deadline:
                raise TimeoutError('GUI action deadline reached')
            return native_execute(self,operation)
        client = docker.from_env()
        start = ContainerCollection.run
        owned = set()
        def marked_start(collection, *args, **kwargs):
            # The frozen provider enters its existing host-wide port lock before this call.
            health = resource_check()
            active = inventory(client,peers)
            if len(active) >= 2 or any(c.labels[LABEL] == attempt for c in active):
                raise Stop('At most one current container per attempt and two per batch')
            if kwargs.get('device_requests') or kwargs.get('runtime') == 'nvidia':
                raise Stop('GUI container must have no GPU')
            kwargs['labels'] = {**(kwargs.get('labels') or {}),LABEL:attempt}
            container = start(collection,*args,**kwargs)
            owned.add(container.id)
            write(Path.cwd()/'owned_containers.json',dict(ids=sorted(owned),last_prelaunch=health))
            return container
    with (native_provider_lock(), patch.object(ContainerCollection,'run',marked_start),
          patch.object(DesktopAdapter,'execute',bounded_action),
          patch.object(DockerProvider,'_get_used_ports',reserve_model_ports)):
        dagger_worker.main()


def scored(value):
    return isinstance(value,(int,float)) and math.isfinite(value) and 0 <= value <= 1


def run_episode(directory, peers, assets, firewall, *, task=None, cfg=None, caps=CAPS,
                authorization='official_stage2_calibration', detector_mode='shadow',
                worker_args=None, retry_detector_errors=True):
    from stateguard.dagger import live, runtime as workers
    from stateguard.dagger.collector import Collector
    from stateguard.dagger.contracts import Journal
    from stateguard.dagger.stagnation import Controller
    meta = read(directory/'attempt.json')
    if task is None:
        row, = (r for r in cal_rows() if r['id'] == meta['task_id'])
        task = checked_task(row)
    cfg = configure() if cfg is None else cfg
    if task['id'] != meta['task_id']:
        raise Stop('Attempt task identity changed')
    started = time.time()
    deadline = time.monotonic()+cfg['episode_limits']['seconds']
    write(directory/'allowance.json',dict(authorization_ref=authorization,status='authorized',
          gpu_ids=[], limits=caps, budget_started_unix=started, rollout_cutoff_unix=started+cfg['episode_limits']['seconds'],
          deadline_unix=started+cfg['episode_limits']['seconds']+120, cleanup_reserve_seconds=120))
    cfg['authorized_budget_path'] = str(directory/'allowance.json')
    write(directory/'config.json',cfg)
    fw_receipt = directory/'student_http.jsonl'
    fw_receipt.touch(exist_ok=False)
    firewall.receipt, firewall.deadline = fw_receipt,deadline
    os.environ.update(SG_CAL_TASK=task['id'], SG_CAL_ATTEMPT=directory.name, SG_CAL_PEERS=json.dumps(peers),
                      SG_CAL_ASSETS=str(assets))
    launch = workers.worker_launch
    def gui_launch(*args,**kwargs):
        if kwargs.get('teacher'):
            raise Stop('Teacher worker is disabled')
        spec = launch(*args,**kwargs)
        spec['args'] = [str(GUI/'bin/python'),'-B',*(worker_args or [str(SCRIPT),'worker'])]
        return spec
    native_run = Collector.run
    def bounded_run(self, *args, **kwargs):
        self.limits = replace(self.limits, seconds=max(1e-6,deadline-time.monotonic()))
        return native_run(self,*args,**kwargs)
    execute = workers.RemoteDesktop.execute
    def bounded_execute(self, operation):
        if time.monotonic() >= deadline:
            raise TimeoutError('GUI action cutoff elapsed')
        return execute(self,operation)
    rollout = directory/('rollout_'+directory.name)
    meta.update(started_unix=started, worker_pid=os.getpid(), status='running')
    write(directory/'attempt.json',meta)
    result, runtime = {}, None
    try:
        with (patch.object(live,'Budget',cpu_budget(live,caps,authorization)), patch.object(workers,'worker_launch',gui_launch),
              patch.object(Collector,'run',bounded_run), patch.object(workers.RemoteDesktop,'execute',bounded_execute),
              record_controller(Controller,Journal,directory/'replay_events.jsonl'),firewall.student()):
            runtime = live.LiveRuntime(cfg)
            _, result = runtime.collect(task,None,'S0',0,rollout,mode='eval',detector_mode=detector_mode)
    except Stop as exc:
        meta.update(status='boundary_stop',error=repr(exc))
        raise
    except (KeyboardInterrupt,SystemExit):
        meta['status']='interrupted'
        raise
    except BaseException as exc:
        meta.update(status='runtime_error',error=repr(exc))
        (directory/'exception.txt').write_text(traceback.format_exc())
    finally:
        if runtime is not None:
            runtime.close()
        if (directory/'boundary.json').exists():
            meta.update(status='boundary_stop',error=read(directory/'boundary.json')['reason'])
        if (rollout/'result.json').is_file():
            result = read(rollout/'result.json')
        cost = result.get('cost',{})
        usage_file = directory/'allowance.usage.json'
        usage = read(usage_file) if usage_file.exists() else {}
        forbidden = ('teacher_queries','teacher_http_calls','takeover_events','takeover_actions','updates')
        if any(cost.get(k,0) or usage.get(k,0) for k in forbidden):
            meta.update(status='boundary_stop',error='Teacher, takeover or training usage')
        if meta['status']=='running':
            meta['status']='scored' if scored(result.get('native_score')) else 'unscored'
        if retry_detector_errors and meta['status']=='scored' and (directory/'replay_events.jsonl').exists():
            signals = (json.loads(line) for line in (directory/'replay_events.jsonl').read_text().splitlines())
            errors = [s.get('error','unavailable') for s in signals
                      if s['kind']=='update' and s.get('status')=='unavailable']
            if errors:
                meta.update(status='detector_unavailable',detector_errors=errors)
        meta.update(native_score=float(result['native_score']) if scored(result.get('native_score')) else None,
                    native_status=result.get('status'), native_score_raw=result.get('native_score'),
                    ended_unix=time.time(), cost=cost, budget_usage=usage,
                    teacher_enabled=False, teacher_http_calls=0, http_8110=firewall.calls, http_8112=0)
        write(directory/'attempt.json',meta)


def prior(task):
    return [read(p) for p in sorted((STAGE/'attempts'/task).glob('*/attempt.json'))]


def eligible(row):
    return row['status']=='scored' and scored(row['native_score'])


def reindex(rows, head):
    attempts = []
    for row in rows:
        histories = prior(row['id'])
        successes = [a for a in histories if eligible(a)]
        if len(successes)>1:
            raise Stop('More than one scored attempt for one task')
        for a in histories:
            a['canonical'] = eligible(a)
            attempts.append(a)
    write(STAGE/'canonical_attempts.json',dict(cal_manifest_sha256=sha(CAL),published_commit=head,
          controller_version=VERSION,detector=DETECTOR,teacher_enabled=False,attempts=attempts))


def pending(rows):
    waiting = []
    for r in rows:
        history = prior(r['id'])
        if any(a['status']=='boundary_stop' for a in history):
            raise Stop('A hard isolation stop requires review')
        if any(eligible(a) for a in history):
            continue
        if any(a['status'] in ('queued','running','interrupted') for a in history):
            raise Stop('Interrupted attempts require explicit recovery before resuming')
        if len(history)>=2:
            raise Stop(f"Calibration task still unscored after two attempts: {r['id']}")
        waiting.append(r)
    # First give every remaining task one pass, then recover isolated unscored attempts.
    return sorted(waiting,key=lambda r:len(prior(r['id'])))


def process_identity():
    # /proc start time plus PID identifies the writer after PID reuse or a batch restart.
    return dict(pid=os.getpid(),start=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19])


def alive(identity):
    try:
        raw = Path('/proc')/str(identity['pid'])/'stat'
        fields = raw.read_text().rsplit(')',1)[1].split()
        return fields[0] != 'Z' and fields[19]==identity['start']
    except (FileNotFoundError,ProcessLookupError):
        return False


def recover_interrupted(client, rows):
    for row in rows:
        for a in prior(row['id']):
            if a['status'] not in ('queued','running','interrupted'):
                continue
            directory = STAGE/a['attempt_dir']
            if directory != STAGE/'attempts'/row['id']/a['attempt_id']:
                raise Stop('Unexpected historical attempt path')
            for name in ('episode_pid.json','gui_pid.json'):
                p = directory/name
                if p.exists() and alive(read(p)):
                    raise Stop('A prior worker is still alive; recovery may not remove its container')
            cleanup(client,[a['attempt_id']])
            a.update(status='unscored_interrupted',ended_unix=time.time(),native_score=None)
            write(directory/'attempt.json',a)


def stop_processes(children):
    for p in children:
        if p.poll() is None:
            p.terminate()
    end = time.monotonic()+60
    for p in children:
        try:
            p.wait(max(0,end-time.monotonic()))
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()


def run_pair(rows, args, client):
    inventory(client,[])
    resource_check()
    peers = [uuid4().hex for _ in rows]
    children, logs = [], []
    try:
        for row, attempt in zip(rows,peers):
            directory = STAGE/'attempts'/row['id']/attempt
            directory.mkdir(parents=True,exist_ok=False)
            rollout = directory/('rollout_'+attempt)
            write(directory/'attempt.json',dict(task_id=row['id'],domain=row['domain'],attempt_id=attempt,
                  status='queued',native_score=None,attempt_dir=str(directory.relative_to(STAGE)),
                  episode_dir=str((rollout/'episode').relative_to(STAGE)),
                  observations_dir=str((rollout/'desktop/observations').relative_to(STAGE)),
                  replay_events=str((directory/'replay_events.jsonl').relative_to(STAGE)),
                  cal_manifest_sha256=sha(CAL),teacher_enabled=False,controller_version=VERSION))
            log = (directory/'runner.log').open('x')
            logs.append(log)
            children.append(subprocess.Popen([str(GUI/'bin/python'),'-B',str(SCRIPT),'episode',str(directory),
                         json.dumps(peers),str(args.asset_root)],cwd=directory,stdout=log,stderr=subprocess.STDOUT))
        deadline = time.monotonic()+1410   # includes native scoring and normal worker shutdown
        while any(p.poll() is None for p in children):
            if any(p.poll() not in (None,0) for p in children) or time.monotonic()>=deadline:
                raise Stop('A child failed or exceeded the native scoring/cleanup reserve')
            time.sleep(1)
        if any(p.returncode != 0 for p in children):
            raise Stop('A child failed its hard boundary')
    finally:
        stop_processes(children)
        # A GUI bridge has its own session. Stop only a verified bridge from this exact attempt,
        # then remove only its labeled containers while holding the same native startup lock.
        for row, attempt in zip(rows,peers):
            pidpath = STAGE/'attempts'/row['id']/attempt/'gui_pid.json'
            if pidpath.exists():
                ident = read(pidpath)
                if alive(ident):
                    os.kill(ident['pid'],signal.SIGTERM)
                    until = time.monotonic()+25
                    while alive(ident) and time.monotonic()<until:
                        time.sleep(.25)
                    if alive(ident):
                        os.kill(ident['pid'],signal.SIGKILL)
        from official_provider_lock import read_only_flock, SHARED_LOCK
        with read_only_flock(SHARED_LOCK,180):
            cleanup(client,peers)
            inventory(client,[])
        for log in logs:
            log.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest='command',required=True)
    for action in ('check','batch','recover'):
        p = cmds.add_parser(action)
        p.add_argument('--published-commit',required=True)
        p.add_argument('--asset-root',type=Path,default=PAPER/'stage1_resources/files')
    p = cmds.add_parser('episode')
    p.add_argument('directory',type=Path)
    p.add_argument('peers')
    p.add_argument('assets',type=Path)
    cmds.add_parser('worker')
    args = parser.parse_args()
    isolate()
    firewall = Firewall()
    sys.addaudithook(firewall.audit)
    if args.command=='worker':
        attempt_dir = Path.cwd().parent.parent
        write(attempt_dir/'gui_pid.json',process_identity())
        firewall.violation = attempt_dir/'boundary.json'
        try:
            worker()
        except Stop as exc:
            write(firewall.violation,dict(reason=str(exc),unix=time.time()))
            raise
        return
    sys.path.insert(0,str(CODE))
    def terminate(*_):
        raise SystemExit(143)
    signal.signal(signal.SIGTERM,terminate)
    if args.command=='episode':
        peers = json.loads(args.peers)
        if (args.directory != STAGE/'attempts'/args.directory.parent.name/args.directory.name or
                args.directory.name not in peers or not 1<=len(peers)<=2):
            raise Stop('Unexpected internal attempt invocation')
        firewall.violation = args.directory/'boundary.json'
        write(args.directory/'episode_pid.json',process_identity())
        run_episode(args.directory,peers,args.assets,firewall)
        if read(args.directory/'attempt.json')['status']=='boundary_stop':
            raise Stop('Episode hard boundary')
        return
    STAGE.mkdir(exist_ok=True)
    os.chdir(STAGE)
    import docker
    client = docker.from_env()
    with (STAGE/'batch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.command=='recover':
            if git('rev-parse','HEAD').decode().strip()!=args.published_commit:
                raise Stop('Recovery commit mismatch')
            recover_interrupted(client,cal_rows())
        checked = preflight(args.published_commit,args.asset_root)
        if args.command !='batch':
            print(json.dumps(checked,ensure_ascii=False))
            return
        write(STAGE/'preflight.json',checked)
        rows = cal_rows()
        try:
            while queue := pending(rows):
                run_pair(queue[:2],args,client)
                reindex(rows,args.published_commit)
        finally:
            reindex(rows,args.published_commit)
        inventory(client,[])
        write(STAGE/'completed.json',dict(tasks=len(rows),ended_unix=time.time(),
              all_scored=True, final_resources=resource_check(), teacher_http_calls=0))


if __name__=='__main__':
    main()
