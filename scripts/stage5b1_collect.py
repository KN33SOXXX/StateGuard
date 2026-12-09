"""Guided R0 collection with an enforced six-task pilot, durable quotas and native GUI workers."""
import argparse
from collections import Counter
from contextlib import ExitStack
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

HEAD = os.environ.get('GUIDED_RUN_COMMIT', '')
TRAIN_SHA = '13eb6f2d3167fce2fee2aef8ceaed0f7447288df041ed277c5acf41090b9f841'
# Tests import the scheduling and accounting helpers without host configuration.
# A real invocation requires an explicitly configured root in load_gui().
PAPER = Path(os.environ.get('SG_PAPER_ROOT', '.')).resolve()
JOINT = os.environ.get('GUIDED_RUN_STAGE') == '5C-v2'
VERIFIED = JOINT or os.environ.get('GUIDED_RUN_STAGE') == '5C'
R0 = PAPER/('stage5c_verified_dagger' if VERIFIED else 'stage5b1_dagger_guided')
ROOT = R0/'collection'/'v2_continuation' if JOINT else R0/'collection'
CODE = Path(__file__).resolve().parents[1]
SELF = Path(__file__).resolve()
GATE = CODE/'scripts/stage5c_gate.py' if VERIFIED else R0/'tools/guided_gate.py'
PILOT_IDS = (
    'adf5e2c3-64c7-4644-b7b6-d2f0167927e7',  # Writer bibliography entry
    '12382c62-0cd1-4bf2-bdc8-1d20bf9b2371',  # Calc named chart and worksheet
    '57242fad-77ca-454f-b71b-f187181a9f23',  # VS Code named file
    '13584542-872b-42d8-b299-866967b5c3ef',  # Terminal profile dimensions
    'bb5e4c0d-f964-439c-97b6-bdb9747de3f4',  # Chrome search settings
    '81c425f5-78f3-4771-afd6-3d2973825947',  # Transfer a Calc table to Writer
)
if JOINT:
    GATE = CODE/'scripts/stage5c_v2_batch.py'
ID = re.compile(r'[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}')


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def read(p):
    return json.loads(Path(p).read_bytes())


def save(p, data):
    p = Path(p)
    temp = p.with_suffix(p.suffix+'.new')
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    temp.replace(p)


def events(p):
    if p.exists():
        with p.open() as f:
            yield from (json.loads(line) for line in f if line.strip())


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def pin(head):
    check(re.fullmatch('[0-9a-f]{40}',head) and head==HEAD and CODE.is_relative_to(PAPER), 'Unexpected frozen code root or HEAD')
    actual = subprocess.check_output(['git','-C',str(CODE),'rev-parse','HEAD'],text=True).strip()
    subprocess.run(['git','-C',str(CODE),'ls-files','--error-unmatch','scripts/stage5b1_collect.py',
                    'scripts/stage4_collect.py','scripts/stage4_collect_guard.py'],check=True,stdout=subprocess.DEVNULL)
    dirty = subprocess.check_output(['git','-C',str(CODE),'status','--porcelain','--untracked-files=no'],text=True)
    check(actual==HEAD and not dirty,'Frozen checkout changed')


def schedule(rows):
    table = {r['id']:r for r in rows}
    check(len(table)==len(rows)==54 and set(PILOT_IDS)<=set(table),'Unexpected train manifest or pilot')
    first = [table[t] for t in PILOT_IDS]
    rest = [r for r in rows if r['id'] not in PILOT_IDS]
    return [first]+[rest[i:i+10] for i in range(0,len(rest),10)]


def training_selection(gui):
    manifest = CODE/'manifests/osworld_v1/train_manifest.json'
    check(sha(manifest)==TRAIN_SHA, 'Training manifest hash changed')
    args = SimpleNamespace(command='collect',teacher_takeover=True,guided_collection=True,smoke=False,round=0,task_id=None,
                           training_universe=None,manifest=manifest,published_commit=HEAD)
    rows = gui.registered(args)
    ids = [r['id'] for r in rows]
    check(len(ids)==len(set(ids))==54 and all(r['split']=='train' and r['domain']!='gimp' for r in rows),
          'Expected the frozen 54 training tasks without gimp')
    # The pinned manifest's top-level ID array precedes its tasks. Stop before task payloads.
    heldout = []
    with (manifest.parent/'test_manifest.json').open('rb',buffering=0) as stream:
        for line in stream:
            if line.strip()==b'"task_ids": [':
                break
            check(b'"tasks":' not in line,'Held-out manifest layout changed')
        for line in stream:
            if line.strip()==b'],':
                break
            value = json.loads(line.strip().rstrip(b','))
            check(ID.fullmatch(value),'Invalid held-out task identity')
            heldout.append(value)
    check(len(heldout)==len(set(heldout))==80 and not set(heldout).intersection(ids),'Training/test identity overlap')
    batches = schedule(rows)
    rows = [r for b in batches for r in b]
    cfg = gui.published_config(args,rows,ROOT)
    cfg.update(concurrency=2,max_attempts_per_task=2,batches=[[r['id'] for r in b] for b in batches],
               coordinator_sha256=sha(SELF),gate_sha256=sha(GATE),gui_python=str(gui.GUI/'bin/python'),
               train_python=str(gui.host.TRAIN/'bin/python'),native_scoring='post-policy OSWorld evaluator',
               run_stage='5C' if VERIFIED else '5B-1',train_test_disjoint=True,heldout_id_count=len(heldout),train_gimp_count=0,
               student_version='S0',controller_version=gui.native.VERSION)
    if VERIFIED:
        cfg.update(verified_teacher_progress=True, teacher_http_total=2400, teacher_http_per_task=55,
                   teacher_http_fair_floor=2400//len(rows), pilot_http_limit=300,
                   teacher_config=dict(gui_only=True,cache_ledger=True,perceiver_enabled=True))
    if JOINT:
        from stage5c_v2_batch import pilot_binding
        cfg.update(verified_progress_version=2,max_takeover_decisions_per_episode=6,
                   inherited_pilot=pilot_binding(ROOT, CODE, HEAD, PILOT_IDS))
        del cfg['max_takeover_actions_per_episode']
        cfg['limits']['takeover_actions']=0
    validate_config(cfg)
    return rows,cfg


def validate_config(c):
    if JOINT:
        check(c.get('verified_progress_version')==2 and c.get('max_takeover_decisions_per_episode')==6
              and 'max_takeover_actions_per_episode' not in c, 'Invalid decision-based takeover quota')
    else:
        check(c['max_takeover_actions_per_episode']==6,'Invalid atomic takeover quota')
    check(c['run_commit']==HEAD and c['coordinator_sha256']==sha(SELF) and c['gate_sha256']==sha(GATE)
          and c['guided_collection'] is True and c['teacher_http_total']==(2400 if VERIFIED else 1300)
          and c['teacher_http_per_task']==(55 if VERIFIED else 30)
          and c['teacher_queries_total']==324 and c['limits']['teacher_queries']==6 and c['early_step_query_cap']==3
          and c['teacher_http_fair_floor']==c['teacher_http_total']//54
          and (not VERIFIED or (c.get('pilot_http_limit')==300 and c.get('verified_teacher_progress') is True and c['run_stage']=='5C'))
          and c['score_training_at_end'] is True
          and c['manifest_sha256']==TRAIN_SHA and c['manifest']==str(CODE/'manifests/osworld_v1/train_manifest.json')
          and c['ledger']==str(ROOT/'teacher_http_ledger.jsonl') and c['student_port']==8110
          and c['teacher_takeover'] is True and c['teacher_enabled'] is True and c['mode']=='collect'
          and c['teacher_config']==dict(gui_only=True,cache_ledger=True,perceiver_enabled=VERIFIED)
          and c['detector_mode']=='active' and c['threshold']==.65 and c['concurrency']==2 and c['thread_profile']=='16'
          and c['limits']==dict(decisions=20,environment_attempts=25,seconds=1200,teacher_queries=6,
                                takeover_events=6,takeover_actions=0 if JOINT else 6,reobservations=1,max_actions_per_burst=5)
          and c['batches'][0]==list(PILOT_IDS) and list(map(len,c['batches']))==[6,10,10,10,10,8]
          and c['task_ids']==[t for batch in c['batches'] for t in batch] and len(set(c['task_ids']))==54,
          'Guided run configuration mismatch')


def valid_score(x):
    return type(x) in (int,float) and math.isfinite(x) and 0 <= x <= 1


def native_score(d):
    rollout = d/('rollout_'+d.name)
    receipts = []
    def add(p,value):
        if value in (None,-1):
            return
        check(valid_score(value), 'Malformed native score in '+str(p))
        receipts.append(dict(path=str(p.relative_to(d)),sha256=sha(p),value=value))
    for p in (rollout/'result.json',rollout/'episode/episode.json'):
        if p.is_file():
            add(p,read(p).get('native_score'))
    for p in sorted((rollout/'desktop').glob('*_finish.response.json')):
        response = read(p)['response']
        if response['ok'] and response['value'].get('status')=='native_scored':
            req = read(p.with_name(p.name.replace('.response.json','.request.json')))
            check(req['method']=='finish' and req['request_id']==response['request_id'],'Mismatched native evaluator IPC')
            add(p,response['value'].get('native_score'))
    values = {q['value'] for q in receipts}
    check(len(values)<=1,'Contradictory native scores')
    if values:
        check(any(v['path'].endswith('_finish.response.json') for v in receipts),'Missing native scorer IPC')
    return next(iter(values),None),receipts


def snapshot(gui):
    s = gui.host.host_sample()
    gui.host.check_resources(s,())
    return dict(host=s,inventory=gui.host.clean_inventory(),
                df_h_root=subprocess.check_output(['df','-h','/'],text=True).strip(),
                free_g=subprocess.check_output(['free','-g'],text=True).strip())


def inspect_disposition(d,code=None,*,interrupted=False,watchdog=False):
    a = read(d/'attempt.json')
    check(not (d/'boundary.json').is_file() and a['status']!='boundary_stop','Hard firewall/host boundary in '+str(d))
    peers = [d/'runner.log',d/('rollout_'+d.name)/'first_failure.txt']
    for p in peers:
        if p.is_file():
            with p.open('rb') as f:
                f.seek(max(0,p.stat().st_size-64000))
                tail=f.read().decode(errors='replace')
            check(not re.search(r'(?m)^(?:[\w.]+\.)?(?:Stop|TeacherFirewallError|IsolationStop):',tail),
                  'Hard worker boundary failure; inspect '+str(p))
    check(not str(a.get('error','')).startswith(('Stop(','TeacherFirewallError(','IsolationStop(')), 'Hard worker boundary')
    score,proof = native_score(d)
    student = Counter(v['endpoint'] for v in events(d/'student_http.jsonl') if v['event']=='dispatch')
    teacher = [v for v in events(d/'teacher_http.jsonl') if v['event']=='dispatch']
    check(set(student)<={8110} and all(v['port']==8112 and v['attempt_id']==d.name and v['task_id']==a['task_id'] for v in teacher),
          'Model endpoint/identity outside R0 collection')
    return dict(attempt_number=a['attempt_number'],native_worker_status=a['status'],native_score=score,
                status='scored' if score is not None else ('unscored_exhausted' if a['attempt_number']==2 else 'unscored'),
                score_evidence=proof,returncode=code,watchdog=watchdog,interrupted=interrupted,
                reason=a.get('error') or a.get('native_status') or a['status'],http_8110=student[8110],
                http_8112=len(teacher),teacher_http_calls=len(teacher),http_8114=0)


def history(rows):
    ids = {r['id'] for r in rows}
    hist = {tid:[] for tid in ids}
    for d in sorted((ROOT/'attempts').glob('*/*')):
        if not (d/'attempt.json').is_file():
            check(d.is_dir() and not any(d.iterdir()),'Unowned attempt directory '+str(d))
            continue
        a = read(d/'attempt.json')
        check(d.parent.name in ids and a['task_id']==d.parent.name and a['attempt_id']==d.name
              and re.fullmatch('[0-9a-f]{32}',d.name) and a['run_commit']==HEAD and d==ROOT/a['attempt_dir']
              and a['mode']=='collect' and a['teacher_enabled'] is True,'Attempt provenance mismatch')
        if (d/'attempt_disposition.json').is_file():
            a.update(read(d/'attempt_disposition.json'))
        hist[d.parent.name].append(a)
    for h in hist.values():
        h.sort(key=lambda a:a['created_unix'])
        check(len(h)<=2 and not any(valid_score(a['native_score']) for a in h[:-1]),'Retry of already-scored task or excess attempts')
        check(all(a.get('attempt_number',i)==i for i,a in enumerate(h,1)),'Attempt sequence changed')
    return hist


def finished(h):
    return bool(h and (valid_score(h[-1]['native_score']) or (len(h)==2 and h[-1]['status']=='unscored_exhausted')))


def ledger_bounds(cfg):
    ids = set(cfg['task_ids'])
    counts = {}
    for key,p,total,task_limit in [
            ('logical_queries_reserved',ROOT/'teacher_query_ledger.jsonl',cfg['teacher_queries_total'],cfg['limits']['teacher_queries']),
            ('teacher_http_reserved',Path(cfg['ledger']),cfg['teacher_http_total'],cfg['teacher_http_per_task'])]:
        entries = list(events(p))
        by_task = Counter(r['task_id'] for r in entries)
        check(set(by_task)<=ids and len(entries)<=total and max(by_task.values(),default=0)<=task_limit,'R0 reservation limit exceeded')
        check(len(set(x['call_id'] for x in entries))==len(entries),'Duplicate reservation ID')
        if key=='logical_queries_reserved':
            check(all(type(r.get('step')) is int and 0<=r['step']<20 and r.get('snapshot_id') for r in entries),
                  'Unregistered decision in logical ledger')
            early=Counter(r['task_id'] for r in entries if r['step']<5)
            check(max(early.values(),default=0)<=cfg['early_step_query_cap'],'Early-query allowance exceeded')
        if key=='teacher_http_reserved' and cfg.get('pilot_http_limit') is not None:
            check(sum(by_task[t] for t in cfg['batches'][0])<=cfg['pilot_http_limit'],'Pilot transport cap exceeded')
        inherited=cfg.get('inherited_pilot',{}).get(key,0)
        check(not inherited or not set(by_task).intersection(cfg['batches'][0]),'Inherited pilot task rerun')
        check(len(entries)+inherited<=total,'Cumulative reservation limit exceeded')
        counts[key]=len(entries)+inherited
    return counts


def acquire_wave(gui,client,selected,cfg,batch,lease):
    gui.host.check_resources(gui.host.host_sample(),())
    gui.inventory(client,[])
    directories = []
    children = []
    timed_out = set()
    interrupted = True
    with ExitStack() as streams:
        try:
            for row,number in selected:
                d = gui.new_attempt(ROOT,cfg,row)
                directories.append(d)
                a=read(d/'attempt.json')
                a.update(attempt_number=number,logical_batch=batch,macro_category=row['macro_category'])
                save(d/'attempt.json',a)
            peers=json.dumps([p.name for p in directories])
            for d in directories:
                log=streams.enter_context((d/'runner.log').open('x'))
                children.append(subprocess.Popen([str(gui.GUI/'bin/python'),'-B',str(SELF),'episode',str(d),peers],
                        cwd=d,stdout=log,stderr=subprocess.STDOUT,pass_fds=(lease,)))
            deadline=time.monotonic()+cfg['limits']['seconds']+210
            while any(p.poll() is None for p in children):
                check(not any((d/'boundary.json').exists() for d in directories),'Worker firewall boundary')
                if time.monotonic()>=deadline:
                    timed_out={d.name for d,p in zip(directories,children) if p.poll() is None}
                    break
                time.sleep(1)
            interrupted=False
        finally:
            gui.shadow.stop_processes(children)
            gui.cleanup_wave(client,directories,HEAD)
            for i,d in enumerate(directories):
                code=children[i].returncode if i<len(children) else None
                save(d/'attempt_disposition.json',inspect_disposition(d,code,interrupted=interrupted,
                        watchdog=d.name in timed_out))
            gui.append(ROOT/'waves.jsonl',dict(logical_batch=batch,attempt_ids=[d.name for d in directories],
                        unix=time.time(),**snapshot(gui)))


def recover(gui,client,rows):
    hist=history(rows)
    pending=[]
    for ls in hist.values():
        for i,a in enumerate(ls,1):
            d=ROOT/a['attempt_dir']
            if (d/'attempt_disposition.json').exists():
                check(not (d/'boundary.json').is_file(),'Previously charged hard stop')
                continue
            for name in ['episode_pid.json']:
                if (d/name).exists():
                    check(not gui.shadow.alive(read(d/name)), 'Registered episode is still running')
            if 'attempt_number' not in a:
                a['attempt_number']=i
                save(d/'attempt.json',a)
            pending.append(d)
    if pending:
        gui.cleanup_wave(client,pending,HEAD)
        for d in pending:
            save(d/'attempt_disposition.json',inspect_disposition(d,interrupted=True))
    gui.inventory(client,[])


def current_index(gui,rows,cfg):
    # Native exporter constructs decision-level examples and teacher journal rollups.
    gui.summarize(ROOT,cfg)
    hist=history(rows)
    attempts=[]
    for row in rows:
        ls=hist[row['id']]
        for i,a in enumerate(ls):
            check((ROOT/a['attempt_dir']/'attempt_disposition.json').is_file(),'Attempt still open at batch boundary')
            attempts.append(dict(a,canonical=i==len(ls)-1 and finished(ls)))
    save(ROOT/'canonical_attempts.json',dict(attempts=attempts,run_commit=HEAD,task_ids=cfg['task_ids'],
                                            manifest_sha256=cfg['manifest_sha256']))
    return attempts


def checkpoint(gui,batch,rows,cfg,all_rows,before,started):
    ids=[r['id'] for r in rows]
    attempts=current_index(gui,all_rows,cfg)
    canonical=[a for a in attempts if a['canonical'] and a['task_id'] in ids]
    check([a['task_id'] for a in canonical]==ids,'Incomplete batch before health gate')
    bounds=ledger_bounds(cfg)
    dispatched=sum(a['http_8112'] for a in attempts)+cfg.get('inherited_pilot',{}).get('teacher_http_dispatched',0)
    check(dispatched<=bounds['teacher_http_reserved'],'Unreserved teacher HTTP dispatch')
    dest=ROOT/'batches'/f'batch_{batch:02d}.json'
    if not dest.exists():
        save(dest,dict(batch_number=batch,task_ids=ids,status='collected',run_commit=HEAD,
                       started_unix=started,ended_unix=time.time(),before=before,after=snapshot(gui),
                       teacher_http_dispatched=dispatched,**bounds))
    else:
        previous=read(dest)
        check(previous['run_commit']==HEAD and previous['task_ids']==ids,'Batch checkpoint changed')
    gate_path=ROOT/'batches'/f'batch_{batch:02d}_gate.json'
    if not gate_path.is_file():
        code=subprocess.run([str(gui.GUI/'bin/python'),'-B',str(GATE),'--collection',str(ROOT),
                             '--checkout',str(CODE),'--batch',str(batch)],cwd=ROOT).returncode
        if code:
            raise SystemExit(code)
    receipt=read(gate_path)
    check(receipt['batch']==batch and receipt['run_commit']==HEAD and receipt['task_ids']==ids
          and receipt['passed'] is True and not receipt['reason_codes'],'Batch gate stopped: '+str(gate_path))


def permitted_tasks(cfg):
    """On restart a later task may exist only after all preceding gates passed."""
    allowed = set()
    for number, ids in enumerate(cfg['batches']):
        if JOINT and number==0:
            continue
        allowed.update(ids)
        path = ROOT/'batches'/f'batch_{number:02}_gate.json'
        if not path.exists():
            break
        gate = read(path)
        check(gate['batch']==number and gate['run_commit']==HEAD and gate['task_ids']==ids,
              'Saved gate provenance mismatch')
        if gate['passed'] is not True or gate['reason_codes']:
            raise SystemExit(42)
    return allowed


def run(gui):
    import docker
    gui.native.activate_cpu_profile('16')
    gui.host.isolate(gui.GUI,'')
    sys.addaudithook(gui.RoleFirewall('collect',8110).audit)
    rows,cfg=training_selection(gui)
    gui.host.output_path(ROOT)
    ROOT.mkdir(exist_ok=True,parents=True)
    (ROOT/'batches').mkdir(exist_ok=True)
    with (PAPER/'stage4_pipeline/collect.lock').open('a') as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        config=ROOT/'run_config.json'
        if config.exists():
            check(read(config)==cfg,'Run configuration changed on resume')
        else:
            save(config,cfg)
        gui.runtime_config(cfg)
        allowed = permitted_tasks(cfg)
        check(all(p.parent.parent.name in allowed for p in (ROOT/'attempts').glob('*/*/attempt.json')),
              'Found a task beyond an unopened batch gate')
        for r in rows:
            gui.shadow.checked_task(r,split='train')
        check(not gui.native.docker_mount()['shares_root_partition'],'Docker must use data disk')
        with ExitStack() as stack:
            client=docker.from_env()
            stack.callback(client.close)
            recover(gui,client,rows)
            with gui.host.ResourceMonitor(ROOT,()):
                for number,batch in enumerate(schedule(rows)):
                    if JOINT and number==0:
                        continue
                    gate_file=ROOT/'batches'/f'batch_{number:02d}_gate.json'
                    if gate_file.exists():
                        saved=read(gate_file)
                        check(saved['batch']==number and saved['run_commit']==HEAD and saved['task_ids']==[r['id'] for r in batch]
                              and saved['passed'] is True and not saved['reason_codes'],'Prior gate stopped at batch '+str(number))
                        hist=history(rows)
                        check(all(finished(hist[r['id']]) for r in batch),'Prior gate has unfinished tasks')
                        continue
                    before=snapshot(gui)
                    started=time.time()
                    if VERIFIED:
                        start_file=ROOT/'batches'/f'batch_{number:02d}_start.json'
                        if start_file.exists():
                            first=read(start_file)
                            check(first['run_commit']==HEAD and first['task_ids']==cfg['batches'][number],
                                  'Batch start belongs to another run')
                            before,started=first['before'],first['started_unix']
                        else:
                            save(start_file,dict(run_commit=HEAD,task_ids=cfg['batches'][number],
                                                before=before,started_unix=started))
                    save(ROOT/'progress.json',dict(stage='collection',status='running',batch=number,
                            run_commit=HEAD,unix=started))
                    while True:
                        hist=history(rows)
                        pending=sorted((r for r in batch if not finished(hist[r['id']])),
                                       key=lambda r:len(hist[r['id']]))
                        if not pending:
                            break
                        ledger_bounds(cfg)
                        chosen=[(r,len(hist[r['id']])+1) for r in pending[:2]]
                        check(all(n<=2 for _,n in chosen),'Unresolved previous attempt')
                        acquire_wave(gui,client,chosen,cfg,number,lease.fileno())
                    checkpoint(gui,number,batch,cfg,rows,before,started)
            checks=read(ROOT/'canonical_attempts.json')
            check(sum(a['canonical'] for a in checks['attempts'])==(48 if JOINT else 54),'Missing canonical training attempts')
            save(ROOT/'complete.json',dict(status='complete',run_commit=HEAD,task_ids=cfg['task_ids'],
                        manifest_sha256=TRAIN_SHA,canonical_index_sha256=sha(ROOT/'canonical_attempts.json'),
                        **({'inherited_pilot':cfg['inherited_pilot']} if JOINT else {}),
                        export_input_sha256=sha(ROOT/'export_input.jsonl'),after=snapshot(gui),
                        **ledger_bounds(cfg),unix=time.time()))
            save(ROOT/'progress.json',dict(stage='collection',status='complete',batch=5,run_commit=HEAD,unix=time.time()))


def load_gui():
    check(SELF==CODE/'scripts/stage5b1_collect.py' and R0.resolve()==R0
          and Path(os.environ['R5C_ROOT' if VERIFIED else 'R0V2_ROOT']).resolve()==R0,'Expected guided run installation')
    check(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.environ.get('SG_PAPER_ROOT')==str(PAPER),
          'CPU-only R0 environment required')
    pin(HEAD)
    sys.path[:0]=[str(CODE/'scripts'),str(CODE)]
    import stage4_collect as gui
    check(gui.CODE==CODE and gui.PAPER==PAPER,'Unexpected frozen GUI module or experiment root')
    # Frozen episode() uses SCRIPT when launching its IPC workers; each invocation
    # returns here and delegates to the original role-specific firewall/worker.
    gui.SCRIPT=SELF
    gui.pin=pin
    return gui


def main():
    global HEAD
    command=sys.argv[1] if len(sys.argv)>1 else None
    check(command in ('run','preflight','episode','worker'),'Expected preflight, run, episode or worker')
    if command in ('run','preflight'):
        parser=argparse.ArgumentParser()
        parser.add_argument('--published-commit',default=HEAD)
        HEAD=parser.parse_args(sys.argv[2:]).published_commit
        check(bool(re.fullmatch('[0-9a-f]{40}',HEAD or '')),'Specify the published 40-character revision')
        os.environ['GUIDED_RUN_COMMIT']=HEAD
    gui=load_gui()
    if command=='preflight':
        rows,cfg=training_selection(gui)
        gui.runtime_config(cfg)
        print(json.dumps(dict(run_commit=HEAD,run_stage=cfg['run_stage'],train_manifest_sha256=TRAIN_SHA,
              batch_sizes=list(map(len,cfg['batches'])),pilot_task_ids=cfg['batches'][0],limits=cfg['limits'],
              logical_total=cfg['teacher_queries_total'],http_per_task=cfg['teacher_http_per_task'],
              http_total=cfg['teacher_http_total'],coordinator_sha256=cfg['coordinator_sha256'],
              gate_sha256=cfg['gate_sha256'])))
        return
    if command=='run':
        def terminate(*_):
            raise SystemExit(143)
        signal.signal(signal.SIGTERM,terminate)
        try:
            run(gui)
        except BaseException as exc:
            if ROOT.is_dir():
                status=read(ROOT/'progress.json') if (ROOT/'progress.json').is_file() else {}
                save(ROOT/'stop.json',dict(status='stopped',stage='collection',last_progress=status,
                                           exception=repr(exc),run_commit=HEAD,unix=time.time()))
            raise
        return
    directory=Path(sys.argv[2] if command=='episode' else sys.argv[3])
    check(directory.is_absolute() and directory.resolve()==directory and directory.parent.parent==ROOT/'attempts'
          and ID.fullmatch(directory.parent.name) and re.fullmatch('[0-9a-f]{32}',directory.name),
          'Invalid private R0 worker directory')
    validate_config(read(ROOT/'run_config.json'))
    gui.main()


if __name__=='__main__':
    main()
