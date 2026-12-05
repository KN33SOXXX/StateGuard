"""Two real native workers per wave, one checkpoint per ten immutable training tasks."""
from collections import Counter
from contextlib import ExitStack
import fcntl
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
from uuid import uuid4

from stage4_offline import CODE,LIMITS,OFFICIAL_TRAIN,OFFICIAL_TRAIN_SHA256,PAPER,digest,read,registered_rows,require,train_rows,write
from stage4_offline_export import attempts,cost,summaries
from stage4_offline_native import Allowance,append,protected_run

ACTIVE={"queued","running","pending"}


def verify_source(head):
    require(re.fullmatch("[0-9a-f]{40}",head),"Pass the published Stage 4 commit")
    require(CODE==(PAPER/"stage4_pipeline/code").resolve(),"Use the official Stage 4 checkout")
    git=["git","-C",str(CODE)]
    actual=subprocess.check_output(git+["rev-parse","HEAD"],text=True).strip()
    require(actual==head,"Collection code commit differs")
    tracked=["scripts/"+name for name in ("stage4_offline.py","stage4_offline_collect.py",
             "stage4_offline_export.py","stage4_offline_native.py","stage4_collect_guard.py","full_mas_task.py")]
    subprocess.run(git+["ls-files","--error-unmatch","--",*tracked],check=True,stdout=subprocess.DEVNULL)
    subprocess.run(git+["diff","--quiet","HEAD","--","scripts","stateguard/dagger","integrations/structagent"],
                   check=True)


def record_config(run,manifest,cfg,universe=OFFICIAL_TRAIN):
    dest=run/"run_config.json"
    saved=run/"train_manifest.json"
    if dest.is_file():
        require(read(dest)==cfg and digest(saved)==cfg["manifest_sha256"],"Cannot resume different training run")
        registered_rows(run,cfg)
        return
    require(not any((run/"attempts").glob("*/*/attempt.json")),"Unregistered attempt history")
    tmp=run/"train_manifest.tmp"
    tmp.write_bytes(manifest.read_bytes())
    require(digest(tmp)==cfg["manifest_sha256"],"Manifest changed while registering")
    tmp.replace(saved)
    universe_sha=cfg.get("training_universe_sha256",OFFICIAL_TRAIN_SHA256)
    if universe_sha!=OFFICIAL_TRAIN_SHA256:
        tmp.write_bytes(universe.read_bytes())
        require(digest(tmp)==universe_sha,"Training universe changed while registering")
        tmp.replace(run/"training_universe.json")
    write(dest,cfg)


def terminal(past):
    return bool(past) and past[-1][0]["status"] in {"scored","env_unrecoverable"}


def checked_history(run,task,cfg):
    past=attempts(run,task)
    for a,d in past:
        require(a["manifest_sha256"]==cfg["manifest_sha256"] and a["run_commit"]==cfg["run_commit"]
                and a["domain"]==task["domain"] and d.resolve()==d, "Training attempt is not owned by this run")
        require(a["status"]!="boundary_stop","Review hard worker boundary before resuming: "+str(d))
    return past


def cleanup(client,dirs,head):
    from official_provider_lock import SHARED_LOCK,read_only_flock
    from official_test_receipts import cleanup_attempt
    with read_only_flock(SHARED_LOCK,180):
        for d in dirs:
            cleanup_attempt(client,d,head)


def settle(client,run,task,cfg):
    """Charge interrupted registrations and close only immutable-ID, experiment-labelled VMs."""
    from full_mas_queue import incomplete_identity_alive,finish_missing,exhaust
    past=checked_history(run,task,cfg)
    if not past:
        return
    a,d=past[-1]
    if a["status"] in ACTIVE:
        if incomplete_identity_alive(d):
            raise RuntimeError("A previous native worker is still finishing: "+d.name)
        with (d/"worker.lock").open("a") as lease:
            fcntl.flock(lease,fcntl.LOCK_EX | fcntl.LOCK_NB)
            cleanup(client,[d],cfg["run_commit"])
            finish_missing(d,"interrupted_collection_worker")
    exhaust(d,[prior for prior,_ in past[:-1]])


def wave(client,run,tasks,batch,number,cfg,guard,watcher):
    from official_shadow import stop_processes
    from official_test_runner import host_boundary
    before=host_boundary(client)
    ids=[uuid4().hex for _ in tasks]
    children,dirs=[],[]
    started=time.time()
    with ExitStack() as stack:
        try:
            for t,aid in zip(tasks,ids):
                d=run/"attempts"/t["id"]/aid
                d.mkdir(parents=True)
                dirs.append(d)
                write(d/"attempt.json",dict(task_id=t["id"],domain=t["domain"],attempt_id=aid,attempt_number=number,
                      logical_batch=batch,run_commit=cfg["run_commit"],manifest_sha256=cfg["manifest_sha256"],
                      peer_attempt_ids=ids,status="queued",created_unix=time.time(),native_policy_started=False,
                      native_score=None,attempt_dir=str(d.relative_to(run))))
                out=stack.enter_context((d/"runner.log").open("x"))
                argv=[sys.executable,"-B","-u",str(CODE/"scripts/stage4_offline.py"),"worker",
                      "--run",str(run),"--task-id",t["id"],"--attempt-id",aid]
                children.append(subprocess.Popen(argv,cwd=d,stdout=out,stderr=subprocess.STDOUT,start_new_session=True))
            next_poll=time.monotonic()+30
            stop_at=time.monotonic()+LIMITS["seconds"]+LIMITS["native_scoring_cleanup_seconds"]+160
            while any(child.poll() is None for child in children):
                require(all(child.poll() in (None,0) for child in children),"Native worker failed; review its retained receipt")
                if time.monotonic() >= stop_at:
                    for c,d in zip(children,dirs):
                        if c.poll() is None:
                            write(d/"watchdog.json",dict(reason="native_cleanup_timeout",unix=time.time()))
                    break
                if time.monotonic() >= next_poll:
                    sample=watcher.sample(*guard.baseline())
                    errors=watcher.violations(sample,False)
                    append(run/"host.jsonl",dict(unix=time.time(),issues=errors,**sample))
                    require(not errors,"Host hard boundary: "+", ".join(errors))
                    next_poll=time.monotonic()+30
                time.sleep(1)
            require(all(child.poll() in (None,0) for child in children),"Native worker exited abnormally")
        finally:
            stop_processes(children)
            cleanup(client,dirs,cfg["run_commit"])
            for t in tasks:
                settle(client,run,t,cfg)
    after=host_boundary(client)
    append(run/"waves.jsonl",dict(batch=batch,task_ids=[t["id"] for t in tasks],attempt_ids=ids,
                                 attempt_number=number,started_unix=started,ended_unix=time.time(),before=before,after=after))


def collect(opts):
    import docker
    import official_shadow_guard as guard
    import watch_calibration_host as watcher
    from official_test_runner import activate_cpu_profile,docker_mount,host_boundary
    from full_mas_table import counts_by_port
    from full_mas_task import locked_profile
    guard.isolate(calibration_threads=False)
    activate_cpu_profile("16")
    verify_source(opts.published_commit)
    require(not docker_mount()["shares_root_partition"] and PAPER.stat().st_dev!=Path("/").stat().st_dev,
            "Training data and Docker must be on data volume")
    run=protected_run(opts.output)
    tasks=train_rows(opts.manifest,opts.training_universe)
    cfg=dict(pipeline="offline_full_mas",run_commit=opts.published_commit,manifest_sha256=digest(opts.manifest),
             gui_only=opts.gui_only,max_teacher_http=opts.max_teacher_http,concurrency=2,batch_size=10,
             max_attempts=3,episode_limits=LIMITS,train_tasks=[t["id"] for t in tasks],
             native_profile=locked_profile(),training_universe_sha256=digest(opts.training_universe))
    run.mkdir(parents=True,exist_ok=True)
    os.umask(0o027)
    def stop(signum,frame):
        raise SystemExit(f"Collection interrupted: {signum}")
    signal.signal(signal.SIGTERM,stop)
    allowance=Allowance(run)
    with ExitStack() as held:
        # Shared with the frozen A/B & Full MAS controllers to prevent overlapping unrelated VM waves.
        for filename in [PAPER/"official_test/queues.lock",PAPER/"official_test/wave.lock",run/"collector.lock"]:
            handle=held.enter_context(filename.open("a"))
            fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        record_config(run,opts.manifest,cfg,opts.training_universe)
        allowance.initialize()
        client=docker.from_env()
        held.callback(client.close)
        for t in tasks:
            settle(client,run,t,cfg)
        host_boundary(client)
        exhausted=False
        for start in range(0,len(tasks),10):
            group=tasks[start:start+10]
            for number in range(1,4):
                pending=[t for t in group if len(h:=checked_history(run,t,cfg))==number-1 and not terminal(h)]
                for index in range(0,len(pending),2):
                    if opts.max_teacher_http is not None and allowance.used()>=opts.max_teacher_http:
                        exhausted=True
                        break
                    wave(client,run,pending[index:index+2],start//10+1,number,cfg,guard,watcher)
                if exhausted:
                    break
            if exhausted:
                break
            ends=[checked_history(run,t,cfg)[-1][0] for t in group]
            require(all(a["status"] in {"scored","env_unrecoverable"} for a in ends),"Batch has unfinished tasks")
            dest=run/"checkpoints"/f"batch_{start//10+1:02}.json"
            dest.parent.mkdir(exist_ok=True)
            data=dict(task_ids=[t["id"] for t in group],attempt_ids=[a["attempt_id"] for a in ends],
                      run_commit=cfg["run_commit"],host=host_boundary(client))
            if dest.exists():
                old=read(dest)
                require(all(data[k]==old[k] for k in ("task_ids","attempt_ids","run_commit")),"Historical checkpoint differs")
            else:
                write(dest,data)
        totals=counts_by_port()
        statuses=Counter()
        for t in tasks:
            past=checked_history(run,t,cfg)
            statuses[past[-1][0]["status"] if past else "not_started"]+=1
            for _,d in past:
                for port,c in cost(d,t["id"]).items():
                    totals[port].update(c)
        summary=dict(status="teacher_http_limit" if exhausted else "complete",status_counts=dict(statuses),
                     teacher_reserved=allowance.used(),http=summaries(totals),host=host_boundary(client),
                     interrupted_requests_count=sum(c["interrupted_requests_count"] for c in totals.values()))
        require(summary["teacher_reserved"]>=totals["8112"]["calls"],"Unreserved teacher dispatch")
        write(run/"collection_summary.json",summary)
        return summary
