"""Run the released native Full MAS row on the frozen OSWorld test manifest."""
import argparse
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

BASE = "83a479f0fb55ec960fc6966080975fd267c77b82"
MANIFEST = "dc734dce1fadb5f8aefe90e73c04d7b3b7dfd3c0967da89e08784260a8a876bd"
PAPER = Path(os.environ.get("SG_PAPER_ROOT", "/data/qin/projects/StructAgent-opd-pilot-20261125/paper_runs/osworld_v1")).resolve()
CODE = PAPER / "official_v1_code"
ROOT = PAPER / "official_test"
MAS = ROOT / "full_mas"
HERE = Path(__file__).resolve().parent
WORKER = HERE / "full_mas_task.py"
TABLE = HERE / "full_mas_table.py"
IN_FLIGHT = {"pending", "queued", "running", "interrupted"}


def require(flag, message):
    if not flag:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    tmp.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(folder, *args):
    return subprocess.check_output(["git", "-C", str(folder), *args], text=True).strip()


def valid_score(a):
    v = a.get("native_score")
    return type(v) in (float, int) and 0 <= v <= 1


def confirmed_ab():
    for name in ("group_a", "group_b"):
        r = read(ROOT / name / "report.json")
        require((r["status"], r["task_count"], r["run_commit"], r["test_manifest_sha256"],
                 r["all_attempt_metrics"]["http_8112"]["calls"]) ==
                ("complete", 80, BASE, MANIFEST, 0), f"Full MAS requires the completed {name} report")
    require(read(ROOT / "group_b" / "canary_continuation.json")["gate_passed"] is False,
            "Missing distinct Group B continuation receipt")


def base_config(controller):
    from full_mas_task import locked_profile
    profile = locked_profile()
    return dict(group="Full MAS", run_commit=BASE, controller_commit=controller,
                controller_sources_sha256={f.name: digest(f) for f in sorted(HERE.glob("full_mas_*")) if f.is_file()},
                test_manifest_sha256=MANIFEST, concurrency=2, thread_profile="16", logical_batch_size=10,
                grants={"phase": "3B", "teacher_inference_port": 8112}, max_attempts_per_task=3,
                episode_limits=dict(decisions=25, environment_attempts=30, seconds=1200,
                                    native_scoring_cleanup_seconds=120),
                service_sampling=profile["service_sampling"], role_cap_policy=profile.get("role_cap_policy"), native_profile=profile,
                prior_reports_sha256={g:digest(ROOT / g / "report.json") for g in ("group_a", "group_b")})


def histories(tasks, controller):
    valid = {r["id"]: r for r in tasks}
    result = {tid: [] for tid in valid}
    for path in MAS.glob("attempts/*/*/attempt.json"):
        a = read(path)
        tid = a["task_id"]
        require(tid in valid and a["domain"] == valid[tid]["domain"] and a["run_commit"] == BASE
                and a["controller_commit"] == controller and a["test_manifest_sha256"] == MANIFEST
                and re.fullmatch("[0-9a-f]{32}", a["attempt_id"])
                and path.parent == MAS / "attempts" / tid / a["attempt_id"], "Attempt identity changed")
        result[tid].append(a)
    for prior in result.values():
        prior.sort(key=lambda a:a["attempt_number"])
        require(len(prior) <= 3 and [a["attempt_number"] for a in prior] == list(range(1,len(prior)+1))
                and not any(valid_score(a) for a in prior[:-1]), "Unordered, duplicate or excessive attempt")
    return result


def ready_for_attempt(ids, all_history, number):
    return [tid for tid in ids if len(all_history[tid]) == number-1
            and (not all_history[tid] or not valid_score(all_history[tid][-1]))][:2]


def incomplete_identity_alive(directory):
    p = directory / "pid.json"
    if not p.exists():
        return False
    ident = read(p)
    require(ident["attempt_id"] == directory.name, "Wrong owner in worker identity")
    try:
        fields = (Path("/proc") / str(int(ident["pid"])) / "stat").read_text().rsplit(")", 1)[1].split()
    except FileNotFoundError:
        return False
    return fields[0] != "Z" and fields[19] == str(ident["start_ticks"])


def finish_missing(directory, reason):
    """Preserve the charged attempt and the original native score, if already committed."""
    a = read(directory / "attempt.json")
    if a["status"] not in IN_FLIGHT:
        return
    require(not incomplete_identity_alive(directory), "A worker for this attempt is still alive")
    ledger = directory / "environment_actions.jsonl"
    events = [json.loads(line) for line in ledger.read_bytes().splitlines()] if ledger.exists() else []
    requests = [x for x in events if x["stage"] == "attempt"]
    completed = [x["action"] for x in events if x["stage"] == "returned"]
    no_worker = a["status"] in {"pending", "queued"} and not any(
        (directory / name).exists() for name in
        ("pid.json", "native_http.jsonl", "native_sampling.jsonl", "environment_actions.jsonl", "vm_lifecycle.jsonl"))
    explicit_done = any(x == "DONE" or isinstance(x, dict) and x.get("action_type") == "DONE" for x in completed)
    incomplete = [] if no_worker else ["decisions", "budget_reason"]
    if not no_worker and not explicit_done:
        incomplete.append("done_claimed")
    a.update(progress_reconstructed=True, incomplete_progress_fields=incomplete,
             http_dispatch_count_complete=no_worker,
             decisions=max((r["decision"] for r in requests), default=0),
             environment_attempts=len(requests), executed_actions=len(completed),
             repeated_actions=sum(x == y for x, y in zip(completed, completed[1:])),
             done_claimed=explicit_done if no_worker or explicit_done else None,
             budget_reason=None, native_score=None)
    relative_result = a.get("native_result_dir")
    if not relative_result:
        candidates = list(directory.glob("results/pyautogui/screenshot/*/" + a["domain"] + "/" + a["task_id"] + "/result.txt"))
        require(len(candidates) <= 1, "Multiple results for one interrupted attempt")
        if candidates:
            relative_result = str(candidates[0].parent.relative_to(directory))
            a["native_result_dir"] = relative_result
    if relative_result:
        saved = (directory / relative_result / "result.txt").resolve()
        require(saved.is_relative_to(directory.resolve()), "Native score outside its attempt")
        if saved.exists():
            a["native_score"] = float(saved.read_text())
            require(valid_score(a), "Malformed saved native evaluator score")
    a.update(status="scored" if valid_score(a) else "unscored",
             ended_unix=time.time(), error=reason)
    a.setdefault("started_unix", a["created_unix"])
    save(directory/"attempt.json", a)


def close_lifetimes(client, directories):
    from official_provider_lock import SHARED_LOCK, read_only_flock
    from official_test_receipts import cleanup_attempt
    with read_only_flock(SHARED_LOCK, 180):
        for directory in directories:
            cleanup_attempt(client, directory, BASE)


def canonical_failure(a):
    return str(a.get("error_fingerprint") or a.get("error_key") or a.get("error")
               or a.get("budget_reason") or a.get("native_status") or "native_score_missing")


def exhaust(directory, prior):
    a = read(directory / "attempt.json")
    if a["status"] == "boundary_stop":
        raise RuntimeError("Full MAS hard boundary: " + str(a.get("error",directory.name)))
    if valid_score(a):
        require(a["status"] == "scored", "Native score lacks a scored terminal")
        return
    require(a["status"] not in IN_FLIGHT and a.get("ended_unix"), "Unscored attempt has no terminal receipt")
    if a["attempt_number"] == 3 and a["status"] != "env_unrecoverable":
        a["unscored_status_before_exhaustion"] = a["status"]
        a["status"] = "env_unrecoverable"
        a["same_failure_all_attempts"] = len({canonical_failure(x) for x in [*prior,a]})==1
        save(directory / "attempt.json", a)


def recover(client, historical):
    for prior in historical.values():
        for a in prior:
            if a["status"] == "boundary_stop":
                raise RuntimeError(f"Hard boundary pending review at {a['attempt_id']}")
            directory = MAS / "attempts" / a["task_id"] / a["attempt_id"]
            if incomplete_identity_alive(directory):
                raise RuntimeError(f"Existing native worker still active at {directory.name}")
            from official_test_receipts import vm_rows
            life = vm_rows(directory)
            created = {x["container_id"] for x in life if x["event"]=="created"}
            removed = {x["container_id"] for x in life if x["event"]=="removed"}
            if a["status"] in IN_FLIGHT or created != removed:
                close_lifetimes(client, [directory])
                finish_missing(directory, "controller_interrupted")
            exhaust(directory, prior[:a["attempt_number"]-1])


def run_pair(client, selected, batch, number, controller, past):
    import official_shadow
    import official_test_runner as native
    ids = [uuid4().hex for _ in selected]
    before = native.host_boundary(client)
    dirs, children, logs = [], [], []
    start = time.time()
    try:
        for r, aid in zip(selected, ids):
            directory = MAS / "attempts" / r["id"] / aid
            directory.mkdir(parents=True)
            dirs.append(directory)
            meta = dict(group="Full MAS", task_id=r["id"], domain=r["domain"], attempt_id=aid,
                        attempt_number=number, logical_batch=batch, run_commit=BASE, controller_commit=controller,
                        test_manifest_sha256=MANIFEST, native_score=None, status="queued", created_unix=time.time(),
                        decisions=0, environment_attempts=0, executed_actions=0, repeated_actions=0, done_claimed=False,
                        attempt_dir=str(directory.relative_to(MAS)), peer_attempt_ids=ids)
            save(directory / "attempt.json", meta)
            log = (directory / "runner.log").open("x")
            logs.append(log)
            cmd = [sys.executable, "-B", "-u", str(WORKER), "--task-id", r["id"], "--attempt-id", aid,
                   "--attempt-number", str(number), "--batch", str(batch), "--published-commit", BASE,
                   "--controller-commit", controller]
            children.append(subprocess.Popen(cmd, cwd=directory, stdout=log, stderr=subprocess.STDOUT,
                                             start_new_session=True))
        limit = time.monotonic() + 1200 + 120 + 160
        while any(c.poll() is None for c in children):
            if any(c.poll() not in (None,0) for c in children):
                raise RuntimeError("Native worker exited abnormally; see retained runner.log")
            if time.monotonic() >= limit:
                for c,d in zip(children,dirs):
                    if c.poll() is None:
                        save(d / "watchdog.json", dict(reason="native_cleanup_timeout",unix=time.time()))
                break
            time.sleep(1)
        if any(c.poll() not in (None,0) for c in children):
            raise RuntimeError("Native worker exited abnormally; see retained runner.log")
    finally:
        try:
            official_shadow.stop_processes(children)
            close_lifetimes(client, dirs)
            for directory in dirs:
                finish_missing(directory, "worker_interrupted_or_cleanup_timeout")
        finally:
            for log in logs:
                log.close()
    after = native.host_boundary(client)
    for row,directory in zip(selected,dirs):
        exhaust(directory, past[row["id"]])
    native.append(MAS/"waves.jsonl",dict(group="Full MAS", logical_batch=batch, attempt_number=number,
                  task_ids=[r["id"] for r in selected],attempt_ids=ids,run_commit=BASE,controller_commit=controller,
                  start_unix=start,end_unix=time.time(),before=before,after=after))


def run(controller, check_only):
    sys.path[1:1] = [str(CODE / "scripts"), str(CODE)]
    import docker
    import official_test_runner as native
    native.activate_cpu_profile("16")
    native.pinned(BASE)
    require(re.fullmatch("[0-9a-f]{40}",controller) and git(HERE,"rev-parse","HEAD")==controller,
            "Wrong controller release")
    require(git(HERE,"diff","--name-only","HEAD","--","scripts")=="", "Modified native controller source")
    require(not native.docker_mount()["shares_root_partition"], "Docker is on root disk")
    tasks = native.frozen_rows()
    rows = {r["id"]:r for r in tasks}
    from official_shadow_guard import resource_check
    resource_check()
    if check_only:
        from full_mas_task import locked_profile
        print(json.dumps(locked_profile(), ensure_ascii=False),flush=True)
        return
    confirmed_ab()
    cfg=base_config(controller)
    MAS.mkdir(exist_ok=True)
    with (ROOT/"queues.lock").open("a") as q, (ROOT/"wave.lock").open("a") as w:
        for lock in (q,w):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        dest=MAS/"run_config.json"
        if dest.exists():
            require(read(dest)==cfg,"Full MAS resume parameters differ")
        else:
            save(dest,cfg)
        client=docker.from_env()
        try:
            recover(client,histories(tasks,controller))
            native.host_boundary(client)
            for batch in range(1,9):
                ids = [r["id"] for r in tasks[(batch-1)*10:batch*10]]
                hist=histories(tasks,controller)
                for number in range(1,4):
                    while (ready:=ready_for_attempt(ids,hist,number)):
                        run_pair(client,[rows[t] for t in ready],batch,number,controller,hist)
                        hist=histories(tasks,controller)
                        require(all(len(hist[t])==number for t in ready),"Attempt registration mismatch")
                ends=[hist[t][-1] for t in ids]
                require(all(valid_score(a) or a["status"]=="env_unrecoverable" for a in ends),"Incomplete batch")
                result=dict(batch=batch,task_ids=ids,final_attempt_ids=[a["attempt_id"] for a in ends],
                            run_commit=BASE,controller_commit=controller,test_manifest_sha256=MANIFEST)
                path=MAS/"checkpoints"/f"batch_{batch:02d}.json"
                if path.exists():
                    require(read(path)==result,"Historical checkpoint differs")
                else:
                    save(path,result)
            native.host_boundary(client)
        finally:
            client.close()
        subprocess.run([sys.executable,"-B",str(TABLE),"--paper-root",str(PAPER),
                        "--checkout",str(CODE),"--run-commit",BASE],check=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--published-commit",required=True)
    parser.add_argument("--controller-commit",required=True)
    parser.add_argument("--check-only",action="store_true")
    args=parser.parse_args()
    require(args.published_commit==BASE,"Wrong official evaluation commit")
    def stop(*_):
        raise SystemExit(143)
    signal.signal(signal.SIGTERM,stop)
    run(args.controller_commit,args.check_only)
