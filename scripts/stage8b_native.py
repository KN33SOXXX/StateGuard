"""Track A after GPU release. In 8B-v2 only the five new Multi-Apps tasks are eligible."""
import argparse
from collections import Counter
from contextlib import ExitStack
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

from unittest.mock import patch

WORKER = Path(__file__).resolve()
CODE = WORKER.parents[1]
STAGE = CODE.parent
PAPER = STAGE.parent
V2 = STAGE.name == "stage8b_v2_stagnation_oec"
LABEL = "8B-v2" if V2 else "8B"
ROOT_ENV = "R8BV2_ROOT" if V2 else "R8B_ROOT"
RUN = STAGE / ("native_mas_train_5" if V2 else "native_mas_train_35")
EXT = STAGE / ("manifests/native_5.json" if V2 else "manifests/train_ext_35.json")
ASSET_ROOT = (PAPER / "stage8b_stagnation_oec" if V2 else STAGE) / "static_files"
OEC = STAGE / "collection_oec"
GUI = Path(sys.executable)
CAP = 2600  # Original 8B receipts.
V2_CAP = 1800
RUN_CAP = V2_CAP if V2 else CAP
PROTOCOL = "c4449436c9dc99a17110d72769f4215bef75bf59"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp = path.with_suffix(".new")
    with temp.open("w") as out:
        json.dump(value,out,indent=2,allow_nan=False)
        out.write("\n")
        out.flush()
        os.fsync(out.fileno())
    os.replace(temp,path)


def frozen(path, record):
    if path.exists():
        require(read(path)==record, "Changed sealed record "+path.name)
    else:
        write(path,record)


def lines(path):
    if not path.is_file():
        return []
    with path.open() as handle:
        return [json.loads(line) for line in handle]


def host():
    from stage4_runtime import check_resources, clean_inventory, host_sample
    sample=host_sample()
    check_resources(sample)
    inventory=clean_inventory()
    require((inventory["running"],inventory["total"],inventory["exact_ids"])==(37,40,True),"Container boundary changed")
    ss = subprocess.check_output(["ss", "-Hltn"], text=True)
    require(not re.search(r":8114\s", ss), "Student service still active")
    return dict(resources=sample,inventory=inventory,port_8114_free=True)


def planned(tids, indices):
    """Schedule only a fresh first attempt or one released unscored retry."""
    for number in (1,2):
        candidates=[]
        for tid in tids:
            past=indices[tid]
            if len(past)!=number-1:
                continue
            if past and (past[-1]["status"]!="unscored" or past[-1].get("native_score") is not None):
                continue
            if past:
                require(past[-1].get("baseline_preserved") is True,"Retry lacks an owned-container release")
            candidates.append(tid)
        if candidates:
            return number,candidates[:2]
    return None,[]


def attempt_index(root, registered, head):
    per={tid:[] for tid in registered}
    for path in (root/"attempts").glob("*/*/attempt.json"):
        data=read(path)
        tid,aid=path.parent.parent.name,path.parent.name
        require(tid in per and data["task_id"]==tid and data["domain"]==registered[tid]["domain"]
                and data["attempt_id"]==aid and re.fullmatch("[a-f0-9]{32}",aid) and data["run_commit"]==head,
                "Foreign task or worker receipt")
        per[tid].append(data)
    for rows in per.values():
        rows.sort(key=lambda a:a["attempt_number"])
        require([a["attempt_number"] for a in rows] == list(range(1,len(rows)+1)) and len(rows)<=2
                and all(a["native_score"] is None and a["status"]=="unscored" for a in rows[:-1]),
                "Invalid native attempt order")
    return per


def shared_debit(config, reservations):
    """Interpret the budget of a receipt by its stage, independent of checkout location."""
    cap = V2_CAP if config.get("stage") == "8B-v2" else CAP
    remaining = config["teacher_http_limit"]
    require(0 <= reservations <= remaining <= cap and
            config.get("combined_teacher_http_limit", cap) == cap and
            config.get("oec_teacher_reserved", cap-remaining) == cap-remaining, "Invalid shared allowance")
    return cap - remaining + reservations


def account(root):
    from native_http_meter import summarize_native_http
    entries=lines(root/"teacher_reservations.jsonl")
    config = read(root/"run_config.json")
    if root == RUN:
        require(config["stage"] == LABEL, "Unexpected native queue stage")
    maximum = config["teacher_http_limit"]
    require(len(entries)<=maximum and [r["ticket"] for r in entries]==list(range(1,len(entries)+1)),
            "Invalid cumulative teacher allowance")
    by_call={r["call_id"]:r for r in entries}
    require(len(by_call)==len(entries),"Duplicate teacher physical call identity")
    charged=set()
    attempt_dir={p.parent.name:p.parent for p in (root/"attempts").glob("*/*/attempt.json")}
    require(all(r["attempt_id"] in attempt_dir for r in entries),"Teacher reservation belongs to unknown worker")
    http_paths=[]
    for aid, d in attempt_dir.items():
        meter=d/"native_http.jsonl"
        if meter.is_file():
            http_paths.append(meter)
        wire=lines(d/"native_sampling.jsonl")
        for w in wire:
            if w["port"]==8112:
                reservation=by_call[w["teacher_call_id"]]
                require((reservation["ticket"],reservation["attempt_id"],reservation["request_sha256"])==
                        (w["teacher_ticket"],aid,w["request_sha256"]), "Teacher physical request fingerprint differs")
        for r in lines(meter):
            if r["event"]!="start" or r["port"]!=8112:
                continue
            call=r["call_id"]
            require(call not in charged and by_call.get(call,{}).get("attempt_id")==aid,
                    "Teacher HTTP dispatch has no unique per-attempt reservation")
            charged.add(call)
    counts=summarize_native_http(http_paths)
    require(counts["8112"]["http_calls"]==len(charged),"Teacher usage accounting differs")
    return dict(endpoints=counts,teacher_limit=maximum,combined_teacher_reserved=shared_debit(config, len(entries)),
                teacher_reserved=len(entries),teacher_dispatched=len(charged),
                reservations_without_dispatch=len(entries)-len(charged))


def outcomes(per, ids):
    counts=Counter()
    for tid in ids:
        a=per[tid][-1]
        score=a["native_score"]
        if score is None:
            require(a["status"]=="unscored" and a["attempt_number"]==2,"Unfinished native evaluation")
            counts["missing"]+=1
        else:
            require(a["status"]=="scored" and type(score) in (float,int) and 0<=score<=1,"Invalid terminal native score")
            counts["full" if score==1 else "zero" if score==0 else "partial"]+=1
    return {k:counts[k] for k in ("full","partial","zero","missing")}


def registered_wave(batch, number, ids, head):
    return dict(batch=batch,number=number,run_commit=head,
                attempts=[dict(task_id=t,attempt_id=uuid4().hex) for t in ids])


def start_or_recover_wave(plan, path, cfg, registered, client, queue_lock):
    from full_mas_queue import finish_missing, incomplete_identity_alive
    from official_provider_lock import SHARED_LOCK,read_only_flock
    from official_shadow import stop_processes
    from official_test_receipts import cleanup_attempt
    head=cfg["run_commit"]
    number,batch=plan["number"],plan["batch"]
    jobs=plan["attempts"]
    ids=[j["attempt_id"] for j in jobs]
    require(plan["run_commit"]==head and number in (1,2) and 0<=batch<len(cfg["batches"]) and
            1<=len(ids)<=2 and len(set(ids))==len(ids) and all(re.fullmatch("[0-9a-f]{32}",i) for i in ids)
            and len(set(j["task_id"] for j in jobs))==len(jobs) and
            all(j["task_id"] in cfg["batches"][batch] for j in jobs),"Invalid wave registration")
    directories=[]
    for job in jobs:
        tid,aid=job["task_id"],job["attempt_id"]
        d=RUN/"attempts"/tid/aid
        d.mkdir(parents=True,exist_ok=True)
        require(d.resolve()==d,"Symlinked attempt")
        ident=dict(task_id=tid,attempt_id=aid,domain=registered[tid]["domain"],attempt_number=number,
                   logical_batch=batch,train_manifest_sha256=cfg["train_manifest_sha256"],run_commit=head,
                   controller_commit=head,peer_attempt_ids=ids,attempt_dir=str(d.relative_to(RUN)),group="Full MAS")
        if (d/"attempt.json").exists():
            a=read(d/"attempt.json")
            require(all(a[k]==v for k,v in ident.items()),"Wave registration disagrees with existing attempt")
        else:
            write(d/"attempt.json",dict(**ident,native_score=None,status="queued",created_unix=time.time(),
                                        started_unix=None))
        directories.append(d)
    sealed=path.with_suffix(".complete.json")
    if sealed.exists():
        witnesses={d.name:digest(d/"attempt.json") for d in directories}
        require(read(sealed)["attempt_sha256"]==witnesses,"Sealed wave attempt changed")
        return
    # Workers inherit queue_lock until exit, so a recovered coordinator cannot race a still-live worker.
    for d in directories:
        require(not incomplete_identity_alive(d),"Native process is still using its registration")
    def clean():
        with read_only_flock(SHARED_LOCK,180):
            for d in directories:
                cleanup_attempt(client,d,head)
    clean()
    before=host()
    if any(read(d/"attempt.json")["status"]=="queued" for d in directories):
        require(account(RUN)["teacher_reserved"]<cfg["teacher_http_limit"],"Teacher allowance consumed; no new native pair")
    children=[]
    watchdog=False
    with ExitStack() as opened:
        try:
            for d in directories:
                a=read(d/"attempt.json")
                if a["status"] in ("running","interrupted") or (d/"pid.json").exists() and a["status"] in ("pending","queued"):
                    finish_missing(d,"native_coordinator_interrupted")
                    a=read(d/"attempt.json")
                if a["status"] in ("unscored","scored"):
                    continue
                require(a["status"]=="queued" and not a.get("started_unix"),"Worker stopped at a hard boundary")
                log=opened.enter_context((d/"runner.log").open("a"))
                cmd=[str(GUI),"-B","-u",str(WORKER),"worker","--capture-bound-observations","--controller-commit",head,
                     "--task-id",a["task_id"],"--attempt-id",d.name,"--attempt-number",str(number),"--batch",str(batch)]
                children.append(subprocess.Popen(cmd,cwd=d,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,
                                                 pass_fds=(queue_lock.fileno(),)))
            end=time.monotonic()+1200+120+160
            while any(p.poll() is None for p in children):
                if not V2 and any(p.poll() not in (0,None) for p in children):
                    raise RuntimeError("Native worker stopped; inspect its boundary receipt")
                if time.monotonic()>=end:
                    watchdog=True
                    break
                time.sleep(1)
            if not watchdog:
                require(all(p.poll()==0 for p in children),"Native worker exited abnormally")
        finally:
            stop_processes(children)
            clean()
            released=host()
            for d in directories:
                a=read(d/"attempt.json")
                if a["status"] in ("running","interrupted"):
                    finish_missing(d,"native_worker_interrupted_or_timed_out")
                a=read(d/"attempt.json")
                if a["status"] in ("scored","unscored") and a.get("baseline_preserved") is not True:
                    a.update(baseline_preserved=True,coordinator_release=released["inventory"])
                    write(d/"attempt.json",a)
    require(all(read(d/"attempt.json")["status"] in ("scored","unscored") for d in directories),
            "Incomplete native pair")
    usage=account(RUN)
    write(sealed,dict(run_commit=head,attempt_sha256={d.name:digest(d/"attempt.json") for d in directories},
                      before=before,after=released,usage=usage,watchdog=watchdog))


def track_b_debit(summary, ledger, expected_ids, head):
    """Only the sealed 25-task OEC debit can open a separate, smaller native allowance."""
    calls = summary["teacher"]["http"]
    require(summary["passed"] is True and summary["completed"] == len(expected_ids) == 25
            and summary["pipeline_commit"] == head and set(summary["per_task"]) == set(expected_ids)
            and all(summary["per_task"].values()), "OEC collection incomplete")
    require(type(calls) is int and 0 < calls < RUN_CAP and
            calls == summary["teacher_http_calls"] == summary["teacher_http_reserved"] == len(ledger)
            and len({r["call_id"] for r in ledger}) == calls
            and all(r["port"] == 8112 and r["task_id"] in expected_ids for r in ledger),
            "OEC teacher charges incomplete")
    return calls


def verify_source(head):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(CODE), *args], text=True).strip()

    reg = read(STAGE/"regression.json")
    require(re.fullmatch("[a-f0-9]{40}", head) and git("rev-parse","HEAD") == head and
            reg["run_commit"] == reg["pipeline_commit"] == head and reg["passed"] is True
            and reg["frozen_protocol_commit"] == PROTOCOL and reg["source_tree"] == git("rev-parse","HEAD^{tree}")
            and not git("status","--porcelain"), "8B release or regression binding changed")


def plan(head):
    from scripts.stage8b_manifest import DRAFT_SHA, FROZEN, stable_ids, batches
    draft = PAPER / "stage8a_diag_and_ab1_modernbert/train_ext_66_candidate.json"
    require(digest(draft) == DRAFT_SHA, "Changed candidate ordering")
    binding = read(draft)["binding"]
    for name, sha in binding["frozen_sha256"].items():
        require(digest(FROZEN/(name+".json")) == sha, "Frozen split differs: "+name)
    ext = read(STAGE/"manifests/train_ext_35.json")
    train = {r["id"]:r for r in ext["tasks"]}
    ids = list(train)
    require(ids == ext["task_ids"] == read(draft)["task_ids"][:35] and ext["task_count"] == len(ids) == 35
            and ext["split"] == "train" and ext["batches"] == batches(ids) and len(ext["tasks"]) == 35
            and all(t["split"] == "train" and "gimp" not in t["related_apps"] and t["domain"] != "gimp"
                    for t in train.values()), "Invalid native training extension")
    for line in read(draft)["tasks"][:35]:
        record = train[line["task_id"]]
        require(record["domain"] == line["domain"] and record["task_sha256"] == line["task_sha256"]
                and line["offline_static_filter"] and not line["historical_task_roles"], "Changed task identity")
    preflight = read(STAGE/"native_preflight.json")
    require(preflight["sorted_task_ids_sha256"] == stable_ids(ids) and preflight["task_count"] == 35
            and preflight["setup_keyword_bindings_checked"] and not preflight["network_attempts_during_import_and_binding"]
            and preflight["single_episode_cache_contract"]["tasks"] == 35, "Missing static input preflight")
    gate = STAGE/"oec_gate/audit.json"
    if V2:
        from scripts.stage8b_v2_plan import verify
        ext = verify(STAGE)["native_5"]
        train = {t:train[t] for t in ext["task_ids"]}
        require(list(train.values()) == ext["tasks"] and len(train) == 5 and
                all(t["domain"] == "multi_apps" for t in train.values()), "Wrong track A subset")
    gate_record = read(gate)
    require(gate_record["passed"] is True and gate_record["run_commit"] == head and
            gate_record["checkpoint_sha256"] == digest(OEC/"checkpoints/batch_00.json"), "OEC four-task gate failed")
    ledger = OEC/"teacher_http_ledger.jsonl"
    b_ids = read(STAGE/"manifests/oec_25.json")["task_ids"]
    debit = track_b_debit(read(OEC/"summary.json"), lines(ledger), b_ids, head)
    cfg = dict(stage=LABEL, track="A", run_commit=head, pipeline_commit=head, frozen_protocol_commit=PROTOCOL,
               gui_only=False, capture_bound_observations=True, perceiver_enabled=True, concurrency=2,
               batches=ext["batches"], train_manifest_sha256=digest(EXT), threads=16, max_attempts_per_task=2,
               limits=dict(decisions=25, environment_attempts=30, seconds=1200),
               oec_gate_sha256=digest(gate), oec_summary_sha256=digest(OEC/"summary.json"),
               oec_ledger_sha256=digest(ledger), oec_teacher_reserved=debit, teacher_http_limit=RUN_CAP-debit,
               combined_teacher_http_limit=RUN_CAP, worker_sha256=digest(WORKER))
    return train, cfg


class CaptureRoot:
    """Adapt only the legacy capture registration path. No filesystem alias or change to the observer."""
    def __init__(self, directory):
        self.directory = directory

    def __truediv__(self, relative):
        require(relative == "native_mas_train_54/attempts", "Unknown legacy observation root")
        return self.directory/"attempts"


def native_worker():
    from scripts import stage7av2_native_worker as worker, stage7av2_bound_capture as capture
    from scripts import stage7av2_action_audit as compiler
    from stateguard.probes import stage7av4_protocol as protocol

    cfg = read(RUN/"run_config.json")
    head = cfg["run_commit"]
    verify_source(head)
    train, expected = plan(head)
    require(cfg == expected, "Worker did not receive the sealed registration")
    original_manifest = worker.manifest
    original_reserve = worker.reserve
    original_episode = worker.original.episode

    def roster(split):
        return train if split == "train" else original_manifest(split)

    def gated(root, run, revision, batch):
        require(root == STAGE and run == RUN and revision == head and 0 <= batch < len(cfg["batches"]),
                "Unknown training registration")
        require(digest(OEC/"teacher_http_ledger.jsonl") == cfg["oec_ledger_sha256"],
                "OEC accounting changed after its release")

    def reserve(path, attempt, request_sha, call_id):
        require(path == RUN/"teacher_reservations.jsonl", "Unexpected physical HTTP ledger")
        return original_reserve(path, attempt, request_sha, call_id, cap=cfg["teacher_http_limit"])

    def bound(native, task, directory, *, enabled, stage_root):
        require(stage_root == STAGE and enabled, "Bound observations required")
        return capture.install_capture(native, task, directory, enabled=True, stage_root=CaptureRoot(RUN))

    def episode(*args):
        assets = args[-1]
        original_stage = assets.stage_task

        def stage(manifest, task_id, legacy, cache):
            require(manifest == EXT and task_id in train and legacy == PAPER/"stage1_resources/files",
                    "Unregistered training asset lookup")
            return original_stage(manifest, task_id, ASSET_ROOT, cache)

        with ExitStack() as stack:
            stack.enter_context(patch.object(assets, "stage_task", stage))
            if V2:
                from scripts.stage8b_v2_isolation import native_frames
                stack.enter_context(native_frames(capture, args[2], time.monotonic()+1200))
            return original_episode(*args)

    with patch.object(compiler, "protocol", protocol), patch.object(capture, "manifest", roster), \
         patch.object(worker.original, "episode", episode), patch.multiple(
             worker, ROOT=STAGE, RUN=RUN, ROOT_ENV=ROOT_ENV, STAGE_NAME=LABEL, TRAIN=EXT, manifest=roster,
             batches=lambda _:cfg["batches"], check_gates=gated, reserve=reserve, install_capture=bound,
             DIGESTS=dict(worker.DIGESTS, train=cfg["train_manifest_sha256"])), \
         patch.object(sys, "argv", [sys.argv[0], *sys.argv[2:]]):
        return worker.main()


def run(head):
    verify_source(head)
    train, cfg = plan(head)
    import docker
    from official_test_runner import activate_cpu_profile, docker_mount
    activate_cpu_profile("16")
    require(not docker_mount()["shares_root_partition"], "Docker storage is not on the data disk")
    schedule = cfg["batches"]
    RUN.mkdir(exist_ok=True)
    require(RUN.resolve() == RUN, "Unexpected collection root")
    with (RUN/"queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        frozen(RUN/"run_config.json", cfg)
        client = docker.from_env()
        try:
            waves = RUN/"waves"
            waves.mkdir(exist_ok=True)
            pending = [p for p in sorted(waves.glob("*.plan.json"))
                       if not p.with_suffix(".complete.json").exists()]
            require(len(pending) <= 1, "Multiple unfinished native waves")
            for p in pending:
                start_or_recover_wave(read(p), p, cfg, train, client, lock)
            for group, ids in enumerate(schedule):
                paths = sorted(waves.glob(f"batch_{group:02d}_wave_*.plan.json"))
                for p in paths:
                    start_or_recover_wave(read(p), p, cfg, train, client, lock)
                before = host()
                while True:
                    historic = attempt_index(RUN, train, head)
                    number, tids = planned(ids, historic)
                    if not tids:
                        break
                    require(account(RUN)["combined_teacher_reserved"] < RUN_CAP, "Shared teacher allowance exhausted")
                    p = waves/f"batch_{group:02d}_wave_{len(paths)+1:02d}.plan.json"
                    wave = registered_wave(group, number, tids, head)
                    frozen(p, wave)
                    start_or_recover_wave(wave, p, cfg, train, client, lock)
                    paths.append(p)
                past = attempt_index(RUN, train, head)
                upto = [t for g in schedule[:group+1] for t in g]
                sample = host()
                scores = outcomes(past, upto)
                cp = RUN/"checkpoints"/f"batch_{group:02d}.json"
                witness = {a["attempt_id"]:digest(RUN/a["attempt_dir"]/"attempt.json")
                           for tid in ids for a in past[tid]}
                if cp.exists():
                    prior = read(cp)
                    require(prior["attempt_sha256"] == witness and prior["outcomes"] == scores and
                            prior["run_commit"] == head and prior["task_ids"] == ids, "Sealed batch changed")
                else:
                    write(cp, dict(run_commit=head, pipeline_commit=head, batch=group, task_ids=ids, cumulative_ids=upto, outcomes=scores,
                                   attempt_sha256=witness, usage=account(RUN), before=before, after=sample))
                print(json.dumps(dict(batch=group, tasks=len(upto), outcomes=scores,
                                      reserved=account(RUN)["combined_teacher_reserved"])), flush=True)
            per = attempt_index(RUN, train, head)
            tasks = {tid:dict(domain=train[tid]["domain"], native_score=per[tid][-1]["native_score"],
                              history=[dict(number=a["attempt_number"], native_score=a["native_score"],
                                            status=a["status"], attempt_id=a["attempt_id"]) for a in per[tid]])
                     for tid in train}
            report = dict(stage=LABEL, track="A", run_commit=head, pipeline_commit=head, frozen_protocol_commit=PROTOCOL,
                          status="complete", export_permitted=True, tasks=tasks, outcomes=outcomes(per, list(train)),
                          usage=account(RUN), config_sha256=digest(RUN/"run_config.json"),
                          checkpoints_sha256={p.name:digest(p) for p in sorted((RUN/"checkpoints").glob("batch_*.json"))})
            frozen(RUN/"report.json", report)
            return 0
        finally:
            client.close()


def main():
    sys.path[:0] = [str(CODE), str(CODE/"scripts"), str(PAPER/"m2_tools")]
    import stage4_runtime as runtime
    runtime.isolate(runtime.GUI, "")
    name = "stage8b_v2_stagnation_oec" if V2 else "stage8b_stagnation_oec"
    require(Path(os.environ[ROOT_ENV]) == STAGE == runtime.PAPER/name
            and CODE == STAGE/"code", "Unknown training data root")
    os.umask(0o027)
    if sys.argv[1:2] == ["worker"]:
        return native_worker()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-commit", required=True)
    args = parser.parse_args()

    def stop(*_):
        raise SystemExit("Interrupted")

    signal.signal(signal.SIGTERM, stop)
    return run(args.run_commit)


if __name__ == "__main__":
    raise SystemExit(main())
