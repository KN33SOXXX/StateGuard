"""Run one registered stage 7A-v2 full native MAS training attempt on server A."""
import argparse
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import sys
import time
from unittest.mock import patch
from uuid import uuid4

CODE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(CODE))
import full_mas_sampling as sampling
import full_mas_task as original
from scripts.stage7a_native_mas_to_v2_export import DIGESTS, manifest
from scripts.stage7av2_bound_capture import install_capture

ROOT=original.PAPER/"stage7a_v2_protocol_v2_sft"
RUN=ROOT/"native_mas_train_54"
STAGE_NAME="7A-v2"
ROOT_ENV="R7AV2_ROOT"
TRAIN=CODE/"manifests/osworld_v1/train_manifest.json"
EXPECTED_GATE_PREFIXES={"4127319a","23393935","841b50aa","37608790"}
CAP=3200
require=original.require


def batches(training):
    first=next(t for t,r in training.items() if r["domain"]=="os")
    office=next(t for t,r in training.items() if r["domain"] in ("libreoffice_calc","libreoffice_impress"))
    rest=[t for t in training if t not in (first,office)]
    return [[first,office],*(rest[i:i+10] for i in range(0,len(rest),10))]


def check_gates(root,run,head,group):
    baseline=root/"s0_v2_canary_20"
    gate=original.read(baseline/"gate_04.json")
    report=original.read(baseline/"report.json")
    roster=original.PAPER/"stage5c_verified_dagger/canary_s1_v3_20tasks/canary_manifest_20.json"
    require(original.sha(roster)=="56ec1a7fc049ec3da86fadb70da079fc8669801ba7e5479b8522bb724a5fd66a",
            "Frozen enhanced canary roster changed")
    ids=set(original.read(roster)["task_ids"])
    require(len(ids)==20 and set(report["native_scores"])==ids and
            report["status"]=="complete" and report["run_commit"]==head and gate["run_commit"]==head and
            gate["passed"] is True and report["gate_sha256"]==original.sha(baseline/"gate_04.json")
            and {t[:8] for t in gate["per_task"]}==EXPECTED_GATE_PREFIXES,
            "Incomplete S0-v2 baseline or four-task gate")
    if group:
        smoke=original.read(run/"batch0_smoke.json")
        require(smoke["passed"] is True and smoke["smoke"] is True,"Live capture gate has not passed")


def selected(task_id,native_root,group,head):
    train=manifest("train")
    test=manifest("test")
    schedule=batches(train)
    cfg=original.read(RUN/"run_config.json")
    require(not train.keys() & test.keys() and not any(r["domain"]=="gimp" for r in train.values()),
            "Frozen training split overlaps the evaluation split")
    require(cfg["stage"]==STAGE_NAME and cfg["train_manifest_sha256"]==DIGESTS["train"] and
            cfg["capture_bound_observations"] is True and cfg["gui_only"] is False and cfg["run_commit"]==head and
            cfg["batches"]==schedule and type(group) is int and 0<=group<len(schedule) and task_id in schedule[group],
            "Training task outside the registered batch")
    check_gates(ROOT,RUN,head,group)
    task=train[task_id]
    path=Path("evaluation_examples/examples")/task["domain"]/(task_id+".json")
    require(Path(task["task_path"])==path and original.sha(native_root/path)==task["task_sha256"],
            "Registered native task file hash changed")
    return task


def registration(args,task,directory):
    row=original.read(directory/"attempt.json")
    identity=dict(task_id=task["id"],domain=task["domain"],attempt_id=args.attempt_id,
                  attempt_number=args.attempt_number,logical_batch=args.batch,run_commit=args.controller_commit,
                  train_manifest_sha256=DIGESTS["train"])
    require(all(row.get(k)==v for k,v in identity.items()) and row.get("status") in ("queued","pending")
            and not row.get("started_unix") and args.attempt_number in (1,2), "Unregistered native attempt")
    peers=row["peer_attempt_ids"]
    require(isinstance(peers,list) and 1<=len(peers)==len(set(peers))<=2 and args.attempt_id in peers and
            all(re.fullmatch(r"[a-f0-9]{32}",x) for x in peers),"Invalid native concurrency registration")
    for other in directory.parent.glob("*/attempt.json"):
        if other.parent==directory:
            continue
        r=original.read(other)
        require(args.attempt_number==2 and r["attempt_number"]==1 and r["status"]=="unscored" and
                r.get("native_score") is None and r.get("baseline_preserved") is True,
                "Only an unscored released training attempt may be retried")
    if args.attempt_number==2:
        require(len(list(directory.parent.glob("*/attempt.json")))==2,"Missing unique initial attempt")
    return row


def reserve(ledger,attempt,request_sha,call_id,cap=CAP):
    """A durable reservation precedes every physical teacher send, across both workers."""
    with ledger.open("a+",encoding="utf-8") as file:
        fcntl.flock(file,fcntl.LOCK_EX)
        file.seek(0)
        count=0
        for line in file:
            entry=json.loads(line)
            count+=1
            require(entry["ticket"]==count,"Teacher reservation sequence changed")
        require(count<cap,"Physical 8112 allowance exhausted")
        file.seek(0,os.SEEK_END)
        file.write(json.dumps(dict(ticket=count+1,attempt_id=attempt,request_sha256=request_sha,call_id=call_id,
                                   unix=time.time()))+"\n")
        file.flush()
        os.fsync(file.fileno())
        return count+1


@contextmanager
def teacher_allowance(directory,attempt,meter):
    verify=sampling.verify_body
    current=ContextVar("teacher_physical_call",default=None)
    def checked(intent,method,url,body):
        row=verify(intent,method,url,body)
        if row["port"]==8112:
            token=uuid4()
            row["teacher_ticket"]=reserve(directory/"teacher_reservations.jsonl",attempt,row["request_sha256"],token.hex)
            row["teacher_call_id"]=token.hex
            current.set(token)
        return row
    def meter_id():
        request=sampling.WIRE.get()
        if request is not None and request.url.port==8112:
            token=current.get()
            require(token is not None,"Unreserved teacher dispatch")
            current.set(None)
            return token
        return uuid4()
    with patch.object(sampling,"verify_body",checked),patch.object(meter,"uuid4",meter_id):
        yield


def run(args):
    head=args.controller_commit
    require(args.capture_bound_observations and re.fullmatch("[a-f0-9]{40}",head)
            and Path(os.environ.get(ROOT_ENV,""))==ROOT and ROOT.resolve()==ROOT
            and os.environ.get("CUDA_VISIBLE_DEVICES")=="","Unexpected native training registration")
    require(sys.version_info[:3]==(3,10,22),"Use the registered GUI Python environment")
    args.published_commit=original.PUBLISHED
    source=original.episode
    write=original.write
    def registered_task(path,tid,native,group):
        require(path==TRAIN,"Unexpected training manifest")
        return selected(tid,native,group,head)
    def write_config(path,record):
        if path.name=="run_config.json":
            record=dict(record)
            record.pop("test_manifest_sha256")
            record.update(stage=STAGE_NAME,source_split="train",train_manifest_sha256=DIGESTS["train"],
                          capture_bound_observations=True,gui_only=False,run_commit=head)
        return write(path,record)
    def episode(args,task,directory,row,native,guard,meter,*rest):
        # native.set_environment restores the frozen role profile before this point.
        os.environ[ROOT_ENV]=str(ROOT)
        os.environ.update(SG_DETECTOR_TORCH_THREADS="16",OPENBLAS_NUM_THREADS="16")
        with teacher_allowance(RUN,args.attempt_id,meter),install_capture(native,task,directory,enabled=True,stage_root=ROOT), \
                patch.object(original,"PUBLISHED",head),patch.object(original,"write",write_config):
            return source(args,task,directory,row,native,guard,meter,*rest)
    with ExitStack() as hooks:
        for key,value in dict(MAS=RUN,MANIFEST=TRAIN,selected_task=registered_task,registration=registration,
                              episode=episode).items():
            hooks.enter_context(patch.object(original,key,value))
        # The protected official checkout still verifies against its own immutable
        # revision. The training worker, capture and compiler verify against head.
        original.verify_commit(CODE,head,["scripts/"+n for n in ("stage7av2_native_worker.py",
            "stage7av2_bound_capture.py","stage7av2_action_audit.py","stage7a_native_mas_to_v2_export.py")])
        return original.run(args)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture-bound-observations",action="store_true",required=True)
    for opt in ("task-id","attempt-id","controller-commit"):
        parser.add_argument("--"+opt,required=True)
    for opt in ("batch","attempt-number"):
        parser.add_argument("--"+opt,type=int,required=True)
    os.umask(0o027)
    def stop(*unused): raise SystemExit("worker interrupted by signal")
    signal.signal(signal.SIGTERM,stop)
    return run(parser.parse_args())


if __name__=="__main__":
    raise SystemExit(main())
