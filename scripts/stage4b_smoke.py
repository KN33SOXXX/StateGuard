"""Run the three authorized R0 tasks through audit, fresh training and an isolated GUI reload."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from urllib.request import ProxyHandler, build_opener

from stage4_runtime import GUI, PAPER, TRAIN, check_resources, clean_inventory, host_sample, isolate, save, sha

CODE = Path(__file__).resolve().parents[1]
ROOT = PAPER/"stage4b_smoke_3tasks"
MANIFEST = CODE/"manifests/osworld_v1/train_manifest.json"
# One previously registered training task per requested class, in collection order.
TASKS = ("0e763496-b6bb-4508-a427-fad0b6c3e195","e2b5e914-ffe1-44d2-8e92-58f8c5d92bb2",
         "efcf0d81-0835-4880-b2fd-d866e8bc2294")

def read(path):
    return json.loads(path.read_bytes())

def record(stage,state,head,**details):
    data=dict(stage=stage,status=state,run_commit=head,unix=time.time(),pid=os.getpid(),**details)
    save(ROOT/"stage_status.json",data)
    with (ROOT/"stage_history.jsonl").open("a") as log:
        log.write(json.dumps(data,ensure_ascii=False)+"\n")

def call(stage, argv, directory, gpu, head):
    record(stage,"running",head)
    env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, PYTHONPATH=str(CODE), PYTHONDONTWRITEBYTECODE="1")
    with (directory/(stage+".log")).open("a") as log:
        proc=subprocess.Popen([str(argv[0]),"-B","-u",*map(str,argv[1:])],cwd=CODE,env=env,
                              stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            rc=proc.wait()
            if rc:
                raise RuntimeError(f"{stage} exited with status {rc}")
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid,signal.SIGTERM)
                proc.wait(timeout=300)
    record(stage,"passed",head)

def run(head):
    isolate(TRAIN,"")
    actual=subprocess.check_output(["git","-C",str(CODE),"rev-parse","HEAD"],text=True).strip()
    if (CODE!=PAPER/"stage4_pipeline/code" or actual!=head or
        subprocess.check_output(["git","-C",str(CODE),"status","--porcelain","--untracked-files=no"])):
        raise ValueError("Run the smoke from the clean published Stage 4A checkout")
    ROOT.mkdir(exist_ok=True)
    with (ROOT/"stage4b.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        p=ROOT/"stage_status.json"
        if p.exists():
            previous=read(p)
            if previous["status"]=="complete" and previous["run_commit"]==head:
                return
            raise ValueError("Existing smoke run; inspect its retained receipts before recovery")
        logs=ROOT/"logs";logs.mkdir(exist_ok=True)
        check_resources(host_sample())
        save(ROOT/"baseline.json",dict(resources=host_sample(),inventory=clean_inventory(),manifest_sha256=sha(MANIFEST),
                                       selected=list(TASKS),run_commit=head))
        col=ROOT/"collection";export=ROOT/"export";trained=ROOT/"checkpoint_smoke"
        launch=ROOT/"reload";ev=ROOT/"eval"
        bridge=CODE/"scripts/stage4_collect.py";fit=CODE/"scripts/stage4_supervision.py"
        gui=GUI/"bin/python";train=TRAIN/"bin/python"
        try:
            task_args=[item for task in TASKS for item in ("--task-id",task)]
            call("collect",[gui,bridge,"collect","--smoke","--manifest",MANIFEST,"--round","0",
                            "--published-commit",head,"--output",col,*task_args],logs,"",head)
            check_resources(host_sample());clean_inventory()
            call("export",[train,fit,"export","--manifest",MANIFEST,"--records",col/"export_input.jsonl",
                           "--output",export],logs,"",head)
            if read(export/"causal_audit.json")["passed"] is not True:
                raise ValueError("Causal audit gate failed")
            call("train",[train,fit,"train","--manifest",MANIFEST,"--examples",export/"examples.jsonl",
                          "--audit",export/"causal_audit.json","--epochs","1.25","--output",trained],logs,"3",head)
            check_resources(host_sample());clean_inventory()
            call("reload",[train,CODE/"scripts/stage4_vllm.py","run","--manifest",trained/"adapter_manifest.json",
                           "--output",launch,"--","eval","--group","D","--smoke","--manifest",MANIFEST,
                           "--selection",col/"selection.json","--task-id",TASKS[0],"--published-commit",head,
                           "--output",ev],logs,"4",head)
            report=read(ev/"eval_report.json");reload=read(launch/"eval_launch.json")
            if report["teacher_http_calls"]!=0 or not reload["port_released"]:
                raise ValueError("Invalid reload or cleanup receipt")
            state=host_sample();check_resources(state);inv=clean_inventory()
            health={}
            op=build_opener(ProxyHandler({}))
            for port in (8110,8112):
                with op.open(f"http://127.0.0.1:{port}/health",timeout=8) as resp:
                    health[str(port)]=resp.status
            if health!={"8110":200,"8112":200}:raise ValueError("Resident inference service health failed")
            save(ROOT/"final_host.json",dict(resources=state,inventory=inv,health_http=health,
                                            health_requests_are_infrastructure=True))
            record("stop_after_4b","complete",head)
        except BaseException as exc:
            last=read(p)["stage"] if p.exists() else "preflight"
            record(last,"stopped",head,error=repr(exc),resources=host_sample())
            raise

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--published-commit",required=True)
    def stop(*_):raise SystemExit(143)
    signal.signal(signal.SIGTERM,stop)
    run(parser.parse_args().published_commit)
