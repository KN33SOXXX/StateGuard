"""Collect frozen train tasks with native Full MAS and export supervised GUI examples."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys


CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
OFFICIAL_TRAIN = CODE / "manifests/osworld_v1/train_manifest.json"
OFFICIAL_TRAIN_SHA256 = "13eb6f2d3167fce2fee2aef8ceaed0f7447288df041ed277c5acf41090b9f841"
OFFICIAL_TEST_SHA256 = "dc734dce1fadb5f8aefe90e73c04d7b3b7dfd3c0967da89e08784260a8a876bd"
PAPER = Path("/data/qin/projects/StructAgent-opd-pilot-20261125/paper_runs/osworld_v1")
DEFAULT_RUN = PAPER / "stage4_pipeline/offline_sft"
TASK_ID = re.compile(r"[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}")
LIMITS = dict(decisions=25, environment_attempts=30, seconds=1200, native_scoring_cleanup_seconds=120)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".new")
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    tmp.replace(path)


def jsonl(path):
    with Path(path).open() as stream:
        for line in stream:
            yield json.loads(line)


def train_rows(manifest, official_train=OFFICIAL_TRAIN):
    """Check a declared training universe. The default reads training metadata alone."""
    universe = Path(official_train)
    if universe.resolve() == OFFICIAL_TRAIN.resolve():
        require(digest(universe) == OFFICIAL_TRAIN_SHA256, "Official 54-task training manifest changed")
    frozen = read(universe)
    require(frozen["split"] == "train", "Expected a frozen training universe")
    by_id = {r["id"]: r for r in frozen["tasks"]}
    require(len(by_id) == len(frozen["tasks"]) and frozen["task_ids"] == list(by_id), "Invalid training universe")
    if universe.resolve() == OFFICIAL_TRAIN.resolve():
        require(len(by_id) == 54, "Expected 54 immutable training tasks")
    else:
        heldout=OFFICIAL_TRAIN.with_name("test_manifest.json")
        require(digest(heldout)==OFFICIAL_TEST_SHA256,"Frozen held-out manifest changed")
        require(not (set(by_id) & set(read(heldout)["task_ids"])),"Custom training universe includes a held-out test ID")
    for tid,r in by_id.items():
        require(TASK_ID.fullmatch(tid) and r.get("task_id",tid)==tid and r["split"]=="train"
                and re.fullmatch(r"[a-z][a-z0-9_]*",r["domain"]) and re.fullmatch(r"[0-9a-f]{64}",r["task_sha256"])
                and r["task_path"]==f"evaluation_examples/examples/{r['domain']}/{tid}.json"
                and isinstance(r["instruction"],str) and r["instruction"] and isinstance(r["offline_assets"],list),
                "Invalid task identity, hash or path in declared training universe")
    data = read(manifest)
    rows = data["tasks"]
    ids = [r["id"] for r in rows]
    require(data["split"] == "train" and ids and len(ids) == len(set(ids))
            and data.get("task_ids", ids) == ids and data.get("task_count",len(ids)) == len(ids),
            "Manifest must be an ordered, unique, nonempty training split")
    for r in rows:
        tid = r["id"]
        require(tid in by_id and r == by_id[tid],
                "Task identity, offline resources or instructions changed")
    return rows


def registered_rows(run,cfg):
    universe_sha=cfg.get("training_universe_sha256",OFFICIAL_TRAIN_SHA256)
    universe=OFFICIAL_TRAIN if universe_sha==OFFICIAL_TRAIN_SHA256 else run/"training_universe.json"
    require(digest(universe)==universe_sha,"Registered training universe changed")
    return train_rows(run/"train_manifest.json",universe)


def args_parser():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="command",required=True)
    for action in ("plan","collect"):
        parser = sub.add_parser(action,help="list training tasks" if action=="plan" else "run/resume native GUI episodes")
        parser.add_argument("--manifest",type=Path,default=OFFICIAL_TRAIN)
        parser.add_argument("--training-universe",type=Path,default=OFFICIAL_TRAIN,
                            help="independently declared training split permitting subsets outside the default 54")
        parser.add_argument("--output",type=Path,default=DEFAULT_RUN)
        mode = parser.add_mutually_exclusive_group()
        mode.add_argument("--gui-only",dest="gui_only",action="store_true")
        mode.add_argument("--native",dest="gui_only",action="store_false")
        parser.set_defaults(gui_only=False)
        parser.add_argument("--max-teacher-http",type=int,help="global 8112 transport dispatch ceiling including retries")
        if action == "collect":
            parser.add_argument("--published-commit",required=True)
    worker = sub.add_parser("worker",help=argparse.SUPPRESS)
    worker.add_argument("--run",required=True,type=Path)
    worker.add_argument("--task-id",required=True)
    worker.add_argument("--attempt-id",required=True)
    export = sub.add_parser("export",help="filter into examples.jsonl for stage4_supervision.py audit and train")
    export.add_argument("--run",type=Path,required=True)
    export.add_argument("--output",type=Path,required=True)
    export.add_argument("--scores",nargs="+",choices=("full","partial","zero"),default=["full"])
    export.add_argument("--include-task",action="append",default=[])
    export.add_argument("--exclude-task",action="append",default=[])
    export.add_argument("--max-samples",type=int)
    export.add_argument("--max-teacher-http",type=int,help="whole-task training-manifest prefix, including failed attempts")
    return cli


def main():
    opts = args_parser().parse_args()
    for name in ("max_samples","max_teacher_http"):
        value = getattr(opts,name,None)
        require(value is None or value >= 0, "Budget must be nonnegative")
    if opts.command == "plan":
        rows = train_rows(opts.manifest,opts.training_universe)
        result = dict(task_ids=[t["id"] for t in rows], episode_limits=LIMITS, gui_only=opts.gui_only,
                      max_teacher_http=opts.max_teacher_http, manifest_sha256=digest(opts.manifest),
                      training_universe_sha256=digest(opts.training_universe),
                      batch_sizes=[len(rows[i:i+10]) for i in range(0,len(rows),10)], concurrency=2)
    elif opts.command == "export":
        from stage4_offline_export import export_run
        from stage4_runtime import TRAIN, isolate, output_path
        isolate(TRAIN, "")
        output_path(opts.output)
        result = export_run(opts)
    elif opts.command == "worker":
        from stage4_offline_native import worker
        return worker(opts)
    else:
        from stage4_offline_collect import collect
        result = collect(opts)
    print(json.dumps(result,ensure_ascii=False,allow_nan=False),flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
