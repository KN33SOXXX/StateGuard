"""Export training decisions, audit complete multimodal sequences, and fit a fresh S0 LoRA."""
import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import signal
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stateguard.dagger.budget import Budget
from stateguard.dagger.contracts import Snapshot, canonical, digest
from stateguard.dagger.data import Aggregate
from stateguard.dagger.export_filter import recovery_wait_response
from stateguard.dagger.frozen_detector import control_rows
from stateguard.dagger.policy import encode_snapshot, student_messages
from stateguard.dagger.training import HFUpdater, encode_supervision
from stage4_runtime import GUI, PAPER, TRAIN, ResourceMonitor, check_resources, clean_inventory, host_sample, isolate, output_path, save, sha

DEFAULT_MANIFEST = Path(__file__).resolve().parents[1]/"manifests/osworld_v1/train_manifest.json"
PRIVATE_FIELDS = {"teacher_action","teacher_target","teacher_reasoning","teacher_query","target_evidence_refs",
                  "student_candidate","student_proposal","post_action_signal","native_score","evaluator","loss_mask",
                  "verified_takeover","progress_evidence","progress_observed","terminal_proof","terminal_proposal",
                  "progress_source","a11y_progress","visual_progress","visual_evidence","verified_source",
                  "changed_pixels","changed_ratio","changed_bbox_xyxy","nuisance_only","rule_sha256",
                  "outcome_for_audit_only","evaluator_evidence","final_audit"}

def read(path):
    return json.loads(Path(path).read_bytes())

def rows(path):
    with Path(path).open() as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)

def train_ids(manifest):
    value = read(manifest)
    ids = [row["id"] for row in value["tasks"]]
    if (not ids or ids != value["task_ids"] or len(ids) != len(set(ids)) or value["split"] != "train"
            or any(row["split"] != "train" for row in value["tasks"])):
        raise ValueError("Invalid training manifest")
    return ids

def model_path(arg):
    proof = read(PAPER/"alignment/server_a_alignment.json")["inference"]["8110"]
    p = Path(proof["weight_path"]).resolve()
    if arg and Path(arg).resolve() != p:
        raise ValueError("Training requires the pinned S0 model")
    if sha(p/"config.json") != proof["config_sha256"] or sha(p/"model.safetensors.index.json") != proof["weight_index_sha256"]:
        raise ValueError("Pinned S0 model configuration or weight index differs")
    return p

def reject_private_fields(value):
    if isinstance(value,dict):
        forbidden = set(value) & PRIVATE_FIELDS
        if forbidden:
            raise ValueError("Private field in student input: " + ", ".join(sorted(forbidden)))
        for child in value.values():
            reject_private_fields(child)
    elif isinstance(value,(list,tuple)):
        for child in value:
            reject_private_fields(child)

def verify_sequence(input_ids, labels, target_ids, *, image_id, start_id, end_id, grid, merge_size,
                    max_length=8192):
    n = len(input_ids) - len(target_ids)
    if len(input_ids) > max_length or n <= 0 or not target_ids or len(labels) != len(input_ids):
        raise ValueError("Sequence exceeds length budget or has invalid target length")
    if input_ids[n:] != target_ids or labels[n:] != target_ids or any(i != -100 for i in labels[:n]):
        raise ValueError("Assistant action and EOS must form the only supervised span")
    if (len(grid)!=3 or any(int(x)<=0 for x in grid) or merge_size <= 0 or
            grid[1] % merge_size or grid[2] % merge_size or len({image_id,start_id,end_id})!=3):
        raise ValueError("Invalid screenshot token grid or vision special IDs")
    expected = math.prod(grid)//(merge_size**2)
    prompt = input_ids[:n]
    if (prompt.count(image_id)!=expected or prompt.count(start_id)!=1 or prompt.count(end_id)!=1 or
            any(v in (image_id,start_id,end_id) for v in target_ids)):
        raise ValueError("Missing, extra, or truncated image placeholder tokens")
    pos = prompt.index(start_id)
    if prompt[pos+1:pos+1+expected]!=[image_id]*expected or prompt.index(end_id)!=pos+expected+1:
        raise ValueError("Incomplete screenshot span")
    return dict(sequence_tokens=len(input_ids), prompt_tokens=n, masked_tokens=n,
                image_tokens=expected, target_eos_tokens=len(target_ids))

def audit_row(processor, row, allowed):
    inp = row["student_input"]
    if inp["task_id"] not in allowed or inp["split"]!="train":
        raise ValueError("Example outside named training split")
    reject_private_fields(inp)
    msgs = student_messages(Snapshot(canonical(inp)))
    if [m["role"] for m in msgs]!=["system","user"]:
        raise ValueError("Student projection contains another role")
    encoded = encode_supervision(processor,row,8192,512)
    tokenizer = processor.tokenizer
    ids = encoded["input_ids"][0].tolist()
    labels = encoded["labels"][0].tolist()
    target_ids = tokenizer.encode(json.dumps(row["target"],separators=(",",":")),add_special_tokens=False) + [tokenizer.eos_token_id]
    public_ids = encode_snapshot(processor, Snapshot(canonical(inp)), 8192)["input_ids"][0].tolist()
    if ids != public_ids + target_ids or tokenizer.eos_token_id in target_ids[:-1]:
        raise ValueError("Token sequence differs from independent public-only prompt plus one action and EOS")
    grid = encoded["image_grid_thw"].tolist()
    if len(grid)!=1 or "pixel_values" not in encoded:
        raise ValueError("Expected exactly one intact raw desktop image")
    vision = [tokenizer.convert_tokens_to_ids(s) for s in ("<|image_pad|>","<|vision_start|>","<|vision_end|>")]
    return dict(example_id=row["example_id"], task_id=inp["task_id"], snapshot_id=row["snapshot_id"],
                **verify_sequence(ids, labels, target_ids, image_id=vision[0], start_id=vision[1], end_id=vision[2],
                                  grid=grid[0],merge_size=processor.image_processor.merge_size))

def audit(examples, manifest, model, output):
    from transformers import AutoProcessor
    processor = AutoProcessor.from_pretrained(model,local_files_only=True,padding_side="left")
    allowed = set(train_ids(manifest))
    results, failures, seen = [], [], set()
    for row in rows(examples):
        try:
            if row["example_id"] in seen:
                raise ValueError("Duplicate decision ID")
            seen.add(row["example_id"])
            results.append(audit_row(processor,row,allowed))
        except Exception as exc:
            failures.append(dict(example_id=row.get("example_id"),error=type(exc).__name__,detail=str(exc)))
    report = dict(passed=bool(results) and not failures, examples_sha256=sha(examples),manifest_sha256=sha(manifest),
                  model_path=str(model),budget_tokens=8192,checked=len(results)+len(failures),
                  passed_rows=len(results),failures=failures,rows=results)
    if report["passed"]:
        report.update(image_truncations=0,overlength=0,private_input_fields=0,prompt_mask_failures=0,
                      maximum_length=max(r["sequence_tokens"] for r in results))
    save(output/"causal_audit.json",report)
    if not report["passed"]:
        raise ValueError("Causal audit failed: "+str(failures[:2]))
    return report

def proportions(counts):
    denom=sum(counts.values())
    return {key:dict(n=n, denominator=denom, proportion=n/denom) for key,n in sorted(counts.items())}

def official_cluster_key(example):
    inp=example["student_input"]
    controls=digest(sorted(control_rows(inp["observation"].get("controls",""))))
    return inp["task_id"],controls,digest(example["target"])

def recover_probe_origin(record, records_path):
    """Join legacy decision exports to the private label receipt of the same snapshot."""
    label=record.get("teacher_target") or {}
    if ((label.get("action") or {}).get("mode")!="PROBE" or label.get("recovery_wait") is not None
            or not record["teacher_query"]["queried"]):
        return record
    snapshot=Snapshot(canonical(record["student_input"]))
    if snapshot.id!=record["snapshot_id"] or snapshot.id!=label.get("snapshot_id"):
        return record
    path=Path(records_path)
    if path.name=="export_input.jsonl" and record.get("source")=="dagger":
        tid=record["student_input"]["task_id"]
        aid=record["attempt_id"]
        if (not tid or not aid or any(Path(v).name!=v or v in (".","..") for v in (tid,aid))
                or record["task_id"]!=tid or record["student_input"]["scope"]["episode_id"]!="rollout_"+aid):
            raise ValueError("Invalid collection attempt identity")
        labels=path.parent/"attempts"/tid/aid/("rollout_"+aid)/"teacher/labels"
    elif path.name=="decisions.jsonl" and path.parent.name=="episode":
        labels=path.parent.parent/"teacher/labels"
    elif path.name=="labeled_decisions.jsonl":
        labels=path.parent/"worker/labels"
    else:
        return record
    native=labels/snapshot.id/"label.json"
    if not native.is_file():
        return record
    proof=read(native)
    original=proof["label"]
    if (proof["snapshot_id"]!=snapshot.id or any(original.get(k)!=label.get(k)
            for k in ("snapshot_id","action","status","evidence_refs","uses_additional_observation","alignment"))):
        raise ValueError("Native teacher receipt differs from the decision label")
    if proof.get("codes")==["WAIT"]:
        origin=recovery_wait_response(proof.get("response"))
    elif proof.get("observation_request")=="Teacher requested a future transition; emit a public probe instead":
        origin=False
    else:
        origin=None
    return dict(record,teacher_target=dict(label,recovery_wait=origin))

def export(records,manifest,output, *, require_verified_progress=False, native_root=None, pilot_replay=None, trial_overlay=None):
    if output.exists():
        raise FileExistsError("Choose a fresh export directory; completed collections are reusable")
    records=Path(records)
    sources=[(records,trial_overlay)]
    if pilot_replay:
        from stage5c_v2_replay import PilotOverlay, PILOT
        if trial_overlay or records.parent.name!="v2_continuation":
            raise ValueError("Historical overlay requires the original pilot and its registered v2 continuation")
        original=records.parent.parent
        overlay=PilotOverlay(pilot_replay,original,manifest,passed=True)
        config=read(records.parent/"run_config.json")
        attempts=read(records.parent/"canonical_attempts.json")["attempts"]
        if (config["run_commit"]!=overlay.meta["run_commit"] or config.get("verified_progress_version")!=2
                or {a["task_id"] for a in attempts if a['canonical']}!=set(train_ids(manifest))-set(PILOT)
                or set(PILOT).intersection(a["task_id"] for a in attempts)):
            raise ValueError("Inconsistent continuation identity or repeated pilot task")
        sources.insert(0,(original/"export_input.jsonl",overlay))
    if (trial_overlay or pilot_replay) and not require_verified_progress:
        raise ValueError("Replay evidence can only be used with verified-progress export")
    contexts=[]
    for path,overlay in sources:
        ctx=None
        if require_verified_progress:
            from stage5c_verified_export import VerifiedCollection
            ctx=VerifiedCollection(path,Path(manifest),native_root or GUI.parent/'agent')
        contexts.append((path,overlay,ctx))
    output.mkdir(parents=True)
    agg=Aggregate(output,{"train":train_ids(manifest)},max_per_cluster=2,key_function=official_cluster_key)
    excluded=Counter(); bindings=[]
    v2=None
    if trial_overlay or pilot_replay or (require_verified_progress and read(records.parent/"run_config.json").get("verified_progress_version")==2):
        from stage5c_v2_replay import ExportCounts
        v2=ExportCounts(read(manifest)['tasks'])
    with (output/"export_decisions.jsonl").open("x") as handle:
        for path,overlay,ctx in contexts:
            for record in rows(path):
                proof=None
                if ctx:
                    record,proof=ctx.prepare(record)
                if overlay:
                    record=overlay.apply(record)
                row=recover_probe_origin(record,path)
                ok,reason=agg.add(row,require_verified_progress=require_verified_progress,terminal_proof=proof)
                if not ok: excluded[reason]+=1
                receipt=dict(decision_id=row["decision_id"],accepted=ok,reason=reason)
                if proof:receipt["terminal_proof"]=proof
                if v2 and ok:
                    receipt["verified_source"]=v2.add(row,agg.examples[row["decision_id"]]["target"],ctx,overlay)
                handle.write(canonical(receipt)+"\n")
            if ctx:
                ctx.finish()
                bindings.append(dict(run_commit=read(ctx.root/'run_config.json')['run_commit'], records_sha256=sha(path),
                    canonical_tasks=len(ctx.attempts),canonical_index_sha256=sha(ctx.root/'canonical_attempts.json'),
                    run_config_sha256=sha(ctx.root/'run_config.json'),overlay_sha256=overlay.meta['overlay_sha256'] if overlay else None))
            if overlay:overlay.finish()
    agg.pruned_path.touch(exist_ok=True)
    agg.path.touch(exist_ok=True)
    summary=agg.action_distribution()
    summary.update(excluded=dict(excluded), source_sha256=sha(records), manifest_sha256=sha(manifest),
                   primitive_distribution=proportions(summary["ops"]),mode_distribution=proportions(summary["modes"]))
    if bindings:
        summary.update(require_verified_progress=True,canonical_index_sha256=bindings[-1]['canonical_index_sha256'],
                       verified_run_config_sha256=bindings[-1]['run_config_sha256'],canonical_tasks=sum(b['canonical_tasks'] for b in bindings))
    if v2:
        summary.update(source_bindings=bindings,verified_v2=v2.summary(),verified_progress_version=2)
    save(output/"export_summary.json",summary)
    return summary

def train(examples, manifest, model, audit_file, out, epochs=1.5, **overrides):
    # Set before HFUpdater or a torch CUDA allocator is initialized.
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF","expandable_segments:True")
    from stateguard.dagger.training import fresh_training_config, training_step_metrics

    gate=read(audit_file)
    data=list(rows(examples))
    if (not gate["passed"] or gate["examples_sha256"]!=sha(examples) or gate["manifest_sha256"]!=sha(manifest)
        or gate["model_path"]!=str(model) or gate["passed_rows"]!=len(data) or not data):
        raise ValueError("Training inputs differ from the causal audit")
    cfg=fresh_training_config(len(data),model,epochs=epochs,**overrides)
    cfg["pytorch_cuda_alloc_conf"] = os.environ["PYTORCH_CUDA_ALLOC_CONF"]
    steps=cfg["max_updates_per_round"]
    if int(os.environ.get("WORLD_SIZE","1"))!=1 or int(os.environ.get("LOCAL_RANK","-1")) not in (-1,0):
        raise ValueError("Single-card training only")
    observed=host_sample()
    check_resources(observed)
    baseline=clean_inventory()
    out.mkdir(parents=True,exist_ok=False)
    save(out/"train_config.json",cfg)
    allowance=out/"allowance.json"
    save(allowance,dict(authorization_ref="stage4_official_train",gpu_ids=[3],limits={"updates":steps},
                        deadline_unix=time.time()+48*3600))
    with ResourceMonitor(out,[3]) as mon:
        result=HFUpdater(cfg,Budget(allowance)).update(data,None,out/"update")
    if result["status"]!="exported" or result["updates"]!=steps or result["rejected_examples"]:
        raise RuntimeError("Incomplete audited Fresh LoRA update")
    path=Path(result["adapter"])
    actual=sha(path/"adapter_model.safetensors")
    if actual!=result["adapter_files"]["adapter_model.safetensors"]:
        raise ValueError("Trainer output digest mismatch")
    receipts=[read(out/"update"/f"optimizer_{i}.json") for i in range(1,steps+1)]
    summary=training_step_metrics(result["train_logs"],receipts,cfg)
    summary.update(torch_gpu_peak_allocated_mib=result["gpu_peak_mem_mb"],resource_monitor=mon.summary(),
                   original_inventory=baseline,train_config_sha256=sha(out/"train_config.json"))
    save(out/"train_metrics.json",summary)
    save(out/"adapter_manifest.json",dict(model_path=str(model),adapter=str(path),adapter_sha256=actual,
        adapter_config_sha256=sha(path/"adapter_config.json"),base_weight_index_sha256=sha(model/"model.safetensors.index.json"),
        examples_sha256=sha(examples),causal_audit_sha256=sha(audit_file),gpu=3,fresh_lora=True,
        resumed=False,vision_frozen=True,bf16=True,low_cpu_mem_usage=True,dataloader_num_workers=0))
    return summary

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    for name in ("export","audit","train"):
        q=sub.add_parser(name)
        q.add_argument("--manifest",type=Path,default=DEFAULT_MANIFEST)
        q.add_argument("--output",type=Path,required=True)
        q.add_argument("--model",type=Path)
        if name=="export":
            q.add_argument("--records",type=Path,required=True)
            q.add_argument("--require-verified-progress",action="store_true")
            q.add_argument("--pilot-replay",type=Path,help="Sealed v2 replay of the six original 5C training tasks")
        else: q.add_argument("--examples",type=Path,required=True)
        if name=="train":
            q.add_argument("--audit",type=Path,required=True)
            q.add_argument("--epochs",type=float,default=1.5)
            q.add_argument("--gradient-accumulation-steps","--effective-batch-size",type=int,
                           help="One example per microbatch; defaults to 4 below 100 examples, otherwise 8")
            q.add_argument("--learning-rate",type=float,default=5e-6)
            q.add_argument("--lr-scheduler-type",default="cosine",
                           choices=("linear","cosine","constant","constant_with_warmup","cosine_with_restarts","polynomial"))
            warm=q.add_mutually_exclusive_group()
            warm.add_argument("--warmup-ratio",type=float,default=0.15)
            warm.add_argument("--warmup-steps",type=int)
            q.add_argument("--max-grad-norm",type=float,default=1.0)
            q.add_argument("--lora-r",type=int,default=16)
            q.add_argument("--lora-alpha",type=int,default=32)
            q.add_argument("--lora-dropout",type=float,default=0.0)
    args=p.parse_args()
    isolate(TRAIN,"3" if args.command=="train" else "")
    root=output_path(args.output)
    model=model_path(args.model)
    if args.command=="export":
        result=export(args.records,args.manifest,root,require_verified_progress=args.require_verified_progress,
                      pilot_replay=args.pilot_replay)
        audit(root/"examples.jsonl",args.manifest,model,root)
    elif args.command=="audit":
        root.mkdir(parents=True,exist_ok=True)
        result=audit(args.examples,args.manifest,model,root)
    else:
        def stop(*_):
            raise SystemExit(143)
        signal.signal(signal.SIGTERM,stop)
        result=train(args.examples,args.manifest,model,args.audit,root,args.epochs,
                     gradient_accumulation_steps=args.gradient_accumulation_steps,learning_rate=args.learning_rate,
                     lr_scheduler_type=args.lr_scheduler_type,warmup_ratio=args.warmup_ratio,
                     warmup_steps=args.warmup_steps,max_grad_norm=args.max_grad_norm,lora_r=args.lora_r,
                     lora_alpha=args.lora_alpha,lora_dropout=args.lora_dropout)
    print(json.dumps({k:v for k,v in result.items() if k!="rows"},ensure_ascii=False))

if __name__=="__main__":
    main()
