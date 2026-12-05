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
from stateguard.dagger.frozen_detector import control_rows
from stateguard.dagger.policy import encode_snapshot, student_messages
from stateguard.dagger.training import HFUpdater, encode_supervision
from stage4_runtime import PAPER, TRAIN, ResourceMonitor, check_resources, clean_inventory, host_sample, isolate, output_path, save, sha

DEFAULT_MANIFEST = Path(__file__).resolve().parents[1]/"manifests/osworld_v1/train_manifest.json"
PRIVATE_FIELDS = {"teacher_action","teacher_target","teacher_reasoning","teacher_query","target_evidence_refs",
                  "student_candidate","student_proposal","post_action_signal","native_score","evaluator","loss_mask"}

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

def export(records,manifest,output):
    if output.exists():
        raise FileExistsError("Choose a fresh export directory; completed collections are reusable")
    output.mkdir(parents=True)
    agg=Aggregate(output,{"train":train_ids(manifest)},max_per_cluster=2,key_function=official_cluster_key)
    excluded=Counter()
    with (output/"export_decisions.jsonl").open("x") as handle:
        for record in rows(records):
            ok, reason=agg.add(record)
            if not ok: excluded[reason]+=1
            handle.write(canonical(dict(decision_id=record["decision_id"],accepted=ok,reason=reason))+"\n")
    agg.pruned_path.touch(exist_ok=True)
    agg.path.touch(exist_ok=True)
    summary=agg.action_distribution()
    summary.update(excluded=dict(excluded), source_sha256=sha(records), manifest_sha256=sha(manifest),
                   primitive_distribution=proportions(summary["ops"]),mode_distribution=proportions(summary["modes"]))
    save(output/"export_summary.json",summary)
    return summary

def train(examples, manifest, model, audit_file, out, epochs):
    gate=read(audit_file)
    data=list(rows(examples))
    if (not gate["passed"] or gate["examples_sha256"]!=sha(examples) or gate["manifest_sha256"]!=sha(manifest)
        or gate["model_path"]!=str(model) or gate["passed_rows"]!=len(data) or not data
        or not 1.0<=epochs<=1.5):
        raise ValueError("Training inputs differ from the causal audit or epoch bounds")
    observed=host_sample()
    check_resources(observed)
    baseline=clean_inventory()
    out.mkdir(parents=True,exist_ok=False)
    steps=max(1,round(len(data)*epochs))
    cfg=dict(model_path=str(model),max_prompt_length=8192,max_completion_length=512,learning_rate=1e-5,seed=0,
             gradient_accumulation_steps=1,target_epochs=epochs,max_updates_per_round=steps,
             resume_from_previous_adapter=False,step_budget_mode="epoch",save_strategy="no")
    allowance=out/"allowance.json"
    save(allowance,dict(authorization_ref="stage4_official_train",gpu_ids=[3],limits={"updates":steps},
                        deadline_unix=time.time()+48*3600))
    # Exposing one CUDA device also makes Trainer run on a single process.
    if int(os.environ.get("WORLD_SIZE","1"))!=1 or int(os.environ.get("LOCAL_RANK","-1")) not in (-1,0):
        raise ValueError("Single-card training only")
    with ResourceMonitor(out,[3]) as mon:
        result=HFUpdater(cfg,Budget(allowance)).update(data,None,out/"update")
    if result["status"]!="exported" or result["updates"]!=steps or result["rejected_examples"]:
        raise RuntimeError("Incomplete audited Fresh LoRA update")
    path=Path(result["adapter"])
    actual=sha(path/"adapter_model.safetensors")
    if actual!=result["adapter_files"]["adapter_model.safetensors"]:
        raise ValueError("Trainer output digest mismatch")
    logs=[x for x in result["train_logs"] if "loss" in x]
    grads=[read(out/"update"/f"optimizer_{i}.json")["grad_norm"] for i in range(1,steps+1)]
    if len(logs)!=steps or any(not math.isfinite(v) for v in [*(x["loss"] for x in logs),*grads]):
        raise ValueError("Finite per-step loss and gradients required")
    summary=dict(updates=steps,examples=len(data),target_epochs=epochs,realized_epochs=steps/len(data),
                 loss_start=logs[0]["loss"],loss_end=logs[-1]["loss"],gradient_norms=grads,
                 loss_curve=[x["loss"] for x in logs],torch_gpu_peak_allocated_mib=result["gpu_peak_mem_mb"],
                 resource_monitor=mon.summary(),original_inventory=baseline)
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
        if name=="export": q.add_argument("--records",type=Path,required=True)
        else: q.add_argument("--examples",type=Path,required=True)
        if name=="train":
            q.add_argument("--audit",type=Path,required=True)
            q.add_argument("--epochs",type=float,default=1.25)
    args=p.parse_args()
    isolate(TRAIN,"3" if args.command=="train" else "")
    root=output_path(args.output)
    model=model_path(args.model)
    if args.command=="export":
        result=export(args.records,args.manifest,root)
        audit(root/"examples.jsonl",args.manifest,model,root)
    elif args.command=="audit":
        root.mkdir(parents=True,exist_ok=True)
        result=audit(args.examples,args.manifest,model,root)
    else:
        def stop(*_):
            raise SystemExit(143)
        signal.signal(signal.SIGTERM,stop)
        result=train(args.examples,args.manifest,model,args.audit,root,args.epochs)
    print(json.dumps({k:v for k,v in result.items() if k!="rows"},ensure_ascii=False))

if __name__=="__main__":
    main()
