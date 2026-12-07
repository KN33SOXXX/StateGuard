"""Build lossless S0 targets using pre-execution native observations. No model calls."""
from collections import Counter
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import re
import tempfile

from stage4_offline import digest, jsonl, read, registered_rows, require
from stateguard.dagger.export_filter import (
    PROBE_REJECTION_REASONS, has_control_data, probe_exclusion, recovery_wait_response,
)


GUI_OPERATIONS = {"click", "left_double", "right_single", "drag", "type", "hotkey", "scroll", "wait", "finished", "impossible"}


def source_operations(response):
    """Read the same Action: section and blank-line framing as the native compiler."""
    if not isinstance(response, str) or "Action:" not in response:
        return []
    names = []
    for step in response.rsplit("Action:", 1)[1].strip().split("\n\n"):
        name = re.match(r"\s*([a-zA-Z_]\w*)\s*\(", step)
        if name:
            names.append(name.group(1).lower())
    return names


def target_from_code(action, operations=()):
    """Keep the complete executed call or reject it; never salvage fragments of macros."""
    from stateguard.dagger.actions import from_mas_actions
    if not isinstance(action,str):
        return None, "unsupported_native_action_type"
    if set(operations) - GUI_OPERATIONS:
        return None, "native_tool_or_mixed_batch"
    try:
        target = from_mas_actions([action])
    except Exception as exc:
        # Only converter/grammar errors describe the native action. Dependency and I/O failures
        # must stop export rather than quietly classifying the entire dataset as non-GUI.
        from jsonschema.exceptions import ValidationError
        if isinstance(exc,(ValueError,TypeError,SyntaxError,ValidationError)):
            return None, "outside_student_action_schema"
        raise
    # Syntactic GUI keystrokes can implement a script. Reject the observed command
    # family and explicit interpreter invocations without relying on the task's score.
    for atom in target["actions"]:
        if atom["op"] == "write" and re.search(
            r"^\s*(?:find\s+.+\s-exec\s+chmod\s|(?:sudo\s+)?(?:[\w./-]*/)?(?:bash|sh|python[\d.]*)\s+-[cm]\s)",
            atom["text"], re.I | re.M
        ):
            return None, "shell_command_typed_via_gui"
    return target, None


def score_class(value):
    if value is None:
        return "unscored"
    require(type(value) in (int,float) and math.isfinite(value) and 0 <= value <= 1, "Invalid native score")
    return "full" if value==1 else "zero" if value==0 else "partial"


def example_from_step(step, task, directory):
    from stateguard.dagger.contracts import Snapshot, canonical
    from stateguard.dagger.policy import student_messages
    from PIL import Image

    if step["status"] != "returned":
        return None, "execution_" + step["status"]
    if step.get("source") == "internal" and step.get("action") in ("WAIT","FAIL","DONE"):
        return None, "internal_control_signal"
    target,reason = target_from_code(step["action"], step.get("source_operations", ()))
    if reason:
        return None,reason
    data = step["student_input"]
    if data is None:
        return None,"no_valid_raw_pre_action_frame"
    require((data["task_id"],data["domain"],data["instruction"],data["split"]) ==
            (task["id"],task["domain"],task["instruction"],"train"),"Step and train manifest identity differ")
    snapshot=Snapshot(canonical(data))
    require(snapshot.id == step["snapshot_id"],"Pre-action input digest changed")
    reason = probe_exclusion(target, data["observation"]["controls"], recovery_wait=step.get("recovery_wait"))
    if reason:
        return None, reason
    path=Path(data["observation"]["image"]).resolve()
    require(path.is_relative_to((directory/"public_frames").resolve()), "Raw frame outside its own episode")
    with Image.open(path) as img:
        require(img.size==(1920,1080) and img.format=="PNG","S0 requires a native 1920x1080 PNG")
        img.verify()
    prompt=student_messages(snapshot)
    txt=prompt[-1]["content"]
    prompt[-1]["content"]=[dict(type="image",image=str(path)),dict(type="text",text=txt)]
    # The training collator reconstructs from student_input and masks system, text, image and history.
    # Retain the same multimodal prompt explicitly; the target is separate from these input messages.
    return dict(example_id=step["step_id"],snapshot_id=snapshot.id,student_input=data,target=target,
                student_messages=prompt,loss_mask=dict(prompt=0,image=0,history=0,student_candidate=0,teacher_action=1),
                source_record=step["step_id"],round_id=0,stratum="offline_full_mas",
                target_evidence_refs=[data["observation"]["image_sha256"]]),None


def cost(directory, tid):
    from full_mas_table import counts_by_port, tally_http
    path=directory/"native_http.jsonl"
    row=read(directory/"attempt.json")
    counts=tally_http(path,tid) if path.is_file() else counts_by_port()
    if row.get("native_policy_started") is not False and (
            not path.is_file() or not row.get("http_dispatch_count_complete")):
        for c in counts.values():
            c["attempts_with_incomplete_dispatch"] += 1
    return counts


def summaries(counters):
    from full_mas_table import token_summary
    return {port:token_summary(c) for port,c in counters.items()}


def attempts(run, task):
    paths=list((run/"attempts"/task["id"]).glob("*/attempt.json"))
    loaded=sorted(((read(p),p.parent) for p in paths),key=lambda pair:pair[0]["attempt_number"])
    require([a["attempt_number"] for a,_ in loaded]==list(range(1,len(loaded)+1)) and len(loaded)<=3,
            "Duplicate or incomplete attempt history")
    for a,d in loaded:
        require(a["task_id"]==task["id"] and a["attempt_id"]==d.name,"Attempt identity differs")
    require(not any(a.get("native_score") is not None for a,_ in loaded[:-1]),"Reran a scored task")
    return loaded


def native_result(row,directory):
    score=row.get("native_score")
    if score is not None:
        result=(directory/row["native_result_dir"]/"result.txt").resolve()
        require(result.is_relative_to(directory.resolve()) and result.is_file()
                and float(result.read_text().strip())==score and row["status"]=="scored",
                "Attempt score differs from the original native evaluator")
    return score


def native_wait_receipts(directory, native_result_dir):
    """Historical captures omitted the teacher response. One predict call owns a decision's outer actions."""
    receipts = {}
    if native_result_dir is None:
        return receipts
    path = (directory/native_result_dir/"traj.jsonl").resolve()
    require(path.is_relative_to(directory.resolve()), "Native trajectory outside its attempt")
    for line, row in enumerate(jsonl(path) if path.is_file() else (), 1):
        if row.get("action") != "WAIT":
            continue
        decision = row["step_num"]
        marker = recovery_wait_response(row.get("response"))
        if decision in receipts:
            require(receipts[decision][0] == marker, "Conflicting WAIT origins within one native decision")
        else:
            receipts[decision] = (marker, line)
    return receipts


def checked_steps(directory, native_result_dir=None):
    raw={}
    actions=directory/"environment_actions.jsonl"
    for rec in jsonl(actions) if actions.is_file() else ():
        if rec["stage"]=="returned":
            idx=rec["attempt"]
            require(idx not in raw,"Duplicate returned action")
            raw[idx]=rec["action"]
    seen=set()
    wait_receipts=None
    trace=directory/"offline_steps.jsonl"
    for step in jsonl(trace) if trace.is_file() else ():
        idx=step["environment_attempt"]
        if step["source"]=="planner_done":
            require(idx is None and step["action"]=="DONE","Invalid native planner terminal")
            yield step
            continue
        require(idx not in seen,"Duplicate capture for native step")
        seen.add(idx)
        if step["status"]=="returned":
            require(idx in raw and raw[idx]==step["action"],"Captured target differs from executed native action")
            if step["source"]=="main_loop" and step["action"]=="WAIT":
                if wait_receipts is None:
                    wait_receipts=native_wait_receipts(directory,native_result_dir)
                recorded=step.get("recovery_wait")
                native_flag,line=wait_receipts.get(step["decision"],(None,None))
                if recorded is not None and native_flag is not None:
                    require(recorded is native_flag,"WAIT provenance differs from native trajectory")
                step=dict(step,recovery_wait=native_flag if native_flag is not None else recorded,
                          native_traj_line=line)
        yield step
    require(raw.keys() <= seen,"Returned native action lacks pre-action capture")


def export_run(opts):
    from full_mas_table import counts_by_port

    run=Path(opts.run).resolve()
    destination=Path(opts.output).resolve()
    require(not destination.exists(), "Use a fresh export destination")
    cfg=read(run/"run_config.json")
    manifest=run/"train_manifest.json"
    require(digest(manifest)==cfg["manifest_sha256"],"Collection manifest changed")
    tasks=registered_rows(run,cfg)
    include,exclude=set(opts.include_task),set(opts.exclude_task)
    require(not (include & exclude) and (include|exclude)<={r["id"] for r in tasks}, "Invalid task filter")
    require((opts.max_samples is None or opts.max_samples>=0) and
            (opts.max_teacher_http is None or opts.max_teacher_http>=0),"Negative export budget")
    destination.parent.mkdir(parents=True,exist_ok=True)
    temp=tempfile.TemporaryDirectory(dir=destination.parent,prefix=".offline-export-")
    work=Path(temp.name)
    distribution,reasons,tasks_by_score=Counter(),Counter(),Counter()
    modes,rejected_labels=Counter(),Counter()
    kept_probe_with_controls=0
    charged=counts_by_port()
    kept=0
    cutoff=False
    all_cost=counts_by_port()
    def log(handle,obj):
        handle.write(json.dumps(obj,ensure_ascii=False,allow_nan=False,separators=(",",":"))+"\n")

    try:
        with ExitStack() as stack:
            examples,details,task_details,rejected=[stack.enter_context((work/name).open("x")) for name in
                    ("examples.jsonl","filter_details.jsonl","task_filter.jsonl","rejected_samples.jsonl")]
            for t in tasks:
                past=attempts(run,t)
                if not past:
                    log(task_details,dict(task_id=t["id"],reason="not_collected"))
                    if opts.max_teacher_http is not None:
                        cutoff=True
                    continue
                require(not any(a["status"] in ("running","queued","pending") for a,_ in past),
                        "Training export requires settled attempts")
                require(not any(a["status"]=="boundary_stop" for a,_ in past),"Run stopped on a hard boundary")
                require(all(a["run_commit"]==cfg["run_commit"] and a["manifest_sha256"]==cfg["manifest_sha256"]
                            for a,_ in past),"Attempt collection configuration differs")
                task_cost=counts_by_port()
                for a,d in past:
                    for port,counts in cost(d,t["id"]).items():
                        task_cost[port].update(counts)
                        all_cost[port].update(counts)
                for _, prior_dir in past[:-1]:
                    prior_trace = prior_dir/"offline_steps.jsonl"
                    for step in jsonl(prior_trace) if prior_trace.is_file() else ():
                        reasons["earlier_unscored_attempt"]+=1
                        log(details,dict(task_id=t["id"],attempt_id=prior_dir.name,step_id=step["step_id"],
                                         reason="earlier_unscored_attempt"))
                a,d=past[-1]
                score=score_class(native_result(a,d))
                tasks_by_score[score]+=1
                # Use a deterministic whole-task prefix. Exclusions, zero-scores and prior failed
                # attempts still consume real 8112 cost. No label uses an unpaid suffix score.
                if opts.max_teacher_http is not None and (task_cost["8112"]["attempts_with_incomplete_dispatch"] or
                        charged["8112"]["calls"]+task_cost["8112"]["calls"]>opts.max_teacher_http):
                    cutoff=True
                if not cutoff:
                    for port in charged:
                        charged[port].update(task_cost[port])
                reason=("teacher_http_prefix_cutoff" if cutoff else "score_excluded" if score not in opts.scores
                        else "task_excluded" if t["id"] in exclude or include and t["id"] not in include else None)
                log(task_details,dict(task_id=t["id"],score_class=score,native_score=a.get("native_score"),
                                     attempts=len(past),charged_8112=task_cost["8112"]["calls"],reason=reason))
                for step in checked_steps(d,a.get("native_result_dir")):
                    item,why=None,reason
                    if why is None and opts.max_samples is not None and kept>=opts.max_samples:
                        why="sample_limit"
                    if why is None:
                        item,why=example_from_step(step,t,d)
                    if item is not None:
                        log(examples,item)
                        kept+=1
                        target=item["target"]
                        modes[target["mode"]]+=1
                        if target["mode"]=="PROBE" and has_control_data(item["student_input"]["observation"]["controls"]):
                            kept_probe_with_controls+=1
                        if target["mode"]=="ACT":
                            distribution.update(x["op"] for x in target["actions"])
                        else:
                            distribution[target["mode"]]+=1
                    reasons[why or "retained"]+=1
                    log(details,dict(task_id=t["id"],attempt_id=d.name,step_id=step["step_id"],reason=why or "retained"))
                    if why in PROBE_REJECTION_REASONS:
                        rejected_labels[why]+=1
                        log(rejected,dict(task_id=t["id"],attempt_id=d.name,step_id=step["step_id"],
                                          decision=step["decision"],reason=why,native_traj_line=step.get("native_traj_line")))
        total=sum(distribution.values())
        summary=dict(task_count=len(tasks),score_counts=dict(tasks_by_score),retained_samples=kept,
                     disposition=dict(reasons),action_distribution=dict(distribution),
                     retained_modes={mode:modes[mode] for mode in ("ACT","PROBE","FINISH","ABSTAIN")},
                     retained_probe_with_nonempty_controls=kept_probe_with_controls,
                     rejected_label_counts=dict(rejected_labels),
                     action_proportions={k:v/total for k,v in distribution.items()},
                     max_samples=opts.max_samples,max_teacher_http=opts.max_teacher_http,
                     budget_policy="frozen-manifest whole-task prefix; all attempts and excluded tasks charged",
                     scores=opts.scores,gui_only=cfg["gui_only"],source_manifest_sha256=cfg["manifest_sha256"],
                     prefix_http=summaries(charged),all_collected_http=summaries(all_cost),
                     interrupted_requests_count=sum(c["interrupted_requests_count"] for c in all_cost.values()),
                     examples_sha256=digest(work/"examples.jsonl"))
        (work/"export_summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
        os.rename(work,destination)
        return summary
    finally:
        temp.cleanup()
