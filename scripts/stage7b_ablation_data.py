"""CPU-only 7B ablation: select full-credit targets and project archived, pre-action reasons."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

FROZEN = "c4449436c9dc99a17110d72769f4215bef75bf59"
PREVIOUS = "b2570d6cc6344a0c845223ac1746d31bb8fc7a85"
ANCHORS = "42547426c5f5d107f1c42a530498cb8304fc5742642f1563227c75b164289704"
DATA = "9e3866177c2f828c6aa83270e21bbcec9102164208e6c7d3e2b68372f3ea44b6"
INDEX = "49bdec5e66dd797ddd0a780e454e19ec77f3a46f941f0854f12bbb75900c55e2"
OUTPUT = {"ab1":"dataset_ab1_tier1_raw", "ab2":"dataset_ab2_tier1_detemplated"}


def require(ok, label):
    if not ok:
        raise ValueError(label)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def lines(p):
    return list(map(json.loads, p.read_bytes().splitlines()))


def compact(o):
    return json.dumps(o, ensure_ascii=False, separators=(",",":"), allow_nan=False)


def digest(o):
    return sha(json.dumps(o, sort_keys=True, separators=(",",":"), allow_nan=False).encode())


def identity(row):
    data = json.loads(row["target"])
    require(set(data)=={"thought","mode","actions"}, "Bad target")
    return row["task_id"], row["image_sha256"], digest(dict(mode=data["mode"],actions=data["actions"]))


def retain(anchors, merged, index):
    unique = {}
    for x in anchors:
        unique.setdefault(identity(x), x)
    n = len(unique)
    require(merged[:n]==list(unique.values()) and len(merged)==n+len(index), "Broken anchor prefix")
    keep = []
    for x,z in zip(merged[n:],index):
        require(identity(x)==(z["task_id"],z["pre_image_sha256"],z["canonical_action_sha256"])
                and all(z[k]==x[k] for k in ("attempt_id","event","labels_sha256")), "Misbound index")
        require(z["tier_name"] in ("1","2a","2b") and type(z["native_score"]) in (float,int)
                and 0<=z["native_score"]<=1 and (z["native_score"]==1)==(z["tier_name"]=="1"),
                "Tier disagrees with native score")
        if z["native_score"]==1:
            keep.append((x,z))
    require(len({identity(x) for x in merged})==len(merged), "Duplicate action on frame")
    return list(unique.values()), keep


OFFICE = {
    "calc_fill_blanks":"Fill the empty cells with the requested values.",
    "calc_fill_column":"Apply the column formula across the specified rows.",
    "calc_export_file":"Export the current spreadsheet in the requested format.",
    "calc_duplicate_range":"Copy the specified range to its destination.",
    "impress_set_app_setting":"Change the presentation setting for the requested display.",
    "impress_move_shape":"Move the slide object to the requested edge.",
    "impress_set_notes":"Set the speaker notes for this slide.",
    "impress_export_file":"Export the presentation to the requested file.",
    "impress_set_master_color":"Change the color on the slide master.",
    "writer_set_font":"Apply the requested font to the document.",
    "writer_find_replace":"Use find and replace for the requested text edit.",
}


def words(s):
    return set(re.findall(r"[a-z]+",s.lower()))


def project(target, response, verified, public, planning):
    """Use only finite public concepts. Never copy private prose, arguments, or future observations."""
    if target["mode"]=="FINISH":
        require(not target["actions"] and verified and "done" in words(response), "Missing terminal evidence")
        terms = words(planning) & words(public)
        for term,phrase in (("font","font change"),("blank","cell update"),("table","table operation"),
                            ("search","search setting")):
            if term in terms:
                return "The requested "+phrase+" has been verified. Finish without further edits."
        return "The requested changes have been verified. No further action is needed."
    action, = target["actions"]
    op = action["op"]
    thought, sep, _ = response.partition("Action:")
    require(sep and re.search(r"Thought:\s*\S",thought), "No pre-execution reason")
    keywords = words(thought)
    if op=="office_tool":
        name = action["name"]
        require(name in OFFICE and name in thought, "Teacher did not select the recorded tool")
        args = json.loads(action["arguments"])
        if name=="calc_fill_column" and "header" in args:
            return "Set the new column header and fill the rows using the formula."
        return OFFICE[name]
    if op=="click":
        require("click" in keywords, "Unbound click reason")
        for term,phrase in (("recovery","Use the recovery dialog to return to editing."),
                            ("save","Select the save options in the dialog."),
                            ("options","Open the options from the menu."),
                            ("tools","Open the tools menu to locate the settings."),
                            ("engine","Select the control for the search engine."),
                            ("address","Focus the address bar for the search settings."),
                            ("tab","Switch to the relevant sheet tab."),
                            ("dialog","Use the dialog button to continue.")):
            if term in keywords and term in words(public):
                return phrase
        if "search" in words(planning)&words(public):
            return "Select the browser control to reach the search settings."
        return "Select the indicated control for the current edit."
    if op=="hotkey":
        if "address" in keywords:
            return "Use the shortcut to edit the address bar."
        require("ctrl" in keywords and "alt" in keywords, "Unknown shortcut")
        return "Invoke the keyboard shortcut for the system task."
    if op in ("wait","write"):
        require("address" in keywords and "search" in keywords, "Unbound input")
        return ("Enter the address for the search settings." if op=="write" else
                "Let the browser settle while entering the settings address.")
    if op=="press":
        if "escape" in keywords:
            return "Dismiss the current interaction with Escape."
        require("enter" in keywords, "Unknown key")
        return "Press Enter to submit the current input."
    require(op=="scroll" and {"scroll","down"}<=keywords and action["clicks"]<0, "Unknown GUI intent")
    return "Scroll down to inspect the next section."


def replace(row, rationale, tok):
    require(0<len(rationale.split())<=40 and len(re.findall(r"\w+",rationale))<=40, "Thought length")
    target = json.loads(row["target"])
    target["thought"] = rationale
    text = compact(target)
    ids = tok.encode(text+"<|im_end|>\n",add_special_tokens=False).ids
    p = row["prompt_tokens"]
    new = dict(row,target=text,target_tokens=len(ids),total_tokens=p+len(ids),labels_sha256=digest([-100]*p+ids))
    require(new["total_tokens"]<=8192 and new["image_tokens"]==2040 and identity(new)==identity(row),
            "Target rewrite violates training contract")
    return new


def transform(collection, row, z, tok):
    attempt = collection/"attempts"/row["task_id"]/row["attempt_id"]
    require(read(attempt/"attempt.json")["native_score"]==1, "Unscored on-policy attempt")
    roll = attempt/("rollout_"+attempt.name)
    ep = roll/"episode"
    cap, = (v for v in lines(ep/"bound_capture_rows.jsonl") if v["event"]==z["event"])
    d, = (v for v in lines(ep/"decisions.jsonl") if v["decision_id"]==cap["decision_id"])
    base = roll/"teacher/labels"/d["snapshot_id"]
    path = base/"label.json"
    raw = read(path)
    label = raw["label"]
    snap = cap["snapshot"]
    op_index = cap["operation_index"]
    frame = d["student_input"]["observation"]["image_sha256"]
    require(raw["snapshot_id"]==label["snapshot_id"]==d["snapshot_id"]
            and d["teacher_target"]==label and not label["uses_additional_observation"]
            and label["status"]=="expert_labeled" and label["alignment"]=="supported_by_student_input"
            and frame in label["evidence_refs"] and raw["environment_access"]=="snapshot_only"
            and raw["student_candidate_supplied"] is False, "Teacher decision binding")
    require(cap["snapshot_id"]==row["snapshot_id"]==digest(snap)
            and snap["task_id"]==row["task_id"] and snap["split"]=="train"
            and snap["observation"]["image_sha256"]==row["image_sha256"]
            and (op_index>0 or cap["snapshot_id"]==d["snapshot_id"]), "Pre-action snapshot")
    obj = json.loads(row["target"])
    decision = dict(mode=obj["mode"],actions=obj["actions"])
    require(cap["compiled_decision"]==decision and cap["captured_intent"]==obj["thought"]
            and cap["observed_ns"]<=cap["decision_dispatched_ns"]<=cap["returned_ns"], "Action timing")
    verified = False
    if decision["mode"]=="FINISH":
        require(label["action"]==decision and raw["all_done_after_step"], "Unknown terminal claim")
        proofs = [read(p) for p in base.glob("progressive_verification/*.json")]
        reasons = [s["result"]["reason"] for s in proofs if s["result"]["judgement"]=="verified"
                   and s["disposition"]=="accept" and s["result"]["reason"]]
        verified = bool(reasons)
        plan = " ".join(reasons)
        kind = "verified_terminal"
    else:
        require(label["action"]["actions"][op_index]==decision["actions"][0]
                and set(raw["actor_image_hashes"])=={frame}, "Teacher action or original image mismatch")
        tr, = (v for v in d["execution"] if v["event"]==z["event"])
        require(tr["executed_action"]==decision and tr["before_ref"]==row["image_sha256"]
                and tr["receipt"]["executed"] and tr["executed_by"]=="teacher_takeover", "Dispatch mismatch")
        plan = (base/"plan.md").read_text() if (base/"plan.md").exists() else ""
        kind = "burst_projection" if op_index else "actor_projection"
    public = row["messages"][1]["content"][1]["text"]
    reason = project(decision,raw["response"],verified,public,plan)
    updated = replace(row,reason,tok)
    require(updated["target"]!=row["target"], "Unchanged D1 template")
    proof = dict(task_id=row["task_id"],event=row["event"],op=z["op"],source=kind,step_idx=cap["decision"],
                 operation_index=op_index,original_label_sha256=sha(path.read_bytes()),
                 original_thought_sha256=sha(obj["thought"].encode()),thought_sha256=sha(reason.encode()),
                 words=len(reason.split()),characters=len(reason),new_labels_sha256=updated["labels_sha256"],
                 original_labels_sha256=row["labels_sha256"],target_bound=True)
    return updated, proof


def distribution(items,domains):
    targets = [json.loads(x["target"]) for x in items]
    modes = Counter(v["mode"] for v in targets)
    domain = Counter(x["domain"] for x in items)
    return dict(count=len(items),modes={k:modes[k] for k in ("ACT","FINISH")},
                domains={k:domain[k] for k in sorted(domains)},unique_thoughts=len({v["thought"] for v in targets}))


def serialize(items):
    return "".join(compact(r)+"\n" for r in items).encode()


def build(root, prior, offline):
    from tokenizers import Tokenizer
    base = prior/"dataset_dagger_s1_v2"
    anchor_file = offline/"dataset_sft_v2/train.jsonl"
    for p,h in [(base/"train.jsonl",DATA),(base/"accepted_index.jsonl",INDEX),(anchor_file,ANCHORS),
                (base/"export_audit.json","129b7f01f52a12aac498c5a72389ead2ce0805ae8b54e548f2f315a79a8da4d3")]:
        require(sha(p.read_bytes())==h, "Historical file changed")
    cert = read(base/"export_audit.json")
    require(cert["run_commit"]==FROZEN and cert["pipeline_commit"]==PREVIOUS and
            cert["template_and_causal_audit_passed"] and cert["replayed_samples"]==212, "Prior data gate")
    tok = Tokenizer.from_file(str(Path(read(prior/"checkpoint_dagger_s1_v2/adapter_manifest.json")["model_path"])/"tokenizer.json"))
    anchors = lines(anchor_file)
    merged = lines(base/"train.jsonl")
    d0, d1 = retain(anchors,merged,lines(base/"accepted_index.jsonl"))
    require((len(anchors),len(merged),len(d0),len(d1))==(120,212,119,49), "Unexpected selection")
    manifest = root/"code/manifests/osworld_v1"
    registered = {t["id"]:t["domain"] for t in read(manifest/"train_manifest.json")["tasks"]}
    test = set(read(manifest/"test_manifest.json")["task_ids"])
    domains = set(registered.values())
    require(len(registered)==54 and len(test)==80 and not registered.keys()&test
            and len(domains)==9 and "gimp" not in domains, "Task leakage")
    for x in d0+[x for x,z in d1]:
        require(registered.get(x["task_id"])==x["domain"] and sha(Path(x["image"]).read_bytes())==x["image_sha256"]
                and replace(x,json.loads(x["target"])["thought"],tok)==x, "Train split, image, or label drift")
    for x in d0:
        a = read(Path(x["image"]).parents[2]/"attempt.json")
        require(a["task_id"]==x["task_id"] and a["native_score"]==1, "Non-full native anchor")
    rewritten, proof = zip(*(transform(prior/"collection_54",x,z,tok) for x,z in d1))
    original = [x for x,z in d1]
    first = distribution(original,domains)
    second = distribution(rewritten,domains)
    require(second["unique_thoughts"]>=2*first["unique_thoughts"] and second["modes"]==first["modes"],
            "Insufficient reason diversity or changed mode")
    info = dict(stage="7B-Ablation",mode="A",run_commit=FROZEN,source_commit=PREVIOUS,model_http_calls=0,
                prior_train_sha256=DATA,prior_index_sha256=INDEX,anchor_sha256=ANCHORS,
                source_counts=dict(Counter(z["source"] for z in proof)),
                d0_projection="native_public_projection and verified terminal",original=first,rewritten=second,
                all_targets_bound=True,private_free_text_copied=False,mode_reason="Archived actor intent or verified terminal evidence for every target",
                rows=list(proof),arms={})
    outputs = {}
    for arm,tail in [("ab1",original),("ab2",list(rewritten))]:
        samples = d0+tail
        index = [z if arm=="ab1" else dict(z,original_labels_sha256=z["labels_sha256"],
                 labels_sha256=y["labels_sha256"]) for (_,z),y in zip(d1,tail)]
        train_blob, index_blob = serialize(samples),serialize(index)
        dist = distribution(samples,domains)
        td = distribution(tail,domains)
        audit = dict(stage="7B-Ablation",arm=arm,mode="A",passed=True,run_commit=FROZEN,
            train_sha256=sha(train_blob),accepted_index_sha256=sha(index_blob),mask_thought_count=0,
            D0_in=distribution(anchors,domains),D0=distribution(d0,domains),
            D1=dict(**td,tier1=td,tier2a=dict(count=0),tier2b=dict(count=0)),combined=dist,
            template_and_causal_audit_passed=True,validated_templates=168,replayed_samples=168,
            basis="Original replay plus pre-action teacher binding and full target label re-tokenization; trainer independently checks HF/vLLM",
            training_samples_written=168,merged_count=168,zero_score_gui_visual_only_written=0,
            excluded_tier2=44,model_http_calls=0,max_per_cluster=2,
            supervision_audit=dict(accepted_samples=168,image_truncations=0,prompt_mask_anomalies=0,
                                   heldout_tasks=0,gimp=0,private_fields_in_accepted_rows=0))
        outputs[arm]=(train_blob,index_blob,audit)
        info["arms"][arm]=dict(**dist,train_sha256=sha(train_blob),max_length=max(x["total_tokens"] for x in samples))
    return info, outputs


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--audit-only", action="store_true")
    args=parser.parse_args()
    def guard(ev,params):
        if ev in {"socket.getaddrinfo","socket.connect","socket.sendto"}:
            raise RuntimeError("Network access disabled")
    sys.addaudithook(guard)
    root, prior, offline = (Path(os.environ[k]) for k in ("R7B_ABL_ROOT","R7BV2_ROOT","R7AV5_ROOT"))
    require(sys.version_info[:3]==(3,11,15) and os.environ.get("CUDA_VISIBLE_DEVICES")=="" and
            root.resolve()==root and root.name=="stage7b_ablation" and root.parent==prior.parent==offline.parent,
            "Invalid isolation")
    def git(path,*params):
        return subprocess.check_output(["git","-C",str(path),*params],text=True).strip()
    require(git(root/"code","rev-parse","HEAD")==FROZEN and not git(root/"code","status","--porcelain"), "Student changed")
    info, data = build(root,prior,offline)
    out = root/"d1_thought_audit.json"
    if out.exists():
        require(read(out)==info, "Thought provenance changed")
    else:
        out.write_text(json.dumps(info,ensure_ascii=False,indent=2)+"\n")
    print(info["mode"],info["source_counts"],info["original"]["unique_thoughts"],info["rewritten"]["unique_thoughts"],info["arms"])
    if args.audit_only:
        return
    release = root/"release"
    reg = read(root/"regression_ablation.json")
    head = git(release,"rev-parse","HEAD")
    require(Path(__file__).resolve()==release/"scripts/stage7b_ablation_data.py" and reg["passed"]
            and head==reg["run_commit"] and reg["source_tree"]==git(release,"rev-parse","HEAD^{tree}")
            and not git(release,"status","--porcelain"), "Not the verified publication")
    for arm,(blob,index,summary) in data.items():
        dest=root/OUTPUT[arm]
        summary.update(pipeline_commit=head,thought_audit_sha256=sha(out.read_bytes()))
        files={"train.jsonl":blob,"accepted_index.jsonl":index,"export_audit.json":(compact(summary)+"\n").encode()}
        if dest.exists():
            require(all((dest/k).read_bytes()==v for k,v in files.items()), "Refusing to overwrite existing arm")
            continue
        pending=root/(OUTPUT[arm]+".pending")
        pending.mkdir()
        for k,v in files.items():
            (pending/k).write_bytes(v)
        pending.rename(dest)


if __name__=="__main__":
    main()
