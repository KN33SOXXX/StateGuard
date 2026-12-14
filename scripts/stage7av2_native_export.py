"""Validate bound Full MAS desktop observations; smoke reads all scores and never writes examples."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
from contextlib import ExitStack
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import tempfile

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from scripts import stage7a_native_mas_to_v2_export as old
from stateguard.dagger.contracts import canonical
from stateguard.dagger.policy import student_messages

STAGE = old.PAPER / "stage7a_v2_protocol_v2_sft"
STAGE_NAME = "7A-v2"
SMOKE_COMPILE_PERCENT = 80
TRAIN = STAGE / "native_mas_train_54"
DEST = STAGE / "dataset_sft_v2"
CONTROL = {"WAIT":"PROBE","DONE":"FINISH","FAIL":"ABSTAIN"}
BIND_KEYS = ("event", "decision", "snapshot_id", "native_action_sha256", "geometry_sha256",
             "observed_ns", "decision_dispatched_ns")
DOMAIN_SET = ("chrome","libreoffice_calc","libreoffice_impress","libreoffice_writer","multi_apps","os",
              "thunderbird","vlc","vs_code")
require = old.require


@dataclass
class Candidate:
    task: dict
    snapshot: object
    decision: dict
    description: str
    event: object
    attempt: str
    native_decision: int


def journal(folder, filename):
    path = folder / filename
    return list(old.lines(old.contained(folder, path))) if path.exists() else []


def index_records(rows):
    result = {}
    for row in rows:
        key = row["event"]
        require(type(key) is int and key > 0 or key == "FINISH", "Invalid capture event")
        require(key not in result, "Duplicate capture event")
        result[key] = row
    return result


def verify_bound(folder, task, row, prepared, event, decision_number, code, earliest, previous, visible):
    if row is None:
        raise old.MissingEvidence("missing_bound_pre_action_observation" if event != "FINISH"
                                  else "missing_bound_terminal_observation")
    if prepared is None:
        raise old.MissingEvidence("missing_prepared_receipt")
    require(all(prepared[k] == row[k] for k in BIND_KEYS), "Committed observation differs from pre-dispatch journal")
    require(prepared["snapshot"] == row["snapshot"], "Pre-dispatch snapshot payload changed")
    require(type(row["returned_ns"]) is int and earliest <= row["observed_ns"]
            <= row["decision_dispatched_ns"] <= row["returned_ns"], "Native action clocks out of order")
    snap = old.public_snapshot(folder, task, row, event, decision_number, code)
    data = snap.data()
    frame = Path(data["observation"]["image"])
    require(old.sha(old.boxes_path(frame).read_bytes()) == row["geometry_sha256"], "Geometry contents changed after dispatch")
    status, _, controls = visible(data["observation"])
    require(status == "observed" and controls == row["control_rows"] == prepared["control_rows"],
            "Displayed control geometry differs from the inference geometry")
    student_messages(snap, history_limit=8)  # check the same public-field contract used by B-Struct-v2
    expected = list(previous.items())[-8:]
    actual = data["actual_history"]
    require([h["event"] for h in actual] == [k for k,_ in expected], "Incomplete or reordered native history")
    for h,(_,witness) in zip(actual,expected):
        if witness is None:
            raise old.MissingEvidence("uncertified_prior_execution")
        decision, after_ref, seq = witness
        require(h["after_ref"] == after_ref and h["observation_sequence"] == seq and h["executed_by"] == "full_mas",
                "Native return identity mismatch")
        if decision is None:
            require(h["decision"] == {"actions":[]} and h["status"] == "executed_outside_student_schema",
                    "Unsupported native action misrepresented in history")
        else:
            require(h["decision"] == decision and h["status"] == "executed", "Prior student action differs from execution")
    return snap


def native_log(native):
    matched = defaultdict(deque)
    terminal = None
    for row in old.lines(old.contained(native, native / "traj.jsonl")):
        if "step_num" not in row or "action" not in row:
            continue
        require(terminal is None, "Native execution after terminal DONE")
        matched[row["step_num"],row["action"]].append(row)
        if row.get("done") is True and row["action"] in ("DONE", "DONE (terminate)"):
            terminal = row
    return matched, terminal


def intent_for(response, decision, snapshot):
    # Only the capture module's deterministic projections may be admitted to a label.
    from scripts import stage7av2_bound_capture as capture
    return capture.public_description(response, decision, snapshot.data()["observation"]["controls"])


def inspect_attempt(folder, native, task, score, compile_action, on_candidate, visible):
    captures = index_records(journal(folder, "bound_capture_rows.jsonl"))
    journal_rows = journal(folder, "bound_capture_journal.jsonl")
    prep = {}
    for r in journal_rows:
        key = (r["event"], r["snapshot_id"])
        if r["stage"] == "prepared":
            require(key not in prep, "Duplicate pre-dispatch snapshot")
            prep[key] = r
        elif r["stage"] == "terminal_revoked":
            require(r["event"] == "FINISH" and key in prep, "Unmatched terminal revocation")
            del prep[key]
    committed = index_records(r for r in journal_rows if r["stage"] == "committed")
    require(committed.keys() == captures.keys() and all(
            all(r[k] == committed[e][k] for k in ("snapshot_id","decision","returned_ns")) for e,r in captures.items()),
            "Final capture and commit receipts differ")
    transitions = index_records(journal(folder, "episode/transitions.jsonl"))
    landed = old.returned_steps(folder)
    require(set(captures) <= {"FINISH", *(r["attempt"] for r in landed)}, "Capture without returned environment action")
    trajectory, terminal = native_log(native)
    previous = {}
    bound_errors, compile_errors, label_errors, atoms = Counter(), Counter(), Counter(), Counter()
    bound = compiled = total = waits = terminal_candidates = 0
    last_clock = 0
    for physical in landed:
        event, n, code = physical["attempt"], physical["decision"], physical["action"]
        row = captures.get(event)
        matched = trajectory[n, code]
        require(physical["source"] != "main_loop" or bool(matched), "Main-loop native action has no matching receipt")
        response = matched.popleft().get("response") if physical["source"] == "main_loop" else None
        # Only WAIT placeholders are dropped from the non-wait denominator.
        # DONE/FAIL delivered to env.step are recorded but cannot be ACT labels.
        is_wait = code == "WAIT"
        snap = None
        try:
            prepared = prep.get((event,(row or {}).get("snapshot_id")))
            snap = verify_bound(folder, task, row, prepared, event, n, code, last_clock, previous, visible)
        except old.MissingEvidence as exc:
            if not is_wait:
                bound_errors[str(exc)] += 1
        if row is not None:
            last_clock = row["returned_ns"]
        if is_wait:
            waits += 1
        else:
            total += 1
            bound += int(snap is not None)
        if code in CONTROL:
            decision = dict(mode=CONTROL[code], actions=[])
            reason = "native_"+code.lower()
        else:
            decision, reason = compile_action(task, code, response, (row or {}).get("native_tool_atom"))
        previous[event] = None
        if row is not None:
            seq = row["snapshot"]["observation"]["sequence"]
            tr = transitions.get(event)
            require(tr and tr["after_ref"]==row["after_ref"] and tr["observation_sequence"]==seq and
                    tr["executed_action"]==(decision or {"actions":[]}), "Public history disagrees with transition receipt")
            previous[event] = (decision,row["after_ref"],seq)
        if is_wait:
            continue
        if reason:
            compile_errors[reason] += 1
            continue
        require(isinstance(decision,dict) and decision["mode"]=="ACT", "Invalid successful compiler result")
        compiled += 1
        atoms.update(a["op"] if a["op"] in old.TOOLS else "gui" for a in decision["actions"])
        if snap is None:
            label_errors["uncertified_frame"] += 1
            continue
        description, source = intent_for(response, decision, snap)
        require((description, source) == (row["captured_intent"], row["intent_source"]),
                "Captured intent differs from the public projection")
        if not description:
            label_errors["missing_public_projection"] += 1
            continue
        on_candidate(Candidate(task, snap, decision, description, event, folder.name, n))
    terminal_required = bool(terminal and score == 1)
    if "FINISH" in captures:
        require(terminal is not None, "Bound terminal lacks corresponding native DONE")
    if terminal_required:
        n, code = terminal["step_num"], terminal["action"]
        require(all(s["decision"] <= n for s in landed), "Command after terminal claim")
        try:
            final = captures.get("FINISH")
            prepared = prep.get(("FINISH",(final or {}).get("snapshot_id")))
            snap = verify_bound(folder, task, final, prepared,"FINISH",n,code,last_clock,previous,visible)
        except old.MissingEvidence as exc:
            label_errors[str(exc)] += 1
        else:
            row=captures["FINISH"]
            require(row["captured_intent"]==old.FINAL and row["intent_source"]=="terminal",
                    "Terminal evidence must use the canonical public label")
            on_candidate(Candidate(task,snap,dict(mode="FINISH",actions=[]),old.FINAL,"FINISH",folder.name,n))
            terminal_candidates += 1
    require(bound + sum(bound_errors.values()) == total and compiled + sum(compile_errors.values()) == total,
            "Incomplete coverage accounting")
    return dict(native_score=score,returned_env_steps=len(landed),native_wait=waits,non_wait=total,
                bound_non_wait=bound,compiled_non_wait=compiled,binding_failures=dict(bound_errors),
                compilation_failures=dict(compile_errors),candidate_exclusions=dict(label_errors),compiled_atoms=dict(atoms),
                terminal_required=int(terminal_required),terminal_candidates=terminal_candidates)


class Renderer:
    def __init__(self, base, *, protocol=None):
        if protocol is None:
            from stateguard.probes import stage7a_protocol as protocol
        self.protocol = protocol
        self.base = base
        self.templates = None

    def __call__(self, candidate):
        from stateguard.probes import stage6b_adapter as paired

        api = self.protocol
        c = candidate
        tid, domain = c.task["id"], c.task["domain"]
        if self.templates is None:
            self.templates = old.Templates(old.PAPER)
        with api.binding(self.base, domain, tid) as (tools, offered):
            cfg = paired.schemas(self.base.schema, "B", domain, offered)
            def validate(action, normalized):
                return (*paired.classify(self.base,"B",action,cfg,domain,tid),
                        paired.proposed_tools({"proposed_tools":[]},normalized,cfg))
            target = api.canonical_target_bytes(c.description,c.decision).decode()
            accepted, diagnostic = api.classify_choice(dict(message={"content":target}, finish_reason="stop"),validate)
            require(diagnostic["valid_schema"] and accepted and json.loads(accepted)==json.loads(target),
                    "Complete target rejected by B-Struct-v2")
            messages, geometry = api.messages(self.base,c.snapshot,domain,tid,offered,tools.domain_tool_prompt(domain))
            obs = c.snapshot.data()["observation"]
            require(geometry["status"]=="observed" and geometry["frame_sha256"]==obs["image_sha256"],
                    "Inference wire geometry differs from the captured frame")
            row = self.templates.check(messages,target,Path(obs["image"]))
        if row is None:
            return None
        require(row["image_tokens"]==2040 and row["total_tokens"]<=8192, "Unexpected native-frame token budget")
        return dict(**row, task_id=tid, domain=domain, event=c.event, native_decision=c.native_decision,
                    attempt_id=c.attempt, snapshot_id=c.snapshot.id, image=obs["image"], image_sha256=obs["image_sha256"],
                    target=target)


def attempts(root, registered, smoke):
    cfg = old.read(old.contained(root,root/"run_config.json"))
    require(cfg.get("stage")==STAGE_NAME and cfg.get("gui_only") is False and cfg.get("capture_bound_observations") is True
            and cfg.get("train_manifest_sha256")==old.DIGESTS["train"], "Unregistered collection configuration")
    tasks = {d.name for d in (root/"attempts").iterdir() if d.is_dir()}
    if smoke:
        require(tasks<=set(registered) and len(tasks)==2 and {registered[t]["domain"] for t in tasks} in
                ({"os","libreoffice_calc"},{"os","libreoffice_impress"}), "Unexpected live smoke cohort")
    else:
        require(tasks==set(registered), "Training collection includes foreign or missing tasks")
        sealed = old.read(old.contained(root,root/"report.json"))["tasks"]
        require(set(sealed)==tasks, "Incomplete native score report")
    for tid in sorted(tasks):
        task = registered[tid]
        ordered = []
        for path in (root/"attempts"/tid).glob("*/attempt.json"):
            info = old.read(old.contained(root,path))
            require(info["task_id"]==tid and info["attempt_id"]==path.parent.name and
                    info["domain"]==task["domain"], "Attempt provenance differs")
            score = info["native_score"]
            require(score is None or type(score) in (float,int) and 0<=score<=1, "Invalid native score")
            ordered.append((info["attempt_number"], path.parent, info))
        ordered.sort(key=lambda entry:entry[0])
        require([i for i,_,_ in ordered] in ([1],[1,2]) and all(info["native_score"] is None
                for _,_,info in ordered[:-1]), "Invalid native retry sequence")
        if not smoke:
            rec = sealed[tid]
            require(rec["domain"]==task["domain"] and rec["native_score"]==ordered[-1][2]["native_score"]
                    and [(h["number"],h["native_score"]) for h in rec["history"]]==
                    [(n,info["native_score"]) for n,_,info in ordered], "Native collection and scores disagree")
        for _, folder, info in ordered:
            score = info["native_score"]
            if not smoke and score != 1:
                continue
            native = old.contained(folder,folder/info["native_result_dir"])
            if score is not None:
                require(info["status"]=="scored" and float(old.contained(native,native/"result.txt").read_text().strip())==score,
                        "Native evaluator result differs from attempt score")
            else:
                require(info["status"]=="unscored" and not (native/"result.txt").exists(), "Ambiguous unscored attempt")
            yield task, folder, native, score


def check_supervision(c, row):
    fields = {"messages","prompt_tokens","total_tokens","target_tokens","labels_sha256","template_prefix_sha256",
              "image_tokens","task_id","domain","event","native_decision","attempt_id","snapshot_id","image",
              "image_sha256","target"}
    require(set(row)==fields and c.task["split"]=="train" and c.task["domain"] in DOMAIN_SET,
            "Unexpected or private supervision fields")
    system,user = row["messages"]
    require(set(system)==set(user)=={"role","content"} and system["role"]=="system" and user["role"]=="user"
            and isinstance(system["content"],str), "Unexpected multimodal messages")
    image,text = user["content"]
    require(image=={"type":"image"} and set(text)=={"type","text"} and text["type"]=="text"
            and isinstance(text["text"],str), "Unexpected observation content")
    require(json.loads(row["target"])==dict(thought=c.description,**c.decision) and
            len(c.description.split())<=40, "Target differs from the audited public decision")
    require((row["task_id"],row["domain"],row["event"],row["attempt_id"],row["snapshot_id"])==
            (c.task["id"],c.task["domain"],c.event,c.attempt,c.snapshot.id), "Supervision identity differs")
    require(0 < row["prompt_tokens"] < row["total_tokens"] <= 8192 and
            row["total_tokens"]-row["prompt_tokens"]==row["target_tokens"] and row["image_tokens"]==2040,
            "Rendered sample violates length or image-token requirements")


def run(root, destination, registered, smoke, compile_action, render, visible):
    sampled, eligible = None, 0
    rng = random.Random(0)
    rows_by_task = defaultdict(list)
    modes, ops, domains = Counter(), Counter(), dict.fromkeys(DOMAIN_SET,0)
    length_exclusions = []
    token_stats = dict(min_total_tokens=None,max_total_tokens=None,min_image_tokens=None,max_image_tokens=None)
    sample_receipt = None
    def account(candidate, row):
        if row is None:
            length_exclusions.append(dict(task_id=candidate.task["id"], event=candidate.event,
                                          mode=candidate.decision["mode"]))
            return
        check_supervision(candidate,row)
        types = candidate.decision["actions"]
        modes[candidate.decision["mode"]] += 1
        ops.update(a["op"] if a["op"] in old.TOOLS else "gui" for a in types)
        domains[candidate.task["domain"]] += 1
        for k in ("total_tokens","image_tokens"):
            for key,fun in (("min_"+k,min),("max_"+k,max)):
                token_stats[key] = row[k] if token_stats[key] is None else fun(token_stats[key],row[k])
        if not smoke:
            stream.write(json.dumps(row,ensure_ascii=True,allow_nan=False)+"\n")

    def candidate(c):
        nonlocal eligible,sampled
        if smoke and c.event!="FINISH":
            eligible += 1
            if rng.randrange(eligible)==0:
                sampled=c
        else:
            account(c,render(c))

    require(smoke or not destination.exists(), "A sealed training dataset already exists")
    with ExitStack() as stack:
        if not smoke:
            staging=Path(stack.enter_context(tempfile.TemporaryDirectory(prefix=".export-",dir=destination.parent)))
            stream=stack.enter_context((staging/"train.jsonl").open("x",encoding="utf-8"))
        scores=[]
        for task, folder, native, score in attempts(root,registered,smoke):
            rec=inspect_attempt(folder,native,task,score,compile_action,candidate,visible)
            rows_by_task[task["id"]].append(rec)
            scores.append(score)
        if sampled:
            row=render(sampled)
            account(sampled,row)
            if row:
                sample_receipt={k:row[k] for k in ("task_id","event","snapshot_id","image_sha256","labels_sha256",
                                "template_prefix_sha256","prompt_tokens","target_tokens","total_tokens","image_tokens")}
        details=[r for values in rows_by_task.values() for r in values]
        totals={k:sum(r[k] for r in details) for k in ("returned_env_steps","native_wait","non_wait",
                "bound_non_wait","compiled_non_wait","terminal_required","terminal_candidates")}
        den=totals["non_wait"]
        bound=totals["bound_non_wait"]
        compiled=totals["compiled_non_wait"]
        all_finishes=modes["FINISH"]==totals["terminal_required"]
        if smoke:
            passed=(den>0 and bound==den and 100*compiled>=SMOKE_COMPILE_PERCENT*den
                    and sample_receipt is not None and all_finishes)
        else:
            if STAGE_NAME == "7A-v5":
                # Every required terminal must be witnessed and validated. A fully
                # rendered target over the context cap cannot enter supervision.
                oversized = sum(r["mode"] == "FINISH" for r in length_exclusions)
                all_finishes = (totals["terminal_candidates"] == totals["terminal_required"]
                                == modes["FINISH"] + oversized)
            passed=(sum(x==1 for x in scores)>=8 and sum(modes.values())>=50 and all_finishes)
        counts={k:ops[k] for k in ("gui","cli_run","open_app","office_tool","edit_json")}
        result=dict(stage=STAGE_NAME,status="passed" if passed else "stopped",passed=passed,smoke=smoke,
                    source_split="train",selected_tasks=len(rows_by_task),full_tasks=sum(x==1 for x in scores),
                    totals=totals,binding_rate=bound/den if den else None,action_compilation_rate=compiled/den if den else None,
                    missing_bound_pre_action_observation=sum(r["binding_failures"].get("missing_bound_pre_action_observation",0)
                                                              for r in details),
                    modes={m:modes[m] for m in ("ACT","FINISH")},
                    landed_atoms=counts,domains=domains,over_8192_exclusions=len(length_exclusions),verified_token_ranges=token_stats,
                    validated_templates=sum(modes.values()),random_act_pool=eligible,random_real_frame=sample_receipt,
                    supervision_audit=dict(accepted_samples=sum(modes.values()),image_truncations=0,
                        prompt_mask_anomalies=0,private_fields_in_accepted_rows=0,heldout_tasks=0),
                    training_samples_written=0,heldout_samples_written=0,model_http_calls=0,
                    tasks=dict(rows_by_task))
        if not smoke and STAGE_NAME == "7A-v5":
            result["excluded_over_context"] = length_exclusions
        if not smoke and passed:
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            result["training_samples_written"]=sum(modes.values())
            result["train_sha256"]=hashlib.sha256((staging/"train.jsonl").read_bytes()).hexdigest()
            (staging/"export_audit.json").write_text(json.dumps(result,allow_nan=False,indent=2)+"\n")
            os.rename(staging,destination)
    return result


def main(argv=None, *, protocol=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run-include-nonzero",action="store_true",
                        help="Audit the two registered live tasks, including all scores, without writing samples")
    args=parser.parse_args(argv)
    require(os.environ.get("CUDA_VISIBLE_DEVICES")=="", "Explicit CPU-only mode required")
    os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
    sys.dont_write_bytecode=True
    def offline(event,args):
        if event=="socket.getaddrinfo" or event in ("socket.connect","socket.sendto") and isinstance(args[1], tuple):
            raise RuntimeError("Network access forbidden during offline export")
    sys.addaudithook(offline)
    train=old.manifest("train")
    test=old.manifest("test")
    require(not (train.keys() & test.keys()) and {t["domain"] for t in train.values()}==set(DOMAIN_SET),
            "Invalid train/test domain registration")
    require(TRAIN.resolve()==TRAIN and DEST.resolve()==DEST,"Invalid source/destination binding")
    from scripts.stage7av2_action_audit import compile_step, load_base
    base=load_base()
    result=run(TRAIN,DEST,train,args.dry_run_include_nonzero,
               lambda task,code,response,hint:compile_step(base,task,code,response,hint),Renderer(base,protocol=protocol),base.visible_boxes)
    print(json.dumps(result,sort_keys=True,allow_nan=False))
    return 0 if result["passed"] else 2


if __name__=="__main__":
    raise SystemExit(main())
