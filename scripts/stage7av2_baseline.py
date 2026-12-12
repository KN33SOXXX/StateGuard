"""Run the frozen 20-task S0-v2 roster, sealing the four-task tool gate before continuation."""
from collections import Counter
from contextlib import contextmanager
import importlib
import os
from pathlib import Path
import time
from types import SimpleNamespace
from unittest.mock import patch

import stage6b_queue as paired
import stage6c_queue as structured
import stage6c_v2_queue as metrics
from stage6b_queue import read, require, sha

ROOT = paired.PAPER / "stage7a_v2_protocol_v2_sft"
CODE = ROOT / "code"
SELF = Path(__file__).resolve()
SCRIPT = "scripts/stage7av2_baseline.py"
BASE = "a39895f3e90f72fd2041711ad7d23103b5e1878d"
GATE = ("4127319a", "23393935", "841b50aa", "37608790")
GROUPS = {"B":"s0_v2_canary_20"}
INITIALIZE = structured.initialize


def schedule(ids):
    require(len(ids)==len(set(ids))==20, "Expected the frozen twenty")
    order = []
    for prefix in GATE:
        hits = [t for t in ids if t.startswith(prefix+"-")]
        require(len(hits)==1, "Gate task missing or ambiguous")
        order.extend(hits)
    return order+[t for t in ids if t not in order]


def initialize(worker, head):
    q, gui, base, _ = INITIALIZE(worker, head)
    audit = read(ROOT / "history_action_audit.json")
    n = audit["totals"]
    require(audit["passed"] and n["nonwait"]==238 and n["compilable"]*100 >= 80*n["nonwait"]
            and audit["training_samples_written"]==audit["endpoint_requests"]==0, "Unpassed historical action gate")
    api = importlib.import_module("stateguard.probes.stage7a_protocol")
    require(Path(api.__file__).resolve()==CODE/"stateguard/probes/stage7a_protocol.py", "Wrong student protocol")
    return q,gui,base,api


def configuration(q,gui,api,head,group):
    require(group=="B" and sha(structured.MAN)==q.MAN_SHA and sha(paired.SELECTION)==q.SEL_SHA, "Frozen baseline manifest changed")
    ids=structured.cohort(q,read(paired.SELECTION),group)
    tasks=gui.registered(SimpleNamespace(command="eval",smoke=False,manifest=structured.MAN,task_id=ids))
    require([t["id"] for t in tasks]==ids and gui.settings("eval",False,False)==structured.LIMITS, "Changed roster or budget")
    proof=sha(ROOT/"history_action_audit.json")
    sources={**paired.SOURCES}
    for path in (SELF, CODE/"scripts/stage6b_queue.py", CODE/"scripts/stage6c_queue.py", CODE/"scripts/stage6c_v2_queue.py",
                 *(CODE/"stateguard/probes").glob("stage*.py")):
        sources[path.name]=sha(path)
    return dict(group=group,stage="7A-v2",mode="eval",round_id=0,smoke=False,concurrency=2,thread_profile="16",
                run_commit=head,manifest=str(structured.MAN),manifest_sha256=q.MAN_SHA,selection_sha256=q.SEL_SHA,
                task_ids=ids,schedule=schedule(ids),teacher_enabled=False,teacher_takeover=False,teacher_config=None,
                teacher_http_per_task=0,teacher_http_total=0,detector_mode="off",threshold=None,student_port=8110,
                model="Qwen/Qwen3.5-9B",endpoint="http://127.0.0.1:8110/v1",served_context_tokens=32768,
                max_prompt_tokens=31744,sampling=api.sampling("json_object"),policy="json_object",
                response_format={"type":"json_object"},limits=structured.LIMITS,max_attempts=2,initial_adapter=None,
                ledger=str(ROOT/GROUPS[group]/"teacher_http_ledger.jsonl"),modules_sha256=sources,
                calibration_sha256=sha(gui.MAN/"calibration_v3_official.json"), regression_sha256=sha(ROOT/"regression.json"),
                audit_sha256=proof,capability_sha256=sha(paired.PAPER/"stage7a_protocol_v2_sft/template_smoke.json")),tasks


def check_wire(body,mode):
    require(mode=="json_object" and body.get("model")=="Qwen/Qwen3.5-9B" and not body.get("stream")
            and body.get("max_tokens")==1024 and body.get("temperature")==0 and body.get("top_p")==1 and body.get("seed")==0
            and body.get("chat_template_kwargs")=={"enable_thinking":False} and body.get("response_format")=={"type":"json_object"},
            "Actual request differs from B-Struct-v2")


def gate_outcome(total, landed, full):
    n, valid, ret, length = (total[k] for k in ("started","schema_valid","returned","length"))
    prop, rejected = total["tool_proposal_decisions"],total["tool_semantic_rejected"]
    require(0<=valid<=n and 0<=length<=ret and 0<=rejected<=prop and 0<=full<=4, "Inconsistent gate counts")
    flags=dict(schema=bool(n) and 100*valid>=85*n, length=bool(ret) and 100*length<=5*ret,
               tool_semantics=bool(prop) and 100*rejected<=15*prop,
               cli_or_office_landed=(landed["cli_run"]+landed["office_tool"]>0), native_score=full>=2)
    require(total["unclassified_returns"]==0,"A returned decision lacks its classification")
    return dict(passed=all(flags.values()), checks=flags, full=full)


def gate_report(q,root,c,hist):
    per, total, landed = {}, Counter(), Counter()
    for tid in c["schedule"][:4]:
        a=hist[tid][-1]
        require(a["status"] in ("scored","unscored"),"Incomplete native gate outcome")
        d,ep=root/a["attempt_dir"],root/a["episode_dir"]
        m=metrics.counts(q,root,a)
        tried,done,_,_=q.attempt_tools(ep,"B")
        policies=q.rows(d/"probe_policy.jsonl")
        fail=Counter(x["reason"] for x in policies if not x["valid_schema"])
        per[tid]=dict(native_score=a["native_score"], attempt_id=a["attempt_id"], attempt_count=len(hist[tid]),
                      counts=dict(m),attempted=dict(tried),landed=dict(done),failures=dict(fail))
        total.update(m)
        landed.update(done)
    return dict(run_commit=c["run_commit"], thresholds=dict(schema_min=.85,length_max=.05,tool_rejection_max=.15,native_full_min=2),
                per_task=per, counts=dict(total),landed=dict(landed),
                **gate_outcome(total,landed,sum(r["native_score"]==1 for r in per.values())))


def validate_attempt(q, root, attempt):
    directory = root / attempt["attempt_dir"]
    require(attempt.get("teacher_http_calls") == 0 and attempt.get("http_8112") == 0 and
            attempt.get("http_8114") == 0 and not (directory/"boundary.json").exists() and
            not q.rows(directory/"teacher_http.jsonl"), "Forbidden request or boundary violation")
    wire = q.rows(directory/"student_http.jsonl")
    require(all(row["endpoint"] == 8110 for row in wire) and
            sum(row["event"] == "dispatch" for row in wire) == attempt["http_8110"],
            "Student HTTP receipt mismatch")


def run_group(q,gui,api,head,group,client):
    root=ROOT/GROUPS[group];root.mkdir(exist_ok=True)
    c,tasks=configuration(q,gui,api,head,group)
    cfg=root/"run_config.json"
    if cfg.exists(): require(read(cfg)==c,"Stored baseline changed")
    else: q.save(cfg,c)
    by={r["id"]:r for r in tasks}
    released=q.recover(gui,client,root,c)
    if not (root/"initial_host.json").exists(): q.save(root/"initial_host.json",released)
    if (root/"report.json").exists():
        result=read(root/"report.json")
        require(result["run_commit"]==head and result["provenance"]["canonical_index_sha256"]==sha(root/"canonical_attempts.json"),
                "Completed report binding changed")
        return result
    paired.check_inputs(q,gui,tasks)
    for limit in (4,12,20):
        hist,index=q.reindex(root,c)
        sub=dict(c,task_ids=c["schedule"])
        gate=root/"gate_04.json"
        if limit>4: require(read(gate)["passed"] is True,"Four-task gate did not pass")
        q.append(root/"batch_checks.jsonl",dict(before=q.boundary(gui),cumulative_task_count=limit))
        while True:
            q.pending(hist,c["task_ids"])
            todo=paired.next_wave(c["schedule"],hist,limit)
            if not todo: break
            q.append(root/"wave_decisions.jsonl",dict(before=q.boundary(gui),unix=time.time(),task_ids=todo))
            with patch.object(gui,"SCRIPT",SELF): gui.wave(root,c,[by[t] for t in todo],client)
            hist,index=q.reindex(root,c)
            for tid in todo: validate_attempt(q,root,hist[tid][-1])
        require(set(c["schedule"][:limit])<=set(index["finished_task_ids"]),"Canonical batch unresolved")
        for tid in c["schedule"][:limit]:
            for attempt in hist[tid]: validate_attempt(q,root,attempt)
        released=q.boundary(gui)
        paired.write_checkpoint(q,root,sub,limit,hist,released)
        if limit==4:
            outcome=gate_report(q,root,c,hist)
            if gate.exists(): require(outcome==read(gate),"Sealed gate outcomes changed")
            else: q.save(gate,outcome)
            if not outcome["passed"]:
                stopped = structured.partial(q,gui,root,c,"four_task_gate")
                stopped["gate_sha256"] = sha(gate)
                stopped["checkpoint_sha256"] = sha(root/"checkpoint_04.json")
                q.save(root/"partial_report.json",stopped)
                return stopped
    parts={}
    for name,ids in (("original",c["task_ids"][:10]),("added",c["task_ids"][10:])):
        sub=dict(index,task_ids=ids,finished_task_ids=ids,attempts=[a for a in index["attempts"] if a["task_id"] in ids])
        parts[name]=q.build_report(root,dict(c,task_ids=ids),sub,released)
    result=paired.combined(q,c,index,parts,released)
    result["gate_sha256"]=sha(gate)
    result["checkpoints_sha256"]={str(n):sha(root/f"checkpoint_{n:02d}.json") for n in (4,12,20)}
    result["decision_diagnostics"]=structured.diagnostics(q,root,index)
    q.save(root/"report.json",result)
    return result


def main():
    require(os.environ.get("R7AV2_ROOT")==str(ROOT) and SELF==CODE/SCRIPT,"Unregistered baseline checkout")
    with patch.dict(os.environ,{"PROBE6C_ROOT":str(ROOT)}), patch.multiple(
            structured,BASE=BASE,ROOT=ROOT,CODE=CODE,SELF=SELF,SCRIPT=SCRIPT,GROUPS=GROUPS,
            MAN=CODE/"manifests/osworld_v1/test_manifest.json",initialize=initialize,
            configuration=configuration,check_wire=check_wire,run_group=run_group,counts=metrics.counts):
        return structured.main()


if __name__=="__main__":
    raise SystemExit(main())
