"""Offline synthetic receipts only. No generated scores from these tests are experiment results."""
import json
import hashlib
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import pytest

import full_mas_table as report
import osworld_test_metrics as metrics


def save(path,obj):
    path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text(json.dumps(obj))


def journal(path,rows):
    path.write_text("".join(json.dumps(x)+"\n" for x in rows))


def headers(i,p=8110):
    return {"event":"start","call_id":str(i),"task_id":"t","port":p,"streaming":False}


def response(i,result,usage,**extra):
    return dict(event="end",call_id=str(i),result=result,usage=usage,
                usage_issue=None if len(usage)==2 else "incomplete_usage",elapsed_seconds=.1,**extra)


def test_usage_bounds_partial_usage_and_proven_interrupt(tmp_path):
    path=tmp_path/"http"
    journal(path,[headers(1),response(1,"returned",{"prompt_tokens":8,"completion_tokens":4}),
                  headers(2),response(2,"returned",{"prompt_tokens":6}),
                  headers(3),response(3,"send_error",{},error_type="WallStop"),headers(4),
                  headers(5,8112),response(5,"send_error",{},error_type="ConnectionError")])
    raw=report.tally_http(path,"t")
    a,b=(report.token_summary(raw[p]) for p in report.PORTS)
    assert a["calls"]==4 and a["interrupted_requests_count"]==1 and a["unfinished"]==1
    assert a["prompt_tokens"]==dict(observed_lower_bound=14,exact_total=None,requests_missing_field=2,
                                    normal_return_mean=8,mean_imputed_total=30)
    assert a["completion_tokens"]["mean_imputed_total"]==16
    assert b["interrupted_requests_count"]==0 and b["prompt_tokens"]["mean_imputed_total"] is None
    assert report.token_summary(Counter())["completion_tokens"]["exact_total"]==0
    journal(path,[headers(1),headers(1)])
    with pytest.raises(ValueError,match="Duplicate"):
        report.tally_http(path,"t")


def generate_ab(root,g,spec,sha,commit):
    d=root/("group_"+g.lower())
    cfg=dict(group=g,run_commit=commit)
    save(d/"run_config.json",cfg)
    chosen={t["id"]:dict(status="scored",native_score=0.0) for t in spec["tasks"]}
    perf,by=report.group_outcomes(metrics,spec["tasks"],chosen)
    m=metrics.metrics(Counter())
    data=dict(group=g,status="complete",run_commit=commit,test_manifest_sha256=sha,
              run_config_sha256=report.sha(d/"run_config.json"),task_count=80,attempt_count=80,
              service_sampling={"8110":{"temperature":0}},episode_limits={"seconds":1200},
              concurrency=2,thread_profile="16",calibration_sha256="a"*64,wall_seconds=1000,
              outcomes=perf,breakdown=by,canonical_behavior=m,all_attempt_metrics=m,
              all_attempt_cost_per_verified_full={},
              task_results=[dict(id=t,native_score=0.0,outcome="zero",attempts=1) for t in chosen])
    save(d/"report.json",data)


def test_complete_80_two_ports_and_retries(tmp_path):
    # The stage runner also loads the previously deployed m2 SDK meter. These
    # expected fixture totals keep this test runnable in a standalone checkout.
    try:
        import native_http_meter as meter
    except ModuleNotFoundError:
        def summary(paths):
            n=len(paths)
            base=dict(http_calls=n,http_errors=0,unfinished_calls=0)
            return {"8110":dict(base,missing_usage_calls=0,send_errors=0,
                                observed_prompt_tokens=10*n,observed_completion_tokens=3*n),
                    "8112":dict(base,missing_usage_calls=n,send_errors=n,
                                observed_prompt_tokens=0,observed_completion_tokens=0)}
        meter=SimpleNamespace(summarize_native_http=summary)
    manifest=Path(metrics.__file__).resolve().parents[1]/"manifests/osworld_v1/test_manifest.json"
    spec=report.read(manifest)
    digest=report.sha(manifest)
    commit="c"*40
    root=tmp_path/"official_test"
    for g in ("A","B"):
        generate_ab(root,g,spec,digest,commit)
    d=root/"full_mas"
    save(d/"run_config.json",dict(run_commit=commit,test_manifest_sha256=digest,
         controller_commit="d"*40,service_sampling={"8110":{},"8112":{}},concurrency=2,thread_profile="16",
         episode_limits=dict(decisions=25,environment_attempts=30,seconds=1200)))
    finals=[]
    for i,t in enumerate(spec["tasks"]):
        tid=t["id"]
        numbers=range(1,4) if i==0 else [1]
        for n in numbers:
            key=f"{i}_{n}"
            f=d/"attempts"/tid/key
            score=None if i==0 else (1 if i==1 else 0)
            a=dict(attempt_id=key,task_id=tid,domain=t["domain"],test_manifest_sha256=digest,
                   run_commit=commit,attempt_number=n,logical_batch=i//10+1,native_score=score,
                   status=("scored" if score is not None else "env_unrecoverable" if n==3 else "unscored"),
                   native_result_dir="native",started_unix=i*10+n,ended_unix=i*10+n+3,
                   done_claimed=i in (0,2),budget_reason=None,decisions=1,executed_actions=1,
                   repeated_actions=0,environment_attempts=1)
            save(f/"attempt.json",a)
            if score is not None:
                (f/"native").mkdir()
                (f/"native/result.txt").write_text(str(score))
            cont=hashlib.sha256(key.encode()).hexdigest()
            journal(f/"vm_lifecycle.jsonl",[dict(event=e,container_id=cont,attempt_id=key,unix=i*10+n+j)
                                           for j,e in enumerate(("created","start","removed"))])
            ev=dict(attempt=1,decision=1,source="main_loop",action="WAIT")
            journal(f/"environment_actions.jsonl",[dict(ev,stage=s) for s in ("attempt","returned")])
            start=dict(headers(1),task_id=tid)
            journal(f/"native_http.jsonl",[start,response(1,"returned",dict(prompt_tokens=10,completion_tokens=3)),
                                          dict(start,port=8112,call_id="2"),
                                          response(2,"send_error",{},error_type="WallStop")])
            journal(f/"native_sampling.jsonl",[dict(port=p,role="test.role",model="test",temperature=0,
                        top_p=.9,max_tokens=1500,seed=0,enable_thinking=False) for p in (8110,8112)])
        finals.append(key)
        if i%10==9:
            save(d/"checkpoints"/f"batch_{i//10+1:02d}.json",dict(batch=i//10+1,
                 task_ids=spec["task_ids"][i-9:i+1],final_attempt_ids=finals[-10:]))
    def build():
        return report.build(metrics,root,manifest,meter,commit)
    full,table=build()
    assert full["attempt_count"]==82 and full["outcomes"]["env_unrecoverable"]==1
    assert full["all_attempt_behavior"]["false_done"]==1 and full["all_attempt_behavior"]["unverified_done"]==3
    assert full["interrupted_requests_count"]==82
    assert full["http"]["8110"]["prompt_tokens"]["exact_total"]==820
    assert full["http"]["8112"]["completion_tokens"]["mean_imputed_total"] is None
    assert full["vm_minutes"]==82/60 and full["wall_seconds"]==793
    assert len(full["breakdown"]["domain"])==10 and len(full["breakdown"]["macro_category"])==5
    assert full["breakdown"]["seen"]["Unseen"]["tasks"]==8
    assert len(table["paired_scores"])==80 and table["groups"]["A"]["cost_per_verified_full"]["vm_minutes"]["rate"] is None
    assert "Full MAS 用量缺失与插补" in report.markdown(table)
    first_dir=d/"attempts"/spec["tasks"][0]["id"]/"0_1"
    recovered=report.read(first_dir/"attempt.json")
    save(first_dir/"attempt.json",dict(recovered,progress_reconstructed=True,
         incomplete_progress_fields=["decisions","done_claimed","budget_reason"],done_claimed=None,
         http_dispatch_count_complete=False))
    interrupted, lower=build()
    assert interrupted["all_attempt_behavior"]["measurement_bounds"]["unverified_done"]=={
        "observed_lower_bound":2,"attempts_with_incomplete_progress":1,"exact_total":None}
    assert interrupted["http"]["8110"]["exact_calls"] is None
    assert interrupted["http"]["8110"]["prompt_tokens"]["mean_imputed_total"] is None
    assert lower["groups"]["Full MAS"]["cost_per_verified_full"]["http_calls"]["lower_bound_only"]
    early=dict(recovered)
    early.update(native_score=None,progress_reconstructed=True,incomplete_progress_fields=[],
                 http_dispatch_count_complete=True,decisions=0,done_claimed=False,environment_attempts=0,
                 executed_actions=0,repeated_actions=0)
    save(first_dir/"attempt.json",early)
    for name in ("native_http.jsonl","native_sampling.jsonl","vm_lifecycle.jsonl","environment_actions.jsonl"):
        (first_dir/name).unlink()
    empty_recovery,_=build()
    assert empty_recovery["http"]["8110"]["exact_calls"]==81
    # Incomplete B and any missing MAS checkpoint must prevent a formal report.
    p=root/"group_b/report.json"
    saved=report.read(p)
    save(p,dict(saved,task_count=10))
    with pytest.raises(ValueError,match="complete frozen"):
        build()
    save(p,saved)
    (d/"checkpoints/batch_08.json").unlink()
    with pytest.raises(FileNotFoundError):
        build()
