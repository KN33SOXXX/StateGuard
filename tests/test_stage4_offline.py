from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import stage4_offline as cli
from stage4_offline_collect import record_config, terminal
from stage4_offline_export import checked_steps, cost, example_from_step, export_run, source_operations, target_from_code
from stage4_offline_native import Allowance, Recorder, append, gui_environment
from stateguard.dagger.contracts import Snapshot, canonical
from stateguard.dagger.policy import student_messages


def subset(destination, records):
    cli.write(destination, {"split":"train", "task_ids":[r["id"] for r in records],
                            "task_count":len(records),"tasks":records})


def pixels(color, size=(1920,1080)):
    buffer = io.BytesIO()
    Image.new("RGB",size,color).save(buffer, format="PNG")
    return buffer.getvalue()


def test_uses_frozen_training_rows_and_rejects_relabelled_or_modified_tasks(tmp_path):
    training = cli.train_rows(cli.OFFICIAL_TRAIN)
    assert [len(training[n:n+10]) for n in range(0,len(training),10)] == [10,10,10,10,10,4]
    path = tmp_path/"train.json"
    subset(path,[training[12],training[2]])
    assert cli.train_rows(path) == [training[12],training[2]]
    for invalid in ([training[0],training[0]], [dict(training[0],instruction="different")],
                    [dict(training[0],split="test")], [dict(training[0],id="00000000-0000-0000-0000-000000000000")]):
        subset(path,invalid)
        with pytest.raises(ValueError):
            cli.train_rows(path)


@pytest.mark.parametrize("code,operations,reason", [
    ("pyautogui.click(11, 19)", ["click"], None),
    ("pyautogui.write('open_app')", ["type"], None),
    ("pyautogui.hotkey('alt','f2')", ["open_app"], "native_tool_or_mixed_batch"),
    ("pyautogui.click(11, 19)", ["click","cli_run"], "native_tool_or_mixed_batch"),
    ("pyautogui.write('find . -type f -exec chmod +x {} +')", ["type"], "shell_command_typed_via_gui"),
    ("import subprocess\npyautogui.click(3, 4)", [], "outside_student_action_schema"),
    ("pyautogui.click(3000,4)", [], "outside_student_action_schema"),
    ("WAIT", [], None), ("DONE", [], None), ("FAIL", [], None),
])
def test_lossless_gui_schema_and_native_provenance(code, operations, reason):
    decision, actual = target_from_code(code,operations)
    assert actual==reason and (decision is None)==bool(reason)


def test_only_look_at_actual_native_operations():
    response="Thought: open_app would be convenient\nAction: click(start_box='(3,4)')\n\ncli_run(...)"
    assert source_operations(response)==["click","cli_run"]
    assert source_operations("Thought: private reasoning") == []


def test_gui_only_native_has_no_office_upload_script_or_private_file_capability():
    calls=[]
    controller=SimpleNamespace(get_screenshot=lambda:b"image",get_accessibility_tree=lambda:"menu",
                               run_python_script=lambda *_:pytest.fail("Office library pre-upload"),
                               get_file=lambda *_:pytest.fail("guest file read"))
    env=SimpleNamespace(controller=controller,step=lambda code:calls.append(code),vm_ip="private")
    public=gui_environment(env)
    assert public._get_obs()=={"screenshot":b"image","accessibility_tree":"menu","terminal":None}
    assert not hasattr(public,"vm_ip") and not hasattr(public,"run_python_script")
    assert not hasattr(public.controller,"get_file") and not hasattr(public.controller,"run_python_script")
    public.step("WAIT")
    assert calls==["WAIT"]


def test_cross_worker_teacher_allowance_survives_reopening(tmp_path):
    quota=Allowance(tmp_path)
    quota.initialize()
    with ThreadPoolExecutor(max_workers=5) as pool:
        granted=list(pool.map(lambda i: Allowance(tmp_path).reserve(str(i),str(i),4),range(12)))
    assert granted.count(True)==4 and quota.used()==4
    assert not Allowance(tmp_path).reserve("retry", "different",4)


def test_exported_snapshot_is_public_pre_action_frame_and_history(tmp_path):
    task=cli.train_rows(cli.OFFICIAL_TRAIN)[0]
    budget=SimpleNamespace(collecting=True,outer=True,attempts=1,decisions=1)
    recorder=Recorder(tmp_path,task,True,budget)
    pre,post=pixels("red"),pixels("blue")
    env=SimpleNamespace(_get_obs=lambda: {"screenshot":pre, "accessibility_tree":"Current menu", "score":1})
    def execute(env,code):
        return ({"screenshot":post},0,False,{"teacher_reasoning":"private"})
    wrapped=recorder.wrap_env(execute)
    wrapped(env,"pyautogui.click(20, 50)")
    first,=cli.jsonl(tmp_path/"offline_steps.jsonl")
    example,reason=example_from_step(first,task,tmp_path)
    assert reason is None
    data=example["student_input"]
    assert data["observation"]["image_sha256"] == hashlib.sha256(pre).hexdigest()
    assert data["actual_history"] == [] and data["student_memory"] == {}
    messages=student_messages(Snapshot(canonical(data)))
    actual=example["student_messages"]
    assert actual[0]==messages[0] and actual[-1]["content"][-1]["text"]==messages[-1]["content"]
    assert actual[-1]["content"][0]=={"type":"image","image":data["observation"]["image"]}
    assert not {"teacher_reasoning","score","target"} & data.keys()
    assert example["loss_mask"]==dict(prompt=0,image=0,history=0,student_candidate=0,teacher_action=1)
    budget.attempts=2
    recorder.operations=["open_app"]
    with pytest.raises(ValueError,match="non-student"):
        recorder.wrap_env(lambda *_:pytest.fail("script reached guest"))(env,"pyautogui.click(3,4)")
    assert list(cli.jsonl(tmp_path/"offline_steps.jsonl"))[-1]["status"]=="gui_rejected"
    budget.attempts=3
    recorder.operations=[]
    wrapped(env,"pyautogui.press('enter')")
    later=list(cli.jsonl(tmp_path/"offline_steps.jsonl"))[-1]
    assert len(later["student_input"]["actual_history"])==1
    assert later["student_input"]["actual_history"][0]["after_ref"]==hashlib.sha256(post).hexdigest()
    assert recorder.snapshot({"screenshot":pixels("red",(1280,720))},[]) is None
    Path(data["observation"]["image"]).write_bytes(post)
    with pytest.raises(ValueError,match="Observation bytes"):
        example_from_step(first,task,tmp_path)


def test_mismatched_physical_trace_is_rejected(tmp_path):
    append(tmp_path/"environment_actions.jsonl", dict(stage="returned",attempt=1,action="WAIT"))
    append(tmp_path/"offline_steps.jsonl",dict(environment_attempt=1,source="main_loop",action="DONE",status="returned"))
    with pytest.raises(ValueError,match="differs from executed"):
        list(checked_steps(tmp_path))


def make_attempt(run, task, cfg, attempt_number, score, calls):
    aid=f"{task['id'].split('-')[0]}-{attempt_number}"
    directory=run/"attempts"/task["id"]/aid
    directory.mkdir(parents=True)
    cli.write(directory/"attempt.json",dict(task_id=task["id"],attempt_id=aid,attempt_number=attempt_number,
              status="unscored" if score is None else "scored", native_score=score, run_commit=cfg["run_commit"],
              manifest_sha256=cfg["manifest_sha256"],native_policy_started=True,http_dispatch_count_complete=True,
              native_result_dir="native_result"))
    if score is not None:
        (directory/"native_result").mkdir()
        (directory/"native_result"/"result.txt").write_text(str(score))
    receipts=directory/"native_http.jsonl"
    receipts.touch()
    for i in range(calls):
        append(receipts,dict(event="start",port=8112,call_id=i,task_id=task["id"]))
        append(receipts,dict(event="end",call_id=i,result="returned",usage=dict(prompt_tokens=20,completion_tokens=5)))
    recorder=Recorder(directory,task,False,SimpleNamespace(decisions=1))
    frame=recorder.snapshot({"screenshot":pixels("green"),"accessibility_tree":"visible control"},[])
    for index,code,ops in [(1,"pyautogui.click(7,8)",["click"]),(2,"pyautogui.press('enter')",["open_app"])]:
        recorder.record(str(index),frame,code,"main_loop","returned",index,ops)
        append(directory/"environment_actions.jsonl",dict(stage="returned",attempt=index,decision=1,action=code))
    return directory


def test_full_score_selection_costs_including_retries_and_uncertain_dispatch(tmp_path):
    tasks=cli.train_rows(cli.OFFICIAL_TRAIN)[:3]
    run=tmp_path/"run"
    run.mkdir()
    manifest=tmp_path/"subset.json"
    subset(manifest,tasks)
    cfg=dict(run_commit="a"*40,manifest_sha256=cli.digest(manifest),gui_only=False)
    record_config(run,manifest,cfg)
    record_config(run,manifest,cfg)
    with pytest.raises(ValueError,match="resume"):
        record_config(run,manifest,dict(cfg,gui_only=True))
    make_attempt(run,tasks[0],cfg,1,None,1)
    make_attempt(run,tasks[0],cfg,2,1,1)
    make_attempt(run,tasks[1],cfg,1,0.5,1)
    last=make_attempt(run,tasks[2],cfg,1,1,1)
    def export(name, *args):
        opts=cli.args_parser().parse_args(["export","--run",str(run),"--output",str(tmp_path/name),*args])
        return export_run(opts)
    summary=export("full")
    assert summary["retained_samples"]==2 and summary["action_distribution"]=={"click":2}
    assert summary["disposition"]=={"earlier_unscored_attempt":2, "retained":2, "score_excluded":2,"native_tool_or_mixed_batch":2}
    assert summary["all_collected_http"]["8112"]["prompt_tokens"]["exact_total"]==80
    limited=export("cap","--scores","partial","full","--max-teacher-http","2")
    assert limited["retained_samples"]==1 and limited["prefix_http"]["8112"]["calls"]==2
    assert limited["disposition"]["teacher_http_prefix_cutoff"]==4
    assert export("samples","--scores","full","partial","--max-samples","1")["retained_samples"]==1
    row=cli.read(last/"attempt.json")
    row["http_dispatch_count_complete"]=False
    cli.write(last/"attempt.json",row)
    uncertain=export("unknown","--max-teacher-http","100")
    assert uncertain["all_collected_http"]["8112"]["exact_calls"] is None
    assert uncertain["prefix_http"]["8112"]["exact_calls"]==3
    assert uncertain["retained_samples"]==1
    assert not terminal([(dict(status="unscored"),last)]) and terminal([(dict(status="scored"),last)])
    assert cost(last,tasks[2]["id"])["8112"]["attempts_with_incomplete_dispatch"]==1


def test_native_planner_terminal_uses_pre_predict_and_drops_ambiguous_internal_step(tmp_path):
    task=cli.train_rows(cli.OFFICIAL_TRAIN)[0]
    pre,after=pixels("purple"),pixels("grey")
    budget=SimpleNamespace(decisions=1,attempts=0,outer=False,collecting=True)
    env=SimpleNamespace(controller=SimpleNamespace(get_accessibility_tree=lambda:{"AT_SPI":"visible status"}))
    recorder=Recorder(tmp_path,task,False,budget)

    class NativePlanner:
        all_done_after_step=True
        def predict(self,instruction,obs,env,*,internal=False):
            if internal:
                budget.attempts+=1
            obs["screenshot"]=after
            return "private planner reasoning", []

    agent=recorder.agent(NativePlanner)()
    agent.predict(task["instruction"],{"screenshot":pre},env)
    budget.decisions=2
    agent.predict(task["instruction"],{"screenshot":pre},env,internal=True)
    terminal,ambiguous=checked_steps(tmp_path)
    example,reason=example_from_step(terminal,task,tmp_path)
    assert reason is None and example["target"]=={"mode":"FINISH","actions":[]}
    assert example["student_input"]["observation"]["controls"]=="visible status"
    assert example["student_input"]["observation"]["image_sha256"]==hashlib.sha256(pre).hexdigest()
    assert example_from_step(ambiguous,task,tmp_path)==(None,"execution_ambiguous_after_internal_action")


def test_historical_wait_labels_join_native_decision_and_keep_terminal(tmp_path):
    task=cli.train_rows(cli.OFFICIAL_TRAIN)[0]
    manifest=tmp_path/"subset.json"
    subset(manifest,[task])
    run=tmp_path/"run"
    run.mkdir()
    cfg=dict(run_commit="a"*40,manifest_sha256=cli.digest(manifest),gui_only=False)
    record_config(run,manifest,cfg)
    directory=make_attempt(run,task,cfg,1,1,0)
    trace=directory/"offline_steps.jsonl"
    origin=next(iter(cli.jsonl(trace)))
    existing=origin["student_input"]
    blank=dict(existing,observation=dict(existing["observation"],controls="tag\ttext\tstate\n"))
    visible_clock=dict(existing,observation=dict(existing["observation"],
                      controls="tag\ttext\tstate\nlabel\tDec 7, 10:22\t-"))
    trajectory=directory/"native_result/traj.jsonl"
    unchanged=trace.read_bytes()
    cases=[
        (3,existing,"<Impossible>"),
        (4,blank,"DONE rejected by ledger; deferring to next turn for replan."),
        (5,visible_clock,"Thought: wait for the window\nAction: wait()"),
        (6,blank,"Action: wait()"),
        (7,blank,None),
    ]
    for i,inp,response in cases:
        step=dict(origin,step_id=f"wait-{i}",environment_attempt=i,decision=i,action="WAIT",
                  source_operations=[],student_input=inp,snapshot_id=Snapshot(canonical(inp)).id)
        step.pop("recovery_wait",None)  # The original 4C schema has no such field.
        append(trace,step)
        append(directory/"environment_actions.jsonl",dict(stage="returned",attempt=i,action="WAIT"))
        if response:
            append(trajectory,dict(step_num=i,action="WAIT",response=response))
    append(trace,dict(origin,step_id="terminal",environment_attempt=None,decision=8,action="DONE",source="planner_done"))
    before=trace.read_bytes()
    assert before.startswith(unchanged)
    out=tmp_path/"clean"
    report=export_run(cli.args_parser().parse_args(["export","--run",str(run),"--output",str(out),"--scores","full"]))
    assert trace.read_bytes()==before
    assert report["retained_modes"]==dict(ACT=1,PROBE=1,FINISH=1,ABSTAIN=0)
    assert report["retained_probe_with_nonempty_controls"]==0
    assert report["rejected_label_counts"]=={
        "recovery_wait_excluded":2,"probe_with_nonempty_controls_excluded":1,"probe_origin_unverified":1,
    }
    rejections=list(cli.jsonl(out/"rejected_samples.jsonl"))
    assert [r["native_traj_line"] for r in rejections]==[1,2,3,None]
    assert all(set(r)=={"task_id","attempt_id","step_id","decision","reason","native_traj_line"} for r in rejections)
    assert set(r["example_id"] for r in cli.jsonl(out/"examples.jsonl"))=={origin["step_id"],"wait-6","terminal"}


def test_separately_declared_training_universe_is_frozen_and_cannot_include_test(tmp_path):
    task=cli.train_rows(cli.OFFICIAL_TRAIN)[0]
    uid="00000000-0000-0000-0000-000000000100"
    task=dict(task,id=uid,task_id=uid,task_path=f"evaluation_examples/examples/{task['domain']}/{uid}.json")
    manifest=tmp_path/"named.json"
    universe=tmp_path/"universe.json"
    subset(universe,[task])
    subset(manifest,[task])
    with pytest.raises(ValueError):
        cli.train_rows(manifest)
    assert cli.train_rows(manifest,universe)==[task]
    run=tmp_path/"run"
    run.mkdir()
    cfg={"manifest_sha256":cli.digest(manifest),"training_universe_sha256":cli.digest(universe)}
    record_config(run,manifest,cfg,universe)
    assert cli.registered_rows(run,cfg)==[task]
    heldout_id=cli.read(cli.OFFICIAL_TRAIN.with_name("test_manifest.json"))["task_ids"][0]
    subset(universe,[dict(task,id=heldout_id,task_id=heldout_id)])
    with pytest.raises(ValueError,match="held-out"):
        cli.train_rows(manifest,universe)
    subset(universe,[dict(task,task_sha256="missing")])
    with pytest.raises(ValueError,match="hash or path"):
        cli.train_rows(manifest,universe)
    assert cli.registered_rows(run,cfg)==[task]
