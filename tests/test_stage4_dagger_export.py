import json
import pytest

from scripts.stage4_supervision import export
from stateguard.dagger.contracts import Scope, Snapshot, canonical
from stateguard.dagger.data import Aggregate, export_record
from stateguard.dagger.teacher import TeacherLabel, usable_label
from tests.test_dagger import Env


def record(root, decision, mode, controls, **label_fields):
    from dataclasses import replace
    obs=replace(Env(root/"frames").observe(), controls=controls)
    snap=Snapshot.build(task_id="t",domain="os",instruction="Open target",
                        observation=obs,scope=Scope("rollout_a"),memory={},history=[],
                        progress_alert=None,round_id=0,student_version="S0",split="train")
    action={"mode":mode,"actions":[{"op":"wait","seconds":1}] if mode=="ACT" else []}
    label=TeacherLabel(snap.id,"expert_labeled",action,[obs.image_sha256],alignment="supported_by_student_input",**label_fields)
    return dict(task_id="t",attempt_id="a",source="dagger",decision_id="rollout_a:"+str(decision),round_id=0,
                snapshot_id=snap.id,student_input=snap.data(),teacher_query={"queried":True},teacher_target=label.to_dict(),
                stratum="normal",execution=[],student_proposal={"valid_schema":True,"decision":action},takeover_reason=None)


def test_probe_filter_and_rejection_receipts_survive_reopen(tmp_path):
    train={"train":["t"]}
    output=tmp_path/"aggregate"
    agg=Aggregate(output,train)
    rows=[record(tmp_path,0,"PROBE","button\ttarget",recovery_wait=True),
          record(tmp_path,1,"PROBE","button\ttarget",recovery_wait=False),
          record(tmp_path,2,"PROBE",""),
          record(tmp_path,3,"PROBE","tag\ttext\n",recovery_wait=False),
          record(tmp_path,4,"ACT","button\ttarget",recovery_wait=True)]
    expected=["recovery_wait_excluded","probe_with_nonempty_controls_excluded","probe_origin_unverified"]
    for i,row in enumerate(rows):
        assert agg.add(row)==((False,expected[i]) if i<3 else (True,None))
    reopened=Aggregate(output,train)
    assert reopened.action_distribution()["retained_modes"]=={"ACT":1,"PROBE":1,"FINISH":0,"ABSTAIN":0}
    assert reopened.action_distribution()["retained_probe_with_nonempty_controls"]==0
    assert reopened.action_distribution()["rejected_label_counts"]==dict.fromkeys(expected,1)
    assert reopened.add(rows[0])==(False,expected[0])
    receipts=[json.loads(line) for line in (output/"rejected_samples.jsonl").read_text().splitlines()]
    assert [x["reason"] for x in receipts]==expected
    assert all(set(x)=={"decision_id","snapshot_id","task_id","reason"} for x in receipts)
    # A legacy aggregate cannot reintroduce a disallowed example on replay.
    old=list(reopened.examples.values())[0]
    del old["recovery_wait"]
    (output/"examples.jsonl").write_text(canonical(old)+"\n")
    with pytest.raises(ValueError,match="probe_origin_unverified"):
        Aggregate(output,train)


@pytest.mark.parametrize("response,observation_requested,controls,expected",[
    ("<Impossible>",False,"","recovery_wait_excluded"),
    ("DONE rejected by ledger; deferring to next turn for replan.",False,"button\tVisible","recovery_wait_excluded"),
    ("Action: wait()",False,"tag\ttext",None),
    (None,True,"",None),
    (None,True,"button\tVisible","probe_with_nonempty_controls_excluded"),
    ("unknown",False,"","probe_origin_unverified"),
])
def test_official_legacy_export_reads_same_snapshot_teacher_proof(tmp_path,response,observation_requested,controls,expected):
    row=record(tmp_path,0,"PROBE",controls)
    del row["teacher_target"]["recovery_wait"]
    p=tmp_path/"attempts/t/a/rollout_a/teacher/labels"/row["snapshot_id"]
    p.mkdir(parents=True)
    receipt=dict(label=row["teacher_target"],snapshot_id=row["snapshot_id"])
    if observation_requested:
        receipt["observation_request"]="Teacher requested a future transition; emit a public probe instead"
    else:
        receipt.update(response=response,codes=["WAIT"])
    (p/"label.json").write_text(json.dumps(receipt))
    (tmp_path/"export_input.jsonl").write_text(json.dumps(row)+"\n")
    manifest=tmp_path/"manifest.json"
    manifest.write_text(json.dumps(dict(task_ids=["t"],tasks=[dict(id="t",split="train")],split="train")))
    stats=export(tmp_path/"export_input.jsonl",manifest,tmp_path/"out")
    assert stats["total_examples"]==int(expected is None)
    assert stats["rejected_label_counts"]==({} if expected is None else {expected:1})
    assert stats["retained_probe_with_nonempty_controls"]==0
    if expected:
        assert json.loads((tmp_path/"out/rejected_samples.jsonl").read_text())["reason"]==expected
    receipt["snapshot_id"]="wrong"
    (p/"label.json").write_text(json.dumps(receipt))
    with pytest.raises(ValueError,match="receipt differs"):
        export(tmp_path/"export_input.jsonl",manifest,tmp_path/"changed")


def test_only_independently_scored_same_decision_teacher_finish_can_train(tmp_path):
    row=record(tmp_path,0,"FINISH","button\tDone",completion_supported=True)
    row.update(stratum="terminal_claim",outcome_for_audit_only=dict(status="native_scored",task_success=True,native_score=1))
    snap=Snapshot(canonical(row["student_input"]))
    target=TeacherLabel(**row["teacher_target"])
    assert not usable_label(snap,target)[0]
    example,reason=export_record(row)
    assert reason is None and example["target"]==target.action
    assert "outcome_for_audit_only" not in example and "native_score" not in canonical(example)
    for change in (dict(outcome_for_audit_only=dict(status="finish_claim_unverified",task_success=None,native_score=None),
                         native_score=1,task_success=True),
                   dict(outcome_for_audit_only=dict(status="native_scored",task_success=True,native_score=True)),
                   dict(student_proposal={"valid_schema":True,"decision":{"mode":"PROBE","actions":[]}}),
                   dict(execution=[{}]),dict(takeover_reason="teacher"),dict(stratum="normal")):
        assert export_record(dict(row,**change))==(None,"terminal_label_requires_public_acceptance_contract")
    for change in (dict(uses_additional_observation=True),dict(snapshot_id="stale"),dict(evidence_refs=["hidden"])):
        assert export_record(dict(row,teacher_target=dict(row["teacher_target"],**change)))[0] is None
    row["teacher_target"]["action"]={"mode":"ABSTAIN","actions":[]}
    assert export_record(row)==(None,"terminal_label_requires_public_acceptance_contract")
