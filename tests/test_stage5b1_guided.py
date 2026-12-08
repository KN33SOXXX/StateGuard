import ast
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from types import ModuleType, SimpleNamespace

import pytest

from integrations.structagent.dagger import FusionTeacherBackend, TeacherMeter
from stateguard.dagger.collector import Collector, Limits
from stateguard.dagger.contracts import Observation, Progress
from stateguard.dagger.data import export_record
from stateguard.dagger.stagnation import Controller, DetectorConfig
from stateguard.dagger.teacher import QueryPolicy, TeacherLabel, TeacherOracle
from tests.test_dagger import CLICK, TASK, Env, Student


def passive():
    return Controller(DetectorConfig("off"))


class Frames(Env):
    def check_progress(self, action, before, after, receipt):
        return Progress('progress_unknown', (before.image_sha256, after.image_sha256))

    def observe(self):
        self.seq += 1
        image = self.path / f"{self.seq}.png"
        image.parent.mkdir(exist_ok=True, parents=True)
        pixels = f"mock observation {self.seq}".encode()
        image.write_bytes(pixels)
        return Observation(self.seq, str(image), hashlib.sha256(pixels).hexdigest(), "button\tOK\tenabled")


class Expert:
    def __init__(self, action, *, recovery_wait=None):
        self.action, self.recovery_wait = action, recovery_wait

    def label(self, snapshot):
        return TeacherLabel(snapshot.id, "expert_labeled", self.action, list(snapshot.evidence_refs()),
                            alignment="supported_by_student_input", recovery_wait=self.recovery_wait)


def test_depth_cap_spreads_ordinary_coverage_and_keeps_late_events_available(tmp_path):
    from tests.test_dagger_pipeline import snapshot

    snap = snapshot(tmp_path)
    ok = dict(valid_schema=True, decision=dict(mode="ACT", actions=[CLICK]))
    policy = QueryPolicy(early_step_query_cap=3)
    asked = []
    for i in range(20):
        # Step seven is a new high-priority schema failure between two coverage opportunities.
        proposal = dict(valid_schema=False) if i == 7 else ok
        decision = policy.choose(snap, proposal, 6-len(asked), decision_index=i, queries_used=len(asked))
        if i in (3,4):
            assert decision["reason"] == "early_step_query_cap"
        if decision["queried"]:
            asked.append(i)
    assert asked == [0,1,2,5,7,10]
    assert not policy.choose(snap, dict(valid_schema=False), 3, decision_index=4, queries_used=3)["queried"]
    assert QueryPolicy().choose(snap, ok, 1)["queried"]


def test_guided_burst_charges_only_dispatched_prefix_and_exports_pre_action_state(tmp_path):
    action = dict(mode="ACT", actions=[dict(op="click", x=x, y=4) for x in (1,2,3,4)])
    indices = []
    class CountingOracle(TeacherOracle):
        def label_at_step(self, snapshot, decision_index):
            indices.append(decision_index)
            return super().label_at_step(snapshot, decision_index)

    env = Frames(tmp_path/"images")
    path = tmp_path/"episode"
    student = Student()
    collector = Collector(student, env, passive(), Limits(7,25,6,60,takeover_events=6,takeover_actions=6),
                          path, mode="train", teacher=CountingOracle(Expert(action),mode="train"),
                          query_policy=QueryPolicy(early_step_query_cap=3), max_takeover_actions_per_episode=6)
    records, result = collector.run(TASK, episode_id="guided")
    assert indices == [0,1,2,5]
    assert result["cost"]["takeover_events"] == 2 and result["cost"]["takeover_actions"] == 6
    assert env.actions == action["actions"] + action["actions"][:2] + [CLICK]*5
    atomic = [a for row in records for a in row["execution"]]
    assert [a["executed_by"] for a in atomic] == ["teacher_takeover"]*6 + ["student"]*5
    dispatches = [json.loads(s) for s in (path/"takeover_dispatches.jsonl").read_text().splitlines()]
    assert len(dispatches) == 6
    assert [(r["before_ref"],r["intended_action"]) for r in dispatches] == [
        (r["before_ref"],r["executed_action"]) for r in atomic[:6]]
    for i in (0,1):
        row = records[i]
        example, reason = export_record(row)
        assert reason is None and example["student_input"] == student.inputs[i]
        assert example["target"] == action and row["student_proposal"]["decision"]["actions"] == [CLICK]
        before = example["student_input"]["observation"]["image_sha256"]
        assert before == row["execution"][0]["before_ref"] and before != row["execution"][-1]["after_ref"]
        assert "teacher_target" not in example["student_input"] and "post_action_signal" not in example["student_input"]
    assert all(event["executed_by"]=="teacher_takeover" for event in student.inputs[2]["actual_history"])


@pytest.mark.parametrize("early_stop", [False, True])
def test_guided_burst_shares_five_action_cap_and_no_effect_guard(tmp_path, early_stop):
    class PublicProgress(Frames):
        def check_progress(self, action, before, after, receipt):
            state = "no_effect_supported" if early_stop else "progress_unknown"
            return Progress(state, (before.image_sha256, after.image_sha256))

    env = PublicProgress(tmp_path / "images")
    actions = [dict(CLICK, x=i) for i in range(9)]
    teacher = TeacherOracle(Expert(dict(mode="ACT", actions=actions)), mode="train")
    runner = Collector(Student(), env, passive(), Limits(1, 20, 1, 30, takeover_events=6, takeover_actions=6),
                       tmp_path / "run", mode="train", teacher=teacher, max_takeover_actions_per_episode=6)
    (row,), result = runner.run(TASK, episode_id="bounded")
    assert env.actions == actions[:2 if early_stop else 5]
    assert result["cost"]["takeover_actions"] == len(env.actions)
    assert row["burst_truncated_count"] == 4
    assert row["cancelled_remaining_operations"] == (3 if early_stop else 0)
    assert row["burst_interrupted_reason"] == ("consecutive_no_effect" if early_stop else None)
    assert export_record(row)[0]["target"]["actions"] == actions


@pytest.mark.parametrize("mode,recovery", [("PROBE",True),("FINISH",None),("ABSTAIN",None),("ACT",True)])
def test_non_executable_or_recovery_labels_never_take_over(tmp_path, mode, recovery):
    target = dict(mode=mode, actions=[dict(op="wait",seconds=1)] if mode=="ACT" else [])
    env = Frames(tmp_path/"imgs")
    collector = Collector(Student(), env, passive(), Limits(1,3,1,60,takeover_events=6,takeover_actions=6),
                          tmp_path/"episode", mode="train", teacher=TeacherOracle(Expert(target,recovery_wait=recovery),mode="train"),
                          max_takeover_actions_per_episode=6)
    rows, result = collector.run(TASK,episode_id="ep")
    assert env.actions == [CLICK] and rows[0]["execution"][0]["executed_by"] == "student"
    assert result["cost"]["takeover_actions"] == 0


@pytest.mark.parametrize("mode", ["eval","calibration"])
def test_independent_collectors_reject_takeover_even_without_teacher(tmp_path,mode):
    with pytest.raises(ValueError,match="Independent inference"):
        Collector(Student(),Frames(tmp_path/"imgs"),passive(),Limits(1,1,0,10,takeover_events=6,takeover_actions=6),
                  tmp_path/"episode",mode=mode)


@pytest.mark.parametrize("score", [-1,None,0,0.25,1])
def test_native_training_end_score_is_only_obtained_after_rollout(tmp_path,score):
    calls = []
    class Scored(Frames):
        def final_audit(self):
            calls.append(self.actions.copy())
            return dict(status="native_scored", native_score=score, task_success=score==1)
    rows, result = Collector(Student(),Scored(tmp_path/"imgs"),passive(),Limits(1,1,0,10),
                             tmp_path/"episode",mode="train",score_training_at_end=True).run(TASK,episode_id="ep")
    assert calls == [[CLICK]]
    assert result["native_score"] == (None if score in (None,-1) else score)
    assert "native_score" not in rows[0]["student_input"]


@pytest.mark.parametrize("gate,native_score,expected", [("pass",1,True),("pass",0,False),("reject",1,False),("limit",1,False)])
def test_frozen_native_planner_done_gate_to_snapshot_label_to_export(monkeypatch,tmp_path,gate,native_score,expected):
    """Use the real native terminal dispatch; replace external auditor/model/VM I/O."""
    source = Path(__file__).resolve().parents[1]/"integrations/structagent/overlay/mm_agents/structagent/loop.py"
    tree = ast.parse(source.read_text())
    cls = next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=="StructAgent")
    method = next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=="_pa_advance_or_finish")
    ns = dict(os=os, logger=None)
    exec(compile(ast.Module(body=[method],type_ignores=[]),str(source),"exec"),ns)
    progressive = ModuleType("mm_agents.structagent.core.final_audit.progressive")
    checked = []
    def completion_gate(agent,env,obs,step,accepted,reason):
        checked.append((step,obs["screenshot"]))
        if gate == "limit":
            raise RuntimeError("Teacher HTTP limit or deadline reached")
        return gate=="pass", False, "insufficient evidence" if gate=="reject" else None
    progressive.completion_gate=completion_gate
    monkeypatch.setitem(sys.modules,progressive.__name__,progressive)
    monkeypatch.setenv("FUSION_PROGRESSIVE","1")
    module = ModuleType("mm_agents.structagent.loop")
    class MAS:
        _pa_advance_or_finish = ns["_pa_advance_or_finish"]
        def __init__(self, **kwargs):
            self._is_text_answer_task = self._is_mmina_task = False
            self.all_done_after_step = False
            self.actions = []
        def reset(self, logger):
            pass
        def _check_done_acceptance(self,env,obs,step):
            return True,None
        def _pa_call_planner(self,*args,**kwargs):
            return None,None
        def predict(self,instruction,obs,env,wall_step_idx):
            ctx = SimpleNamespace(instruction=instruction,obs=obs,env=env,step_idx=wall_step_idx)
            return self._pa_advance_or_finish(ctx,None,"DONE",False)
    module.StructAgent=MAS
    monkeypatch.setitem(sys.modules,module.__name__,module)
    monkeypatch.setattr(TeacherMeter,"installed",lambda self:nullcontext())
    class FinishStudent(Student):
        def generate(self,snap):
            return super().generate(snap) if not snap.data()["actual_history"] else dict(
                valid_schema=True,decision=dict(mode="FINISH",actions=[]))
    class Scored(Frames):
        def finish(self):
            return dict(status="native_scored",native_score=native_score,task_success=native_score==1)
    class LaterOracle(TeacherOracle):
        def remaining_queries_at_step(self,step):
            return int(step > 0)
    backend=FusionTeacherBackend(tmp_path/"labels", max_http_calls=2, deadline=time.time()+30)
    c=Collector(FinishStudent(),Scored(tmp_path/"images"),passive(),Limits(2,2,1,10),
                tmp_path/"episode",mode="train",teacher=LaterOracle(backend,mode="train"),
                query_policy=QueryPolicy(early_step_query_cap=3),score_training_at_end=True)
    recs,_=c.run(TASK,episode_id="guided")
    terminal=recs[-1]
    assert len(checked)==1 and checked[0][0]==1
    assert hashlib.sha256(checked[0][1]).hexdigest()==terminal["student_input"]["observation"]["image_sha256"]
    item, reason=export_record(terminal)
    assert (item is not None) == expected
    if expected:
        assert item["target"] == {"mode":"FINISH","actions":[]} and reason is None
        assert "native_score" not in item["student_input"]
    elif gate=="pass":
        assert reason=="terminal_label_requires_public_acceptance_contract"
