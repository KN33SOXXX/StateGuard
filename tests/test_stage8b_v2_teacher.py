"""CPU only. A rejected proposal is never executed or inserted into the public history."""
from contextlib import nullcontext
from contextvars import ContextVar
from hashlib import sha256
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

from integrations.structagent.dagger import FusionTeacherBackend
from scripts import stage8b_online as oec
from stateguard.dagger.contracts import Scope, Snapshot
from tests.test_stage7a_protocol import frozen_office
from tests.test_stage7b_online import ACT, DONE, Desktop, TASK, rows
from tests.test_stage8b_online import roll


def test_v2_teacher_rejection_reaches_next_planner_and_actor_only(frozen_office, tmp_path, monkeypatch):
    """Use the frozen compiler and snapshot labeler. Stub native model responses only."""
    active = ContextVar("test_snapshot")
    guard = SimpleNamespace(SNAPSHOT=active, gui_policy=None)
    monkeypatch.setitem(sys.modules, "stage4_collect_guard", guard)
    prompts = []
    actor = SimpleNamespace(_call_decomposer=lambda **kw: prompts.append(kw["system_prompt"]))
    monkeypatch.setattr(oec.prior, "mixed_policy", lambda cls: oec.prior.teacher_actor_prompt(actor))

    class Agent:
        def __init__(self, **kwargs):
            self.turn = 0

        def reset(self, logger):
            pass

        def _pa_call_planner(self, instruction):
            messages = [dict(role="system", content="planner"), dict(role="user", content=instruction)]
            self._planner_call_retry_parse(messages, self.turn, "progress_check")
            assert messages[0]["content"] == "planner"

        def _planner_call_retry_parse(self, messages, step_idx, mode):
            prompts.append(messages[0]["content"])

        def _pa_call_actor(self, *args):
            actor._call_decomposer(system_prompt="actor")

        def predict(self, instruction, obs, env, wall_step_idx):
            oec.no_leaks(instruction, [])
            self.turn += 1
            self._pa_call_planner(instruction)
            self._pa_call_actor(instruction, "select", obs["screenshot"], (1920, 1080))
            if self.turn == 1:
                return "Action: cli_run(command='libreoffice --headless private.odt')", ["wrapper"]
            return "", ["pyautogui.click(2, 8)"]

    mods = {key: ModuleType(key) for key in ("mm_agents.structagent.loop", "mm_agents.structagent",
            "mm_agents.structagent.perception", "mm_agents.structagent.core.actor")}
    loop = mods["mm_agents.structagent.loop"]
    loop.StructAgent, loop._linearize_obs_a11y = Agent, Mock()
    mods["mm_agents.structagent"].loop = loop
    mods["mm_agents.structagent.perception"].perceiver = SimpleNamespace(perceive=Mock())
    mods["mm_agents.structagent.core.actor"].decomposer_actor = actor
    for name, mod in mods.items():
        monkeypatch.setitem(sys.modules, name, mod)
    backend = FusionTeacherBackend(tmp_path / "teacher", max_http_calls=0, deadline=0, **oec.TEACHER)
    monkeypatch.setattr(backend.meter, "installed", nullcontext)
    desktop = Desktop(tmp_path)

    def ask():
        snap = Snapshot.build(task_id=TASK["id"], instruction=TASK["instruction"], domain=TASK["domain"],
            scope=Scope("single_episode"), observation=desktop.observe(), history=[], memory={}, progress_alert=None,
            round_id=0, student_version="Ab1", split="train")
        token = active.set(snap)
        try:
            answer = backend.label(snap)
            oec.no_leaks([snap.data(), answer.action], [])
            return answer
        finally:
            active.reset(token)

    with oec.teacher_worker(frozen_office, TASK, [], tmp_path, v2=True), guard.gui_policy(Agent):
        first, second, third = ask(), ask(), ask()
    assert first.query_cost["action_compilation"]["reason"] == "local_file_command"
    assert not first.action and second.action == third.action == dict(mode="ACT", actions=[dict(op="click", x=2, y=8)])
    assert len(oec.CLI_RULE.splitlines()) == 2 and len(prompts) == 6
    assert all(oec.CLI_RULE in p and "private.odt" not in p for p in prompts)
    assert [i for i, p in enumerate(prompts) if "[OEC_REJECTION] local_file_command" in p] == [2, 3]
    sent = rows(tmp_path / "teacher_prompt_receipts.jsonl")
    assert [(r["role"], r["snapshot_id"], r["feedback_from"]) for r in sent if r["reason"]] == [
        ("planner", second.snapshot_id, first.snapshot_id), ("actor", second.snapshot_id, first.snapshot_id)]
    assert not backend.meter.receipts


@pytest.mark.parametrize("reason", ["local_file_command", "invalid_tool_signature", "path_outside_workspace"])
def test_actor_burst_skips_planner_and_retries_without_losing_feedback(reason):
    receipts = []
    feedback = oec.TeacherFeedback(receipts.append)
    feedback.finish("rejected", dict(reason=reason, compiled=0))
    for _ in range(2):
        note = feedback.prompt("actor", "same_burst")
        assert reason in note
        with pytest.raises(ValueError):
            oec.no_leaks(dict(history=[note]), [])
    feedback.finish("same_burst", dict(reason=None, compiled=1))
    assert reason not in feedback.prompt("actor", "next")
    assert reason in feedback.prompt("planner", "next")
    feedback.finish("next", dict(reason="native_control", compiled=0))
    assert reason not in feedback.prompt("planner", "later")
    feedback.finish("later", dict(reason="PRIVATE path/content", compiled=0))
    assert "PRIVATE" not in feedback.prompt("actor", "last")


@pytest.mark.parametrize("high,step,trigger", [(False, 8, "explore"), (True, 3, "modernbert")])
def test_actual_v2_handoff_and_public_snapshots(tmp_path, monkeypatch, high, step, trigger):
    collect = oec.collection
    monkeypatch.setattr(oec, "collection", lambda *args: collect(*args, v2=True))
    records, result, choices, captures = roll(tmp_path, [ACT, DONE], high=high)
    assert [c["controller"] for c in choices] == ["student"] * (step - 1) + ["teacher"] * 2
    assert choices[step - 1]["trigger"] == trigger and result["cost"]["student_calls"] == step
    assert records[step - 1]["student_proposal"]["shadow_only"]
    assert bool(captures[0]["snapshot"]["progress_alert"]) == high
    assert all(not r["snapshot"]["progress_alert"] for r in captures[1:])
    oec.no_leaks(captures, [])
    for source in ("model", "model+rule"):
        alert = dict(trigger_source=source)
        assert oec.route(7, False, alert, v2=True) == (True, "modernbert", alert)


def test_v2_shared_transport_limits_include_failed_attempts():
    groups = [["pilot"], ["rest"]]
    def event(i, task, attempt):
        return dict(task_id=task, attempt_id=attempt, call_id=str(i), snapshot_id=str(i))
    rows = [event(i, "pilot" if i < 220 else "rest", str(i % 2)) for i in range(1800)]
    totals = oec.budgets(groups, [], rows, rows, v2=True)
    assert totals["pilot_reserved"] == 220 and totals["teacher_http_calls"] == 1800
    for bad in (rows + [event(1800, "rest", "1")], rows[:220] + [event(221, "pilot", "0")],
                rows[:2] + [event(2, "pilot", "2")]):
        with pytest.raises(ValueError):
            oec.budgets(groups, [], bad, bad, v2=True)


def test_v2_pilot_must_be_diverse_and_preserve_frozen_membership(monkeypatch):
    domains = ["os", "vs_code", "vlc", "multi_apps"] + ["multi_apps"] * 16 + ["os"] * 3 + ["vs_code", "thunderbird"]
    tasks = {str(i): dict(TASK, task_id=str(i), id=str(i), domain=d) for i, d in enumerate(domains)}
    ids = list(tasks)
    monkeypatch.setattr(oec, "V2_TASKS_SHA", sha256(("\n".join(sorted(ids)) + "\n").encode()).hexdigest())
    def enroll(order):
        plan = dict(task_ids=order, tasks=[tasks[t] for t in order], batches=[order[:4], order[4:14], order[14:]])
        return oec.enrollment(plan, tasks, ids[3:7], [], v2=True)
    assert enroll(ids) == ids
    with pytest.raises(ValueError):
        enroll(ids[3:] + ids[:3])
    tasks["other"] = dict(tasks[ids[-1]], id="other", task_id="other")
    with pytest.raises(ValueError):
        enroll(ids[:-1] + ["other"])
