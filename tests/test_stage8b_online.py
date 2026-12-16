"""CPU-only OEC tests on the actual 7B collector and native frame bindings."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from integrations.structagent.dagger import FusionTeacherBackend
from scripts import stage8b_online as oec
from stateguard.dagger import collector
from stateguard.dagger.stagnation import Controller, DetectorConfig
from stateguard.dagger.teacher import TeacherLabel, TeacherOracle, QueryPolicy
from tests.test_stage7b_online import TASK, Desktop, rows, CLICK, ACT, DONE


def roll(path, teacher_actions, high=False, student_finish=False):
    desktop = Desktop(path)
    replies = iter(teacher_actions)

    def teacher(frame):
        action = next(replies)
        if action is None:
            return TeacherLabel(frame.id)
        return TeacherLabel(frame.id, "expert_labeled", action, [frame.data()["observation"]["image_sha256"]],
                            alignment="supported_by_student_input")

    def student(frame):
        seq = frame.data()["observation"]["sequence"]
        decision = DONE if student_finish else dict(mode="ACT", actions=[dict(CLICK, x=20 * seq)])
        return dict(valid_schema=True, decision=decision)

    controller = Controller(DetectorConfig("active", .65, "test", version=oec.ACTIVE),
                            SimpleNamespace(score=lambda *args, **kwargs: 0.9 if high else .1))
    before = collector.Collector.run
    with oec.collection(desktop, SimpleNamespace(runtime_config=None), TASK, [], path):
        instance = collector.Collector(SimpleNamespace(generate=student), desktop, controller,
            collector.Limits(**oec.LIMITS), path / "episode", mode="train",
            teacher=TeacherOracle(SimpleNamespace(label=teacher), mode="train"),
            query_policy=QueryPolicy(early_step_query_cap=5),
            max_takeover_decisions_per_episode=25, score_training_at_end=True,
            verified_teacher_progress=True, verified_progress_version=2)
        records, result = instance.run(TASK, episode_id="rollout_oec")
    assert before is collector.Collector.run and desktop.closed
    return records, result, rows(path / "oec.jsonl"), rows(path / "episode/bound_capture_rows.jsonl")


def test_real_post_action_alert_bound_once_across_burst(tmp_path):
    records, result, choices, captures = roll(tmp_path, [ACT, DONE], True)
    assert [c["trigger"] for c in choices] == [None, None, "modernbert", None]
    alert = records[1]["post_action_signal"][-1]["next_alert"]
    assert alert["trigger_source"] == "model"
    assert [r["snapshot"]["progress_alert"] for r in captures] == [alert, None, None, None, None]
    assert records[2]["student_proposal"]["shadow_only"]
    assert records[-1]["student_proposal"]["shadow_skipped"]
    assert result["cost"]["student_calls"] == 3
    assert captures[-1]["event"] == "FINISH"


def test_sixth_decision_takes_over_without_alert_or_fallback(tmp_path):
    records, result, choices, captures = roll(tmp_path, [None, ACT, DONE])
    assert [c["controller"] for c in choices] == ["student"] * 5 + ["teacher"] * 3
    assert [c["trigger"] for c in choices] == [None] * 5 + ["explore", None, None]
    assert result["cost"]["student_calls"] == 6 and result["cost"]["teacher_queries"] == 3
    assert records[5]["execution"] == [] and records[5]["public_probe_ref"]
    assert all(x["executed_by"] == "teacher_takeover" for r in records[5:] for x in r["execution"])
    assert all(c["snapshot"]["progress_alert"] is None for c in captures)
    assert records[-1]["takeover_reason"] == "teacher_done"


def test_unbroken_teacher_control_beyond_previously_allowed_six(tmp_path):
    rows_, result, choices, captures = roll(tmp_path, [dict(mode="ACT", actions=[CLICK])] * 7 + [DONE])
    assert result["cost"]["takeover_decisions"] == 7 and result["cost"]["teacher_queries"] == 8
    assert len(captures) == 8 and choices[-1]["controller"] == "teacher"
    assert not any(c["snapshot"]["progress_alert"] for c in captures)


def test_completed_student_does_not_invoke_mas(tmp_path):
    _, result, choices, captures = roll(tmp_path, [], student_finish=True)
    assert result["cost"]["teacher_queries"] == 0 and not captures and len(choices) == 1


def test_real_alarm_beats_exploration_and_guards_are_not_model_alerts():
    alert = dict(trigger_source="model+rule")
    assert oec.route(5, False, alert) == (True, "modernbert", alert)
    assert oec.route(6, True, alert) == (True, None, None)
    assert not oec.route(2, False, dict(trigger_source="burst_guard"))[0]
    assert oec.route(5, False, dict(trigger_source="rule")) == (True, "explore", None)
    assert not oec.query_at(True, 0, None)["queried"]


def test_sgcd_projection_and_planner_only():
    secret = dict(op="cli_run", command="never copy this")
    traps = oec.failure_traps([(0, [CLICK, CLICK, secret, secret]), (1, [dict(op="wait")])])
    assert len(traps) == 2 and "never copy" not in str(traps) and "wait" not in str(traps)
    assert oec.failure_traps([(1, [CLICK]), (None, []), (.5, [CLICK])]) == []
    assert 1 <= len(oec.failure_traps([(0, [])])) <= 3
    with pytest.raises(ValueError):
        oec.no_leaks(dict(history=traps), traps)
    with pytest.raises(ValueError):
        oec.private_block(traps * 2)

    class Fake:
        def _pa_call_planner(self, instruction):
            return instruction

    receipt = Mock()
    with oec.planner_only(Fake, traps, receipt):
        assert all(h in Fake()._pa_call_planner("inspect") for h in traps)
    assert Fake()._pa_call_planner("inspect") == "inspect"
    assert receipt.called
    assert callable(oec.persistent_teacher(FusionTeacherBackend.label, None, TASK, traps))


def test_registration_rejects_score_leakage_and_foreign_tasks():
    tasks = {str(n): dict(TASK, id=str(n), task_id=str(n)) for n in range(4)}
    plan = dict(task_ids=list(tasks), batches=[list(tasks)], tasks=list(tasks.values()))
    assert oec.enrollment(plan, tasks, tasks, []) == list(tasks)
    with pytest.raises(ValueError):
        oec.enrollment(plan, tasks, tasks, ["1"])
    with pytest.raises(ValueError):
        oec.check_task(dict(TASK, split="test"), TASK)


def test_transport_ledger_denies_duplicates_overdraft_and_misbinding():
    def row(n):
        return dict(call_id=str(n), task_id="train", attempt_id="one", snapshot_id=str(n))
    batches = [["train"]]
    pilot = [row(i) for i in range(220)]
    assert oec.budgets(batches, [row(1)], pilot, pilot)["pilot_reserved"] == 220
    with pytest.raises(ValueError):
        oec.budgets(batches, [], pilot, pilot[:-1])
    with pytest.raises(ValueError):
        oec.budgets(batches, [], [row(1)], [dict(row(1), attempt_id="other")])
    with pytest.raises(ValueError):
        oec.budgets(batches, [], pilot + [row(220)], pilot + [row(220)])
    with pytest.raises(ValueError):
        oec.budgets(batches, [], pilot + [row(1)], pilot + [row(1)])


def test_same_task_mas_keeps_private_plan_and_rebinds_each_frame(tmp_path, monkeypatch):
    import sys
    from contextlib import nullcontext
    from types import ModuleType
    from stateguard.dagger.contracts import Snapshot, Scope

    resets = []

    class FakeTeacher:
        def __init__(self, **kwargs):
            self.turn = 0

        def reset(self, logger):
            resets.append(logger)

        def predict(self, instruction, obs, env, wall_step_idx):
            self.turn += 1
            self.all_done_after_step = self.turn == 2
            if self.turn == 1:
                self._pa_call_actor(instruction, "first", obs["screenshot"], (1920, 1080))
            return "sample", ["DONE"] if self.all_done_after_step else ["WAIT"]

        def _pa_call_actor(self, *args):
            return None

    mods = {key: ModuleType(key) for key in ("mm_agents.structagent.loop", "mm_agents.structagent",
                                             "mm_agents.structagent.perception")}
    loop = mods["mm_agents.structagent.loop"]
    loop.StructAgent = FakeTeacher
    loop._linearize_obs_a11y = Mock()
    mods["mm_agents.structagent"].loop = loop
    mods["mm_agents.structagent.perception"].perceiver = SimpleNamespace(perceive=Mock())
    for key, mod in mods.items():
        monkeypatch.setitem(sys.modules, key, mod)
    backend = FusionTeacherBackend(tmp_path / "labels", max_http_calls=0, deadline=0, **oec.TEACHER)
    monkeypatch.setattr(backend.meter, "installed", nullcontext)
    label = oec.persistent_teacher(FusionTeacherBackend.label, None, TASK, [])
    desktop = Desktop(tmp_path)

    def ask(episode):
        snapshot = Snapshot.build(task_id=TASK["id"], instruction=TASK["instruction"], domain=TASK["domain"],
            scope=Scope(episode), observation=desktop.observe(), history=[], memory={}, progress_alert=None,
            round_id=0, student_version="Ab1", split="train")
        answer = label(backend, snapshot)
        assert answer.snapshot_id == snapshot.id
        return answer

    assert ask("one").action == dict(mode="PROBE", actions=[])
    assert ask("one").action == DONE
    assert len(resets) == 1
    with pytest.raises(ValueError, match="Cross-episode"):
        ask("foreign")


def test_frozen_runtime_binds_25_30_limits_and_8114():
    from pathlib import Path
    from scripts.stage7b_export import read, sha
    manifest = Path(__file__).resolve().parents[1] / "manifests/osworld_v1"
    calibration = read(manifest / "calibration_v3_official.json")

    def group_config(group):
        assert group == "config2"
        return dict(training={}, evaluation={}, runtime={}, detector=dict(version=oec.ACTIVE,
                    threshold=.65, mode="active", threshold_provenance=calibration["threshold_provenance"]))

    gui = SimpleNamespace(native=SimpleNamespace(group_config=group_config), MAN=manifest,
                          sha=sha, read=lambda p: read(p) if p else dict(runtime=dict(teacher_environment={})),
                          shadow=SimpleNamespace(REFERENCE=None))
    cfg = dict(capture_bound_observations=True, frozen_protocol_commit=oec.PROTOCOL,
        guided_collection=True, mode="collect", teacher_enabled=True, teacher_takeover=True,
        teacher_config=oec.TEACHER, verified_teacher_progress=True, verified_progress_version=2,
        max_takeover_decisions_per_episode=25, task_ids=["t"], teacher_queries_total=25, pilot_http_limit=220,
        limits=oec.LIMITS, score_training_at_end=True, early_step_query_cap=5, student_port=8114,
        endpoint="http://127.0.0.1:8114/v1", model="stage4-student", detector_mode="active", threshold=.65,
        calibration_sha256=oec.CALIBRATION, teacher_http_per_task=oec.TASK_MAX, teacher_http_total=2600)
    actual = oec.runtime_config(gui, cfg)
    assert actual["episode_limits"] == dict(decisions=25, environment_attempts=30, seconds=1200, reobservations=1,
        teacher_queries=25, takeover_events=25, takeover_actions=0, max_actions_per_burst=5)
    assert actual["vllm_student"]["base_url"] == cfg["endpoint"]
    assert actual["runtime"]["teacher_environment"]["PERCEIVER_ENABLED"] == "1"
    assert actual["runtime"]["teacher_environment"]["VLLM_QWEN35_VL_URL"] == "http://127.0.0.1:8112/v1"
    with pytest.raises(ValueError):
        oec.runtime_config(gui, dict(cfg, student_port=8110))
