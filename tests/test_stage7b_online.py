"""No VM, GPU, SDK or network. Exercise the actual mixed collector on native-size PNGs."""
from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image

from integrations.structagent.dagger import FusionTeacherBackend
from scripts.stage7a_native_mas_to_v2_export import FINAL, manifest
from scripts import stage7b_online as online
from stateguard.dagger.actions import action_schema
from stateguard.dagger import collector
from stateguard.dagger.contracts import Observation, Progress, canonical
from stateguard.dagger.geometry import boxes_path
from stateguard.dagger.stagnation import Controller, DetectorConfig
from stateguard.dagger.teacher import QueryPolicy, TeacherLabel, TeacherOracle
from tests.test_stage7a_protocol import frozen_office

TASK = next(row for row in manifest("train").values() if row["domain"] == "os")
CLICK = dict(op="click", x=21, y=17)
BURST = [CLICK, CLICK, dict(op="write", text="name"), dict(op="press", key="enter")]
DONE = dict(mode="FINISH", actions=[])
ACT = dict(mode="ACT", actions=BURST)


def test_teacher_uses_real_frozen_mixed_validator(frozen_office):
    row = dict(TASK, task_id=TASK["id"])
    receipt = {}
    action = online.compile_teacher(frozen_office, row, ["native wrapper"],
                                    "Action: open_app(app='files')", False, receipt)
    assert action == dict(mode="ACT", actions=[dict(op="open_app", app="files")])
    assert receipt == dict(proposed=1, compiled=1, reason=None, raw_proposed=1,
                           raw_compiled=1, teacher_burst_truncated_decisions=0)
    with unittest.TestCase().assertRaises(ValueError):
        online.compile_teacher(frozen_office, row, ["native wrapper"],
                               "Action: open_app(app='Terminal')", False, receipt)
    assert receipt["proposed"] == 1 and receipt["compiled"] == 0
    codes = ["import pyautogui\npyautogui.write('name')", "import pyautogui\npyautogui.press('enter')"]
    submit = online.compile_teacher(frozen_office, row, codes, "", False, receipt)
    assert submit == dict(mode="ACT", actions=BURST[-2:])
    assert receipt == dict(proposed=2, compiled=2, reason=None, raw_proposed=2,
                           raw_compiled=2, teacher_burst_truncated_decisions=0)


def test_real_frozen_overlong_and_disallowed_app(frozen_office):
    row = dict(TASK, task_id=TASK["id"])
    receipt = {}
    codes = [f"pyautogui.click({i}, 7)" for i in range(6)]
    expected = [dict(op="click", x=i, y=7) for i in range(5)]
    assert online.compile_teacher(frozen_office, row, codes, "", False, receipt)["actions"] == expected
    assert receipt["raw_proposed"] == 6 and receipt["teacher_burst_truncated_decisions"] == 1
    with unittest.TestCase().assertRaises(ValueError):
        online.compile_teacher(frozen_office, row, ["wrapper"], "Action: open_app(app='os')", False, receipt)
    assert receipt["compiled"] == receipt["teacher_burst_truncated_decisions"] == 0
    assert receipt["reason"] == "invalid_tool_signature"


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


class Desktop:
    def __init__(self, path):
        self.path = path
        self.actions = []
        self.sequence = 0
        self.closed = False
        self.prepared = []

    def observe(self):
        self.sequence += 1
        path = self.path / f"observation_{self.sequence:05d}.png"
        Image.new("RGB", (1920, 1080), "white").save(path)
        obs = Observation(self.sequence, str(path), sha256(path.read_bytes()).hexdigest(),
                          "tag\ttext\tstate\npush-button\tTarget\tenabled")
        side = boxes_path(path)
        side.parent.mkdir(exist_ok=True)
        side.write_text(canonical(dict(sequence=self.sequence, image_sha256=obs.image_sha256)))
        return obs

    def visible_boxes(self, obs):
        geometry = json.loads(boxes_path(obs["image"]).read_bytes())
        if geometry != {k: obs[k] for k in ("sequence", "image_sha256")}:
            raise ValueError("wrong sequence")
        return "observed", 1, [["push-button", "Target", [0, 0, 42, 34], [20, 16]]]

    def execute(self, operation):
        self.prepared.append(len(rows(self.path / "episode/bound_capture_journal.jsonl")))
        self.actions.append(operation)
        return dict(status="returned", executed=True, terminal=False)

    def check_progress(self, operation, before, after, receipt):
        return Progress("no_effect_supported", (before.image_sha256, after.image_sha256))

    def finish(self):
        self.prepared.append(len(rows(self.path / "episode/bound_capture_journal.jsonl")))
        return dict(status="native_scored", native_score=0.5, task_success=False)

    def close(self):
        self.closed = True


class OnlineTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.desktop = Desktop(Path(directory.name))
        self.folder = self.desktop.path / "episode"

    def roll(self, replies, *, env_limit=25, student_action=None):
        answers = iter(replies)

        def label(snapshot):
            return TeacherLabel(snapshot.id, "expert_labeled", next(answers),
                                [snapshot.data()["observation"]["image_sha256"]],
                                alignment="supported_by_student_input")

        student = SimpleNamespace(generate=lambda snap: dict(
            valid_schema=True, decision=student_action or dict(mode="ACT", actions=[CLICK])))
        oracle = TeacherOracle(SimpleNamespace(label=label), mode="train")
        controller = Controller(DetectorConfig("rules"))
        listener = collector.Collector(student, self.desktop, controller,
            collector.Limits(len(replies), env_limit, 6, 1200, takeover_events=6), self.folder,
            teacher=oracle, mode="train", query_policy=QueryPolicy(early_step_query_cap=3),
            max_takeover_decisions_per_episode=6, verified_teacher_progress=True,
            verified_progress_version=2, score_training_at_end=True)
        old = collector.Collector.run
        with online.collection(self.desktop, SimpleNamespace(runtime_config=None)):
            records, result = listener.run(TASK, episode_id="rollout_example")
        self.assertIs(collector.Collector.run, old)
        self.assertTrue(self.desktop.closed)
        return records, result

    def test_teacher_keeps_submit_even_across_a_detector_alert_and_binds_each_frame(self):
        records, result = self.roll([ACT, DONE])
        self.assertEqual(self.desktop.actions, BURST)
        self.assertEqual(self.desktop.prepared, [1, 2, 3, 4, 5])
        self.assertTrue(any(s["next_alert"] for s in records[0]["post_action_signal"]))
        self.assertEqual(result["cost"]["takeover_events"], 1)
        self.assertEqual(result["cost"]["teacher_queries"], 2)
        self.assertEqual(result["native_score"], 0.5)
        self.assertEqual(records[1]["takeover_reason"], "teacher_done")
        before = rows(self.folder / "bound_capture_journal.jsonl")
        bound = rows(self.folder / "bound_capture_rows.jsonl")
        self.assertEqual([r["event"] for r in bound], [1, 2, 3, 4, "FINISH"])
        self.assertEqual(bound[-1]["captured_intent"], FINAL)
        self.assertEqual(bound[-1]["snapshot_id"], records[1]["snapshot_id"])
        self.assertEqual(bound[0]["snapshot_id"], records[0]["snapshot_id"])
        for i, (a, b) in enumerate(zip(before, bound)):
            self.assertEqual(a.pop("stage"), "prepared")
            self.assertEqual(a, {k: b[k] for k in a})
            self.assertEqual(a["snapshot"]["observation"]["sequence"], i + 1)
            self.assertEqual(len(a["snapshot"]["actual_history"]), i)
            self.assertLessEqual(a["observed_ns"], a["decision_dispatched_ns"])
            self.assertLessEqual(a["decision_dispatched_ns"], b["returned_ns"])
            self.assertNotIn("native_score", canonical(a))

    def compile_gui(self, codes, receipt):
        from stateguard.probes import stage7av4_protocol as api
        base = SimpleNamespace(schema=lambda *args: action_schema())
        with patch.object(api, "binding", return_value=nullcontext((None, set()))):
            return online.compile_teacher(base, dict(TASK, task_id=TASK["id"]), codes, "", False, receipt)

    def test_oversize_gui_burst_prefix_is_exactly_the_label_execution_and_bound_frames(self):
        receipt = {}
        codes = ["import pyautogui\n" + "\n".join(f"pyautogui.click({x}, 1)" for x in range(6))]
        decision = self.compile_gui(codes, receipt)
        expected = [dict(op="click", x=x, y=1) for x in range(5)]
        self.assertEqual(receipt, dict(proposed=5, compiled=5, raw_proposed=6, raw_compiled=0,
                                       reason=None, teacher_burst_truncated_decisions=1))
        self.assertEqual(decision, dict(mode="ACT", actions=expected))
        records, result = self.roll([decision])
        self.assertEqual(records[0]["teacher_target"]["action"], decision)
        self.assertEqual(self.desktop.actions, expected)
        self.assertEqual(result["cost"]["takeover_actions"], 5)
        self.assertEqual([r["compiled_decision"]["actions"][0]
                          for r in rows(self.folder / "bound_capture_rows.jsonl")], expected)

    def test_gui_burst_does_not_hide_invalid_suffix_or_native_tool(self):
        from jsonschema import ValidationError
        prefix = ["pyautogui.click(42, 133)"] * 5
        for tail in ("pyautogui.click(1920, 12)", "open_app(app='files')", "WAIT"):
            receipt = {}
            with self.assertRaises((ValueError, ValidationError)):
                self.compile_gui([*prefix, tail], receipt)
            self.assertEqual(receipt["raw_proposed"], 6)
            self.assertEqual(receipt["proposed"], 6)
            self.assertEqual(receipt["compiled"], 0)
            self.assertEqual(receipt["teacher_burst_truncated_decisions"], 0)

    def test_gui_complete_validation_across_native_list_cap(self):
        receipt = {}
        codes = [f"pyautogui.click({x}, 1)" for x in range(17)]
        self.assertEqual(len(self.compile_gui(codes, receipt)["actions"]), 5)
        self.assertEqual(receipt["raw_proposed"], 17)
        self.assertEqual(receipt["teacher_burst_truncated_decisions"], 1)

    def test_teacher_actor_receives_signature_table_and_student_remains_frozen(self):
        from stateguard.probes import stage7a_protocol as v2, stage7av4_protocol as api
        def native(**kwargs):
            return kwargs
        actor = SimpleNamespace(_call_decomposer=native)
        earlier = api.system_prompt("", set(v2._SIGNATURES))
        with online.teacher_actor_prompt(actor):
            result = actor._call_decomposer(system_prompt="original", model="test")
            self.assertEqual(result["model"], "test")
            prompt = result["system_prompt"]
            self.assertTrue(prompt.startswith("original\n\n"))
            self.assertIn("at most 5 pure GUI", prompt)
            self.assertIn("exactly 1 non-GUI", prompt)
            self.assertIn(", ".join(api.APPS), prompt)
            self.assertIn("Never use os or terminal", prompt)
            table, = [line for line in prompt.splitlines() if "tool signatures" in line]
            self.assertTrue(all(signature in table for signature in v2._SIGNATURES.values()))
            self.assertEqual(earlier, api.system_prompt("", set(v2._SIGNATURES)))
        self.assertIs(actor._call_decomposer, native)

    def test_refuse_an_over_budget_burst_before_first_dispatch(self):
        records, result = self.roll([ACT], env_limit=3)
        self.assertEqual(self.desktop.actions, [CLICK])
        self.assertEqual(result["cost"]["takeover_actions"], 0)
        self.assertEqual(records[0]["training"]["rejection_reason"], "insufficient_budget_for_entire_burst")
        self.assertFalse((self.folder / "bound_capture_rows.jsonl").exists())

    def test_student_guard_unchanged_and_probe_is_not_a_takeover(self):
        records, _ = self.roll([dict(mode="PROBE", actions=[])], student_action=ACT)
        self.assertEqual(self.desktop.actions, BURST[:2])
        self.assertEqual(records[0]["burst_interrupted_reason"], "stagnation_alert")
        self.assertFalse((self.folder / "bound_capture_rows.jsonl").exists())

    def test_done_requires_snapshot_and_split(self):
        row = dict(TASK, task_id=TASK["id"])
        receipt = {}
        self.assertEqual(online.compile_teacher(None, row, ["WAIT"], "", True, receipt), DONE)
        self.assertEqual(receipt, dict(proposed=0, compiled=0, reason="terminal", raw_proposed=0,
                                       raw_compiled=0, teacher_burst_truncated_decisions=0))
        with self.assertRaises(ValueError):
            online.compile_teacher(None, dict(row, split="test"), ["DONE"], "", True, {})
        with self.assertRaises(ValueError):
            online.compile_teacher(None, dict(row, instruction="changed"), ["DONE"], "", True, {})

    def test_teacher_retains_original_label_and_meter_code(self):
        fn = online.teacher_label(FusionTeacherBackend.label, object())
        self.assertIn("measured_native_perceiver", fn.__code__.co_names)
        self.assertIn("installed", fn.__code__.co_names)
        self.assertIn("_compile", fn.__code__.co_names)
        with self.assertRaises(ValueError):
            online.check_teacher(SimpleNamespace(config_summary=dict(online.TEACHER, gui_only=True)), TASK)

    def test_active_config_rejects_eval_before_allocating_assets(self):
        with self.assertRaises(ValueError):
            online.runtime_config(None, dict(mode="eval", group="D"))

    def test_mixed_atom_keeps_real_tool_outcome(self):
        original = self.desktop.execute
        atom = dict(op="open_app", app="files")

        def tool(op):
            return dict(original(op), probe_tool=dict(outcome="returned", name=op["op"]))

        with (patch.object(self.desktop, "execute", tool),
              patch.object(collector, "parse_action", json.loads),
              patch.object(collector, "action_code", canonical)):
            records, _ = self.roll([dict(mode="ACT", actions=[atom])])
        capture, = rows(self.folder / "bound_capture_rows.jsonl")
        self.assertEqual(capture["outcome"], "returned")
        self.assertEqual(records[0]["execution"][0]["executed_action"], capture["compiled_decision"])
        self.assertNotIn("outcome", rows(self.folder / "bound_capture_journal.jsonl")[0])

    def test_projected_teacher_claim_cannot_reuse_prior_frame(self):
        fake = SimpleNamespace(id="expected", data=lambda: {"observation": {"image_sha256": "now"}},
                               evidence_refs=lambda: {"before", "now"})
        claim = TeacherLabel("expected", "expert_labeled", DONE, ["before"], alignment="supported_by_student_input")
        self.assertFalse(online.admissible(fake, claim, 3)[0])
        claim.evidence_refs = ["now"]
        self.assertTrue(online.admissible(fake, claim, 3)[0])
        claim.recovery_wait = True
        self.assertFalse(online.admissible(fake, claim, 3)[0])
