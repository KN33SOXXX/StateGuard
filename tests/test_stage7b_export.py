"""Stage 7B replay invariants, with no model calls, GPUs, or desktop workers."""
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from scripts import stage7b_export as export
from stateguard.dagger.contracts import Observation, Scope, Snapshot, canonical, digest


def decision(op="click"):
    return dict(mode="ACT", actions=[dict(op=op)])


def sample(image, thought="Select a control.", task="a", action=None):
    return dict(task_id=task, image_sha256=image, attempt_id="attempt", event=1, domain="os",
                labels_sha256="proof", target=json.dumps(dict(thought=thought, **(action or decision()))),
                image_tokens=2040, total_tokens=4096)


class Rules(unittest.TestCase):
    def test_full_score_keeps_executed_actions_and_done(self):
        for target in [decision(), decision("edit_json"), export.FINISH]:
            self.assertEqual(export.tier(1., target, "none", None), (1, None))
        self.assertEqual(export.tier(1, decision(), "visual", None), (1, None))

    def test_no_nonfull_finish_or_unscored_training(self):
        for score in (0, .5, None):
            self.assertIsNone(export.tier(score, export.FINISH, "none", None)[0])
        self.assertIsNone(export.tier(None, decision("cli_run"), "none", "returned")[0])

    def test_visual_only_is_a_hard_veto(self):
        for score in (0., .9):
            for target in [decision(), decision("open_app"), None]:
                self.assertEqual(export.tier(score, target, "visual", "returned"), (None, export.VISUAL))

    def test_gui_needs_strict_a11y(self):
        self.assertIsNone(export.tier(.5, decision(), "none", "returned")[0])
        for source in ("a11y", "a11y+visual"):
            self.assertEqual(export.tier(0, decision(), source, None), (2, None))
        with self.assertRaises(ValueError):
            export.tier(0, decision(), "not_a11y", None)

    def test_confirmation_is_specific_to_non_gui(self):
        for op in export.TOOLS:
            self.assertEqual(export.tier(0, decision(op), "none", "returned"), (2, None))
            for status in ("failed", "unknown", None):
                self.assertIsNone(export.tier(0, decision(op), "a11y", status)[0])

    def test_wait_and_probe(self):
        self.assertEqual(export.tier(1, decision("wait"), "none", None, recovery_wait=True),
                         (None, "recovery_wait_excluded"))
        self.assertIsNone(export.tier(1, dict(mode="PROBE", actions=[]), "none", None)[0])

    def test_invalid_scores(self):
        for score in (True, -1, "1", float("nan")):
            with self.assertRaises(ValueError):
                export.tier(score, decision(), "a11y", None)

    def test_inclusive_batch0_boundaries(self):
        self.assertTrue(export.gate(True, 4, 4, 3, 2, 0))
        for bad in [(0, 0, 0, 2, 0), (4, 3, 3, 2, 0), (4, 4, 2, 2, 0), (4, 4, 4, 1, 0), (4, 4, 4, 2, 1)]:
            self.assertFalse(export.gate(True, *bad))

    def test_stop_before_training(self):
        self.assertFalse(export.gate(False, 80, 80, 80, 39, 0))
        self.assertTrue(export.gate(False, 80, 80, 80, 40, 0))

    def test_key_ignores_rationale_and_tracks_image_task_and_action(self):
        first = sample("img")
        self.assertEqual(export.key(first), export.key(sample("img", thought="Another description.")))
        for other in (sample("img2"), sample("img", task="b"), sample("img", action=export.FINISH)):
            self.assertNotEqual(export.key(first), export.key(other))
        self.assertEqual(export.key(first)[2], digest(decision()))

    def test_unexpected_target_fields_are_rejected(self):
        with self.assertRaises(ValueError):
            export.key(sample("img", action=dict(decision(), reward=1)))

    def test_anchor_priority_and_cluster_limit(self):
        original = sample("x")
        agg = export.Aggregation([original, sample("x", thought="Other wording.")])
        self.assertEqual(agg.d0, [original])
        self.assertEqual(agg.rejected[0]["reason"], "duplicate_anchor")
        def add(image):
            inp = dict(task_id="a", observation=dict(controls="entry\tDocument", image_sha256=image))
            candidate = SimpleNamespace(snapshot=Snapshot(canonical(inp)), decision=decision())
            return agg.accept(sample(image), candidate, 2, "a11y", 0, True)
        self.assertEqual(add("x"), "duplicate_task_image_action")
        self.assertIsNone(add("first"))
        self.assertIsNone(add("second"))
        self.assertEqual(add("third"), "max_per_cluster")
        self.assertEqual(len(agg.d1), 2)

    def test_cannot_hide_rejected_proposals_behind_successful_landings(self):
        agg = export.Aggregation([])
        agg.d1 = [sample("x"), sample("y")]
        agg.retained = [dict(native_score=0, progress_source="a11y", matched_student_wire=True)] * 2
        totals = dict(landed=2, bound=2, compiled=2, proposed=4, proposed_compiled=2, terminal=0, retained=2)
        report = export.summarize(agg, [], {"a": [totals]}, True, ["os"])
        self.assertEqual(report["landed_compilation_rate"], 1.)
        self.assertEqual(report["action_compilation_rate"], .5)
        self.assertFalse(report["passed"])

    def test_duplicate_receipt_ids(self):
        with self.assertRaises(ValueError):
            export.unique([dict(event=1), dict(event=1)], "event")

    def test_no_training_file_on_stop_or_smoke(self):
        with TemporaryDirectory() as tmp:
            for passed, batch0 in [(True, True), (False, False)]:
                target = Path(tmp) / str(batch0)
                aggregate = export.Aggregation([sample("x")])
                export.save(target, aggregate, dict(passed=passed, batch0=batch0))
                self.assertFalse((target / "train.jsonl").exists())
                self.assertTrue((target / "export_audit.json").is_file())
                with self.assertRaises(ValueError):
                    export.save(target, aggregate, {})

    def test_private_memory_or_foreign_history_rejected(self):
        task = dict(id="task", domain="os", instruction="Click")
        data = dict(task_id="task", domain="os", instruction="Click", split="train",
                    scope=asdict(Scope("e")), actual_history=[], student_memory={}, progress_alert=None)
        export.valid_history(data, task, "e", [])
        for payload in (dict(student_memory=dict(reward=1)), dict(actual_history=[dict(event=1)]),
                        dict(split="test"), dict(progress_alert=dict(native_score=1))):
            with self.assertRaises(ValueError):
                export.valid_history(dict(data, **payload), task, "e", [])

    def test_local_read_only_replay_guard(self):
        for event in ("socket.connect", "socket.sendto", "socket.getaddrinfo"):
            with self.assertRaises(RuntimeError):
                export.offline(event, (None, ("127.0.0.1", 8112)))


class BoundFrames(unittest.TestCase):
    def test_real_raw_frame_and_pre_dispatch_snapshot(self):
        from PIL import Image
        from scripts import stage7b_online as online, stage7av2_native_export as native
        from stateguard.dagger.geometry import boxes_path

        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            frame = directory / "observation_00001.png"
            Image.new("RGB", (1920, 1080)).save(frame)
            observation = Observation(1, str(frame), sha256(frame.read_bytes()).hexdigest(), "entry\tDocument")
            boxes_path(frame).parent.mkdir()
            boxes_path(frame).write_text("{}")
            task = dict(id="task", instruction="Click", domain="os")
            snap = Snapshot.build(task_id="task", instruction=task["instruction"], domain="os",
                                  scope=Scope("ep"), observation=observation, history=[], memory={},
                                  progress_alert=None, round_id=1, student_version="student", split="train")
            base = SimpleNamespace(visible_boxes=lambda data: ("observed", 0, []))
            journal = SimpleNamespace(directory=directory)
            decision_id = "ep:0"
            row = online.prepare(base, journal, 1, decision_id, snap, decision(), 0, observation, [], {}, None)
            online.commit(journal, row, {"progress_source": "a11y"})
            [prepared] = export.lines(directory / "bound_capture_journal.jsonl")
            [returned] = export.lines(directory / "bound_capture_rows.jsonl")
            record = dict(decision_id=decision_id, snapshot_id=snap.id)
            args = (prepared, 1, record, decision(), observation, [], task, "ep", 0, base, native)
            self.assertEqual(export.verify_capture(returned, *args), snap)
            for field in ("control_rows", "captured_intent", "snapshot_id", "returned_ns"):
                with self.assertRaises(ValueError):
                    export.verify_capture(dict(returned, **{field: 0}), *args)
            boxes_path(frame).write_text('{"tampered": true}')
            with self.assertRaises(ValueError):
                export.verify_capture(returned, *args)
