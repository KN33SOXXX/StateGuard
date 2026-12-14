"""Stage 7B-v2 replay invariants, with no model calls, GPUs, or desktop workers."""
from collections import Counter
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

    def test_visual_only_is_a_hard_veto_for_gui(self):
        for score in (0., .9):
            self.assertEqual(export.tier(score, decision(), "visual", "returned"), (None, export.VISUAL))
            self.assertEqual(export.tier(score, None, "visual", "returned"), (None, "uncompilable_or_non_act"))

    def test_visual_tool_requires_success_and_never_falls_back_to_gui(self):
        for op in export.TOOLS:
            for score in (0, .25):
                self.assertEqual(export.tier(score, decision(op), "visual", "returned"), (2, None))
                for source in ("visual", "a11y", "a11y+visual", "none"):
                    self.assertEqual(export.tier(score, decision(op), source, "unknown"),
                                     (None, "tool_success_not_confirmed"))

    def test_recheck_backend_receipt_before_counting_success(self):
        base = SimpleNamespace(result_info=lambda op, data: (data["verdict"], ""))
        receipt = dict(status="returned", executed=True, tool_receipt=dict(verdict="returned"),
                       probe_tool=dict(dispatched=True, kind="office_tool", outcome="returned"))
        self.assertEqual(export.confirmed_outcome(base, "office_tool", receipt), "returned")
        for change in (dict(tool_receipt={"verdict":"failed"}), dict(status="failed"),
                       dict(probe_tool=dict(receipt["probe_tool"], kind="cli_run")),
                       dict(probe_tool=dict(receipt["probe_tool"], dispatched=False))):
            with self.assertRaises(ValueError):
                export.confirmed_outcome(base, "office_tool", dict(receipt, **change))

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
        self.assertTrue(export.gate(True, 4, 4, 3, 4, 0))
        for bad in [(0, 0, 0, 4, 0), (4, 3, 3, 4, 0), (4, 4, 2, 4, 0), (4, 4, 4, 3, 0), (4, 4, 4, 4, 1)]:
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

    def pilot(self):
        agg = export.Aggregation([])
        for i, (op, progress) in enumerate([("office_tool", "visual"), ("click", "visual"),
                                           ("press", "a11y"), ("office_tool", "none"), ("click", "a11y+visual")]):
            image = str(i)
            target = decision(op)
            outcome = "returned" if op == "office_tool" else None
            category, reason = export.tier(0, target, progress, outcome)
            if reason:
                agg.reject("a", "attempt", i, reason)
                continue
            inp = dict(task_id="a", observation=dict(controls="entry\tCalc", image_sha256=image))
            candidate = SimpleNamespace(snapshot=Snapshot(canonical(inp)), decision=target)
            self.assertIsNone(agg.accept(sample(image, action=target), candidate, category, progress, 0, True, outcome))
        totals = dict(landed=5, bound=5, compiled=5, proposed=5, proposed_compiled=5, terminal=0, retained=4,
                      raw_proposed=5, raw_compiled=5, teacher_burst_truncated_decisions=0,
                      teacher_execution_failures=0, missing_bound_capture=0, tier1=0, tier2a=2, tier2b=2)
        return agg, totals

    def test_calc_restored_and_gui_visual_rejected_in_same_zero_scored_episode(self):
        agg, totals = self.pilot()
        report = export.summarize(agg, [], {"a": [totals]}, True, ["os"])
        self.assertTrue(report["passed"])
        self.assertEqual(report["tier2a_visual_only_retained"], 1)
        self.assertEqual(report["D1"]["tier2a"]["landed_atoms"]["office_tool"], 2)
        self.assertEqual(report["D1"]["tier2b"]["landed_atoms"]["gui"], 2)
        self.assertEqual(report["zero_score_gui_visual_only_written"], 0)
        self.assertEqual(report["rejections"], {export.VISUAL: 1})

    def test_cannot_hide_rejected_proposals_behind_successful_landings(self):
        agg, totals = self.pilot()
        totals.update(proposed=10, raw_proposed=10)
        report = export.summarize(agg, [], {"a": [totals]}, True, ["os"])
        self.assertEqual(report["landed_compilation_rate"], 1.)
        self.assertEqual(report["action_compilation_rate"], .5)
        self.assertFalse(report["raw_action_compilation_passed"])
        self.assertTrue(report["template_and_causal_audit_passed"])
        self.assertFalse(report["passed"])

    def test_truncated_and_untruncated_counts_remain_distinct(self):
        item = dict(proposed=5, compiled=5, raw_proposed=6, raw_compiled=0, teacher_burst_truncated_decisions=1)
        output = Counter()
        export.count_proposal(output, item)
        self.assertEqual(output["raw_proposed"], 6)
        self.assertEqual(output["proposed_compiled"], 5)
        for change in [dict(raw_proposed=5), dict(compiled=4), dict(raw_compiled=5), dict(teacher_burst_truncated_decisions=0)]:
            with self.assertRaises(ValueError):
                export.count_proposal(output, dict(item, **change))
        agg, totals = self.pilot()
        totals.update(output)
        report = export.summarize(agg, [], {"a": [totals]}, True, ["os"])
        self.assertEqual(report["action_compilation_rate"], 1.)
        self.assertEqual(report["untruncated_action_compilation_rate"], 0.)
        self.assertEqual(report["teacher_burst_truncated_decisions"], 1)

    def test_template_check_independent_of_compilation(self):
        for change in [dict(image_tokens=2039), dict(total_tokens=8193)]:
            agg, totals = self.pilot()
            agg.d1[0].update(change)
            report = export.summarize(agg, [], {"a": [totals]}, True, ["os"])
            self.assertFalse(report["passed"])
            self.assertFalse(report["template_and_causal_audit_passed"])
            self.assertTrue(report["raw_action_compilation_passed"])

    def test_mixed_release_config_is_rejected_before_any_replay(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "run_config.json").write_text(json.dumps(dict(run_commit=export.RUNTIME, pipeline_commit="old")))
            with self.assertRaisesRegex(ValueError, "release mismatch"):
                list(export.registered_attempts(root, {}, True, "new"))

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
