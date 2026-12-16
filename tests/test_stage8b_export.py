"""Offline regression cases for full-credit causal supervision."""
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts import stage8b_export as ex


def act(op="click", **fields):
    return dict(mode="ACT", actions=[dict(op=op, **fields)])


def item(event, op="click", domain="chrome", aid="a", source="oec", idle=False):
    choice = act(op) if op != "FINISH" else ex.b.FINISH
    row = dict(task_id="t", domain=domain, event=event, attempt_id=aid, image_sha256=str(event),
               labels_sha256="l", target=json.dumps(dict(thought="Current step.", **choice)))
    return dict(row=row, source=source, alert=False, idle=idle)


class TestCleanLabels(unittest.TestCase):
    def test_causal_recovery_field(self):
        alert = {"trigger_source": "model", "source_window_id": "sample"}
        row = item(1)["row"]
        row["messages"] = [{}, dict(content=[{}, dict(text=ex.ALERT + json.dumps(alert) + "\ngeometry")])]
        ex.clean_wire(row, alert, [])
        with self.assertRaises(ValueError):
            ex.clean_wire(row, None, [])
        with self.assertRaises(ValueError):
            ex.clean_wire(row, dict(alert, source_window_id="future"), [])

    def test_traps_excluded_from_prompts_and_targets(self):
        row = item(1)["row"]
        row["messages"] = [{}, dict(content=[{}, dict(text=ex.ALERT + "null")])]
        for bad in ["Failure Traps", "sgcd", "Prior failure hint", "native_score"]:
            with self.assertRaises(ValueError):
                ex.clean_wire(dict(row, target=bad), None, ["Prior failure hint"])

    def test_short_local_intent_has_no_next_operation_or_argument(self):
        command = act("office_tool", name="impress_set_notes", arguments={"body":"private"})
        value = ex.short_reason(command, [["dialog", "private"]])
        self.assertIn("dialog", value)
        self.assertIn("speaker notes", value)
        self.assertNotIn("private", value)
        self.assertLessEqual(len(value.split()), 40)
        with self.assertRaises(ValueError):
            ex.short_reason(dict(mode="PROBE", actions=[]), [])

    def test_adjacent_action_hash_ignores_thought(self):
        items = [item(1), item(2), item(3, "press"), item(5, "press"), item("FINISH", "FINISH")]
        items[1]["row"]["target"] = items[1]["row"]["target"].replace("Current", "Another")
        self.assertEqual(ex.exclusions(items), {1:"adjacent_repeat"})

    def test_three_key_dedup_across_tasks(self):
        items = [item(1), item(1, aid="b"), item(1, "press", aid="c"), item(1, aid="d")]
        items[-1]["row"]["task_id"] = "different"
        self.assertEqual(ex.exclusions(items), {1:"duplicate_task_image_action"})

    def test_idle_run_removes_entire_span_and_no_bridge(self):
        items = [item(1, "scroll", idle=True), item(2, "moveTo", idle=True),
                 item(4, "moveTo", idle=True), item(5, "scroll")]
        self.assertEqual(ex.exclusions(items), {0:"idle_scroll_move_run", 1:"idle_scroll_move_run"})
        self.assertFalse(ex.idle_move(act("scroll"), False))
        self.assertTrue(ex.idle_move(act("scroll"), True))
        self.assertFalse(ex.idle_move(dict(mode="ACT", actions=[dict(op="scroll"),dict(op="click")]), True))

    def test_domains_and_diversity(self):
        items = [item(x, domain=d, source="D0") for d in ex.OFFICE for x in range(42)]
        items.extend([item(43, "press", ex.OFFICE[0]), item("FINISH", "FINISH", ex.OFFICE[0])])
        items.extend(item(x) for x in range(100))
        keep = ex.quota(items)
        self.assertEqual(keep, ex.quota(items))
        self.assertEqual(len(keep), 190)
        self.assertTrue(set(range(126, 228)) <= keep)
        report = ex.distribution([items[i] for i in keep], (*ex.OFFICE, "chrome"))
        self.assertEqual(report["office"], 90)
        self.assertEqual(report["non_office"], 100)
        self.assertEqual(report["by_first_op"][ex.OFFICE[0]]["press"], 1)

    def test_no_old_or_office_credit_for_nonoffice_threshold(self):
        new = [item(i) for i in range(60)]
        prior = [item(i, source="D0") for i in range(60, 71)]
        self.assertFalse(ex.quality(new+prior[:-1])["passed"])
        self.assertFalse(ex.quality(new[:-1]+prior+prior)["passed"])
        self.assertTrue(ex.quality(new+prior)["passed"])

    def test_student_only_rules_and_one_model_handoff(self):
        alert = dict(trigger_source="rule")
        prefix = dict(trigger=None, controller="student", alert=alert, shadow_only=False)
        self.assertIsNone(ex.handoff(4, False, alert, prefix))
        model = dict(trigger_source="model+rule")
        teacher = dict(trigger="modernbert", controller="teacher", alert=model, shadow_only=True)
        self.assertEqual(ex.handoff(5, False, model, teacher), "modernbert")
        with self.assertRaises(ValueError):
            ex.handoff(6, True, model, teacher)
        tail = dict(trigger=None, controller="teacher", alert=None, shadow_only=False)
        self.assertIsNone(ex.handoff(6, True, None, tail))
        with self.assertRaises(ValueError):
            ex.handoff(6, False, None, tail)

    def test_gate_checks_rejected_proposals_alert_and_cpu(self):
        counts = Counter(landed=4, bound=4, compiled=4, proposed=8, proposed_compiled=6,
                         templates=5, terminal=1, alert_handoff=1, alert_bound=1)
        usage = dict(np_bool_failures=0, steady_ms=1800, http_8110=0, teacher={"http":220})
        self.assertTrue(all(ex.gate_check(counts, usage).values()))
        for key in ("bound", "proposed_compiled", "templates", "alert_bound"):
            broken = counts.copy()
            broken[key] -= 1
            self.assertFalse(all(ex.gate_check(broken, usage).values()))
        for kw in [dict(steady_ms=1801), dict(teacher={"http":221}), dict(np_bool_failures=1)]:
            self.assertFalse(all(ex.gate_check(counts, dict(usage, **kw)).values()))

    def test_pair_evidence(self):
        current = dict(student_input=dict(progress_alert=None))
        prev = [dict(executed_by="student", receipt=dict(executed=True), executed_action=act())]
        self.assertEqual(ex.pair_reason(act("press"), act(), current, []), "no_student_stall_evidence")
        self.assertEqual(ex.pair_reason(act("press"), act(), current, prev), "proposed_repeat")
        self.assertEqual(ex.pair_reason(act(), act(), current, prev), "same_first_action")
        current["student_input"]["progress_alert"] = {"status":"stagnation"}
        self.assertEqual(ex.pair_reason(act("press"), act(), current, []), "alert")
        self.assertEqual(ex.pair_reason(ex.b.FINISH, act(), current, []), "non_act")

    def test_no_train_file_at_gate_or_stop(self):
        with TemporaryDirectory() as tmp:
            for gate in (True, False):
                folder = Path(tmp) / str(gate)
                ex.save(folder, dict(gate=gate, passed=gate), [item(1)], [])
                self.assertFalse((folder / "train.jsonl").exists())
                self.assertEqual(ex.read(folder / "audit.json")["training_samples_written"], 0)
                with self.assertRaises(ValueError):
                    ex.save(folder, dict(gate=False, passed=True), [item(1)], [])

    def test_training_file_hash_and_no_audit_fields(self):
        with TemporaryDirectory() as tmp:
            destination = Path(tmp) / "train"
            report = dict(gate=False, passed=True)
            ex.save(destination, report, [item(1)], [])
            self.assertEqual(ex.b.sha(destination / "train.jsonl"), report["train_sha256"])
            self.assertEqual(ex.lines(destination / "train.jsonl"), [item(1)["row"]])
