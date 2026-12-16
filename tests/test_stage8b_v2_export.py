"""8B-v2 isolation, length accounting, masks and score gates, CPU only."""
from collections import Counter
import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from scripts import stage8b_export as ex
from tests.test_stage8b_export import act, item


class TestExportGate(unittest.TestCase):
    def setUp(self):
        self.counts = Counter(landed=4, bound=4, compiled=4, proposed=8, proposed_compiled=6,
                              terminal=1, templates=3, over_8192=2, alert_handoff=2, alert_landed=1,
                              alert_over_8192=1)
        self.usage = dict(np_bool_failures=0, steady_ms=1800, http_8110=0, teacher={"http": 220})
        self.entries = {str(i): [dict(native_score=0)] for i in range(4)}

    def passed(self, **kw):
        return all(ex.v2_gate_check(self.counts, dict(self.usage, **kw), self.entries).values())

    def test_three_of_five_with_verified_overlength_alert(self):
        self.assertTrue(self.passed())
        self.assertEqual(ex.length_summary(self.counts), dict(
            compiled_landed=5, exportable=3, over_8192=2, exportable_ratio=.6))
        self.assertFalse(self.passed(steady_ms=1801))
        self.assertFalse(self.passed(teacher={"http": 221}))
        self.assertFalse(self.passed(np_bool_failures=1))
        for key in ("bound", "proposed_compiled", "alert_over_8192", "over_8192"):
            self.counts[key] -= 1
            self.assertFalse(self.passed(), key)
            self.counts[key] += 1

    def test_minimum_sample_count_and_ratio_are_independent(self):
        self.counts.update(landed=1, bound=1, compiled=1, over_8192=1)
        self.assertFalse(self.passed())  # 3/6
        self.counts.update(landed=-3, bound=-3, compiled=-3, over_8192=-2, templates=-1)
        self.assertFalse(self.passed())  # 2/3

    def test_only_one_exhausted_at_spi_retry(self):
        failure = dict(native_score=None, at_spi_unavailable=1, at_spi_500_exhausted=1)
        self.entries["0"] = [failure]
        self.assertFalse(self.passed())
        self.entries["0"].append(failure)
        self.assertTrue(self.passed())
        self.entries["1"] = [failure, failure]
        self.assertFalse(self.passed())
        self.entries["1"] = [failure, dict(native_score=0)]
        self.assertTrue(self.passed())
        self.entries["0"][-1] = dict(failure, at_spi_500_exhausted=0)
        self.assertFalse(self.passed())

    def test_gate_roster_and_batch_order(self):
        domains = ["os", "vs_code", "vlc"] + ["multi_apps"] * 22
        tasks = {str(i): dict(id=str(i), domain=d) for i, d in enumerate(domains)}
        ids = list(tasks)
        doc = dict(tasks=list(tasks.values()), task_ids=ids, batches=[ids[:4], ids[4:14], ids[14:]])
        self.assertEqual(ex.v2_plan(doc, tasks, [4, 10, 11]), doc["batches"])
        with self.assertRaises(ValueError):
            ex.v2_plan(dict(doc, task_ids=ids[::-1]), tasks, [4, 10, 11])
        tasks["2"]["domain"] = "multi_apps"
        with self.assertRaises(ValueError):
            ex.v2_plan(doc, tasks, [4, 10, 11])

    def test_eighth_call_only_unless_model_triggered(self):
        def actor(trigger, alert=None):
            return dict(trigger=trigger, controller="teacher" if trigger else "student",
                        alert=alert, shadow_only=bool(trigger))

        for call in range(1, 8):
            self.assertIsNone(ex.handoff(call, False, None, actor(None), v2=True))
        self.assertEqual(ex.handoff(8, False, None, actor("explore"), v2=True), "explore")
        alert = dict(trigger_source="model+rule")
        for call in (2, 8):
            self.assertEqual(ex.handoff(call, False, alert, actor("modernbert", alert), v2=True), "modernbert")
        with self.assertRaises(ValueError):
            ex.handoff(6, False, None, actor("explore"), v2=True)

    def test_proposal_in_unscored_trailing_turn_is_not_a_landed_action(self):
        did = "rollout:8"
        started = {did: dict(decision_id=did, student_input={}, snapshot_id="a")}
        controls = {did: dict(controller="teacher")}
        labels = {did: dict(teacher_target={"proposal": 1}, teacher_query=dict(queried=True))}

        def tail(transitions, score=None):
            return ex.interrupted_tail([], started, labels, controls, transitions, score)

        self.assertFalse(tail([])["execution"])
        self.assertEqual(tail([])["teacher_target"], labels[did]["teacher_target"])
        self.assertEqual(tail([{"event": 1}])["execution"], [{"event": 1}])
        with self.assertRaises(ValueError):
            tail([], 1)
        with self.assertRaises(ValueError):
            ex.interrupted_tail([], started, {}, controls, [{"event": 1}], None)


class TestExportRows(unittest.TestCase):
    def test_length_exclusion_is_per_frame_and_domain(self):
        # The frozen renderer returns None only on total_tokens > 8192.
        def render(c):
            if c.length > 8192:
                return None
            return dict(messages=[{}, dict(content=[{}, dict(text=ex.ALERT + "null")])],
                        target="safe", total_tokens=c.length)

        export = Mock()
        audit = ex.Replay(export, render, [], True, v2=True)
        lengths = (8193, 8192, 8200, 8000)
        rows = []
        for i, length in enumerate(lengths):
            c = SimpleNamespace(task=dict(id="task", domain="os"), event=i, attempt="a",
                                decision=act(), length=length)
            rows.append(audit.render(c, [], None, source="oec", score=int(i == 0)))
        self.assertEqual([r["total_tokens"] for r in rows if r], [8192, 8000])
        self.assertEqual(export.check_supervision.call_count, 2)
        self.assertEqual([r["event"] for r in audit.dropped], [0, 2])
        by_domain = ex.domain_exclusions(audit.dropped, ["os", "chrome"])
        self.assertEqual(by_domain["os"]["over_8192"], 2)
        self.assertEqual(by_domain["os"]["full_score_over_8192"], 1)
        self.assertEqual(by_domain["chrome"]["over_8192"], 0)

    def test_reject_teacher_text_but_preserve_student_feedback(self):
        row = item(1)["row"]
        for marker in ("[OEC_CLI_RULE]", "[OEC_REJECTION]"):
            row["messages"] = [{}, dict(content=[{}, dict(text=marker + ex.ALERT + "null")])]
            with self.assertRaises(ValueError):
                ex.clean_wire(row, None, [])
        row["messages"] = [{}, dict(content=[{}, dict(text="local_file_command" + ex.ALERT + "null")])]
        ex.clean_wire(row, None, [])

    def test_weight_and_inventory_only_for_kept_rows(self):
        audit = ex.Replay(None, None, [], False, v2=True)
        alert = dict(trigger_source="model")
        mask = dict(model_switch_idx=2, decision_idx=2, controller="teacher")
        for i, reason, pair in [(1, alert, "p1"), (2, None, "p2")]:
            audit.add(item(i)["row"], act(), "oec", reason, False, mask, pair)
        audit.pairs["seen"].update(["p1", "p2"])
        audit.add(item(3, "press")["row"], act("press"), "native", None, False)
        audit.add(item("FINISH", "FINISH")["row"], ex.b.FINISH, "oec", alert, False, mask)
        with self.assertRaises(ValueError):
            audit.add(item(4)["row"], act(), "oec", alert, False, dict(mask, decision_idx=3))
        for x in audit.pool:
            x["row"]["total_tokens"] = 1024
        report = {}
        chosen = audit.finalize(report, ["chrome"])
        self.assertEqual([ex.index_row(x)["loss_weight"] for x in chosen], [2, 1, 1])
        self.assertTrue(all("loss_weight" not in x["row"] for x in chosen))
        self.assertEqual(report["oec_exclusions"]["adjacent_repeat"], 1)
        self.assertEqual(report["dpo"]["eligible"], 2)
        self.assertEqual(report["dpo"]["combined_eligible"], 1)

    def test_quota_and_new_stop_loss(self):
        items = [item(i, source="native") for i in range(25)] + [item(i, source="D0") for i in range(25, 50)]
        self.assertTrue(ex.quality(items, v2=True)["passed"])
        self.assertFalse(ex.quality(items[:-1], v2=True)["passed"])
        self.assertFalse(ex.quality(items[1:] + [items[-1]], v2=True)["passed"])
        office = [item(i, domain=ex.OFFICE[0], source="D0") for i in range(32)]
        target = json.loads(office[-1]["row"]["target"])
        target["actions"].append(dict(op="press"))
        office[-1]["row"]["target"] = json.dumps(target)
        keep = ex.quota(office + items, v2=True)
        self.assertEqual(len(keep), 80)
        self.assertTrue(set(range(31, 82)) <= keep)
