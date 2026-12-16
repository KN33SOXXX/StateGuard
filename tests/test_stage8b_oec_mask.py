"""Decision-based OEC masking and independent execution provenance."""
import unittest
from copy import deepcopy

from scripts import stage8b_export as ex
from tests.test_stage8b_export import item


def test_mask_on_original_collector_receipts(tmp_path):
    from tests.test_stage8b_online import roll, ACT, DONE

    for i, (replies, high, done, switch) in enumerate([
            ([ACT, DONE], True, False, 2), ([None, ACT, DONE], False, False, 5), ([], False, True, None)]):
        directory = tmp_path / str(i)
        directory.mkdir()
        records, _, actors, captures = roll(directory, replies, high, done)
        control = ex.b.unique(actors, "decision_id")
        mask = ex.Replay.switch_mask(records, control)
        assert mask["model_switch_idx"] == switch
        assert len(captures) == (0 if done else 5)
        for cap in captures:
            ex.Replay.label_mask(cap["decision"], cap, control[cap["decision_id"]], switch)


def rollout(switch, n):
    records, control = [], {}
    for i in range(n):
        suffix = switch is not None and i >= switch
        enter = i == switch
        did = f"rollout_fixture:{i}"
        trigger = ("explore" if i == 5 else "modernbert") if enter else None
        end = i == n-1
        control[did] = dict(decision_id=did, controller="teacher" if suffix else "student",
                            trigger=trigger, shadow_only=enter)
        proposal = dict(shadow_only=True) if enter else dict(shadow_skipped=True) if suffix else {}
        records.append(dict(decision_id=did, student_proposal=proposal, oec_suffix=suffix, oec_trigger=trigger,
                            teacher_query=dict(queried=suffix), teacher_target={} if suffix else None,
                            takeover_reason="teacher_done" if end and suffix else None,
                            execution=[] if end else [dict(executed_by="teacher_takeover" if suffix else "student")]))
    return records, control


class TestDecisionMask(unittest.TestCase):
    def test_student_finish_masks_every_decision(self):
        records, control = rollout(None, 3)
        mask = ex.Replay.switch_mask(records, control)
        self.assertEqual(mask, dict(model_switch_idx=None, masked_prefix_decisions=3,
                                    suffix_decisions=0, shadow_queries=0))
        with self.assertRaises(ValueError):
            ex.Replay.label_mask(2, dict(decision=2, decision_id="x"),
                                 dict(decision_id="x", controller="teacher"), mask["model_switch_idx"])
        row = dict(mask, native_score=1, compile_failures={}, landed=0, proposed=0)
        summary = ex.summarize_oec({"t": [row]})
        self.assertNotIn("model_switch_idx", summary["totals"])

    def test_sixth_turn_after_five_decisions_even_if_no_dispatch(self):
        records, control = rollout(5, 8)
        records[5]["execution"] = []
        records[6]["execution"] *= 4
        mask = ex.Replay.switch_mask(records, control)
        self.assertEqual(mask, dict(model_switch_idx=5, masked_prefix_decisions=5,
                                    suffix_decisions=3, shadow_queries=1))

    def test_all_handoff_atoms_and_terminal_are_index_only(self):
        records, control = rollout(2, 4)
        records[2]["execution"] *= 2
        switch = ex.Replay.switch_mask(records, control)["model_switch_idx"]
        stream = [item(3), item(4), item("FINISH", "FINISH")]
        for step, x in zip((2, 2, 3), stream):
            original = deepcopy(x["row"])
            did = records[step]["decision_id"]
            x.update(ex.Replay.label_mask(step, dict(decision_id=did, decision=step), control[did], switch))
            index = ex.index_row(x)
            self.assertEqual((index["decision_idx"], index["model_switch_idx"]), (step, 2))
            self.assertEqual(x["row"], original)
        self.assertEqual(ex.selected_mask(stream), dict(student_prefix_labels=0, oec_checked_labels=3,
                                                         oec_switch_labels=2))
        for name in ("D0", "D1", "native"):
            x = item(5, source=name)
            self.assertNotIn("decision_idx", ex.index_row(x))
            self.assertEqual(ex.selected_mask([x])["oec_checked_labels"], 0)

    def test_reject_shadow_drift_or_student_resumption(self):
        for edit in (dict(oec_suffix=False), dict(oec_trigger=None), dict(student_proposal={}),
                     dict(execution=[dict(executed_by="student")])):
            records, control = rollout(2, 4)
            records[2].update(edit)
            with self.assertRaises(ValueError):
                ex.Replay.switch_mask(records, control)

    def test_fail_closed_if_control_or_index_disagrees(self):
        records, control = rollout(2, 4)
        control.pop(records[-1]["decision_id"])
        with self.assertRaises(ValueError):
            ex.Replay.switch_mask(records, control)
        with self.assertRaises(ValueError):
            ex.Replay.label_mask(2, dict(decision_id="x", decision=1), dict(decision_id="x", controller="teacher"), 2)
        for proof in ({}, dict(decision_idx=0, model_switch_idx=2, controller="teacher"),
                      dict(decision_idx=3, model_switch_idx=2, controller="student")):
            with self.assertRaises(ValueError):
                ex.selected_mask([dict(item(1), **proof)])
