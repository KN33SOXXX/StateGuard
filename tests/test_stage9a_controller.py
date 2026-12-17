"""Network-free tests for the stage 9A decision boundary."""
import json
import unittest

from scripts.stage9a_controller import ACTIVE, PERIODIC, ROUTE, RouteController
from stateguard.dagger.contracts import digest


def alert(window="w1", source="model", n=2):
    return {"source_window_id": window, "trigger_source": source,
            "recent_attempts": [{"step": i + 1} for i in range(n)]}


def proposal(*actions, mode="ACT"):
    return dict(valid_schema=True, decision=dict(mode=mode, actions=list(actions)))


def click(x=100, y=120, op="click"):
    return dict(op=op, x=x, y=y)


class ActiveTests(unittest.TestCase):
    def armed(self):
        policy = RouteController(ACTIVE, "task")
        policy.after_student(alert(), [click()])
        return policy

    def test_same_frame_retry_with_fixed_distinct_seeds(self):
        seed_runs = []
        for _ in range(2):
            p = self.armed()
            initial = proposal({"op": "press", "key": "tab"}, click(115, 140))  # distance == 25
            other = proposal(click(116, 140))  # distance > 25
            results = iter([proposal(click()), other])
            calls = []

            def retry(suffix, temperature, top_p, seed):
                self.assertIn("click at (100, 120)", suffix)
                self.assertIn("office_tool", suffix)
                self.assertEqual((temperature, top_p), (0.4, 0.95))
                calls.append(seed)
                return next(results)

            selected, info = p.select(initial, retry)
            self.assertIs(selected, other)
            self.assertEqual(len(set(calls)), 2)
            self.assertNotIn(0, calls)
            self.assertEqual(info["requests"], 3)
            self.assertEqual(info["selected_index"], 2)
            self.assertTrue(info["escaped"])
            self.assertFalse(info["blacklist_escape_failed"])
            self.assertFalse(p.teacher)
            self.assertEqual(p.student_steps, 1)
            self.assertEqual(p.state()["escapes"], 1)
            with self.assertRaises(RuntimeError):
                p.select(initial, retry)
            seed_runs.append(calls)
        self.assertEqual(*seed_runs)

    def test_same_position_other_click_kind_or_valid_finish(self):
        for answer in (proposal(click(op="doubleClick")), proposal(click(op="rightClick")),
                       proposal(mode="FINISH"), proposal(mode="ABSTAIN")):
            chosen, info = self.armed().select(answer, self.fail)
            self.assertIs(chosen, answer)
            self.assertEqual(info["requests"], 1)
            self.assertFalse(info["intercepted"])

    def test_two_decisions_only_even_if_same_alert_is_redelivered(self):
        p = self.armed()
        for _ in range(2):
            _, audit = p.select(proposal(click()), lambda *a: proposal(click(102)))
            self.assertTrue(audit["blacklist_escape_failed"])
            self.assertFalse(p.after_student(alert(), [click(102)]))
        _, audit = p.select(proposal(click()), self.fail)
        self.assertFalse(audit["active"])
        self.assertEqual(p.state()["blacklist_escape_failed"], 2)
        self.assertEqual(p.resamples, 4)

    def test_bad_resamples_release_only_last_validated_proposal(self):
        bad = dict(valid_schema=False, decision=None)
        for last, index in [(bad, 0), (proposal(click(105)), 1), (proposal(click(480)), 1)]:
            initial = proposal(click())
            retries = iter([last, bad])
            picked, audit = self.armed().select(initial, lambda *a: next(retries))
            self.assertIs(picked, (initial, last)[index])
            self.assertEqual(audit["selected_index"], index)
            self.assertLessEqual(audit["requests"], 3)
            self.assertTrue(picked["valid_schema"])
        for invalid in [bad, None]:
            picked, audit = self.armed().select(invalid, self.fail)
            self.assertIs(picked, invalid)
            self.assertFalse(audit["intercepted"])

    def test_canonical_hash_and_instruction_do_not_expose_arguments(self):
        p = RouteController(ACTIVE, "task")
        atom = {"command": "ls private", "op": "cli_run"}
        p.after_student(alert(), [atom])
        suffixes = []
        def retry(suffix, *args):
            suffixes.append(suffix)
            return proposal(mode="FINISH")

        picked, info = p.select(proposal(dict(op="cli_run", command="ls private")), retry)
        self.assertEqual(picked["decision"]["mode"], "FINISH")
        self.assertEqual(info["blocked_sha256"], [digest(proposal(atom)["decision"])])
        self.assertNotIn("private", json.dumps([info, suffixes]))
        self.assertIn("cli_run", suffixes[0])

    def test_current_window_excludes_stale_control(self):
        p = RouteController(ACTIVE, "task")
        p.after_student(None, [click()])
        p.after_student(alert(n=1), [click(320)])
        _, info = p.select(proposal(click()), self.fail)
        self.assertTrue(info["active"])
        self.assertFalse(info["intercepted"])

    def test_probe_loop_and_execution_feedback_are_distinct(self):
        p = RouteController(ACTIVE, "task")
        p.after_student(alert(source="burst_guard"), [click()])
        _, audit = p.select(proposal(click()), self.fail)
        self.assertFalse(audit["active"])
        p.after_student(alert(source="consecutive_probe", n=0), [])
        answer, audit = p.select(proposal(mode="PROBE"), lambda *a: proposal(click(160)))
        self.assertTrue(audit["escaped"])
        self.assertEqual(answer, proposal(click(160)))


class RescueTests(unittest.TestCase):
    def complete_burst(self, p):
        for _ in range(2):
            self.assertTrue(p.teacher)
            self.assertIsNone(p.after_teacher(["click"]))
        summary = p.after_teacher(["cli_run", "ls private"])
        self.assertEqual(summary, "[RECOVERY_HANDOFF] executed: click | click | cli_run, native_action")
        self.assertEqual(p.cooldown, 2)
        self.assertFalse(p.teacher)
        return summary

    def test_gated_bursts_cooldown_and_exhaustion(self):
        p = RouteController(ROUTE, "task")
        self.assertFalse(p.after_student(None, []))
        self.assertTrue(p.after_student(alert(), [click()]))
        with self.assertRaises(RuntimeError):
            p.select(proposal(click()), self.fail)
        self.complete_burst(p)
        self.assertFalse(p.after_student(alert("w2"), [click()]))
        self.assertFalse(p.after_student(alert("w3"), [click()]))
        self.assertFalse(p.after_student(alert("w3"), []))  # redelivery
        self.assertTrue(p.after_student(alert("w4", "model+rule"), [click()]))
        self.complete_burst(p)
        for i in range(4):
            self.assertFalse(p.after_student(alert("x" + str(i)), [click()]))
        self.assertEqual((p.bursts, p.teacher_steps, p.handoffs), (2, 6, 2))
        self.assertEqual(p.trigger_sources, ["model", "model+rule"])
        self.assertEqual(p.trigger_steps, [2, 9])
        with self.assertRaises(RuntimeError):
            p.after_teacher([])

    def test_done_ends_immediately_even_on_last_burst_step(self):
        for done_at in [1, 2, 3]:
            p = RouteController(ROUTE, "task")
            self.assertTrue(p.after_student(alert(source="rule"), [click()]))
            for _ in range(done_at - 1):
                self.assertIsNone(p.after_teacher([]))
            self.assertIsNone(p.after_teacher(["DONE"], done=True))
            self.assertTrue(p.finished and p.done)
            self.assertFalse(p.teacher)
            self.assertEqual((p.teacher_steps, p.handoffs), (done_at, 0))
            with self.assertRaises(RuntimeError):
                p.after_student(None, [])

    def test_periodic_student_only_checkpoints_even_with_spurious_signals(self):
        p = RouteController(PERIODIC, "task")
        started = []
        while not p.finished:
            if p.after_student(alert(str(p.steps)), [click()]):
                started.append(p.student_steps)
                self.complete_burst(p)
        self.assertEqual(started, [4, 12])
        self.assertEqual(p.trigger_steps, [4, 15])
        self.assertEqual(p.trigger_sources, ["periodic", "periodic"])
        self.assertEqual((p.steps, p.teacher_steps), (25, 6))

    def test_termination_at_checkpoint_and_budget_cutoff(self):
        p = RouteController(PERIODIC, "task")
        for _ in range(3):
            self.assertFalse(p.after_student(None, []))
        self.assertFalse(p.after_student(None, [], terminal=True))
        self.assertEqual(p.bursts, 0)
        q = RouteController(ROUTE, "task")
        for _ in range(23):
            self.assertFalse(q.after_student(None, []))
        self.assertTrue(q.after_student(alert(), [click()]))
        self.assertIsNone(q.after_teacher(["click"]))
        self.assertTrue(q.finished)
        self.assertFalse(q.teacher)

    def test_rebuilt_vm_retains_task_budget(self):
        p = RouteController(ROUTE, "task", spent_bursts=1)
        self.assertTrue(p.after_student(alert(), [click()]))
        self.complete_burst(p)
        for i in range(4):
            self.assertFalse(p.after_student(alert("new" + str(i)), [click()]))
        self.assertEqual((p.spent_bursts, p.bursts), (1, 1))
        with self.assertRaises(ValueError):
            RouteController(ACTIVE, "task", spent_bursts=1)
        with self.assertRaises(ValueError):
            RouteController("other", "task")
