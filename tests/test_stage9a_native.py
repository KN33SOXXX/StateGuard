"""CPU-only in-place routing fixtures. No SDK calls or VM startup."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts import stage9a_native as native


class Meter:
    open = False
    reconciled = 0

    @contextmanager
    def native(self, cls):
        assert not self.open and cls is Client and self.step >= 1
        self.open = True
        try:
            yield
            self.reconciled += 1
        finally:
            self.open = False


class Guest:
    action_space = "pyautogui"
    vm_ip = "guest"
    require_a11y_tree = False

    def __init__(self, meter):
        self.meter = meter
        self.commands = []
        self.plan = []

    def _get_obs(self):
        assert self.require_a11y_tree and self.meter.open
        return {"screenshot": len(self.commands)}

    def step(self, command, pause=2):
        assert self.meter.open
        self.commands.append((command, pause))
        return self._get_obs(), 0, command in ("DONE", "FAIL"), {"fail": command == "FAIL"}


class Client:
    pass


class FullAgent(Client):
    def __init__(self, **config):
        self.config = config
        self.all_done_after_step = False

    def reset(self, logger):
        self.seen = []

    def _pa_build_initial_plan_prompt(self, goal, retrieved_knowledge=None):
        return goal

    def predict(self, instruction, obs, env, wall_step_idx):
        assert env.meter.open and env.vm_ip == self._vm_ip
        self.seen.append((instruction, obs["screenshot"], wall_step_idx,
                          self._pa_build_initial_plan_prompt(instruction)))
        policy = env.plan.pop(0)
        if callable(policy):
            return policy(self, env)
        return policy


class TestNativeRescue(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        for manager in (patch.dict(os.environ, CUDA_VISIBLE_DEVICES="", PERCEIVER_ENABLED="0"),
                        patch.object(native, "_native_types", return_value=(FullAgent, Client))):
            manager.start()
            self.addCleanup(manager.stop)
        self.meter = Meter()
        self.env = Guest(self.meter)
        self.desktop = SimpleNamespace(env=self.env, task_id="example")
        self.task = dict(id="example", instruction="Use a shortcut",
                         related_apps=["terminal", "os", "VSCode"], evaluator="forbidden")
        self.runner = native.NativeRescue(self.desktop, self.task, self.folder, self.meter)
        self.history = [dict(event=1, decision=dict(mode="ACT", actions=[{"op": "press"}],
                                                    thought="private"), score="forbidden")]

    def run_one(self, n=5, remaining=30, deadline=None):
        row = self.runner.step(self.history, n, remaining, deadline)
        self.assertFalse(self.meter.open)
        self.assertFalse(self.env.require_a11y_tree)
        self.assertEqual(os.environ["PERCEIVER_ENABLED"], "0")
        self.assertEqual(row, json.loads(json.dumps(row)))
        return row

    def test_native_execution_preserves_program_and_limits_handoff(self):
        def predict(agent, env):
            self.assertEqual(agent.config["model"], "vllm_qwen35-vl")
            self.assertEqual(agent.config["verifier_model"], "vllm_qwen35-27b")
            self.assertTrue(os.environ["VLLM_QWEN35_VL_URL"].endswith(":8110/v1"))
            self.assertTrue(os.environ["VLLM_QWEN35_27B_URL"].endswith(":8112/v1"))
            self.assertEqual(agent._related_apps, ["os", "vs_code"])
            return "Action: cli_run(command='private')", ["native-private-program"]

        self.env.plan = [predict]
        result = self.run_one()
        agent = self.runner.agent
        self.assertEqual(agent.seen[0][:3], ("[multi_apps] Use a shortcut", 0, 4))
        self.assertIn("press", agent.seen[0][3])
        self.assertNotIn("private", agent.seen[0][3])
        self.assertNotIn("forbidden", agent.seen[0][3])
        self.assertEqual(result["ops"], ["cli_run"])
        self.assertEqual(result["attempts"], 1)
        self.assertNotIn("private", json.dumps(result))
        self.assertEqual(self.env.commands, [("native-private-program", 3)])

    def test_accepted_done_stops_without_placeholder(self):
        def done(agent, env):
            agent.all_done_after_step = True
            return "done", ["placeholder"]

        self.env.plan = [("Action: finished()", ["WAIT"]), done]
        self.assertFalse(self.run_one()["done"])
        result = self.run_one(6)
        self.assertTrue(result["done"] and result["planner_done"])
        self.assertEqual(result["attempts"], 0)
        self.assertEqual(self.env.commands, [("WAIT", 3)])
        with self.assertRaises(ValueError):
            self.run_one(7)

    def test_environment_terminal_stops_remaining_commands(self):
        self.env.plan = [("", ["FAIL", "unused"])]
        result = self.run_one()
        self.assertEqual(result["ops"], ["FAIL"])
        self.assertTrue(result["done"] and result["failed"])
        self.assertFalse(result["planner_done"])
        self.assertEqual(self.env.commands, [("FAIL", 3)])
        self.assertEqual(self.meter.reconciled, 1)

    def test_external_and_internal_attempts_consume_one_shared_limit(self):
        def wait(agent, env):
            env.step("WAIT")
            return "", ["pyautogui.click(1, 2)", "not reached"]

        self.env.plan = [wait]
        result = self.run_one(remaining=2)
        self.assertEqual(result["internal_attempts"], 1)
        self.assertEqual(result["ops"], ["WAIT", "click"])
        self.assertEqual(result["attempts"], 2)
        self.assertTrue(result["exhausted"])
        self.assertEqual(len(self.env.commands), 2)
        self.assertEqual(self.meter.reconciled, 1)

    def test_last_internal_attempt_cannot_retry(self):
        def waiting(agent, env):
            try:
                env.step("WAIT")
            except Exception:
                pass
            self.fail("native parser continued after 30th environment attempt")

        self.env.plan = [waiting]
        self.assertTrue(self.run_one(remaining=1)["exhausted"])
        self.assertEqual(len(self.env.commands), 1)

    def test_live_state_and_history_resynchronize_between_bursts(self):
        self.env.plan = [("Action: calc_write()", ["native"])] * 6
        self.assertEqual(self.run_one()["ops"], ["office_tool"])
        first = self.runner.agent
        first._done_audit_budget_remaining = 1
        self.run_one(6)
        self.run_one(7)
        self.assertEqual([x[1] for x in first.seen], [0, 1, 2])
        with self.assertRaises(ValueError):
            self.run_one(8)
        self.history.append(dict(event=2, status="recent_edit"))
        self.run_one(10)
        second = self.runner.agent
        self.assertIsNot(first, second)
        self.assertEqual(second._done_audit_budget_remaining, 1)
        self.assertEqual(second.seen[0][1], 3)
        self.assertIn("recent_edit", second.seen[0][3])
        self.run_one(11)
        self.run_one(12)
        with self.assertRaises(ValueError):
            self.run_one(15)

    def test_deadline_before_entry_and_after_prediction(self):
        def late(agent, env):
            clock.return_value = 200
            return "", ["not executed"]

        self.env.plan = [late]
        with patch.object(native.time, "monotonic", return_value=5) as clock:
            self.assertTrue(self.run_one(deadline=100)["timed_out"])
            self.assertEqual(self.env.commands, [])
            other = native.NativeRescue(self.desktop, self.task, self.folder, self.meter)
            self.assertTrue(other.step([], 6, 8, 100)["timed_out"])
            self.assertFalse(self.meter.open)

    def test_scope_mismatch_and_worker_failure_restore_environment(self):
        with self.assertRaises(ValueError):
            native.NativeRescue(self.desktop, dict(self.task, id="other"), self.folder, self.meter)
        with self.assertRaises(IndexError):
            self.run_one()
        self.assertFalse(self.meter.open)
        self.assertNotIn("step", vars(self.env))
        self.assertFalse(self.env.require_a11y_tree)
        self.assertEqual(os.environ["PERCEIVER_ENABLED"], "0")
