import importlib
import sys
import types
import unittest
from copy import deepcopy
from unittest.mock import patch

from state_test_support import (
    TaskState, StateAgent, Outcome, ProgressLedger, InitialContext, method, package, ROOT,
)


class TaskStateTests(unittest.TestCase):
    def setUp(self):
        self.outcome = Outcome('a', 'Required property', '')
        self.ledger = ProgressLedger(InitialContext(), [self.outcome])
        self.agent = StateAgent(ledger=self.ledger)
        self.state = self.agent.task_state

    def begin(self, outcomes=(), step=1, image='image'):
        attempt = self.state.begin_audit('Task', outcomes, step, 'test')
        self.state.start_evidence({'current': image}, {'history_0': 'old'}, {})
        self.state.advance_stage()
        return attempt

    def reply(self, judgement='unknown', **extra):
        signature = self.state.evidence_signature()
        event = self.state.reserve_call({'stage': self.state.attempt.stage})
        result = dict(judgement=judgement, confidence='HIGH', evidence_ids=['current'], **extra)
        if result.get('technical_error'):
            event['error'] = 'transport error'
        self.state.record_result(result, signature, event)
        return signature

    def test_agent_ledger_is_an_alias_not_a_second_owner(self):
        self.assertIs(self.agent.ledger, self.state.ledger)
        self.assertNotIn('ledger', vars(self.agent))
        replacement = ProgressLedger(InitialContext(), [])
        self.agent.ledger = replacement
        self.assertIs(self.state.ledger, replacement)
        self.state.ledger = self.ledger
        self.assertIs(self.agent.ledger, self.ledger)

    def test_native_result_and_execution_share_ledger_without_debt_or_budget(self):
        self.state.record_execution(route='outcome_check', targets=['a'], status='complete',
                                    subgoal='Required property', reason='Observed')
        self.state.commit_outcome(self.outcome, 'verified', 1, {'source': 'boundary_verify'})
        self.assertTrue(self.agent.ledger.get('a').is_verified())
        self.assertIn('a: verified', self.agent.ledger.render_execution_feedback())
        self.assertEqual(self.state.budget.calls, 0)
        self.assertFalse(self.state.budget.scope_attempts)
        self.assertIsNone(self.state._debt)

    def test_unknown_result_commits_cache_debt_and_stage_in_one_transition(self):
        attempt = self.begin([self.outcome])
        signature = self.reply(history_ids=['history_0'])
        debt = self.state.debt.state_for(attempt.scope, self.state.semantic_id)
        self.assertEqual(debt.consecutive_unknown, 1)
        self.assertEqual(self.state.budget.calls, 1)
        self.assertEqual(attempt.stage, 'static')
        self.assertEqual(self.state.evidence_results[signature], attempt.result)
        self.assertIs(attempt.events[-1]['result'], attempt.result)
        self.assertEqual(attempt.events[-1]['debt_action'], attempt.debt_action)
        self.assertEqual(self.state.advance_stage(), 'retrospection')
        self.assertTrue(self.state.select_history())
        self.assertEqual(attempt.available, {'current', 'history_0'})
        self.assertEqual(self.state.budget.calls, 1)

    def test_fresh_evidence_advances_original_debt_algorithm(self):
        attempt = self.begin()
        self.reply(history_ids=['history_0'])
        self.state.advance_stage()
        self.state.select_history()
        self.reply(probe_kind='accessibility')
        self.assertEqual(self.state.advance_stage(), 'probe')
        self.state.attach_evidence(probe={'accessibility_tree': 'required property'}, source='accessibility')
        self.reply('verified')
        debt = self.state.debt.state_for(attempt.scope, self.state.semantic_id)
        self.assertEqual(debt.consecutive_unknown, 0)
        self.assertEqual(debt.debt_score, 0)
        self.assertEqual(debt.attempted_sources, {'screenshot', 'accessibility_tree'})
        self.assertEqual(self.state.finish_audit(), (True, False))
        self.assertEqual(self.state.budget.calls, 3)
        self.assertEqual(self.ledger.task_verification.last_result['judgement'], 'verified')
        self.assertIsNone(self.state.advance_stage())

    def test_identical_evidence_skip_does_not_charge_or_update_debt(self):
        attempt = self.begin()
        self.reply(history_ids=['history_0'])
        self.state.finish_audit()
        debt = self.state.debt.state_for(attempt.scope, self.state.semantic_id)
        before = deepcopy(vars(debt))
        second = self.begin(step=2)
        self.assertTrue(self.state.reuse_evidence(self.state.evidence_signature()))
        self.assertEqual(self.state.budget.calls, 1)
        self.assertEqual(vars(debt), before)
        self.assertEqual(second.result['judgement'], 'unknown')
        self.assertEqual(second.result['history_ids'], ['history_0'])
        self.assertEqual(self.state.budget.scope_attempts['entire_task'], 2)

    def test_technical_error_charges_call_but_not_semantic_debt_or_cache(self):
        self.begin([self.outcome])
        signature = self.reply(technical_error=True, reason='transport error')
        self.assertIsNone(self.state.advance_stage())
        self.assertIsNone(self.state.reserve_call({}))
        self.assertEqual(self.state.finish_audit(), (False, False))
        self.state.commit_audit_targets([self.outcome])
        self.assertEqual(self.state.budget.calls, 1)
        self.assertIsNone(self.state._debt)
        self.assertNotIn(signature, self.state.evidence_results)
        self.assertEqual(self.state.attempt.status, 'technical_failure')
        self.assertEqual(self.outcome.last_verifier_trace['judgement'], 'technical_error')
        self.assertIsNone(self.state.advance_stage())

    def test_scope_budget_and_evidence_cache_are_isolated_but_calls_shared(self):
        first = self.begin([self.outcome])
        signature = self.reply()
        self.state.finish_audit()
        second = self.begin()
        self.assertNotEqual(second.scope, first.scope)
        self.assertNotEqual(self.state.evidence_signature(), signature)
        self.assertFalse(self.state.reuse_evidence(self.state.evidence_signature()))
        self.reply()
        self.assertEqual(self.state.budget.calls, 2)
        self.assertEqual(self.state.budget.scope_attempts, {'["a"]': 1, 'entire_task': 1})
        self.assertIsNot(self.state.debt.state_for(first.scope, self.state.semantic_id),
                         self.state.debt.state_for(second.scope, self.state.semantic_id))

    def test_conclusive_result_closes_evidence_stages_before_final_commit(self):
        for judgement in ('verified', 'contradicted'):
            with self.subTest(judgement=judgement):
                self.begin(image=judgement)
                self.reply(judgement)
                self.assertIsNone(self.state.advance_stage())
                self.assertIsNone(self.state.reserve_call({}))
                self.state.finish_audit()

    def test_ledger_attachment_cannot_reset_evidence_budget(self):
        self.begin()
        self.reply()
        budget, debt, cache = self.state.budget, self.state.debt, self.state.evidence_results
        self.agent.ledger = None
        self.agent.ledger = self.ledger
        self.assertIs(self.state.budget, budget)
        self.assertIs(self.state.debt, debt)
        self.assertIs(self.state.evidence_results, cache)
        self.assertEqual(self.state.budget.calls, 1)

    def test_blocked_fourth_attempt_cannot_call_or_forge_a_final_verdict(self):
        for step in range(3):
            self.begin(step=step, image=str(step))
            self.reply()
            self.state.finish_audit()
        last = deepcopy(self.ledger.task_verification.last_result)
        denied = self.state.begin_audit('Task', [], 4, 'task_done')
        self.assertFalse(denied.admitted)
        self.assertIsNone(self.state.advance_stage())
        self.assertIsNone(self.state.reserve_call({}))
        self.assertEqual(self.state.finish_audit(), (False, True))
        self.assertEqual(self.ledger.task_verification.last_result, last)
        self.assertEqual(self.state.budget.calls, 3)

    def test_local_success_cannot_erase_global_counterexample_or_its_budget(self):
        whole = self.begin()
        self.reply('contradicted', reason='Wrong object also changed')
        self.state.finish_audit()
        blockers = deepcopy(self.state.blockers)
        local = self.begin([self.outcome], step=2, image='repaired target')
        self.reply('verified', outcome_results=[dict(outcome_id='a', judgement='verified',
            confidence='HIGH', evidence_ids=['current'], reason='Required property present')])
        self.state.finish_audit()
        self.state.commit_audit_targets([self.outcome])
        self.assertTrue(self.outcome.is_verified())
        self.assertFalse(self.ledger.all_done())
        self.assertEqual(self.ledger.task_verification.blockers, blockers)
        self.assertEqual(self.state.budget.scope_attempts[whole.scope], 1)
        self.assertEqual(self.state.budget.scope_attempts[local.scope], 1)

    def test_no_new_evidence_debt_escalation_does_not_add_new_strategy_calls(self):
        attempt = self.begin()
        actions = []
        for _ in range(6):
            # Exercise the unchanged StateGuard policy directly; the normal
            # orchestrator skips identical evidence before reserving a call.
            self.reply()
            actions.append(attempt.debt_action)
        self.assertEqual(actions, ['normal', 'normal', 'mark_suspicious',
                                  'reground_contract', 'switch_strategy', 'unverifiable'])
        self.assertEqual(self.state.finish_audit(), (False, True))
        self.assertEqual(self.state.budget.calls, 6)

    def test_production_reset_replaces_entire_root_even_for_same_instruction(self):
        reset = method('mm_agents/structagent/loop.py', '_reset_task_state')
        packages = {'mm_agents.structagent': package}
        for name in ('actor', 'recovery'):
            key = 'mm_agents.structagent.core.' + name
            packages[key] = types.ModuleType(key)
            packages[key].__path__ = [str(ROOT / 'mm_agents/structagent/core' / name)]
        with patch.dict(sys.modules, packages):
            burst = importlib.import_module('mm_agents.structagent.core.actor.burst_state')
            recovery = importlib.import_module('mm_agents.structagent.core.recovery.state')
            timeline = importlib.import_module('mm_agents.structagent.ledger.core.timeline')
        reset.__globals__.update(ActorBurstState=burst.ActorBurstState, RecoveryState=recovery.RecoveryState)
        self.begin()
        self.reply()
        self.state.claim_unknown_targets([self.outcome], 1)
        self.agent.enable_done_auditor = True
        self.agent.done_auditor_max_per_task = 10
        with patch.dict(sys.modules, {'mm_agents.structagent.ledger.core.timeline': timeline}):
            reset(self.agent)
        fresh = self.agent.task_state
        self.assertIsNot(fresh, self.state)
        self.assertIsNone(self.agent.ledger)
        self.assertIsNone(fresh.attempt)
        self.assertIsNone(fresh._debt)
        self.assertFalse(fresh.boundary_checks)
        self.assertFalse(fresh.evidence_results)
        self.assertEqual(fresh.budget.calls, 0)
        self.assertEqual(self.agent._done_audit_budget_remaining, 10)
        fresh.begin_audit('Task', [], 1, 'task_done')
        self.assertEqual(fresh.attempt.number, 1)


if __name__ == '__main__':
    unittest.main()
