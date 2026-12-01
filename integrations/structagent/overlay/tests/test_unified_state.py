import json
import os
import re
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from state_test_support import (Outcome, ProgressLedger, InitialContext, boundary, timeline,
                                method, StateAgent, TaskState, audit_stub)
from test_progressive import p

LOOP = 'mm_agents/structagent/loop.py'
PLANNER = 'mm_agents/structagent/core/planner/planner.py'


class UnifiedStateTests(unittest.TestCase):
    def setUp(self):
        self.outcome = Outcome('a', 'Only C20 has a green background', '')
        self.ledger = ProgressLedger(InitialContext(), [self.outcome])

    def test_typed_outcome_transitions_and_stale_receipt(self):
        self.outcome.apply_verification('verified', 2, {'source': 'boundary_verify'})
        self.outcome.apply_verification('contradicted', 3, {'verdict_reason': 'C9 also green'})
        self.outcome.apply_verification('verified', 2, {})
        self.assertEqual(self.outcome.state, 'reverted')
        self.assertFalse(self.ledger.can_accept_done_claim()[0])
        self.outcome.apply_verification('verified', 4, {})
        self.assertTrue(self.ledger.can_accept_done_claim()[0])

    def test_whole_task_counterexample_survives_local_success_and_unknown(self):
        self.outcome.apply_verification('verified', 7, {})
        task = self.ledger.task_verification
        task.record(dict(judgement='contradicted', reason='C9 is green too', evidence_ids=['current']), 7, 'audit7')
        self.outcome.apply_verification('verified', 9, {'verdict_reason': 'C20 green'})
        task.record(dict(judgement='unknown', reason='C9 is not visible'), 9, 'audit9')
        self.assertFalse(self.ledger.all_done())
        self.assertFalse(self.ledger.can_accept_done_claim()[0])
        self.assertTrue(self.ledger.can_accept_done_claim(require_task=False)[0])
        self.assertIn('C9 is green too', self.ledger.to_prompt_block())
        self.assertIn('NOT accepted', self.ledger.to_prompt_block())

    def test_final_resolution_requires_each_counterexample_and_current_evidence(self):
        blockers = [{'id': 'a7'}, {'id': 'a8'}]
        result = dict(judgement='verified', confidence='HIGH', evidence_ids=['current'])
        self.assertEqual(p.parse(json.dumps(result), ['current'], blockers=blockers)['judgement'], 'unknown')
        for citations in (['history_0'], [], ['missing']):
            result['resolved_blockers'] = [dict(id=b['id'], reason='fixed', evidence_ids=citations) for b in blockers]
            self.assertEqual(p.parse(json.dumps(result), ['current', 'history_0'], blockers=blockers)['judgement'], 'unknown')
        result['resolved_blockers'] = [dict(id=b['id'], reason='C9 default; C20 green', evidence_ids=['current']) for b in blockers]
        checked = p.parse(json.dumps(result), ['current'], blockers=blockers)
        self.assertEqual(checked['judgement'], 'verified')
        self.ledger.task_verification.blockers = blockers
        self.ledger.task_verification.record(checked, 10, 'audit10')
        self.assertEqual(self.ledger.task_verification.blockers, [])

    def test_scope_mismatch_cannot_promote_intro_or_refute_it_with_body(self):
        row = dict(outcome_id='intro', judgement='verified', confidence='HIGH', evidence_ids=['document_structure'])
        result = dict(judgement='contradicted', confidence='HIGH', evidence_ids=['document_structure'],
                      reason='Body is single spaced', outcome_results=[row])
        checked = p.parse(json.dumps(result), ['document_structure'], ['intro'])
        self.assertEqual(checked['judgement'], 'unknown')
        self.assertEqual(checked['outcome_results'], [])
        result['judgement'] = 'verified'
        checked = p.parse(json.dumps(result), ['document_structure'], ['intro'])
        self.assertEqual(checked['judgement'], 'verified')

    def test_ledger_round_trip_preserves_task_conflicts_and_execution(self):
        self.ledger.execution = dict(route='progress_only', status='complete', reason='dialog opened',
                                     subgoal='Open Format', targets=['a'], step=4)
        self.ledger.task_verification.record(dict(judgement='contradicted', reason='C9 green'), 7, 'audit7')
        restored = ProgressLedger.from_dict(self.ledger.to_dict())
        self.assertEqual(restored.task_verification.blockers, self.ledger.task_verification.blockers)
        self.assertEqual(restored.render_execution_feedback(), self.ledger.render_execution_feedback())

    def test_navigation_and_recovery_do_not_verify_or_spend_budget(self):
        run = method(LOOP, '_verify_actor_loop_exit_for_planner')
        for purpose, status, route in [('progress', 'complete', 'progress_only'),
                                       ('outcome', 'no_effect', 'recovery_feedback'),
                                       ('outcome', 'blocked', 'recovery_feedback')]:
            with self.subTest(purpose=purpose, status=status):
                agent = StateAgent(ledger=self.ledger, current_subgoal_targets=['a'],
                    current_subgoal_purpose=purpose, current_subgoal='Open Format',
                    _actor_burst_state=SimpleNamespace(last_verdict=status, last_reason='details'),
                    _run_boundary_verify=Mock())
                agent.task_state.budget.calls = 2
                agent.task_state.budget.scope_attempts = {'entire_task': 1}
                run(agent, SimpleNamespace(step_idx=5, env=None), 'exit')
                agent._run_boundary_verify.assert_not_called()
                self.assertEqual(self.ledger.execution['route'], route)
                self.assertEqual(agent.task_state.budget.calls, 2)
                self.assertEqual(agent.task_state.budget.scope_attempts, {'entire_task': 1})
                self.assertEqual(self.outcome.state, 'pending')

    def test_navigation_can_itself_be_the_required_outcome(self):
        run = method(LOOP, '_verify_actor_loop_exit_for_planner')
        agent = StateAgent(ledger=self.ledger, current_subgoal_targets=['a'],
            current_subgoal_purpose='outcome', current_subgoal='Leave Vignette dialog open',
            _actor_burst_state=SimpleNamespace(last_verdict='complete', last_reason='dialog visible'),
            _run_boundary_verify=Mock())
        run(agent, SimpleNamespace(step_idx=5, env=None), 'complete')
        agent._run_boundary_verify.assert_called_once()

    def test_plan_purpose_is_semantic_and_safe_for_legacy_plans(self):
        parse = method(PLANNER, '_pa_parse_plan_into_subgoals')
        plan = ('<step target="a" purpose="progress"><text>Open Format</text></step>'
                '<step target="a" purpose="outcome"><text>Open Vignette</text></step>'
                '<step target="a"><text>Apply</text></step>'
                '<step target="a" purpose="garbage"><text>Apply</text></step>')
        rows = parse(SimpleNamespace(_SUBGOAL_SKIP_RE=re.compile(r'^$')), plan)
        self.assertEqual([r['purpose'] for r in rows], ['progress', 'outcome', 'progress', 'progress'])

    def test_native_verdict_classifies_unknown_refutation_and_technical_failure(self):
        for raw, expected in [('garbage', 'technical_error'), ('[]', 'technical_error'),
                               ('uncertain', 'unknown'), ('not_verified', 'contradicted'), ('verified', 'verified')]:
            reply = json.dumps([dict(outcome_id='a', obs_verdict=raw)]) if raw not in ('garbage', '[]') else raw
            model = Mock(return_value=reply)
            verdict = boundary.verify_milestone([self.outcome], boundary.VerifyContext(domain='os'), model, 'test')[0]
            self.assertEqual(verdict.judgement, expected)
            model.assert_called_once()

    def test_native_refutation_and_technical_error_never_trigger_progressive(self):
        for judgement in ('contradicted', 'technical_error'):
            self.outcome.apply_verification(judgement, 1, {})
            with patch.object(p, 'audit') as audit:
                p.recover_pending(StateAgent(), None, {}, 1, [self.outcome], 'done_rejected')
            audit.assert_not_called()

    def test_recovered_boundary_return_and_planner_agree_with_ledger(self):
        run = method(LOOP, '_run_boundary_verify')
        agent = StateAgent(_candidate_step=SimpleNamespace(a11y='', screenshot_b64='image'),
            _current_domain='os', _physical_domain=None, current_subgoal='target', timeline=[],
            _verifier_memory_on=False, instruction='task', current_subgoal_expected_post_state='done',
            actor_history=[], _current_snapshot=None, call_llm=None, verifier_model='test', ledger=self.ledger)
        native = boundary.MilestoneVerdict('a', False, reason='not visible', judgement='unknown')
        def recover(*args):
            self.outcome.apply_verification('verified', 3, dict(source='progressive_verification', verdict_reason='live probe confirms'))
        modules = {
            'mm_agents.structagent.core.verifier.boundary_verify': SimpleNamespace(
                verify_milestone=Mock(return_value=[native]), VerifyContext=boundary.VerifyContext,
                allowed_probes_for_domain=lambda _: []),
            'mm_agents.structagent.ledger.core.ledger': SimpleNamespace(OUTCOME_VERIFIED='verified'),
            'mm_agents.structagent.ledger.support.a11y_prefilter': SimpleNamespace(prefilter_linearized_a11y=lambda **k: ''),
            'mm_agents.structagent.core.final_audit.progressive': SimpleNamespace(recover_pending=recover),
        }
        with patch.dict(sys.modules, modules), patch.dict(os.environ, {'FUSION_PROGRESSIVE': '1'}):
            result = run(agent, [self.outcome], 3, None, dump_name='test.json', dump_targets=['a'])
        self.assertTrue(result[0].verified)
        self.assertEqual(result[0].reason, 'live probe confirms')
        self.assertEqual(agent._replans_since_last_progress, 0)
        self.ledger.execution = dict(route='outcome_check', targets=['a'], status='complete', reason='', subgoal='target')
        self.assertIn('a: verified; judgement=verified', self.ledger.render_execution_feedback())
        self.assertNotIn('not visible', self.ledger.render_execution_feedback())

    def test_same_step_recovery_is_idempotent(self):
        agent = StateAgent()
        with patch.object(p, 'audit', side_effect=audit_stub(agent)) as audit:
            p.recover_pending(agent, None, {}, 3, [self.outcome], 'boundary_insufficient')
            p.recover_pending(agent, None, {}, 3, [self.outcome], 'done_rejected')
        audit.assert_called_once()

    def test_task_audit_known_counterexample_uses_existing_call(self):
        self.outcome.apply_verification('verified', 7, {})
        self.ledger.task_verification.record(dict(judgement='contradicted', reason='C9 green'), 7, 'audit7')
        with tempfile.TemporaryDirectory() as directory:
            def model(payload, *_):
                prompt = json.loads(payload['messages'][0]['content'][0]['text'])
                self.assertEqual(prompt['unresolved_counterexamples'][0]['id'], 'audit7')
                return json.dumps(dict(judgement='verified', confidence='HIGH', evidence_ids=['current'],
                    resolved_blockers=[dict(id='audit7', reason='C9 default; only C20 green', evidence_ids=['current'])]))
            agent = StateAgent(ledger=self.ledger, _results_dir=directory, verifier_model='test', call_llm=Mock(side_effect=model))
            snap = SimpleNamespace(task_instruction='Only maximum green', recent_screenshots_b64=[])
            p.__package__ = 'fusion_test'
            with patch.dict(sys.modules, {'fusion_test.snapshot': SimpleNamespace(build_snapshot_from_live_state=lambda _: snap)}):
                result = p.completion_gate(agent, None, {'screenshot': b'fixed'}, 9, True, '')
            self.assertTrue(result[0])
            agent.call_llm.assert_called_once()
            self.assertEqual(agent.task_state.budget.calls, 1)
            self.assertTrue(self.ledger.all_done())

    def test_keynode_and_verifier_share_state_transition(self):
        kn = timeline.KeyNode('outcome_satisfied', 'a', 'C20 green', 'HIGH', 1)
        self.outcome.apply_keynode(kn, 1)
        self.assertTrue(self.outcome.is_verified())
        self.assertEqual(self.outcome.last_verifier_trace['judgement'], 'verified')

    def test_negative_trace_cannot_retain_a_positive_compatibility_flag(self):
        self.outcome.apply_verification('verified', 1, {})
        self.outcome.apply_verification('contradicted', 2, dict(self.outcome.last_verifier_trace))
        self.assertFalse(self.outcome.last_verifier_trace['verified'])
        self.assertIs(self.outcome.last_verifier_trace['verdict'], False)
        self.outcome.apply_verification('technical_error', 3, {})
        self.assertIsNone(self.outcome.last_verifier_trace['verdict'])
        self.assertFalse(self.ledger.all_done())

    def test_long_counterexample_and_repair_survive_planner_render(self):
        reason = 'Observed properties: ' + 'unchanged; ' * 80 + 'Scale the LAYER, not the crop rectangle.'
        self.ledger.task_verification.record(dict(judgement='contradicted', reason=reason), 43, 'gimp43')
        self.assertIn(reason, self.ledger.to_prompt_block())

    def test_technical_failure_does_not_open_evidence_stages(self):
        with tempfile.TemporaryDirectory() as directory:
            model = Mock(side_effect=RuntimeError('transport unavailable'))
            agent = StateAgent(ledger=self.ledger, _results_dir=directory, verifier_model='test', call_llm=model)
            snap = SimpleNamespace(task_instruction='Task', recent_screenshots_b64=['old', 'current'])
            p.__package__ = 'fusion_test'
            with patch.dict(sys.modules, {'fusion_test.snapshot': SimpleNamespace(build_snapshot_from_live_state=lambda _: snap)}), \
                    patch.object(p, 'refresh_structure') as refresh:
                result = p.audit(agent, None, {'screenshot': b'image'}, 1)
            self.assertFalse(result[0])
            model.assert_called_once()
            refresh.assert_not_called()
            self.assertEqual(agent.task_state.budget.calls, 1)
            self.assertIn('technical_error', self.ledger.task_verification.rejection_reason())

    def test_twelve_call_cap_and_three_scope_rounds_are_unchanged(self):
        with tempfile.TemporaryDirectory() as directory:
            def model(payload, *_):
                prompt = json.loads(payload['messages'][0]['content'][0]['text'])
                result = dict(judgement='verified', confidence='HIGH', evidence_ids=['current'])
                result['outcome_results'] = [dict(outcome_id=t['outcome_id'], **result) for t in prompt['targets']]
                return json.dumps(result)
            agent = StateAgent(_results_dir=directory, verifier_model='test', call_llm=Mock(side_effect=model))
            snap = SimpleNamespace(task_instruction='Task', recent_screenshots_b64=[])
            p.__package__ = 'fusion_test'
            with patch.dict(sys.modules, {'fusion_test.snapshot': SimpleNamespace(build_snapshot_from_live_state=lambda _: snap)}):
                for i in range(12):
                    self.assertTrue(p.audit(agent, None, {'screenshot': str(i).encode()}, i,
                                            [Outcome(str(i), 'target', '')])[0])
                self.assertEqual(p.audit(agent, None, {'screenshot': b'13'}, 13, [self.outcome])[:2], (False, True))
                self.assertEqual(agent.call_llm.call_count, 12)
                # New episode with the same instruction must not inherit quotas.
                agent.task_state = TaskState()
                agent.call_llm.reset_mock()
                for i in range(3):
                    self.assertTrue(p.audit(agent, None, {'screenshot': str(i).encode()}, i, [self.outcome])[0])
                self.assertEqual(p.audit(agent, None, {'screenshot': b'fourth'}, 4, [self.outcome])[:2], (False, True))
                self.assertEqual(agent.call_llm.call_count, 3)

    def test_progress_to_outcome_queue_clears_only_execution_not_counterexamples(self):
        pop = method('mm_agents/structagent/core/recovery/dispatcher.py', '_pop_next_subgoal')
        self.ledger.task_verification.record(dict(judgement='contradicted', reason='C9 green'), 7, 'audit7')
        self.ledger.execution = dict(route='progress_only')
        agent = StateAgent(ledger=self.ledger, subgoal_queue=['Open Format', 'Clear C9'],
            subgoal_expected_post_states=['dialog', 'default color'], subgoal_apps=[None, None],
            subgoal_targets=[['a'], ['a']], subgoal_purposes=['progress', 'outcome'])
        pop(agent, step_idx=8)
        self.assertEqual(agent.current_subgoal_purpose, 'progress')
        self.assertFalse(self.ledger.execution)
        pop(agent, step_idx=9)
        self.assertEqual(agent.current_subgoal_purpose, 'outcome')
        self.assertIn('C9 green', self.ledger.task_verification.rejection_reason())

    def test_existing_positive_boundary_has_one_call_and_no_supplement(self):
        run = method(LOOP, '_run_boundary_verify')
        model = Mock(return_value=json.dumps([dict(outcome_id='a', obs_verdict='verified',
                                                   reason='Only C20 green', evidence='C20')]))
        agent = StateAgent(_candidate_step=SimpleNamespace(a11y='', screenshot_b64='image'),
            _current_domain='os', _physical_domain=None, current_subgoal='target', timeline=[],
            _verifier_memory_on=False, instruction='task', current_subgoal_expected_post_state='done',
            actor_history=[], _current_snapshot=None, call_llm=model, verifier_model='test', ledger=self.ledger,
            _replans_since_last_progress=3)
        modules = {
            'mm_agents.structagent.core.verifier.boundary_verify': boundary,
            'mm_agents.structagent.ledger.core.ledger': SimpleNamespace(OUTCOME_VERIFIED='verified'),
            'mm_agents.structagent.ledger.support.a11y_prefilter': SimpleNamespace(prefilter_linearized_a11y=lambda **k: ''),
            'mm_agents.structagent.core.final_audit.progressive': p,
        }
        with patch.dict(sys.modules, modules), patch.dict(os.environ, {'FUSION_PROGRESSIVE': '1'}), patch.object(p, 'audit') as audit:
            verdicts = run(agent, [self.outcome], 1, None, dump_name='test.json', dump_targets=['a'])
        model.assert_called_once()
        audit.assert_not_called()
        self.assertTrue(verdicts[0].verified)
        self.assertEqual(agent._replans_since_last_progress, 0)

    def test_done_does_not_repeat_same_observation_boundary_check(self):
        run = method(LOOP, '_boundary_verify_done_leaves')
        self.outcome.apply_verification('unknown', 3, {'source': 'boundary_verify'})
        agent = SimpleNamespace(ledger=self.ledger, _run_boundary_verify=Mock(return_value=[]))
        run(agent, {}, 3)
        agent._run_boundary_verify.assert_not_called()
        run(agent, {}, 4)
        agent._run_boundary_verify.assert_called_once()

    def test_progressive_deduplicates_overlapping_target_sets(self):
        second = Outcome('b', 'target b', '')
        agent = StateAgent()
        with patch.object(p, 'audit', side_effect=audit_stub(agent)) as audit:
            p.recover_pending(agent, None, {}, 3, [self.outcome], 'boundary_insufficient')
            p.recover_pending(agent, None, {}, 3, [self.outcome, second], 'done_rejected')
        self.assertEqual([o.id for o in audit.call_args.kwargs['outcomes']], ['b'])

    def test_done_counters_commit_only_final_disposition(self):
        run = method(LOOP, '_pa_advance_or_finish')
        for accepted in (False, True):
            with self.subTest(accepted=accepted):
                self.outcome.done_rejected_count = 0
                agent = SimpleNamespace(ledger=self.ledger, _done_rejected_count=0,
                    _check_done_acceptance=Mock(return_value=(False, 'pending')),
                    _pa_call_planner=Mock(return_value=(None, 'DONE')), actions=[],
                    _is_text_answer_task=False, _is_mmina_task=False, all_done_after_step=False)
                gate = Mock(return_value=(accepted, False, 'whole-task rejection' if not accepted else ''))
                modules = {'mm_agents.structagent.core.final_audit.progressive': SimpleNamespace(completion_gate=gate)}
                with patch.dict(sys.modules, modules), patch.dict(os.environ, {'FUSION_PROGRESSIVE': '1'}):
                    run(agent, SimpleNamespace(instruction='task', obs={}, env=None, step_idx=4), None, 'DONE', False)
                self.assertEqual(agent._done_rejected_count, 0 if accepted else 1)
                self.assertEqual(self.outcome.done_rejected_count, 0 if accepted else 1)
                self.assertEqual(agent.all_done_after_step, accepted)
                self.assertEqual(agent._pa_call_planner.call_count, 0 if accepted else 1)

    def test_latest_typed_receipt_overrides_historical_evidence(self):
        self.outcome.verify = boundary.VerifySpec(kind='file_grep', file_path='/tmp/a', patterns=['x'])
        self.outcome.evidence = [SimpleNamespace(verifier_trace={'verdict_reason': 'STALE_REASON'})]
        self.outcome.apply_verification('contradicted', 2, {'verdict_reason': 'CURRENT_REASON'})
        rendered = timeline.render_verifier_feedback(self.outcome)
        self.assertIn('CURRENT_REASON', rendered)
        self.assertNotIn('STALE_REASON', rendered)

    def test_reverted_target_can_be_rechecked_on_later_unknown_observation(self):
        self.outcome.apply_verification('verified', 1, {})
        self.outcome.apply_verification('contradicted', 2, {'verdict_reason': 'C9 green'})
        agent = StateAgent()
        result = dict(
            judgement='verified', outcome_results=[dict(outcome_id='a', judgement='verified',
            reason='C9 repaired', confidence='HIGH', evidence_ids=['current'])])
        with patch.object(p, 'audit', side_effect=audit_stub(agent, result, 'new_audit')) as audit:
            p.recover_pending(agent, None, {}, 2, [self.outcome], 'boundary_insufficient')
            audit.assert_not_called()
            self.outcome.apply_verification('unknown', 3, {'source': 'boundary_verify'})
            p.recover_pending(agent, None, {}, 3, [self.outcome], 'boundary_insufficient')
            audit.assert_called_once()
        self.assertTrue(self.outcome.is_verified())

    def test_legacy_done_cannot_resurrect_explicitly_reverted_outcome(self):
        self.outcome.apply_verification('verified', 1, {})
        self.outcome.apply_verification('contradicted', 2, {})
        payload = self.ledger.to_dict()
        payload['done'] = [dict(outcome_id='a', verified_at_step=1,
                               verified_at_subgoal='target', evidence='old evidence')]
        self.assertEqual(ProgressLedger.from_dict(payload).get('a').state, 'reverted')
        payload['outcome_cache'] = dict(states={'a': 'verified'})
        self.assertEqual(ProgressLedger.from_dict(payload).get('a').state, 'reverted')
        del payload['required_outcomes'][0]['state']
        self.assertEqual(ProgressLedger.from_dict(payload).get('a').state, 'verified')
        del payload['outcome_cache']
        self.assertEqual(ProgressLedger.from_dict(payload).get('a').state, 'verified')


if __name__ == '__main__':
    unittest.main()
