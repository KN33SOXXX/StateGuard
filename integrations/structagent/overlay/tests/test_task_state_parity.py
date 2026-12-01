"""Offline differential replay against the frozen pre-migration implementation.

No model, GUI or remote service is used. Compare full request payloads, receipts,
ledger feedback, StateGuard debt and budgets, not just success booleans.
"""
import hashlib
import ast
import importlib.util
import inspect
import json
import sys
import tempfile
import unittest
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from state_test_support import ROOT, StateAgent, TaskState, Outcome, ProgressLedger, InitialContext
from test_progressive import p
from lib_episode_budget import EpisodeStopped

REFERENCE = ROOT / 'tests/fixtures/progressive_before_task_state.py'
spec = importlib.util.spec_from_file_location('fusion_test.reference_progressive', REFERENCE)
reference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reference)


def verdict(judgement='verified', evidence='current', **extra):
    return dict(judgement=judgement, confidence='HIGH', evidence_ids=[evidence],
                reason='Observed required properties', **extra)


def cases():
    unknown = dict(judgement='unknown', confidence='LOW', reason='Need evidence')
    return [
        dict(name='static_success', responses=[verdict()], expected_calls=1),
        dict(name='static_refutation', responses=[verdict('contradicted')], expected_calls=1),
        dict(name='selected_history', history=['old', 'current'],
             responses=[dict(unknown, history_ids=['history_0']), verdict(evidence='history_0')], expected_calls=2),
        dict(name='history_then_accessibility', history=['old', 'current'],
             responses=[dict(unknown, history_ids=['history_0']), dict(unknown, probe_kind='accessibility'),
                        verdict(evidence='accessibility')], expected_calls=3),
        dict(name='file_metadata', instruction='Save to /home/user/test.txt',
             responses=[dict(unknown, probe_path='/home/user/test.txt'), verdict(evidence='file_metadata')], expected_calls=2),
        dict(name='live_document_structure', structure='paragraph 0 lh=200',
             responses=[dict(unknown, probe_kind='document_structure'), verdict(evidence='document_structure')], expected_calls=2),
        dict(name='unknown_skip_and_three_round_stop', rounds=4, same_image=True,
             responses=[unknown], expected_calls=1),
        dict(name='cached_acquisition_requests', rounds=2, same_image=True, history=['old', 'current'],
             responses=[dict(unknown, history_ids=['history_0']), dict(unknown, probe_kind='accessibility'), unknown],
             expected_calls=3),
        dict(name='malformed_response_can_retry', rounds=2, same_image=True,
             responses=['not JSON', verdict()], expected_calls=2),
        dict(name='transport_failure_can_retry', rounds=2, same_image=True,
             responses=[RuntimeError('transport unavailable'), verdict()], expected_calls=2),
        dict(name='local_then_final_success', mode='completion', responses=[verdict(), verdict()], expected_calls=2),
        dict(name='partial_target_coverage', mode='recover', target_ids=['a', 'b'], responses=[dict(
             unknown, outcome_results=[dict(outcome_id='a', **verdict())])], expected_calls=1),
        dict(name='unrelated_refutation_cannot_promote_target', mode='recover', responses=[dict(
             verdict('contradicted'), outcome_results=[dict(outcome_id='a', **verdict())])], expected_calls=1),
        dict(name='repair_whole_task_counterexample', rounds=2, responses=[verdict('contradicted'), verdict(
             resolved_blockers=[dict(id='audit0000', reason='Wrong object repaired', evidence_ids=['current'])])],
             expected_calls=2),
        dict(name='twelve_shared_calls_across_scopes', rounds=13, mode='scope_sequence', expected_calls=12),
        dict(name='fourth_scope_round_denied', rounds=4, mode='target_audit', expected_calls=3),
        dict(name='same_step_overlap_deduplicated', rounds=2, same_image=True, same_step=True,
             mode='recover', responses=[unknown], expected_calls=1),
        dict(name='empty_evidence_remains_unknown', empty_evidence=True, responses=[unknown], expected_calls=1),
    ]


def replay(module, case):
    with tempfile.TemporaryDirectory() as directory:
        outcomes = [Outcome(i, 'Required property ' + i, '') for i in case.get('target_ids', ['a'])]
        ledger = ProgressLedger(InitialContext(), outcomes)
        agent = StateAgent(ledger=ledger, _results_dir=directory, verifier_model='same-local-verifier')
        payloads, results, probe_calls, artifacts = [], [], [], []
        replies = iter(case.get('responses', []))

        def model(payload, model_name):
            payloads.append(deepcopy((payload, model_name)))
            prompt = json.loads(payload['messages'][0]['content'][0]['text'])
            response = next(replies) if 'responses' in case else verdict()
            if isinstance(response, Exception):
                raise response
            if isinstance(response, str):
                return response
            response = deepcopy(response)
            if prompt['targets'] and 'outcome_results' not in response:
                response['outcome_results'] = [dict(outcome_id=t['outcome_id'], **response)
                                              for t in prompt['targets']]
            return json.dumps(response)

        def probe(kind, response):
            probe_calls.append(kind)
            return response

        def structure(*args):
            probe_calls.append('document_structure')
            text = case.get('structure')
            return {'document_structure': {'text': text, 'observed_step': args[2],
                    'source': 'independent_live_office_probe', 'scope': 'open_document_not_disk'}} if text else {}

        agent.call_llm = model
        env = SimpleNamespace(controller=SimpleNamespace(
            get_accessibility_tree=lambda: probe('accessibility', '<text>Required property</text>'),
            execute_python_command=lambda code: probe(code, dict(returncode=0, output='exists=true'))))
        snapshot = SimpleNamespace(task_instruction=case.get('instruction', 'Task'),
                                   recent_screenshots_b64=case.get('history', []))
        module.__package__ = 'fusion_test'
        ids = iter(f'audit{i:04d}' for i in range(100))
        uuid_module = reference.uuid if module is reference else inspect.unwrap(TaskState.begin_audit).__globals__['uuid']
        with patch.dict(sys.modules, {'fusion_test.snapshot': SimpleNamespace(
                build_snapshot_from_live_state=lambda _: snapshot)}), \
                patch.object(module, 'refresh_structure', side_effect=structure), \
                patch.object(uuid_module, 'uuid4', side_effect=lambda: SimpleNamespace(hex=next(ids))):
            for i in range(case.get('rounds', 1)):
                step = 0 if case.get('same_step') else i
                obs = {} if case.get('empty_evidence') else dict(
                    screenshot=b'image' if case.get('same_image') else f'image{i}'.encode())
                mode = case.get('mode', 'audit')
                try:
                    if mode == 'completion':
                        result = module.completion_gate(agent, env, obs, step, False, 'pending')
                    elif mode == 'recover':
                        result = module.recover_pending(agent, env, obs, step, outcomes, 'boundary_insufficient')
                    elif mode == 'scope_sequence':
                        result = module.audit(agent, env, obs, step, [Outcome(str(i), 'target', '')])
                    else:
                        result = module.audit(agent, env, obs, step, outcomes if mode == 'target_audit' else ())
                except EpisodeStopped as exc:
                    result = (exc.reason, exc.details)
                results.append(result)
        artifacts = [json.loads(f.read_text()) for f in sorted(Path(directory).glob('progressive_verification/*.json'))]
        if module is reference:
            calls, scopes = agent._fusion_calls, agent._fusion_scope_attempts
            tracker, semantic_id = agent._fusion_debt, agent._fusion_semantic_id
        else:
            calls, scopes = agent.task_state.budget.calls, agent.task_state.budget.scope_attempts
            tracker, semantic_id = agent.task_state.debt, agent.task_state.semantic_id
        debt = {scope: asdict(tracker.state_for(scope, semantic_id)) for scope in scopes}
        return dict(payloads=payloads, results=results, artifacts=artifacts, probe_calls=probe_calls,
                    calls=calls, scopes=scopes, debt=debt,
                    outcomes=[(o.state, o.last_verifier_trace) for o in outcomes],
                    task_verification=asdict(ledger.task_verification),
                    planner_feedback=ledger.to_prompt_block())


class TaskStateParityTests(unittest.TestCase):
    def test_acceptance_and_read_only_probe_rules_are_unchanged(self):
        before = ast.parse(REFERENCE.read_text())
        after = ast.parse((ROOT / 'mm_agents/structagent/core/final_audit/progressive.py').read_text())
        for name in ('parse', 'allowed_path', 'probe_code', 'current_structure', 'refresh_structure'):
            left = next(n for n in before.body if isinstance(n, ast.FunctionDef) and n.name == name)
            right = next(n for n in after.body if isinstance(n, ast.FunctionDef) and n.name == name)
            self.assertEqual(ast.dump(left), ast.dump(right), name)

    def test_pre_migration_differential_replays(self):
        for case in cases():
            with self.subTest(case=case['name']):
                before, after = replay(reference, case), replay(p, case)
                self.assertEqual(after['calls'], case['expected_calls'])
                self.assertEqual(before, after)


def report(destination):
    rows = []
    for case in cases():
        before, after = replay(reference, case), replay(p, case)
        if before != after or after['calls'] != case['expected_calls']:
            raise AssertionError(case['name'])
        encoded = json.dumps(after['payloads'], sort_keys=True).encode()
        rows.append(dict(name=case['name'], exact_match=True,
                         model_invocations=after['calls'], request_bytes=len(encoded),
                         request_sha256=hashlib.sha256(encoded).hexdigest(),
                         audit_artifacts=len(after['artifacts'])))
    Path(destination).write_text(json.dumps(dict(
        kind='offline_controlled_replay_not_benchmark',
        reference_sha256=hashlib.sha256(REFERENCE.read_bytes()).hexdigest(),
        actual_http_calls=None, measured_tokens=None, real_episode_seconds=None,
        compared=['full_request_payloads', 'return_values', 'audit_artifacts', 'probe_calls',
                  'scope_attempts', 'call_budget', 'stateguard_debt', 'outcome_traces',
                  'whole_task_verdicts', 'planner_feedback'],
        cases=rows), indent=2) + '\n')


if __name__ == '__main__':
    unittest.main()
