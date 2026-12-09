"""Live backend. Construction requires an explicit unexpired resource allowance."""
from __future__ import annotations

import json
import os
from pathlib import Path
import time
import traceback

from .budget import Budget, BudgetedStudent
from .collector import Collector, Limits, decision_quota_matches
from .contracts import Snapshot, canonical
from .evaluation import intervention_metrics
from .policy import HFStudent, VLLMStudent
from .runtime import RemoteDesktop, RemoteTeacher
from .stagnation import Controller, DetectorConfig, FrozenScorer, PREPROCESS_VERSION, scoring_runtime_versions
from .teacher import QueryPolicy, TeacherFirewallError, TeacherOracle
from .training import HFUpdater, assert_host_resources


def controller_settings(config, mode):
    settings = dict(config['detector'], mode=mode)
    if mode == 'active':
        path = config.get('calibration_path')
        if not path:
            raise ValueError('Active mode is blocked until held-out calibration')
        artifact = json.loads(Path(path).read_text())
        if (artifact['split'] != 'calibration' or not artifact['task_ids'] or
                not set(artifact['task_ids']) <= set(config['splits']['calibration']) or
                artifact['detector_version'] != config['detector_assets']['version'] or
                artifact['preprocessing'] != PREPROCESS_VERSION or
                artifact['detector_runtime'] != scoring_runtime_versions() or
                artifact['false_positive_rate'] > config['evaluation']['max_false_positive_rate']):
            raise ValueError('Calibration provenance does not match this run')
        settings.update(threshold=artifact['threshold'], threshold_provenance=artifact['threshold_provenance'])
    return settings


def training_rescue(snapshot, proposal, label):
    """Use the aligned teacher action only for a live, train-only intervention."""
    if label.action['mode'] == 'ACT':
        if snapshot.data()['progress_alert']:
            return 'public_progress_alert'
        if not proposal.get('valid_schema'):
            return 'invalid_student_schema'
    return None


class LiveRuntime:
    def __init__(self, config):
        self.config = config
        self.budget = Budget(config.get('authorized_budget_path'))
        self.student, self.adapter = None, None
        self.scorer = FrozenScorer(**config['detector_assets'])

    def load_student(self, adapter):
        self.budget.check_time()
        if self.budget.remaining('student_calls') <= 0:
            raise RuntimeError('No student-call budget before model allocation')
        backend = self.config.get('student_backend', 'hf')
        if backend == 'vllm':
            vllm_cfg = self.config.get('vllm_student', {})
            if adapter is None:
                url = vllm_cfg.get('base_url', 'http://127.0.0.1:8110/v1')
                model_name = vllm_cfg.get('base_model', 'Qwen/Qwen3.5-9B')
            else:
                url = vllm_cfg.get('adapter_url')
                model_name = vllm_cfg.get('adapter_model')
                if not url or not model_name:
                    raise ValueError('vllm_student.adapter_url and adapter_model required when serving an adapter')
            key = ('vllm', url, model_name, adapter)
            if self.student is None or self.adapter != key:
                self.close()
                self.student = BudgetedStudent(VLLMStudent(
                    url, model_name,
                    max_prompt_length=self.config['training'].get('max_prompt_length', 8192),
                    max_new_tokens=self.config['training'].get('max_completion_length', 512),
                ), self.budget)
                self.adapter = key
            return self.student

        if os.environ.get('CUDA_VISIBLE_DEVICES') not in {str(g) for g in self.budget.allowance['gpu_ids']}:
            raise ValueError('Student GPU is not included in the explicit allowance')
        if self.student is None or adapter != self.adapter:
            self.close()
            self.student = BudgetedStudent(HFStudent(self.config['training']['model_path'], adapter,
                max_prompt_length=self.config['training'].get('max_prompt_length', 8192),
                max_new_tokens=self.config['training'].get('max_completion_length', 512)), self.budget)
            self.adapter = adapter
        return self.student

    def detector(self, mode):
        return Controller(DetectorConfig(**controller_settings(self.config, mode)), self.scorer)

    def collect(self, task, adapter, version, round_id, directory, *, mode, detector_mode,
                defer_teacher_labels=False):
        takeover = self.config.get('teacher_takeover', False)
        verified = self.config.get('verified_teacher_progress', False)
        progress_version = self.config.get('verified_progress_version', 1)
        decision_cap = self.config.get('max_takeover_decisions_per_episode')
        if type(progress_version) is not int or progress_version not in (1, 2):
            raise TeacherFirewallError('Unsupported verified-progress version')
        if (progress_version == 2) != (decision_cap is not None):
            raise TeacherFirewallError('Verified v2 requires the guided takeover decision quota')
        if decision_cap is not None and (not verified or not takeover or
                self.config.get('max_takeover_actions_per_episode') is not None or
                not decision_quota_matches(decision_cap, self.config['episode_limits']['takeover_events'],
                                            self.config['episode_limits']['takeover_actions'])):
            raise TeacherFirewallError('Verified v2 requires a matching guided takeover decision quota')
        if verified and (mode != 'train' or not takeover or defer_teacher_labels
                or self.config.get('teacher') != dict(gui_only=True,cache_ledger=True,perceiver_enabled=True)):
            raise TeacherFirewallError('Verified progress requires online GUI-only training and the native perceiver')
        if takeover and (mode != 'train' or defer_teacher_labels):
            raise TeacherFirewallError('Teacher takeover requires online training labels')
        guided_cap = self.config.get('max_takeover_actions_per_episode') if takeover else None
        if guided_cap is not None and (type(guided_cap) is not int or not 1 <= guided_cap <= 6
                or self.config['episode_limits']['takeover_actions'] != guided_cap
                or self.config['episode_limits']['takeover_events'] < guided_cap):
            raise TeacherFirewallError('Guided takeover must have a matching one-to-six action limit')
        guided = guided_cap is not None or decision_cap is not None
        if takeover and not guided and (self.config['episode_limits']['takeover_events'] != 1
                         or self.config['episode_limits']['takeover_actions'] not in (1, 2)):
            raise TeacherFirewallError('Training takeover requires one event and at most two actions')
        score_training = mode == 'train' and self.config.get('score_training_at_end', False)
        if (guided or score_training) and task['split'] != 'train':
            raise TeacherFirewallError('Guided collection and training scores require a registered training task')
        start = time.monotonic()
        assert_host_resources()
        controller = self.detector(detector_mode)  # Reject bad configuration before GPU/VM allocation.
        self.budget.check_time()
        eval_teacher_flag = self.config.get('evaluation', {}).get('teacher_enabled', False)
        if mode != 'train' and eval_teacher_flag:
            raise TeacherFirewallError('evaluation.teacher_enabled must be false in eval/calibration modes')
        student = self.load_student(adapter)
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=False)
        limits = dict(self.config['episode_limits'])
        if mode != 'train':
            limits.update(teacher_queries=0, takeover_events=0, takeover_actions=0)
        limits['seconds'] = min(limits['seconds'], self.budget.allowance['deadline_unix']-time.time())
        teacher = env = None
        collector_started = False
        try:
            if mode == 'train' and not defer_teacher_labels:
                teacher = RemoteTeacher(self.config['runtime'], root/'teacher', self.budget,
                                        teacher_config=self.config.get('teacher'))
            desktop_runtime = dict(self.config['runtime'], capture_control_boxes=True) if verified else self.config['runtime']
            env = RemoteDesktop(desktop_runtime, task, root/'desktop', self.budget,
                                native_acceptance=(mode == 'eval' or score_training))
            oracle = TeacherOracle(teacher, mode=mode, teacher_enabled=(mode == 'train')) if teacher else None
            collector = Collector(student, env, controller, Limits(**limits), root/'episode', mode=mode,
                teacher=oracle, takeover=training_rescue if takeover and not guided else None,
                max_takeover_actions_per_episode=guided_cap, score_training_at_end=score_training,
                verified_teacher_progress=verified, verified_progress_version=progress_version,
                max_takeover_decisions_per_episode=decision_cap,
                query_policy=QueryPolicy(
                    self.config['normal_query_probability'],
                    self.config['seed']+round_id,
                    first_round_probability=self.config.get('first_round_query_probability', 1.0),
                    early_step_query_cap=self.config.get('early_step_query_cap'),
                ))
            collector_started = True
            records, result = collector.run(task, episode_id=root.name, round_id=round_id, student_version=version)
            result['elapsed_seconds'] = time.monotonic()-start  # Include model load / VM setup / failed attempts.
            result['interventions'] = intervention_metrics(records,
                recovery_horizon=self.config['evaluation']['recovery_horizon'])
            result['teacher_label_timing'] = 'after_rollout' if defer_teacher_labels else 'during_decision'
            if teacher is not None:
                result['teacher_config'] = getattr(teacher, 'open_info', {}).get('teacher_config', self.config.get('teacher', {}))
            (root/'result.json').write_text(canonical(result))
            return records, result
        except BaseException:
            (root/'first_failure.txt').write_text(traceback.format_exc())
            partial = root/'episode/episode.json'
            failure = json.loads(partial.read_text()) if partial.exists() else dict(
                status='setup_or_runtime_error', native_score=None, task_success=None,
                mode=mode, teacher_enabled=mode == 'train' and not defer_teacher_labels,
                cost={}, cost_completeness='see_worker_receipts')
            failure['elapsed_seconds'] = time.monotonic()-start
            (root/'result.json').write_text(canonical(failure))
            raise
        finally:
            if env and not collector_started:
                try:
                    env.close()
                except Exception as exc:
                    (root/'desktop_cleanup_error.json').write_text(canonical(dict(error=repr(exc))))
            if teacher:
                try:
                    teacher.close()
                except Exception as exc:
                    (root/'teacher_cleanup_error.json').write_text(canonical(dict(error=repr(exc))))

    def update(self, examples, adapter, directory):
        self.close()
        return HFUpdater(self.config['training'], self.budget).update(examples, adapter, directory)

    def label_visited_states(self, records, directory):
        from copy import deepcopy
        from .contracts import Journal
        from .teacher import usable_label
        self.close()
        root = Path(directory)
        journal = Journal(root)
        teacher = None
        labeled = []
        try:
            teacher = RemoteTeacher(self.config['runtime'], root/'worker', self.budget,
                                    teacher_config=self.config.get('teacher'))
            for original in records[:self.config['episode_limits']['teacher_queries']]:
                snapshot = Snapshot(canonical(original['student_input']))
                if snapshot.id != original['snapshot_id']:
                    raise ValueError('Visited snapshot changed before deferred labeling')
                row = deepcopy(original)
                query = dict(queried=True, probability=1, reason='visited_student_state_after_rollout',
                    timing='after_student_rollout', decision_id=row['decision_id'], snapshot_id=snapshot.id)
                journal.append('queries.jsonl', query)
                started = time.monotonic()
                try:
                    label = teacher.label(snapshot)
                finally:
                    journal.append('query_timing.jsonl', dict(decision_id=row['decision_id'],
                        snapshot_id=snapshot.id, elapsed_seconds=time.monotonic()-started))
                accepted, reason = usable_label(snapshot, label)
                row.update(teacher_query=query, teacher_target=label.to_dict(),
                    training=dict(accepted=accepted, rejection_reason=reason))
                journal.append('labels.jsonl', dict(decision_id=row['decision_id'], snapshot_id=snapshot.id,
                    teacher_target=row['teacher_target'], query_cost=label.query_cost))
                journal.append('labeled_decisions.jsonl', row)
                labeled.append(row)
            return labeled
        except BaseException:
            (root/'first_failure.txt').write_text(traceback.format_exc())
            raise
        finally:
            if teacher:
                try:
                    teacher.close()
                except Exception:
                    (root/'cleanup_failure.txt').write_text(traceback.format_exc())

    def verify_reload(self, adapter, example, directory):
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=False)
        student = self.load_student(adapter)
        start = time.monotonic()
        response = student.generate(Snapshot(canonical(example['student_input'])))
        response.update(elapsed_seconds=time.monotonic()-start, source_snapshot_id=example['snapshot_id'],
            executed=False, diagnostic_only=True, effectiveness_claim=False, adapter=adapter)
        (path/'generation.json').write_text(canonical(response))
        return response

    def close(self):
        if self.student:
            self.student.close()
            self.student = None

    def verify_reload_fresh(self, adapter, example, directory):
        from .reload import fresh_reload
        self.close()
        return fresh_reload(self.config, self.budget, adapter, example, directory)

    def accounting(self):
        return self.budget.usage()
