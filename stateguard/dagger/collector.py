"""A single owner of actual GUI transitions; teacher labels never execute implicitly."""
from __future__ import annotations

from dataclasses import dataclass
import json
import time

from .actions import action_code, parse_action
from .budget import ResourceLimit
from .contracts import Journal, Progress, Scope, Snapshot, canonical
from .frozen_detector import control_rows
from .stagnation import Window, equivalent
from .teacher import QueryPolicy, usable_label


@dataclass(frozen=True)
class Limits:
    decisions: int
    environment_attempts: int
    teacher_queries: int
    seconds: float
    reobservations: int = 1
    takeover_events: int = 0
    takeover_actions: int = 0
    max_actions_per_burst: int = 5

    def __post_init__(self):
        if type(self.max_actions_per_burst) is not int or self.max_actions_per_burst < 1:
            raise ValueError('max_actions_per_burst must be a positive integer')
        if min(self.decisions, self.environment_attempts, self.teacher_queries,
               self.reobservations, self.takeover_events, self.takeover_actions) < 0 or self.seconds <= 0:
            raise ValueError('Explicit nonnegative bounded runtime limits required')


def decision_quota_matches(cap, event_limit, atom_limit):
    return type(cap) is int and 1 <= cap <= 6 and event_limit == cap and atom_limit == 0


class Collector:
    def __init__(self, student, environment, controller, limits, directory, *, mode='eval',
                 teacher=None, query_policy=None, takeover=None, max_takeover_actions_per_episode=None,
                 score_training_at_end=False, verified_teacher_progress=False,
                 max_takeover_decisions_per_episode=None, verified_progress_version=1):
        if mode not in {'train', 'eval', 'calibration'}:
            raise ValueError('Invalid collector mode')
        if mode != 'train' and (teacher is not None or takeover is not None or limits.teacher_queries
                                or limits.takeover_events or limits.takeover_actions
                                or max_takeover_actions_per_episode is not None or max_takeover_decisions_per_episode is not None
                                or score_training_at_end or verified_teacher_progress):
            raise ValueError('Independent inference must disable teacher queries and takeovers')
        if takeover and (not limits.takeover_events or not limits.takeover_actions):
            raise ValueError('Takeover requires explicit event/action limits')
        if max_takeover_actions_per_episode is not None and (
                type(max_takeover_actions_per_episode) is not int or not 1 <= max_takeover_actions_per_episode <= 6
                or teacher is None or takeover is not None
                or limits.takeover_events < max_takeover_actions_per_episode
                or limits.takeover_actions != max_takeover_actions_per_episode):
            raise ValueError('Guided collection requires a teacher and matching explicit limits of at most six actions')
        self.decision_quota = max_takeover_decisions_per_episode is not None
        if self.decision_quota and (not decision_quota_matches(max_takeover_decisions_per_episode,
                limits.takeover_events, limits.takeover_actions) or max_takeover_actions_per_episode is not None
                or teacher is None or takeover is not None):
            raise ValueError('Guided decision quota requires a teacher and a matching event limit without an atom quota')
        if type(verified_progress_version) is not int or verified_progress_version not in (1, 2) or (
                verified_progress_version == 2 and (not verified_teacher_progress or not self.decision_quota)):
            raise ValueError('Verified progress v2 requires verified decision-quota training')
        self.verified_progress_version = verified_progress_version
        self.student, self.env, self.controller, self.limits = student, environment, controller, limits
        self.mode, self.teacher, self.takeover = mode, teacher, takeover
        self.guided = self.decision_quota or max_takeover_actions_per_episode is not None
        if verified_teacher_progress and not self.guided:
            raise ValueError('Verified progress requires guided teacher takeover')
        self.verified_teacher_progress = verified_teacher_progress
        self.score_training_at_end = score_training_at_end
        self.query = query_policy or QueryPolicy()
        self.journal = Journal(directory)

    def run(self, task, *, episode_id, round_id=0, student_version='S0'):
        if (self.guided or self.score_training_at_end) and task.get('split') != 'train':
            raise ValueError('Guided collection and training scores require a training task')
        started = time.monotonic()
        deadline = started + self.limits.seconds
        from .public_progress import EpisodeProgress
        evidence_tracker = None
        if self.verified_teacher_progress:
            evidence_tracker = EpisodeProgress(v2=True) if self.verified_progress_version == 2 else EpisodeProgress()
        history, memory, alert = [], {}, None
        scope = Scope(episode_id)
        cost = dict(student_calls=0, teacher_queries=0, environment_attempts=0,
            observations=0, reobservations=0, takeover_events=0, takeover_actions=0,
            student_seconds=0.0, teacher_seconds=0.0, environment_seconds=0.0,
            observation_seconds=0.0, native_evaluation_seconds=0.0,
            detector_seconds=0.0, teacher_http_calls=0, teacher_failed_calls=0,
            teacher_tokens_known=0, teacher_usage_unknown=0,
            prompt_tokens_known=0, completion_tokens_known=0,
            student_usage_unknown=0, extra_generation_calls=0)
        result = dict(status='budget_stop', task_success=None, native_score=None)
        records = []
        event = 0

        def scored(verdict):
            if not self.score_training_at_end:
                return verdict
            score = verdict.get('native_score')
            if score is None or score == -1:
                return dict(status='native_score_unavailable', native_score=None, task_success=None)
            if type(score) not in (int, float) or not 0 <= score <= 1:
                raise ValueError('Invalid native training score')
            return verdict

        def observe(retry=False):
            cost['observations'] += 1
            cost['reobservations'] += int(retry)
            begin = time.monotonic()
            try:
                obs = self.env.observe()
                obs.verify()
                return obs
            finally:
                elapsed = time.monotonic()-begin
                cost['observation_seconds'] += elapsed
                cost['environment_seconds'] += elapsed

        def fresh_after(receipt):
            candidate = receipt.pop('observation', None)
            try:
                if candidate is None:
                    candidate = observe()
                candidate.verify()
                if candidate.sequence <= observation.sequence:
                    raise ValueError('Stale post-action observation')
                return candidate
            except Exception as exc:
                self.controller.reset_counts()
                self.journal.append('observation_failures.jsonl', dict(event=event, error=repr(exc)))
                for _ in range(self.limits.reobservations):
                    if time.monotonic() >= deadline:
                        break
                    try:
                        candidate = observe(retry=True)
                        if candidate.sequence <= observation.sequence:
                            raise ValueError('Reobservation returned a stale frame')
                        return candidate
                    except Exception as retry_error:
                        self.journal.append('observation_failures.jsonl', dict(event=event, error=repr(retry_error)))
                return None

        try:
            observation = observe()
            window = Window(scope, observation)
            for decision_index in range(self.limits.decisions):
                if time.monotonic() >= deadline:
                    break
                snapshot = Snapshot.build(task_id=task['id'], instruction=task['instruction'],
                    domain=task['domain'], scope=scope, observation=observation, history=history,
                    memory=memory, progress_alert=alert, round_id=round_id,
                    student_version=student_version, split=task['split'])
                decision_id = f'{episode_id}:{decision_index}'
                self.journal.append('decisions_started.jsonl', dict(decision_id=decision_id,
                    snapshot_id=snapshot.id, student_input=snapshot.data()))
                if alert:
                    self.journal.append('interventions.jsonl', dict(event='consumed_by_normal_call',
                        decision_id=decision_id, alert=alert, extra_generation_calls=0))
                cost['student_calls'] += 1
                begin = time.monotonic()
                try:
                    proposal = self.student.generate(snapshot)
                    if proposal.get('valid_schema'):
                        proposal['decision'] = parse_action(json.dumps(proposal['decision']))
                except Exception as exc:
                    proposal = dict(valid_schema=False, decision=None, schema_error=repr(exc))
                cost['student_seconds'] += time.monotonic() - begin
                usage = proposal.get('usage')
                if usage is None:
                    cost['student_usage_unknown'] += 1
                else:
                    cost['prompt_tokens_known'] += usage['prompt_tokens']
                    cost['completion_tokens_known'] += usage['completion_tokens']
                self.journal.append('student_calls.jsonl', dict(decision_id=decision_id, response=proposal))
                label = None
                query = dict(queried=False, probability=0, reason='independent_mode')
                if self.mode == 'train' and self.teacher:
                    remaining = self.limits.teacher_queries - cost['teacher_queries']
                    distributed = getattr(self.query, 'early_step_query_cap', None) is not None
                    step_quota = getattr(self.teacher, 'remaining_queries_at_step', None) if distributed else None
                    global_remaining = (step_quota(decision_index) if step_quota else
                                        getattr(self.teacher, 'remaining_queries', None))
                    if global_remaining is not None:
                        remaining = min(remaining, global_remaining)
                    depth = dict(decision_index=decision_index, queries_used=cost['teacher_queries']) if distributed else {}
                    query = self.query.choose(snapshot, proposal, remaining, **depth)
                    if query['queried'] and time.monotonic() < deadline:
                        cost['teacher_queries'] += 1
                        begin = time.monotonic()
                        try:
                            step_label = getattr(self.teacher, 'label_at_step', None) if distributed else None
                            label = step_label(snapshot, decision_index) if step_label else self.teacher.label(snapshot)
                        except Exception as exc:
                            query['error'] = repr(exc)
                        cost['teacher_seconds'] += time.monotonic() - begin
                    elif query['queried']:
                        query.update(queried=False, reason='deadline', probability=0)
                accepted, rejected = usable_label(snapshot, label)
                if label:
                    for key, source in [('teacher_http_calls', 'http_calls'),
                            ('teacher_failed_calls', 'failed_calls'), ('teacher_tokens_known', 'tokens_known'),
                            ('teacher_usage_unknown', 'usage_unknown')]:
                        cost[key] += label.query_cost.get(source, 0)
                behavior = proposal.get('decision') if proposal.get('valid_schema') else None
                executed_by, takeover_reason = 'student', None
                # A v2 event owns a fresh burst. Legacy teacher policies share an episode atom quota.
                left = (self.limits.max_actions_per_burst if self.decision_quota
                        else self.limits.takeover_actions - cost['takeover_actions'])
                if accepted and label.action['mode'] == 'ACT' and left > 0 and cost['takeover_events'] < self.limits.takeover_events:
                    if self.guided and label.recovery_wait is not True:
                        takeover_reason = 'guided_teacher_action'
                    elif self.takeover and len(label.action['actions']) <= left:
                        takeover_reason = self.takeover(snapshot, proposal, label)
                    if takeover_reason:
                        behavior = label.action
                        executed_by = 'teacher_takeover'
                record = dict(schema_version='dagger_v1', decision_id=decision_id, round_id=round_id,
                    snapshot_id=snapshot.id, student_input=snapshot.data(), student_proposal=proposal,
                    teacher_query=query, teacher_target=label.to_dict() if label else None,
                    execution=[], post_action_signal=[], training=dict(accepted=accepted, rejection_reason=rejected),
                    stratum='stagnation' if alert else ('normal' if proposal.get('valid_schema') else 'parse_error'),
                    outcome_for_audit_only={}, takeover_reason=takeover_reason)
                # Persist the label before any execution. A crash cannot turn its
                # target into an implicit claim of teacher behavior.
                self.journal.append('labels.jsonl', dict(decision_id=decision_id,
                    teacher_query=query, teacher_target=record['teacher_target']))
                alert = None
                terminal = False
                if time.monotonic() >= deadline:
                    result['status'] = 'budget_stop'
                    terminal = True
                elif behavior is None:
                    record['stratum'] = 'parse_error'
                    memory = dict(memory, last_parse_error=proposal.get('schema_error', 'invalid action'))
                    alert = snapshot.data()['progress_alert']
                elif behavior['mode'] in {'FINISH', 'ABSTAIN'}:
                    record['stratum'] = 'terminal_claim'
                    if behavior['mode'] == 'FINISH':
                        begin = time.monotonic()
                        try:
                            result = scored(self.env.finish())
                        finally:
                            elapsed = time.monotonic()-begin
                            cost['native_evaluation_seconds'] += elapsed
                            cost['environment_seconds'] += elapsed
                        result.setdefault('task_success', None)
                        result.setdefault('native_score', None)
                    else:
                        result = dict(status='student_abstain', task_success=None, native_score=None)
                    record['outcome_for_audit_only'] = result.copy()
                    terminal = True
                elif behavior['mode'] == 'PROBE':
                    before_controls = sorted(control_rows(observation.controls))
                    next_obs = fresh_after({})
                    if next_obs is None:
                        result['status'], terminal = 'observation_failure', True
                    else:
                        after_controls = sorted(control_rows(next_obs.controls))
                        had_substantive_progress = bool(after_controls) and (after_controls != before_controls)
                        observation = next_obs
                        record['public_probe_ref'] = observation.image_sha256
                        # Preserve StagnationWindow and counts across PROBE; escalate on >=2 consecutive PROBEs.
                        signal = self.controller.record_probe(
                            window=window,
                            event=event,
                            decision_index=decision_index,
                            observation_ref=observation.image_sha256,
                            had_substantive_progress=had_substantive_progress,
                        )
                        if signal:
                            record['post_action_signal'].append(signal)
                            cost['detector_seconds'] += signal['elapsed_seconds']
                            alert = signal['next_alert']
                            self.journal.append('interventions.jsonl', signal)
                else:
                    operations = behavior['actions']
                    bounded_burst = executed_by == 'student' or self.guided
                    if bounded_burst:
                        operations = operations[:self.limits.max_actions_per_burst]
                        dropped = len(behavior['actions']) - len(operations)
                        record.update(burst_truncated=bool(dropped), burst_truncated_count=dropped,
                                      burst_interrupted_reason=None, cancelled_remaining_operations=0)
                        if executed_by == 'teacher_takeover':
                            record['takeover_budget_truncated_count'] = max(0, len(operations) - left)
                            operations = operations[:left]
                    consecutive_no_effect = 0
                    for operation_index, operation in enumerate(operations):
                        if cost['environment_attempts'] >= self.limits.environment_attempts or time.monotonic() >= deadline:
                            if self.decision_quota and executed_by == 'teacher_takeover':
                                record.update(burst_interrupted_reason=(
                                    'environment_attempt_limit' if cost['environment_attempts'] >= self.limits.environment_attempts
                                    else 'deadline'), cancelled_remaining_operations=len(operations) - operation_index)
                            terminal = True
                            break
                        event += 1
                        cost['environment_attempts'] += 1
                        cost['takeover_actions'] += int(executed_by == 'teacher_takeover')
                        before_ref = observation.image_sha256
                        one = dict(mode='ACT', actions=[operation])
                        if executed_by == 'teacher_takeover':
                            cost['takeover_events'] += int(operation_index == 0)
                            dispatch = dict(decision_id=decision_id,
                                snapshot_id=snapshot.id, event=event, operation_index=operation_index,
                                executed_by=executed_by, intended_action=one, before_ref=before_ref)
                            if self.decision_quota:
                                dispatch['takeover_decision_number'] = cost['takeover_events']
                            self.journal.append('takeover_dispatches.jsonl', dispatch)
                        begin = time.monotonic()
                        try:
                            receipt = self.env.execute(operation)
                        except Exception as exc:
                            receipt = dict(status='execution_unknown', error=repr(exc), executed=False)
                        cost['environment_seconds'] += time.monotonic() - begin
                        next_obs = fresh_after(receipt)
                        execution = dict(event=event, operation_index=operation_index,
                            executed_action=one, executed_by=executed_by, receipt=receipt,
                            before_ref=before_ref, after_ref=next_obs.image_sha256 if next_obs else None,
                            observation_sequence=next_obs.sequence if next_obs else observation.sequence)
                        record['execution'].append(execution)
                        try:
                            progress = Progress()
                            if next_obs is not None:
                                progress = self.env.check_progress(operation, observation, next_obs, receipt)
                                if not isinstance(progress, Progress):
                                    raise TypeError('Public checkpoint must return Progress')
                                if not set(progress.evidence_refs) <= {before_ref, next_obs.image_sha256}:
                                    raise ValueError('Checkpoint used non-public or unrelated evidence')
                            if evidence_tracker is not None and receipt.get('executed'):
                                teacher_step = executed_by == 'teacher_takeover'
                                evidence = evidence_tracker.transition(operation, observation, next_obs,
                                                                       progress, scope, teacher=teacher_step)
                                if teacher_step:
                                    execution.update(progress_observed=evidence['progress_observed'], progress_evidence=evidence)
                                    if self.verified_progress_version == 2:
                                        execution['progress_source'] = evidence['progress_source']
                        finally:
                            self.journal.append('transitions.jsonl', execution)
                        if next_obs is None:
                            result['status'], terminal = 'observation_failure', True
                            if self.decision_quota and executed_by == 'teacher_takeover' and operation_index + 1 < len(operations):
                                record.update(burst_interrupted_reason='observation_failure',
                                              cancelled_remaining_operations=len(operations) - operation_index - 1)
                            break
                        history.append(dict(event=event, decision=one, executed_by=executed_by,
                            status=receipt['status'], after_ref=next_obs.image_sha256,
                            observation_sequence=next_obs.sequence))
                        memory = dict(last_event=event, last_execution_status=receipt['status'])
                        observation = next_obs
                        if receipt.get('terminal'):
                            result = scored(dict(status='environment_terminal', task_success=receipt.get('task_success'),
                                                 native_score=receipt.get('native_score')))
                            record['outcome_for_audit_only'], terminal = result.copy(), True
                            if self.decision_quota and executed_by == 'teacher_takeover' and operation_index + 1 < len(operations):
                                record.update(burst_interrupted_reason='environment_terminal',
                                              cancelled_remaining_operations=len(operations) - operation_index - 1)
                            break
                        if receipt.get('executed'):
                            window_id = window.append(event, action_code(one), observation)
                            signal = self.controller.update(window_id=window_id, window=window,
                                instruction=task['instruction'], event=event, action=operation, progress=progress)
                            if signal:
                                record['post_action_signal'].append(signal)
                                cost['detector_seconds'] += signal['elapsed_seconds']
                                alert = signal['next_alert']
                                self.journal.append('interventions.jsonl', signal)
                            if progress.status == 'progress_observed':
                                window.reset(scope, observation)
                            if operation['op'] == 'wait':
                                record['stratum'] = 'reasonable_wait' if progress.reasonable_wait else 'wait_unknown'
                            elif progress.recovery_in_progress:
                                record['stratum'] = 'recovery'
                            elif snapshot.data()['progress_alert'] and progress.status == 'progress_observed':
                                record['stratum'] = 'recovered_or_false_alert'
                            remaining = len(operations) - operation_index - 1
                            no_effect = (progress.status == 'no_effect_supported' and
                                         progress.target == scope.node_id and
                                         not progress.reasonable_wait and not progress.recovery_in_progress)
                            consecutive_no_effect = consecutive_no_effect + 1 if no_effect else 0
                            if remaining and alert:
                                record['cancelled_remaining_operations'] = remaining
                                if bounded_burst:
                                    record['burst_interrupted_reason'] = 'stagnation_alert'
                                break
                            if bounded_burst and remaining and consecutive_no_effect >= self.controller.config.patience:
                                record.update(burst_interrupted_reason='consecutive_no_effect',
                                              cancelled_remaining_operations=remaining)
                                # Uniform execution feedback, independent of the detector mode.
                                alert = dict(status='suspected_no_progress', trigger_source='burst_guard',
                                    source_window_id=window_id, target=scope.node_id,
                                    observed_effect=progress.status, consecutive_no_effect=consecutive_no_effect,
                                    evidence_refs=list(progress.evidence_refs))
                                break
                        else:
                            consecutive_no_effect = 0
                            self.controller.reset_counts()
                            window.reset(scope, observation)
                previous_alert = snapshot.data()['progress_alert']
                if previous_alert:
                    effects = [s['progress']['status'] for s in record['post_action_signal']]
                    actual = record['execution']
                    previous_history = snapshot.data()['actual_history']
                    previous_action = previous_history[-1]['decision']['actions'][-1] if previous_history else None
                    changed = (not equivalent(previous_action, actual[0]['executed_action']['actions'][0])
                               if previous_action and actual else None)
                    record['intervention_outcome'] = dict(source_window_id=previous_alert['source_window_id'],
                        resolution=('progress' if 'progress_observed' in effects else
                                    'no_effect' if 'no_effect_supported' in effects else
                                    'unknown' if actual else 'no_execution'),
                        action_changed=changed, terminal=terminal, success_not_inferred=True)
                    self.journal.append('interventions.jsonl', dict(event='response_outcome',
                        decision_id=decision_id, **record['intervention_outcome']))
                if evidence_tracker is not None:
                    landed = [x for x in record['execution'] if x.get('executed_by') == 'teacher_takeover'
                              and x['receipt'].get('executed')]
                    if landed:
                        positive = sum(x['progress_observed'] for x in landed)
                        record['progress_observed'] = positive > 0
                        if self.verified_progress_version == 2:
                            sources = {source for x in landed for source in x['progress_source'].split('+')}
                            record['progress_source'] = '+'.join(s for s in ('a11y', 'visual') if s in sources) or 'none'
                        record['verified_takeover'] = dict(landed_actions=len(landed), progress_actions=positive,
                            complete=all(x['progress_evidence']['complete'] for x in landed))
                self.journal.append('decisions.jsonl', record)
                records.append(record)
                if terminal:
                    break
        except BaseException as exc:
            status = ('resource_budget_stop' if isinstance(exc, ResourceLimit) else
                      'user_interrupted' if isinstance(exc, KeyboardInterrupt) else 'runtime_error')
            result.update(status=status, error=repr(exc))
            self.journal.append('failures.jsonl', dict(first_error=repr(exc)))
            raise
        finally:
            if ((self.mode == 'eval' or self.score_training_at_end) and result['native_score'] is None and
                    result['status'] in {'budget_stop', 'student_abstain', 'finish_claim_unverified'} and
                    hasattr(self.env, 'final_audit')):
                begin = time.monotonic()
                try:
                    audit = self.env.final_audit()
                    if audit:
                        audit = scored(audit)
                        result.update(native_score=audit['native_score'], task_success=audit['task_success'],
                                      final_audit=audit)
                except Exception as exc:
                    result['evaluation_error'] = repr(exc)
                elapsed = time.monotonic()-begin
                cost['native_evaluation_seconds'] += elapsed
                cost['environment_seconds'] += elapsed
            try:
                self.env.close()
            except Exception as exc:
                self.journal.append('cleanup_errors.jsonl', dict(error=repr(exc)))
                result.setdefault('cleanup_error', repr(exc))
            if self.decision_quota:
                cost['takeover_decisions'] = cost['takeover_events']
            result.update(cost=cost, elapsed_seconds=time.monotonic() - started,
                          teacher_enabled=self.teacher is not None, mode=self.mode)
            self.journal.save('episode.json', result)
        return records, result
