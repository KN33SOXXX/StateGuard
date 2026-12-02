"""Training-only labels; backend has no reference to the real environment."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import random
import time

from .actions import parse_action
from .contracts import digest
from .frozen_detector import control_rows


class TeacherFirewallError(RuntimeError, ValueError):
    """Hard firewall error when teacher access is attempted with evaluation.teacher_enabled=false or non-train mode."""


@dataclass
class TeacherLabel:
    snapshot_id: str
    status: str = 'abstain'
    action: dict | None = None
    evidence_refs: list[str] = field(default_factory=list)
    uses_additional_observation: bool = False
    alignment: str = 'unknown'
    reason: str | None = None
    completion_supported: bool = False
    query_cost: dict = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)


def usable_label(snapshot, label):
    if label is None or label.status != 'expert_labeled':
        return False, 'no_usable_teacher_target'
    if label.snapshot_id != snapshot.id:
        return False, 'different_decision_state'
    if label.uses_additional_observation or label.alignment != 'supported_by_student_input':
        return False, 'target_needs_unavailable_evidence'
    if not label.evidence_refs or not set(label.evidence_refs) <= snapshot.evidence_refs():
        return False, 'unavailable_evidence_reference'
    try:
        action = parse_action(json.dumps(label.action))
    except Exception as exc:
        return False, 'invalid_teacher_action:' + type(exc).__name__
    if action['mode'] in {'FINISH', 'ABSTAIN'}:
        # No hidden/native score is available at this decision boundary. Do not
        # accept a teacher's own approval flag as independent public evidence.
        return False, 'terminal_label_requires_public_acceptance_contract'
    return True, None


class TeacherOracle:
    def __init__(self, backend, *, mode, teacher_enabled=True):
        if mode != 'train' or not teacher_enabled:
            raise TeacherFirewallError('TeacherOracle is forbidden in independent inference/evaluation or when teacher_enabled=false')
        self.backend = backend

    @property
    def remaining_queries(self):
        budget = getattr(self.backend, 'budget', None)
        if budget:
            return budget.remaining('teacher_queries') if budget.remaining('teacher_http_calls') > 0 else 0
        return None

    def label(self, snapshot):
        started = time.monotonic()
        try:
            label = self.backend.label(snapshot)
            if not isinstance(label, TeacherLabel):
                raise TypeError('Backend must return TeacherLabel')
            return label
        finally:
            self.last_seconds = time.monotonic() - started


class QueryPolicy:
    def __init__(self, normal_probability=.25, seed=0, *, first_round_probability=1.0, deduplicate_loops=True):
        if not 0 <= normal_probability <= 1 or not 0 <= first_round_probability <= 1:
            raise ValueError('Invalid query probability')
        self.probability = normal_probability
        self.first_round_probability = first_round_probability
        self.deduplicate_loops = deduplicate_loops
        self.random = random.Random(seed)
        self._queried_loop_keys = set()

    def choose(self, snapshot, proposal, remaining):
        if remaining <= 0:
            return dict(queried=False, probability=0, reason='teacher_budget_exhausted')
        data = snapshot.data()
        alert_active = data['progress_alert'] is not None
        parse_err = not proposal.get('valid_schema')
        terminal_claim = (proposal.get('decision') or {}).get('mode') in {'FINISH', 'ABSTAIN'}
        exec_anomaly = any(x['status'] != 'returned' for x in data['actual_history'][-1:])
        event = alert_active or parse_err or terminal_claim or exec_anomaly

        last_act = json.dumps(data['actual_history'][-1]['decision'], sort_keys=True) if data['actual_history'] else ''
        obs = data['observation']
        rows = control_rows(obs.get('controls', ''))
        state_hash = digest(sorted(rows)) if rows else obs['image_sha256']
        scope = data.get('scope') or {}
        loop_key = (
            data['task_id'],
            scope.get('node_id'),
            scope.get('node_generation'),
            state_hash,
            alert_active,
            last_act,
        )
        if self.deduplicate_loops and alert_active and loop_key in self._queried_loop_keys:
            return dict(queried=False, probability=0, reason='duplicate_dead_loop_state')

        if event:
            probability, reason = 1.0, 'event_priority'
        elif data['round_id'] == 0:
            probability = self.first_round_probability
            reason = 'first_round_coverage' if probability >= 1.0 else 'first_round_sampled'
        else:
            probability, reason = self.probability, 'normal_coverage'

        queried = self.random.random() < probability
        if queried and alert_active:
            self._queried_loop_keys.add(loop_key)
        return dict(queried=queried, probability=probability, reason=reason)
