"""Task-owned state shared by the ledger, evidence stages and StateGuard.

This module owns transitions, not model/probe I/O. StateGuard is loaded only
when progressive verification is used; the ordinary StructAgent path stays lazy.
"""
from __future__ import annotations

import hashlib
import json
import uuid
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, ClassVar


@dataclass
class VerificationBudget:
    """Original progressive-call budget, not a counter of HTTP retry attempts."""
    MAX_SCOPE_ATTEMPTS: ClassVar[int] = 3
    MAX_CALLS: ClassVar[int] = 12
    scope_attempts: dict[str, int] = field(default_factory=dict)
    calls: int = 0

    def begin_scope(self, scope):
        attempt = self.scope_attempts.get(scope, 0) + 1
        self.scope_attempts[scope] = attempt
        return attempt, attempt <= self.MAX_SCOPE_ATTEMPTS and self.calls < self.MAX_CALLS

    def reserve_call(self):
        if self.calls >= self.MAX_CALLS:
            return False
        self.calls += 1
        return True


@dataclass
class EvidenceAttempt:
    scope: str
    number: int
    admitted: bool
    step: int
    trigger: str
    targets: list
    contract: Any
    audit_id: str | None
    previous_audit_id: str | None
    stage: str | None = None
    stage_index: int = -1
    status: str = 'active'
    result: dict = field(default_factory=lambda: dict(judgement='unknown', reason='no evidence'))
    debt_action: str = 'normal'
    images: dict = field(default_factory=dict)
    history: dict = field(default_factory=dict)
    structured: dict = field(default_factory=dict)
    available: set = field(default_factory=set)
    probe: Any = None
    fingerprints: dict = field(default_factory=dict)
    events: list = field(default_factory=list)


@dataclass
class TaskState:
    ledger: Any = None
    semantic_id: str | None = None
    budget: VerificationBudget = field(default_factory=VerificationBudget)
    evidence_results: dict = field(default_factory=dict)
    boundary_checks: set = field(default_factory=set)
    attempt: EvidenceAttempt | None = None
    last_audit_id: str | None = None
    _debt: Any = field(default=None, repr=False)
    STAGES: ClassVar[tuple[str, ...]] = ('static', 'retrospection', 'probe')

    @property
    def debt(self):
        if self._debt is None:
            from stateguard.runtime.verification_debt import VerificationDebtTracker
            self._debt = VerificationDebtTracker()
        return self._debt

    def commit_outcome(self, outcome, judgement, step, trace):
        outcome.apply_verification(judgement, step, trace)

    def record_execution(self, **execution):
        if self.ledger is not None:
            self.ledger.execution = execution

    def claim_unknown_targets(self, outcomes, step):
        pending = []
        for outcome in outcomes:
            trace = outcome.last_verifier_trace
            if outcome.is_verified() or trace.get('judgement', 'unknown') != 'unknown':
                continue
            if outcome.is_reverted() and (
                    trace.get('judgement') != 'unknown'
                    or trace.get('step_idx', -1) <= (outcome.last_invalidate_step or 0)):
                continue
            if (step, outcome.id) not in self.boundary_checks:
                pending.append(outcome)
        self.boundary_checks.update((step, o.id) for o in pending)
        return pending

    def begin_audit(self, instruction, outcomes, step, trigger):
        from stateguard.verification.contracts import EvidenceContract, EvidenceType, EvidenceSource
        semantic_id = hashlib.sha256(instruction.encode()).hexdigest()
        if self.semantic_id != semantic_id:
            self.semantic_id = semantic_id
            self.budget = VerificationBudget()
            self.evidence_results.clear()
            self._debt = None
            self.last_audit_id = None
        targets = [{'outcome_id': o.id, 'description': o.description,
                    'evidence_hint': getattr(o, 'evidence_hint', '')} for o in outcomes]
        scope = json.dumps(sorted(t['outcome_id'] for t in targets)) if targets else 'entire_task'
        number, admitted = self.budget.begin_scope(scope)
        contract = EvidenceContract(semantic_id, EvidenceType.HYBRID,
            (EvidenceSource.SCREENSHOT,), {'task': instruction, 'targets': targets})
        self.attempt = EvidenceAttempt(scope, number, admitted, step, trigger, targets,
            contract, uuid.uuid4().hex if admitted else None, self.last_audit_id)
        if not admitted:
            self.attempt.result = dict(judgement='unknown', reason='verification budget exhausted')
        return self.attempt

    @property
    def blockers(self):
        if self.ledger is not None and self.attempt is not None and not self.attempt.targets:
            return self.ledger.task_verification.blockers
        return []

    def start_evidence(self, images, history, structured):
        self.attempt.history = history
        self.attach_evidence(images=images, structured=structured)

    def advance_stage(self):
        attempt = self.attempt
        if attempt.status != 'active' or not attempt.admitted:
            return None
        attempt.stage_index += 1
        if attempt.stage_index >= len(self.STAGES):
            return None
        attempt.stage = self.STAGES[attempt.stage_index]
        return attempt.stage

    def attach_evidence(self, *, images=None, structured=None, probe=None, source=None):
        attempt = self.attempt
        if images:
            attempt.images.update(images)
            attempt.available.update(images)
        if structured:
            attempt.structured.update(structured)
            attempt.available.update(structured)
        if probe is not None:
            attempt.probe = probe
        if source:
            attempt.available.add(source)

    def select_history(self):
        selected = self.attempt.result.get('history_ids', [])
        if not isinstance(selected, list):
            selected = []
        images = {k: self.attempt.history[k] for k in selected[:3]
                  if isinstance(k, str) and k in self.attempt.history}
        self.attach_evidence(images=images)
        return bool(images)

    def unavailable(self, reason, **receipt):
        self.attempt.events.append(dict(stage=self.attempt.stage, unavailable=reason, **receipt))

    def evidence_signature(self):
        attempt = self.attempt
        fingerprints = {key: hashlib.sha256(value.encode()).hexdigest()
                        for key, value in attempt.images.items()}
        if attempt.probe:
            fingerprints['probe'] = hashlib.sha256(
                json.dumps(attempt.probe, sort_keys=True).encode()).hexdigest()
        for key, value in attempt.structured.items():
            fingerprints[key] = hashlib.sha256(value['text'].encode()).hexdigest()
        attempt.fingerprints = fingerprints
        return attempt.scope + json.dumps(fingerprints, sort_keys=True)

    def reuse_evidence(self, signature):
        if signature not in self.evidence_results:
            return False
        attempt = self.attempt
        attempt.events.append(dict(stage=attempt.stage, skipped='Identical evidence already verified',
                                   fingerprints=attempt.fingerprints))
        # Reuse acquisition requests, never a cached completion decision.
        attempt.result = dict(self.evidence_results[signature], judgement='unknown',
                              reason='No new evidence since previous verification')
        return True

    def reserve_call(self, prompt):
        if not self.attempt.admitted or self.attempt.status != 'active':
            return None
        if not self.budget.reserve_call():
            return None
        attempt = self.attempt
        return dict(audit_id=attempt.audit_id, step=attempt.step, stage=attempt.stage, prompt=prompt)

    def record_result(self, result, signature, event):
        attempt = self.attempt
        attempt.result = result
        event['result'] = result
        if 'error' not in event:
            self.evidence_results[signature] = deepcopy(result)
        if not result.get('technical_error'):
            from stateguard.verification.contracts import EvidenceSource
            from stateguard.verification.result import EvidenceResult, EvidenceJudgement
            sources = list(attempt.contract.sources)
            if 'file_metadata' in attempt.available:
                sources.append(EvidenceSource.EXTERNAL_TOOL)
            if 'accessibility' in attempt.available:
                sources.append(EvidenceSource.ACCESSIBILITY_TREE)
            if attempt.structured:
                sources.append(EvidenceSource.STRUCTURED_STATE)
            update = self.debt.update(attempt.scope, attempt.contract, EvidenceResult(
                EvidenceJudgement(result['judgement']), 'progressive', tuple(sources),
                relevant_values=attempt.fingerprints,
                verification_target=attempt.contract.success_condition['task'],
                reason=result.get('reason', '')), attempt.step)
            attempt.debt_action = update.action.value
            event.update(debt_action=update.action.value, information_gain=update.information_gain,
                         fingerprints=attempt.fingerprints)
        attempt.events.append(event)
        if (result.get('technical_error') or result['judgement'] != 'unknown'
                or attempt.debt_action == 'unverifiable'):
            attempt.status = 'evidence_complete'

    def commit_audit_targets(self, outcomes):
        attempt = self.attempt
        result = attempt.result
        rows = {r['outcome_id']: r for r in result.get('outcome_results', [])}
        for outcome in outcomes:
            row = rows.get(outcome.id, dict(judgement='unknown',
                reason=result.get('reason', ''), evidence_ids=[]))
            trace = {'source': 'progressive_verification',
                     'verdict_reason': row.get('reason', ''),
                     'evidence': row.get('reason', '') + ' [' + ', '.join(row.get('evidence_ids', [])) + ']',
                     'confidence': row.get('confidence', 'LOW').lower(),
                     'evidence_ids': row.get('evidence_ids', []),
                     'audit_id': attempt.audit_id or attempt.previous_audit_id}
            judgement = 'technical_error' if result.get('technical_error') else row['judgement']
            self.commit_outcome(outcome, judgement, attempt.step, trace)

    def finish_audit(self):
        attempt = self.attempt
        result = attempt.result
        accepted = result['judgement'] == 'verified'
        exhausted = not accepted and (
            not attempt.admitted or attempt.number >= self.budget.MAX_SCOPE_ATTEMPTS
            or self.budget.calls >= self.budget.MAX_CALLS or attempt.debt_action == 'unverifiable')
        attempt.status = ('accept' if accepted else 'unresolved_stop' if exhausted
                          else 'technical_failure' if result.get('technical_error')
                          else 'replan_for_repair' if result['judgement'] == 'contradicted'
                          else 'replan_for_evidence')
        if attempt.admitted:
            self.last_audit_id = attempt.audit_id
            if self.ledger is not None and not attempt.targets:
                self.ledger.task_verification.record(result, attempt.step, attempt.audit_id)
        return accepted, exhausted

    def audit_record(self):
        attempt = self.attempt
        return dict(contract=attempt.contract.to_dict(), events=attempt.events, result=attempt.result,
                    attempt=attempt.number, trigger=attempt.trigger, targets=attempt.targets,
                    disposition=attempt.status, previous_audit_id=attempt.previous_audit_id)
