"""Whole-task evidence owned by the ledger, separate from leaf achievement."""
from dataclasses import dataclass, field


@dataclass
class TaskVerificationState:
    last_result: dict = field(default_factory=dict)
    blockers: list = field(default_factory=list)

    def record(self, result, step, audit_id):
        self.last_result = dict(result, step=step, audit_id=audit_id)
        if result['judgement'] == 'contradicted':
            self.blockers.append({
                'id': audit_id, 'step': step, 'reason': result.get('reason', ''),
                'evidence_ids': list(result.get('evidence_ids', [])),
            })
        elif result['judgement'] == 'verified':
            # The audit parser requires current evidence for every outstanding
            # counterexample before it can return verified.
            resolved = {r['id'] for r in result.get('resolved_blockers', [])}
            self.blockers = [b for b in self.blockers if b['id'] not in resolved]

    def rejection_reason(self):
        if self.blockers:
            return 'Whole-task counterexamples remain: ' + '; '.join(
                f"{b['id']}: {b['reason']}" for b in self.blockers)
        if self.last_result and self.last_result['judgement'] != 'verified':
            status = 'technical_error' if self.last_result.get('technical_error') else self.last_result['judgement']
            return 'Whole-task verification ' + status + ': ' + self.last_result.get('reason', '')
        return ''

    def to_prompt_block(self):
        reason = self.rejection_reason()
        if not reason:
            return ''
        return ('\n[Whole-task verification: NOT accepted]\n' + reason +
                '\nVerified leaves are local evidence, not whole-task success. '
                'Repair the counterexamples or acquire the missing evidence; '
                'navigation and local success cannot clear this state.\n')
