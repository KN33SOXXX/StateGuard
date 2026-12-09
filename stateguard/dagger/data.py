"""Causal export, append-only aggregation and bounded stratified replay."""
from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
import random

from .contracts import Snapshot, canonical, digest
from .export_filter import PROBE_REJECTION_REASONS, VERIFICATION_REASONS, has_control_data, probe_exclusion, verified_prefix
from .frozen_detector import control_rows
from .policy import student_messages
from .teacher import TeacherLabel, usable_label


def cluster_key(example):
    """Stable (task_id, clock_stripped_control_hash, normalized_teacher_target_hash) cluster key."""
    student_input = example['student_input']
    obs = student_input['observation']
    rows = control_rows(obs.get('controls', ''))
    state_hash = digest(sorted(rows)) if rows else obs['image_sha256']
    target_hash = digest(example['target'])
    return (student_input['task_id'], state_hash, target_hash)


def export_record(record, *, require_verified_progress=False, terminal_proof=None):
    snapshot = Snapshot(canonical(record['student_input']))
    student_messages(snapshot)  # validates raw image provenance and public fields
    if snapshot.id != record['snapshot_id']:
        raise ValueError('Snapshot changed after decision')
    if snapshot.data()['split'] != 'train':
        return None, 'not_training_split'
    label = TeacherLabel(**record['teacher_target']) if record.get('teacher_target') else None
    accepted, reason = usable_label(snapshot, label, terminal_record=record)
    # The native terminal receipt was joined by the exporter; never project it
    # into a Snapshot or online TeacherOracle.
    if require_verified_progress and label and label.action == {'mode':'FINISH','actions':[]}:
        if (not isinstance(terminal_proof,dict) or terminal_proof.get('snapshot_id') != snapshot.id
                or terminal_proof.get('final_frame_sha256') != record['student_input']['observation']['image_sha256']
                or type(terminal_proof.get('native_score')) not in (float,int) or terminal_proof['native_score'] != 1
                or not terminal_proof.get('native_finish_sha256') or not terminal_proof.get('teacher_receipt_sha256')):
            return None, 'terminal_state_unverified'
        if reason == 'terminal_label_requires_public_acceptance_contract':
            accepted, reason = True, None
    if not record['teacher_query']['queried'] or not accepted:
        return None, reason or 'not_queried'
    reason = probe_exclusion(label.action, record['student_input']['observation']['controls'],
                             recovery_wait=label.recovery_wait)
    if reason:
        return None, reason
    target = label.action
    if require_verified_progress and target['mode'] != 'FINISH':
        target, reason = verified_prefix(record, target)
        if reason:
            return None, reason
    example = dict(example_id=record['decision_id'], snapshot_id=snapshot.id,
        student_input=snapshot.data(), target=target,
        loss_mask=dict(prompt=0, image=0, history=0, student_candidate=0, teacher_action=1),
        source_record=record['decision_id'], round_id=record['round_id'],
        stratum=record['stratum'], target_evidence_refs=label.evidence_refs)
    if label.action['mode'] == 'PROBE':
        example['recovery_wait'] = label.recovery_wait
    return example, None


class Aggregate:
    def __init__(self, directory, split_tasks, *, max_per_cluster=2, key_function=cluster_key):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.splits = split_tasks
        if max_per_cluster is not None and max_per_cluster < 1:
            raise ValueError('max_per_cluster must be >= 1 or None')
        self.max_per_cluster = max_per_cluster
        self.key_function = key_function
        values = [task for tasks in split_tasks.values() for task in tasks]
        if len(values) != len(set(values)):
            raise ValueError('Task splits overlap')
        manifest = self.directory/'splits.json'
        if manifest.exists() and json.loads(manifest.read_text()) != split_tasks:
            raise ValueError('Cannot change task splits in an existing aggregate')
        if not manifest.exists():
            with manifest.open('x') as handle:
                handle.write(canonical(split_tasks))
        self.path = self.directory / 'examples.jsonl'
        self.pairs_audit_path = self.directory / 'correction_pairs_audit.jsonl'
        self.pruned_path = self.directory / 'pruned_clusters.jsonl'
        self.rejected_path = self.directory / 'rejected_samples.jsonl'
        self.rejected_labels = {}
        self.rejected_path.touch(exist_ok=True)
        with self.rejected_path.open() as handle:
            for line in handle:
                row = json.loads(line)
                self.rejected_labels[row['decision_id']] = row
        self.examples = {}
        self.cluster_counts = defaultdict(int)
        self.pruned_count = 0
        self.pruned_reasons = Counter()
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                row = json.loads(line)
                if row['student_input']['split'] != 'train' or row['student_input']['task_id'] not in split_tasks['train']:
                    raise ValueError('Non-training row in aggregate')
                exclusion = probe_exclusion(row['target'], row['student_input']['observation']['controls'],
                                            recovery_wait=row.get('recovery_wait'))
                if exclusion:
                    raise ValueError(f'Existing aggregate contains {exclusion}; re-export its decision records')
                if row['example_id'] in self.examples and row != self.examples[row['example_id']]:
                    raise ValueError('Conflicting persisted teacher target')
                if row['example_id'] not in self.examples:
                    self.examples[row['example_id']] = row
                    self.cluster_counts[self.key_function(row)] += 1
        if self.pruned_path.exists():
            for line in self.pruned_path.read_text().splitlines():
                if not line.strip():
                    continue
                item = json.loads(line)
                self.pruned_count += 1
                self.pruned_reasons[item.get('reason', 'cluster_cap_exceeded')] += 1

    def add(self, record, *, require_verified_progress=False, terminal_proof=None):
        example, reason = export_record(record, require_verified_progress=require_verified_progress, terminal_proof=terminal_proof)
        if example is None:
            if reason in PROBE_REJECTION_REASONS or (require_verified_progress and reason in VERIFICATION_REASONS):
                key = record['decision_id']
                row = dict(decision_id=key, snapshot_id=record['snapshot_id'],
                           task_id=record['student_input']['task_id'], reason=reason)
                prior = self.rejected_labels.get(key)
                if key in self.examples or (prior is not None and prior != row):
                    raise ValueError('Conflicting probe evidence for the same decision')
                if prior is None:
                    with self.rejected_path.open('a') as handle:
                        handle.write(canonical(row) + '\n')
                    self.rejected_labels[key] = row
            return False, reason
        if example['student_input']['task_id'] not in self.splits.get('train', []):
            return False, 'task_not_in_frozen_training_split'
        key = example['example_id']
        if key in self.rejected_labels:
            raise ValueError('Conflicting probe evidence for the same decision')
        if key in self.examples:
            if self.examples[key] != example:
                raise ValueError('Conflicting label for same immutable decision')
            return False, 'duplicate_decision'
        ckey = self.key_function(example)
        if self.max_per_cluster is not None and self.cluster_counts[ckey] >= self.max_per_cluster:
            pruned_row = dict(
                example_id=key,
                snapshot_id=example['snapshot_id'],
                task_id=example['student_input']['task_id'],
                cluster_key=list(ckey),
                existing_count=self.cluster_counts[ckey],
                max_per_cluster=self.max_per_cluster,
                reason='cluster_cap_exceeded',
                target=example['target'],
            )
            with self.pruned_path.open('a') as handle:
                handle.write(canonical(pruned_row) + '\n')
            self.pruned_count += 1
            self.pruned_reasons['cluster_cap_exceeded'] += 1
            return False, 'cluster_cap_exceeded'
        with self.path.open('a') as handle:
            handle.write(canonical(example) + '\n')
        # Preserve (student_proposal, teacher_target) correspondence in an audit-only sidecar;
        # training still uses masked teacher CE only.
        pair_row = dict(
            example_id=key,
            snapshot_id=example['snapshot_id'],
            round_id=example['round_id'],
            stratum=example['stratum'],
            student_proposal=record.get('student_proposal'),
            teacher_target=example['target'],
        )
        with self.pairs_audit_path.open('a') as handle:
            handle.write(canonical(pair_row) + '\n')
        self.examples[key] = example
        self.cluster_counts[ckey] += 1
        return True, None

    def action_distribution(self):
        modes = Counter()
        ops = Counter()
        tasks = Counter()
        probes_with_controls = 0
        for row in self.examples.values():
            target = row['target']
            modes[target.get('mode', 'UNKNOWN')] += 1
            if target['mode'] == 'PROBE' and has_control_data(row['student_input']['observation']['controls']):
                probes_with_controls += 1
            tasks[row['student_input']['task_id']] += 1
            for act in target.get('actions', []):
                ops[act.get('op', 'unknown')] += 1
        return dict(
            total_examples=len(self.examples),
            unique_clusters=len(self.cluster_counts),
            max_per_cluster=self.max_per_cluster,
            pruned_count=self.pruned_count,
            pruned_reasons=dict(self.pruned_reasons),
            modes=dict(sorted(modes.items())),
            retained_modes={mode: modes[mode] for mode in ('ACT', 'PROBE', 'FINISH', 'ABSTAIN')},
            retained_probe_with_nonempty_controls=probes_with_controls,
            rejected_label_counts=dict(Counter(row['reason'] for row in self.rejected_labels.values())),
            ops=dict(sorted(ops.items())),
            tasks=dict(sorted(tasks.items())),
        )

    def write_export_summary(self, *, print_summary=True):
        summary = self.action_distribution()
        (self.directory / 'export_summary.json').write_text(canonical(summary))
        if print_summary:
            print(
                f"[Aggregate Export] total={summary['total_examples']} "
                f"clusters={summary['unique_clusters']} pruned={summary['pruned_count']} "
                f"modes={summary['modes']} ops={summary['ops']}"
            )
        return summary

    def replay(self, round_id, count, seed=0, max_per_episode_stratum=8):
        if count <= 0 or not self.examples:
            return []
        rng = random.Random(seed)
        buckets = defaultdict(list)
        for row in self.examples.values():
            episode = row['student_input']['scope']['episode_id']
            buckets[(row['round_id'] == round_id, episode, row['stratum'])].append(row)
        pools = {True: [], False: []}
        for (new, _, _), rows in sorted(buckets.items()):
            rng.shuffle(rows)
            pools[new].extend(rows[:max_per_episode_stratum])
        for rows in pools.values():
            rng.shuffle(rows)
        output = []
        for index in range(count):
            key = index % 2 == 0
            if not pools[key]:
                key = not key
            if not pools[key]:
                break
            output.append(pools[key].pop())
        return output

    @property
    def version(self):
        return digest([self.examples[k] for k in sorted(self.examples)])
