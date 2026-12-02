"""Independent result accounting, held-out calibration and validation selection."""
from __future__ import annotations

from collections import Counter
import math

from .contracts import canonical, digest


def summarize(episodes):
    if any(row.get('teacher_enabled') or row.get('mode') != 'eval' or
           row['cost'].get('teacher_queries', 0) or row['cost'].get('takeover_actions', 0) for row in episodes):
        raise ValueError('Teacher-assisted result cannot be an independent score')
    scores = [row.get('native_score') for row in episodes]
    if any(s is not None and (not math.isfinite(s) or not 0 <= s <= 1) for s in scores):
        raise ValueError('Invalid native score')
    success = sum(s == 1 for s in scores)
    wall = sum(row['elapsed_seconds'] for row in episodes)
    keys = {key for row in episodes for key in row['cost']}
    costs = {key:sum(row['cost'].get(key, 0) for row in episodes) for key in keys}
    return dict(attempted=len(episodes), full_success=success,
        partial=sum(s is not None and 0 < s < 1 for s in scores), actual_zero=sum(s == 0 for s in scores),
        unscored=sum(s is None for s in scores), success_rate=success/len(episodes) if episodes else None,
        false_finish=sum(row['status'] == 'native_scored' and row.get('native_score') != 1 for row in episodes),
        stop_reasons=dict(Counter(row['status'] for row in episodes)), all_attempts_cost=costs,
        incompletely_metered_attempts=sum(row.get('cost_completeness', 'complete') != 'complete' for row in episodes),
        wall_seconds=wall, seconds_per_verified_success=wall/success if success else None,
        money_cost=None, device_energy_cost=None, effectiveness_proven=False)


def calibrate(rows, allowed_tasks, *, max_false_positive_rate=.05):
    if not rows or not 0 <= max_false_positive_rate <= 1:
        raise ValueError('Labeled calibration evidence is required')
    for row in rows:
        if (row['split'] != 'calibration' or row['task_id'] not in allowed_tasks or
                row['label_source'] not in {'human_public_evidence', 'public_checkpoint'} or
                not row['evidence_refs'] or type(row['stagnant']) is not bool or
                not math.isfinite(row['p_stagnant']) or not 0 <= row['p_stagnant'] <= 1):
            raise ValueError('Invalid/contaminated threshold calibration row')
    versions = {(r['detector_version'], r['preprocessing'], canonical(r['detector_runtime'])) for r in rows}
    if len(versions) != 1 or not any(r['stagnant'] for r in rows) or not any(not r['stagnant'] for r in rows):
        raise ValueError('Both labeled classes and one frozen detector version are required')
    candidates = []
    for threshold in sorted({r['p_stagnant'] for r in rows}):
        positives = [r for r in rows if r['stagnant']]
        negatives = [r for r in rows if not r['stagnant']]
        recall = sum(r['p_stagnant'] >= threshold for r in positives)/len(positives)
        fpr = sum(r['p_stagnant'] >= threshold for r in negatives)/len(negatives)
        if fpr <= max_false_positive_rate and recall > 0:
            candidates.append((recall, -fpr, threshold))
    if not candidates:
        raise ValueError('No active threshold meets the frozen calibration constraint; keep shadow')
    recall, neg_fpr, threshold = max(candidates)
    detector_version, preprocessing, _ = versions.pop()
    return dict(threshold=threshold, threshold_provenance=digest(rows), split='calibration',
        task_ids=sorted({r['task_id'] for r in rows}), detector_version=detector_version,
        preprocessing=preprocessing, recall=recall, false_positive_rate=-neg_fpr,
        detector_runtime=rows[0]['detector_runtime'],
        max_false_positive_rate=max_false_positive_rate, samples=len(rows))


def select_checkpoint(validation_rows, *, minimum_success_rate):
    eligible = []
    for row in validation_rows:
        if row['split'] != 'validation':
            raise ValueError('Test data cannot select a checkpoint')
        summary = row['summary']
        if (summary['attempted'] and not summary['unscored'] and summary['full_success'] and
                summary['success_rate'] >= minimum_success_rate):
            eligible.append(row)
    if not eligible:
        return dict(selected=None, reason='no_checkpoint_met_success_constraint')
    best = min(eligible, key=lambda r:(-r['summary']['success_rate'], r['summary']['seconds_per_verified_success']))
    return dict(selected=best['student_version'], reason='validation_success_then_all_attempt_cost',
                independent_improvement_proven=False)


def intervention_metrics(records, *, recovery_horizon=3):
    signals = [s for r in records for s in r['post_action_signal']]
    alerts = [s for s in signals if s['next_alert']]
    recovered = sum(any(x['event'] > s['event'] and x['event'] <= s['event']+recovery_horizon and
        x['scope'] == s['scope'] and x['progress']['status'] == 'progress_observed' for x in signals) for s in alerts)
    return dict(alerts=len(alerts), public_progress_after_alert=recovered,
        recovery_horizon=recovery_horizon, recovery_rate=recovered/len(alerts) if alerts else None,
        no_effect_events=sum(s['progress']['status'] == 'no_effect_supported' for s in signals),
        detector_unavailable=sum(s['status'] in {'unavailable', 'insufficient_history'} for s in signals),
        labeled_stagnation_detection_delay=None, delay_reason='requires_independent_onset_labels',
        false_alert_rate=None, extra_generation_calls=sum(s['extra_generation_calls'] for s in signals))
