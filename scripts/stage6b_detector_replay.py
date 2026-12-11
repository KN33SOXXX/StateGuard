"""Replay the frozen post-action controller on the two completed paired cohorts, offline on CPU."""
import argparse
from collections import Counter, defaultdict, deque
import json
import os
from pathlib import Path
import sys
import time

import analyze_official_calibration as archive

ROOT = Path(__file__).resolve().parents[1]
GROUPS = {'A+': 'probe_a_plus_20', 'B+': 'probe_b_plus_20'}
TOOLS = {'cli_run', 'open_app', 'office_tool', 'edit_json'}
BUCKETS = ('all', 'pure_gui_window', 'contains_tool', 'current_cli_run', 'current_office_tool')


def feature_family(features, by_event):
    if not features:
        return None
    actions, observations = features
    if not actions or len(actions) > 8 or not 2 <= len(observations) <= 3:
        raise ValueError('Invalid saved frozen-controller features')
    if not all(isinstance(o.get('text'), str) for o in observations) or not observations[-1]['text']:
        raise ValueError('Missing observed control text')
    return 'contains_tool' if any(by_event[a['step']]['op'] in TOOLS for a in actions) else 'pure_gui_window'


def update_counts(counters, row, label, repeated):
    counters['windows'] += 1
    scored = row['status'] == 'scored'
    counters['features'] += int(row['window_features'] is not None)
    counters['scored'] += int(scored)
    counters['unavailable'] += int(row['status'] == 'unavailable')
    counters['insufficient_history'] += int(row['status'] == 'insufficient_history')
    if scored:
        counters['score_seconds'] += row['model_score_seconds']
        counters['p_sum'] += row['p_stagnant']
        counters['at_or_above_threshold'] += int(row['p_stagnant'] >= 0.65)
    if row.get('next_alert'):
        counters['alerts'] += 1
        counters['alert_repeated'] += int(repeated)
        counters['alert_' + label] += 1
        counters['alert_repeat_or_supported_no_effect'] += int(repeated or label == 'positive')


def measures(c):
    def ratio(n, d):
        return {'numerator': c[n], 'denominator': c[d], 'value': c[n] / c[d] if c[d] else None}
    return dict(counts=dict(c), feature_coverage=ratio('features','windows'),
                score_coverage=ratio('scored','windows'), threshold_rate=ratio('at_or_above_threshold','scored'),
                alert_rate=ratio('alerts','windows'), repeated_at_alert=ratio('alert_repeated','alerts'),
                supported_no_effect_at_alert=ratio('alert_positive','alerts'),
                repeat_or_supported_no_effect_at_alert=ratio('alert_repeat_or_supported_no_effect','alerts'),
                mean_score_seconds=ratio('score_seconds','scored'), mean_probability=ratio('p_sum','scored'))


def replay_episode(steps, native, config, scorer, instruction, totals, errors):
    from stateguard.dagger.stagnation import equivalent
    ctl = native.controller(config, scorer)
    window = archive.CachedWindow()
    by_event = {s['event']: s['action'] for s in steps if s['kind'] == 'update'}
    previous = None
    history = deque(maxlen=8)
    for s in steps:
        if s['kind'] == 'reset_counts':
            ctl.reset_counts()
            window.actions = []
            history.clear()
            continue
        sig = s['signal']
        window.scope = native.scope(**sig['scope'])
        if s['kind'] == 'probe':
            row = ctl.record_probe(window=window, event=s['event'], decision_index=sig['decision_index'],
                                   observation_ref=s['after_ref'], had_substantive_progress=sig['had_substantive_progress'])
            archive.require(row['window_id'] == s['window_id'], 'PROBE window identity changed')
            totals['probe']['decisions'] += 1
            if row.get('next_alert'):
                totals['probe']['alerts'] += 1
                totals['probe']['alert_' + s['label']] += 1
            continue
        archive.require(sig['status'] == 'disabled' and sig['proposal'] is None, 'Live detector affected the paired trace')
        window.features_used = sig['window_features']
        history.append(s['event'])
        if window.features_used:
            history.clear()
            history.extend(a['step'] for a in window.features_used[0])
            family = feature_family(window.features_used, by_event)
        else:
            family = 'contains_tool' if any(by_event[i]['op'] in TOOLS for i in history) else 'pure_gui_window'
        window.actions = window.features_used[0] if window.features_used else []
        p = sig['progress']
        progress = native.progress(**dict(p, evidence_refs=tuple(p['evidence_refs'])))
        action = s['action']
        row = ctl.update(window_id=s['window_id'],window=window,instruction=instruction,
                         event=s['event'],action=action,progress=progress)
        archive.require(row and row['window_id'] == s['window_id'], 'Action window identity changed')
        repeated = previous is not None and equivalent(previous, action)
        buckets = ['all']
        buckets.append(family)
        if action['op'] in ('cli_run','office_tool'):
            buckets.append('current_' + action['op'])
        for name in buckets:
            update_counts(totals[name], row, s['label'], repeated)
        if row['status'] == 'unavailable':
            errors[str(row.get('error','unknown')).partition('(')[0][:65]] += 1
        if p['status'] == 'progress_observed':
            window.actions = []
            history.clear()
        previous = action


def run(root):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or os.environ.get('HF_HUB_OFFLINE') != '1':
        raise RuntimeError('Offline CPU environment required')
    def offline(event, args):
        if event == 'socket.connect':
            raise RuntimeError('Network disabled for post-action replay')
    sys.addaudithook(offline)
    import stage4_runtime as host
    host.clean_inventory()
    host.check_resources(host.host_sample(), ())
    native = archive.native_api(ROOT)
    from stateguard.dagger.frozen_detector import load_scorer
    from stateguard.dagger.stagnation import FrozenScorer
    man = ROOT/'manifests/osworld_v1'
    calibration = archive.load(man/'calibration_v3_official.json')
    settings = calibration['provenance']['controller_parameters']
    archive.require(settings['version'] == 'post-action-policy-v3-active' and calibration['threshold'] == 0.65,
                    'Calibration identity differs')
    cfg = native.config(mode='active',threshold=0.65,threshold_provenance=calibration['threshold_provenance'],**settings)
    tasks = {r['id']: r for r in archive.load(man/'test_manifest.json')['tasks']}
    groups = {}
    cohort_ids = []
    for directory in GROUPS.values():
        result = archive.load(root/directory/'report.json')
        archive.require(len(set(result['task_ids'])) == 20 and result['status'] == 'complete', 'Incomplete paired run')
        cohort_ids.append(result['task_ids'])
    archive.require(cohort_ids[0] == cohort_ids[1], 'Different paired task order')
    scorer, asset_identity, load_seconds = None, None, None
    head_sha, encoder_sha = None, None
    for name, directory in GROUPS.items():
        b = root/directory
        summary = archive.load(b/'report.json')
        idx = archive.load(b/'canonical_attempts.json')
        archive.require(len(set(summary['task_ids'])) == 20 and idx['finished_task_ids'] == summary['task_ids'],
                        'Both complete cohorts are required')
        totals = defaultdict(Counter)
        errors = Counter()
        skipped = []
        for a in (a for a in idx['attempts'] if a['canonical']):
            if not (archive.local_path(b,a['episode_dir'])/'episode.json').exists() and a['native_score'] is None:
                skipped.append(a['task_id'])
                continue
            config = archive.load(archive.local_path(b,a['attempt_dir'])/'config.json')
            assets = config['detector_assets']
            if scorer is None:
                head_sha = archive.file_hash(Path(assets['head_path']))
                archive.require(head_sha == archive.load(man/'detector_train_exclude.json')['head']['sha256']
                                and assets['version'] == calibration['detector_version'], 'Detector assets differ')
                encoder_sha = host.sha(Path(assets['model_dir'])/'model.safetensors')
                archive.require(encoder_sha == '44510fec5d3a81a1877f225637b869495f18e55f6f23a09abb9be0acc030295f',
                                'Encoder differs from the frozen calibration weights')
                started = time.perf_counter()
                scorer = FrozenScorer(assets['model_dir'],assets['head_path'],assets['version'])
                scorer._model = load_scorer(assets['model_dir'],assets['head_path'])
                scorer._model.model.requires_grad_(False)
                archive.require(all(p.device.type == 'cpu' for p in scorer._model.model.parameters()), 'Expected CPU model')
                asset_identity, load_seconds = assets, time.perf_counter()-started
            archive.require(assets == asset_identity and config['detector']['mode'] == 'off', 'Mixed detector or live scoring')
            steps, _, _ = archive.canonical_steps(native,b,a,{},expected_split='test')
            replay_episode(steps,native,cfg,scorer,tasks[a['task_id']]['instruction'],totals,errors)
        alert_count = totals['all']['alerts'] + totals['probe']['alerts']
        event_count = totals['all']['windows'] + totals['probe']['decisions']
        groups[name] = dict(controller_alert_rate=dict(numerator=alert_count,denominator=event_count,
                                 value=alert_count/event_count if event_count else None),metrics={k:measures(totals[k]) for k in BUCKETS},probe=dict(totals['probe']),
                            unscored_without_episode=skipped,errors=dict(errors))
    host.clean_inventory()
    host.check_resources(host.host_sample(), ())
    archive.save(root/'offline_detector.json',dict(groups=groups,device='cpu',model_load_seconds=load_seconds,
                   controller=settings['version'],threshold=0.65,head_sha256=head_sha,detector_version=calibration['detector_version'],
                   encoder_sha256=encoder_sha,runtime_versions=scorer.runtime_versions if scorer else None,
                   held_out_labels='Frozen score-blind public-evidence labels; unknown remains separate',http_calls=0,vm_episodes=0))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root',type=Path)
    run(ap.parse_args().root.resolve())
