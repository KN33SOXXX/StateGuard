"""CPU-only offline compatibility of the frozen controller on the registered 30 Stage 6C episodes."""
import argparse
from collections import Counter, defaultdict
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import analyze_official_calibration as archive
import stage6b_detector_replay as prior

CODE = Path(__file__).resolve().parents[1]
GROUPS = {'B-Struct':'b_struct_20','A-Struct':'a_struct_new10'}
TOOLS = ('cli_run','open_app','office_tool','edit_json')
BUCKETS = ('all','pure_gui_window','contains_tool',*('current_'+op for op in TOOLS))
SOURCES = ('model','rule','model+rule','consecutive_probe')
OUTCOMES = ('full','partial','zero','writer_corrected_false_full','unscored')
WRITER = '8472fece-c7dd-4241-8d65-9b3cd1a0b568'
ENCODER = '44510fec5d3a81a1877f225637b869495f18e55f6f23a09abb9be0acc030295f'


def outcome(task_id, score):
    if score is None:
        return 'unscored'
    archive.require(type(score) in (int,float) and 0 <= score <= 1,'Invalid native score')
    if score == 1:
        return 'writer_corrected_false_full' if task_id == WRITER else 'full'
    return 'zero' if score == 0 else 'partial'


def ratio(n,d):
    return dict(numerator=n,denominator=d,value=n/d if d else None)


def compatibility(c):
    if not c['windows']: return 'no_exposure'
    if not c['features']: return 'no_features'
    if not c['scored']: return 'no_scores'
    if c['scored'] < c['windows']: return 'partial'
    return 'full'


def replay_episode(steps,native,cfg,scorer,instruction,totals,errors,summary):
    from stateguard.dagger.stagnation import equivalent
    controller = native.controller(cfg,scorer)
    forward = SimpleNamespace(controller=lambda *_:controller,scope=native.scope,progress=native.progress)
    # Replay the original controller against the stored, independently matched action windows.
    prior.replay_episode(steps,forward,cfg,scorer,instruction,totals,errors)
    recorded = [s for s in steps if s['kind']!='reset_counts']
    archive.require(len(recorded)==len(controller.records),'Unexpected number of controller events')
    current_run = None
    previous = None
    alerts = Counter()
    loops = Counter()
    received = iter(controller.records)
    for s in steps:
        if s['kind']=='reset_counts':
            continue
        row = next(received)
        archive.require(s['window_id']==row['window_id'] and s['event']==row['event'],'Unmatched offline controller event')
        emitted = row.get('next_alert')
        if emitted:
            source = emitted['trigger_source']
            archive.require(source in SOURCES,'Unexpected alert source')
            alerts[source] += 1
        if s['kind']=='probe':
            summary['probes'] += 1
            # No-action probes between two equal landed operations do not create or break an action loop.
            continue
        summary['updates'] += 1
        action = s['action']
        repeated = previous is not None and equivalent(previous,action)
        if repeated:
            loops['repeated_updates'] += 1
            if current_run is None:
                loops['runs'] += 1
                current_run = False
            if emitted:
                loops['alerts_on_repeated_updates'] += 1
                if not current_run:
                    loops['runs_with_alert'] += 1
                    current_run = True
        else:
            current_run = None
        previous = action
        if action['op'] in ('open_app','edit_json'):
            prior.update_counts(totals['current_'+action['op']],row,s['label'],repeated)
    summary['alerts'] += sum(alerts.values())
    summary['episodes_with_alert'] += int(bool(alerts))
    return alerts,loops


def count_tool_landings(ep,steps,exposure):
    recorded = {s['event']:s['action']['op'] for s in steps if s['kind']=='update'}
    path = ep/'transitions.jsonl'
    for tr in (archive.lines(path) if path.is_file() else ()):
        op, = tr['executed_action']['actions']
        name = op['op']
        if name not in TOOLS: continue
        c = exposure[name]
        c['attempted_atoms'] += 1
        if tr['receipt']['executed'] is True:
            c['landed_atoms'] += 1
            if recorded.get(tr['event'])==name: c['matched_update'] += 1


def check_cohorts(root,selection):
    paired = archive.load(root/'paired_queue.json')
    archive.require(paired['status']=='complete','Both queues must finish first')
    original, added = selection['original_ids'], selection['added_ids']
    archive.require(len(original)==len(added)==10 and len(set(original+added))==20
                    and selection['task_ids']==original+added,'Invalid selection')
    groups = []
    for name,directory in GROUPS.items():
        group = name[0]
        ids = original+added if group=='B' else added
        b = root/directory
        report = archive.load(b/'report.json')
        cfg = archive.load(b/'run_config.json')
        idx = archive.load(b/'canonical_attempts.json')
        canonical = [a for a in idx['attempts'] if a['canonical']]
        archive.require(paired['reports_sha256'][group]==archive.file_hash(b/'report.json')
                        and report['status']=='complete' and report['group']==idx['group']==cfg['group']==group
                        and report['run_commit']==idx['run_commit']==cfg['run_commit']==paired['run_commit']
                        and report['provenance']['canonical_index_sha256']==archive.file_hash(b/'canonical_attempts.json')
                        and report['provenance']['run_config_sha256']==idx['run_config_sha256']==archive.file_hash(b/'run_config.json')
                        and cfg['task_ids']==report['task_ids']==idx['task_ids']==idx['finished_task_ids']==ids
                        and [a['task_id'] for a in canonical]==ids and cfg['detector_mode']=='off'
                        and cfg['teacher_enabled'] is False and report['teacher_http_calls']==0,'Incomplete or mismatched 6C cohort')
        groups.append((name,b,canonical,report))
    return groups,paired


def run(root):
    archive.require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.environ.get('HF_HUB_OFFLINE')=='1'
                    and str(root)==os.environ.get('PROBE6C_ROOT'),'Offline CPU environment and registered root required')
    def offline(event,args):
        if event=='socket.connect':
            raise RuntimeError('Network disabled for replay')
    sys.addaudithook(offline)
    import stage4_runtime as host
    from stateguard.dagger.frozen_detector import load_scorer
    from stateguard.dagger.stagnation import FrozenScorer
    host.clean_inventory()
    host.check_resources(host.host_sample(),())
    man = CODE/'manifests/osworld_v1'
    selection = Path(os.environ['SG_PAPER_ROOT'])/'stage5c_verified_dagger/canary_s1_v3_20tasks/canary_manifest_20.json'
    archive.require(archive.file_hash(selection)=='56ec1a7fc049ec3da86fadb70da079fc8669801ba7e5479b8522bb724a5fd66a','Frozen selection mismatch')
    cohorts,paired = check_cohorts(root,archive.load(selection))
    native = archive.native_api(CODE)
    calibration = archive.load(man/'calibration_v3_official.json')
    settings = calibration['provenance']['controller_parameters']
    archive.require(settings['version']=='post-action-policy-v3-active' and calibration['threshold']==0.65,'Wrong controller')
    cfg = native.config(mode='active',threshold=0.65,threshold_provenance=calibration['threshold_provenance'],**settings)
    tasks = {t['id']:t for t in archive.load(man/'test_manifest.json')['tasks']}
    scorer = identity = load_seconds = head_sha = None
    results = {}
    for name,b,canonical,report in cohorts:
        outcomes = {k:Counter(episodes=0,alerts=0,episodes_with_alert=0,updates=0,probes=0,without_episode=0) for k in OUTCOMES}
        totals,errors,sources = defaultdict(Counter),Counter(),Counter(dict.fromkeys(SOURCES,0))
        loops = Counter(runs=0,runs_with_alert=0,repeated_updates=0,alerts_on_repeated_updates=0)
        exposure = {op:Counter(attempted_atoms=0,landed_atoms=0,matched_update=0) for op in TOOLS}
        missing = []
        for a in canonical:
            tid = a['task_id']; score = a['native_score']
            archive.require(score==report['native_scores'][tid],'Native score mismatch')
            summary = outcomes[outcome(tid,score)]
            summary['episodes'] += 1
            ep = archive.local_path(b,a['episode_dir'])
            if score is None and not (ep/'episode.json').exists():
                missing.append(tid)
                summary['without_episode'] += 1
                count_tool_landings(ep,[],exposure)
                continue
            c = archive.load(archive.local_path(b,a['attempt_dir'])/'config.json')
            props = c['detector_assets']
            archive.require(c['detector']['mode']=='off','Live detector changed the trajectory')
            if scorer is None:
                head_sha = archive.file_hash(Path(props['head_path']))
                archive.require(head_sha==archive.load(man/'detector_train_exclude.json')['head']['sha256']
                                and props['version']==calibration['detector_version']
                                and host.sha(Path(props['model_dir'])/'model.safetensors')==ENCODER,'Different frozen detector')
                t = time.perf_counter()
                scorer = FrozenScorer(props['model_dir'],props['head_path'],props['version'])
                scorer._model = load_scorer(props['model_dir'],props['head_path'])
                scorer._model.model.requires_grad_(False)
                archive.require(all(p.device.type=='cpu' for p in scorer._model.model.parameters()),'CPU is required')
                identity,load_seconds = props,time.perf_counter()-t
            archive.require(identity==props,'Detector identity changed')
            steps,_,_ = archive.canonical_steps(native,b,a,{},expected_split='test')
            count_tool_landings(ep,steps,exposure)
            alerts,repeat = replay_episode(steps,native,cfg,scorer,tasks[tid]['instruction'],totals,errors,summary)
            sources.update(alerts); loops.update(repeat)
        all_actions, probes = totals['all'], totals['probe']
        archive.require(sum(sources.values())==all_actions['alerts']+probes['alerts'],'Alert sources do not reconcile')
        failed = sum((v for k,v in outcomes.items() if k not in ('full','unscored')), Counter())
        metrics = {k:prior.measures(totals[k]) for k in BUCKETS}
        tool_landing = {}
        for op,c in exposure.items():
            tool = totals['current_'+op]
            archive.require(c['matched_update']==tool['windows'],'Current tool exposure differs from native transitions')
            tool_landing[op] = dict(c,landed_without_matched_update=c['landed_atoms']-c['matched_update'],
                                    feature_coverage_per_landed=ratio(tool['features'],c['landed_atoms']),
                                    score_coverage_per_landed=ratio(tool['scored'],c['landed_atoms']))
        results[name] = dict(metrics=metrics,probe=dict(probes),controller_alert_rate=ratio(sum(sources.values()),all_actions['windows']+probes['decisions']),
                             alert_sources=dict(sources),repeat_loops=dict(loops),trajectory_outcomes=outcomes,tool_landing=tool_landing,
                             failed_episode_alert_coverage=ratio(failed['episodes_with_alert'],failed['episodes']),
                             compatibility={k:compatibility(totals[k]) for k in BUCKETS},unscored_without_episode=missing,errors=dict(errors),
                             canonical_tasks=len(canonical),reports_sha256=paired['reports_sha256'][name[0]])
    host.clean_inventory()
    host.check_resources(host.host_sample(),())
    archive.save(root/'offline_detector.json',dict(groups=results,run_commit=paired['run_commit'],device='cpu',vm_episodes=0,http_calls=0,
                 controller=settings['version'],threshold=.65,head_sha256=head_sha,encoder_sha256=ENCODER if scorer else None,
                 detector_version=calibration['detector_version'],runtime_versions=scorer.runtime_versions if scorer else None,
                 model_load_seconds=load_seconds,selection_sha256=archive.file_hash(selection),paired_queue_sha256=archive.file_hash(root/'paired_queue.json'),
                 interpretation=dict(failed='Scored below corrected full; unknown native score is separate.',
                                     loop='Runs of at least two equivalent consecutive controller-observed landed operations. PROBE creates no action; hits count from the second operation.',
                                     labels='Frozen score-blind public evidence; unknown remains unclassified.',
                                     exposure='No exposure gives no claim about that tool. Offline results do not measure closed-loop intervention benefit.')))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    run(parser.parse_args().root.resolve())
