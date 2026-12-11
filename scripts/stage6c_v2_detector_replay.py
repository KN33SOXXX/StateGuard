"""Replay the frozen controller once on the sealed 6C-v2 data; group windows and outcomes for reporting."""
import argparse
from collections import Counter, deque
from contextlib import contextmanager
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import stage6c_detector_replay as legacy

REPLAY = legacy.replay_episode
SAVE = legacy.archive.save
HISTORIES = tuple('history_'+op for op in legacy.TOOLS)


def replay_episode(steps,native,cfg,scorer,instruction,totals,errors,summary):
    from stateguard.dagger.stagnation import equivalent
    controller = native.controller(cfg,scorer)
    forward = SimpleNamespace(controller=lambda *_:controller,scope=native.scope,progress=native.progress)
    sources,loops = REPLAY(steps,forward,cfg,scorer,instruction,totals,errors,summary)
    for src,n in sources.items():
        summary['source_'+src] += n
    by_event = {s['event']:s['action']['op'] for s in steps if s['kind']=='update'}
    history = deque(maxlen=8)
    emitted = iter(controller.records)
    previous = None
    for step in steps:
        if step['kind']=='reset_counts':
            history.clear()
            continue
        row = next(emitted)
        if step['kind']=='probe': continue
        action = step['action']
        features = row['window_features']
        if features:
            history.clear()
            history.extend(by_event[a['step']] for a in features[0])
        else:
            history.append(action['op'])
        repeated = previous is not None and equivalent(previous,action)
        for op in set(history).intersection(legacy.TOOLS):
            legacy.prior.update_counts(totals['history_'+op],row,step['label'],repeated)
        previous=action
        if step['signal']['progress']['status']=='progress_observed':
            history.clear()
    return sources,loops


def outcome_view(rows,keys):
    rolled=Counter()
    for key in keys:
        rolled.update(rows[key])
    alerts=rolled['alerts']
    opportunities=rolled['updates']+rolled['probes']
    by_source={src:rolled['source_'+src] for src in legacy.SOURCES}
    legacy.archive.require(sum(by_source.values())==alerts,'Unreconciled alerts by native outcome')
    return dict(episodes=rolled['episodes'],episodes_with_alert=rolled['episodes_with_alert'],
                without_episode=rolled['without_episode'],updates=rolled['updates'],probes=rolled['probes'],
                alerts=alerts,by_source=by_source,alert_rate=legacy.ratio(alerts,opportunities),
                episode_alert_coverage=legacy.ratio(rolled['episodes_with_alert'],rolled['episodes']))


def save(path,data):
    for group in data['groups'].values():
        rows=group['trajectory_outcomes']
        group['score_strata']={label:outcome_view(rows,keys) for label,keys in {
            'native_zero':('zero',),'native_full':('full','writer_corrected_false_full'),
            'corrected_true_full':('full',),'writer_false_full':('writer_corrected_false_full',),
            'native_partial':('partial',),'unscored':('unscored',)}.items()}
    data.update(stage='6C-v2')
    data['interpretation']['tool_history']='Overlapping windows containing at least one recorded operation of each kind; scope resets and visible progress clear history. Each window counts once per kind.'
    SAVE(path,data)


@contextmanager
def installation(root):
    root=Path(root).resolve()
    paper=Path(os.environ['SG_PAPER_ROOT']).resolve()
    legacy.archive.require(root==paper/'stage6c_v2_structured_cot' and str(root)==os.environ.get('PROBE6CV2_ROOT')
                           and Path(__file__).resolve().parents[1]==root/'code','Wrong 6C-v2 replay deployment')
    with patch.dict(os.environ,{'PROBE6C_ROOT':str(root)}), patch.multiple(
            legacy,BUCKETS=(*legacy.BUCKETS,*HISTORIES),replay_episode=replay_episode), patch.object(legacy.archive,'save',save):
        yield


def run(root):
    with installation(root):
        legacy.run(root)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    run(parser.parse_args().root.resolve())
