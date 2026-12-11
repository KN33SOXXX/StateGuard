from collections import Counter
import sys
from pathlib import Path

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import stage6b_detector_replay as replay


def test_mixed_tool_history_in_gui_current_window():
    features = ([{'step':1}, {'step':2}], [{'text':'file'},{'text':'folder'}])
    actions = {1:{'op':'cli_run'}, 2:{'op':'click'}}
    assert replay.feature_family(features,actions) == 'contains_tool'
    assert replay.feature_family(None,actions) is None
    assert replay.feature_family((features[0],[{'text':''},{'text':'folder'}]),actions) == 'contains_tool'
    with pytest.raises(ValueError,match='control'):
        replay.feature_family((features[0],[{'text':'folder'},{'text':''}]),actions)


def test_offline_alerts_keep_unknown_labels_and_missing_windows():
    counts = Counter()
    row = dict(status='scored',window_features=[1],model_score_seconds=0.03,p_stagnant=0.7,next_alert={'level':1})
    replay.update_counts(counts,row,'unknown',False)
    replay.update_counts(counts,dict(row,p_stagnant=0.6,next_alert=None),'positive',True)
    replay.update_counts(counts,dict(row,status='insufficient_history',window_features=None,next_alert=None),'negative',False)
    rates = replay.measures(counts)
    assert rates['feature_coverage']['value'] == 2/3
    assert rates['alert_rate']['value'] == 1/3
    assert rates['supported_no_effect_at_alert']['value'] == 0
    assert rates['counts']['alert_unknown'] == 1
    assert rates['mean_score_seconds']['value'] == 0.03
    assert replay.measures(Counter())['score_coverage']['value'] is None


def test_missing_features_still_count_in_tool_window_denominator():
    from stateguard.dagger.stagnation import DetectorConfig
    native = replay.archive.native_api(Path(replay.__file__).resolve().parents[1])
    s = dict(kind='update',event=1,window_id='w1',action={'op':'cli_run'},label='unknown',
             signal=dict(status='disabled',proposal=None,scope={'episode_id':'e'},
                         window_features=None,progress={'status':'progress_unknown','evidence_refs':[]}))
    totals = replay.defaultdict(Counter)
    replay.replay_episode([s],native,DetectorConfig(mode='active',threshold=.65,threshold_provenance='fixture'),
                          None,'Open the document',totals,Counter())
    assert totals['contains_tool']['windows'] == totals['current_cli_run']['windows'] == 1
    assert replay.measures(totals['contains_tool'])['feature_coverage']['value'] == 0
