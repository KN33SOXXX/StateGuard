from collections import Counter,defaultdict
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import stage6c_v2_detector_replay as r


def test_scored_failure_and_full_comparisons_have_distinct_native_denominators():
    rows={k:Counter(episodes=0) for k in r.legacy.OUTCOMES}
    rows['full'].update(episodes=2,updates=10,probes=2,episodes_with_alert=1,alerts=2,source_model=2)
    rows['writer_corrected_false_full'].update(episodes=1,updates=3,episodes_with_alert=1,alerts=1,source_rule=1)
    rows['zero'].update(episodes=4,updates=16,probes=1,episodes_with_alert=1,alerts=1,source_consecutive_probe=1)
    assert r.outcome_view(rows,['zero'])['alert_rate']==r.legacy.ratio(1,17)
    assert r.outcome_view(rows,['full'])['episode_alert_coverage']==r.legacy.ratio(1,2)
    native=r.outcome_view(rows,['full','writer_corrected_false_full'])
    assert native['episode_alert_coverage']==r.legacy.ratio(2,3) and native['alert_rate']==r.legacy.ratio(3,15)
    assert r.outcome_view(rows,['unscored'])['alert_rate']['value'] is None


def test_mixed_history_counts_following_gui_and_no_double_cpu_scoring():
    native=r.legacy.archive.native_api(Path(r.__file__).resolve().parents[1])
    cfg=native.config(mode='active',threshold=.65,threshold_provenance='fixture',patience=2)
    class Scorer:
        calls=0
        def score(self,*args,**kw):self.calls+=1;return .9
    scorer=Scorer();scope=dict(episode_id='e',node_id='n');steps=[]
    for i,op in enumerate(('cli_run','open_app','click'),1):
        sig=dict(status='disabled',scope=scope,proposal=None,
                 window_features=([{'step':j,'text':'fixture'} for j in range(1,i+1)],[{'step':0,'text':''},{'step':i,'text':'document'}]),
                 progress=dict(status='progress_unknown',evidence_refs=[]))
        steps.append(dict(kind='update',event=i,action={'op':op},window_id=str(i),label='unknown',signal=sig))
    totals=defaultdict(Counter);summary=Counter()
    r.replay_episode(steps,native,cfg,scorer,'fixture',totals,Counter(),summary)
    assert scorer.calls==3
    assert totals['history_cli_run']['scored']==3 and totals['history_open_app']['scored']==2
    assert totals['history_office_tool']['scored']==0 and totals['current_cli_run']['scored']==1
    assert summary['source_model']==summary['alerts']==1
