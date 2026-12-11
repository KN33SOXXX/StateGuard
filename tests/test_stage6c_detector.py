from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import stage6c_detector_replay as r


def test_window_sources_loop_and_tool_scopes_preserve_rates():
    native=r.archive.native_api(Path(r.__file__).resolve().parents[1])
    conf=native.config(mode='active',threshold=.65,threshold_provenance='fixture',patience=2,cooldown=1)
    scope=dict(episode_id='e',node_id='n')
    class MockScorer:
        version='fixture'
        def score(self,instruction,actions,observations,proposal=None):return .9
    ops=['open_app','open_app','edit_json','edit_json']
    signals=[]
    for i,op in enumerate(ops,1):
        signal=dict(status='disabled',scope=scope,proposal=None,window_features=([{'step':i,'text':op}],
                    [{'step':0,'text':''},{'step':i,'text':'window'}]),progress=dict(status='progress_unknown',evidence_refs=[]))
        signals.append(dict(kind='update',event=i,action={'op':op},window_id=f'w{i}',label='unknown',signal=signal))
    for i in (5,6):
        signals.append(dict(kind='probe',event=4,action=None,window_id=f'probe:e:{i}',label='unknown',after_ref=str(i),
                            signal=dict(scope=scope,decision_index=i,had_substantive_progress=False)))
    counts=defaultdict(Counter);outcome=Counter()
    alerts,loops=r.replay_episode(signals,native,conf,MockScorer(),'instruction',counts,Counter(),outcome)
    assert counts['contains_tool']['windows']==4
    assert counts['current_open_app']['scored']==counts['current_edit_json']['scored']==2
    assert counts['probe']['decisions']==2
    assert alerts['model']>=1 and alerts['consecutive_probe']==1
    assert outcome['alerts']==sum(alerts.values()) and outcome['episodes_with_alert']==1
    assert loops['runs']==loops['repeated_updates']==2
    assert r.compatibility(counts['current_cli_run'])=='no_exposure'


@pytest.mark.parametrize('task,score,expect',[('t',None,'unscored'),('t',0,'zero'),('t',.5,'partial'),('t',1,'full'),
           (r.WRITER,1,'writer_corrected_false_full')])
def test_score_scope_and_writer(task,score,expect):
    assert r.outcome(task,score)==expect


def test_full_30_binding_rejects_wrong_a_subset_even_with_complete_flags(tmp_path):
    old=[str(i) for i in range(10)];new=[str(i) for i in range(10,20)]
    def put(p,obj):p.write_text(json.dumps(obj))
    paired=dict(status='complete',run_commit='head',reports_sha256={})
    def prepare(group,ids):
        b=tmp_path/r.GROUPS[group+'-Struct'];b.mkdir(exist_ok=True)
        ident=dict(group=group,run_commit='head',task_ids=ids)
        put(b/'run_config.json',dict(ident,teacher_enabled=False,detector_mode='off'))
        runhash=r.archive.file_hash(b/'run_config.json')
        put(b/'canonical_attempts.json',dict(ident,run_config_sha256=runhash,finished_task_ids=ids,
            attempts=[dict(canonical=True,task_id=i) for i in ids]))
        put(b/'report.json',dict(ident,status='complete',teacher_http_calls=0,
            provenance=dict(run_config_sha256=runhash,canonical_index_sha256=r.archive.file_hash(b/'canonical_attempts.json'))))
        paired['reports_sha256'][group]=r.archive.file_hash(b/'report.json')
        put(tmp_path/'paired_queue.json',paired)
    sel=dict(original_ids=old,added_ids=new,task_ids=old+new)
    prepare('B',old+new);prepare('A',new)
    groups,_=r.check_cohorts(tmp_path,sel)
    assert [len(entry[2]) for entry in groups]==[20,10]
    prepare('A',old)
    with pytest.raises(ValueError):r.check_cohorts(tmp_path,sel)


def test_landed_without_observation_remains_in_tool_denominator(tmp_path):
    rows=[dict(event=i,executed_action={'actions':[{'op':'open_app'}]},receipt={'executed':state})
          for i,state in enumerate((True,False,True),1)]
    (tmp_path/'transitions.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in rows))
    exposure={op:Counter() for op in r.TOOLS}
    r.count_tool_landings(tmp_path,[dict(kind='update',event=1,action={'op':'open_app'})],exposure)
    assert exposure['open_app']==dict(landed_atoms=2,attempted_atoms=3,matched_update=1)
