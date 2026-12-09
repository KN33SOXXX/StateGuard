from copy import deepcopy
from dataclasses import asdict
import json

from PIL import Image, ImageDraw
import pytest

from scripts.stage4_supervision import export, reject_private_fields
from scripts.stage5c_v2_replay import (ExportCounts, RULE_SHA, digest, projected, qualifies,
                                        read, replay_episode, sha)
from stateguard.dagger.contracts import Observation, Progress
from stateguard.dagger.data import export_record
from stateguard.dagger.public_progress import EpisodeProgress, visual_rule_sha256_v2
from tests.test_stage4_dagger_export import record
from tests.test_stage5c_verified_export import collection, put


def fixture(tmp):
    root=tmp/'collection'
    ep=root/'attempts/t/a/rollout_a/episode'
    folder=ep.parent/'desktop/observations'
    folder.mkdir(parents=True)
    frames=[]
    for i in range(1,4):
        p=folder/f'observation_{i:05}.png'
        img=Image.new('RGB',(1920,1080))
        if i==3:
            ImageDraw.Draw(img).rectangle((280,120,530,200),fill=(200,180,170))
        img.save(p)
        frame=Observation(i,str(p),sha(p),'')
        put(p.with_suffix('.json'),asdict(frame))
        frames.append(frame)
    r=record(tmp,0,'ACT','')
    r['student_input']['observation']=asdict(frames[0])
    r['snapshot_id']=digest(r['student_input'])
    ops=[dict(op='click',x=640,y=400),dict(op='write',text='test'),dict(op='press',key='enter')]
    target=r['teacher_target']
    target.update(snapshot_id=r['snapshot_id'],action=dict(mode='ACT',actions=ops),evidence_refs=[frames[0].image_sha256])
    r.update(takeover_reason='guided',post_action_signal=[],progress_observed=False,verified_takeover={})
    dispatch=[]
    for i in range(2):
        a,b=frames[i:i+2]
        act=dict(mode='ACT',actions=[ops[i]])
        r['execution'].append(dict(event=i+1,operation_index=i,executed_by='teacher_takeover',executed_action=act,
            receipt=dict(executed=True,terminal=False),before_ref=a.image_sha256,after_ref=b.image_sha256,
            observation_sequence=b.sequence,progress_observed=False,progress_evidence={'complete':False}))
        r['post_action_signal'].append(dict(event=i+1,action=ops[i],scope=r['student_input']['scope'],
                                           progress=asdict(Progress())))
        dispatch.append(dict(event=i+1,decision_id=r['decision_id'],snapshot_id=r['snapshot_id'],operation_index=i,
                             before_ref=a.image_sha256,intended_action=act))
    records,manifest=collection(tmp,[r],score=0)
    # The native final frame matches sequence 1 here; the fixture helper copied its own public observation.
    m=read(manifest);m['tasks'][0]['domain']='os';put(manifest,m)
    cfg=root/'run_config.json';idx=root/'canonical_attempts.json'
    for p in (cfg,idx):
        put(p,dict(read(p),manifest_sha256=sha(manifest)))
    put(ep/'takeover_dispatches.jsonl',dispatch,journal=True)
    return records,manifest,read(idx)['attempts'][0],r


def test_actual_prefix_real_png_and_same_311_export_function(tmp_path):
    records,manifest,a,r=fixture(tmp_path)
    raw=deepcopy(r)
    rows,tails=replay_episode(records.parent,a,EpisodeProgress(v2=True))
    assert len(rows)==1 and [t['operation']['key'] for t in tails]==['enter']
    assert all(t['executed'] is t['eligible'] is False for t in tails)
    ev=[x['progress_evidence'] for x in rows[0]['events']]
    assert [x['progress_source'] for x in ev]==['none','visual']
    assert all(x['complete'] is True and x['visual_evidence']['rule_sha256']==RULE_SHA for x in ev)
    assert ev[1]['visual_evidence']['changed_bbox_xyxy']==[280,120,531,201]
    assert ev[1]['visual_evidence']['changed_pixels']==251*81
    assert ev[0]['visual_evidence']['changed_pixels']==0
    fixed=projected(r,rows[0])
    assert r==raw and fixed['student_input']==raw['student_input']
    example,reason=export_record(fixed,require_verified_progress=True)
    assert reason is None and example['target']['actions']==raw['teacher_target']['action']['actions'][:2]
    class Overlay:
        meta={'overlay_sha256':'fixture'}
        def apply(self,source):return projected(source,rows[0])
        def finish(self):pass
    dst=tmp_path/'results'
    stats=export(records,manifest,dst,require_verified_progress=True,native_root=tmp_path/'native',trial_overlay=Overlay())
    assert stats['ops']=={'click':1,'write':1} and stats['verified_v2']['retained_input_sources']=={'pilot_replay':1}
    assert stats['verified_v2']['retained_click_geometry']==dict(total=1,measured=0,missing=1,hits=0)
    assert read(dst/'examples.jsonl')['student_input']==raw['student_input']
    wrong=deepcopy(raw);wrong['execution'][0]['executed_action']['actions'][0]['x']+=1
    with pytest.raises(ValueError,match='physical source'):projected(wrong,rows[0])


def test_changed_public_frame_and_dispatch_do_not_become_labels(tmp_path):
    records,_,a,_=fixture(tmp_path)
    ep=records.parent/a['episode_dir']
    p=ep/'takeover_dispatches.jsonl'
    ds=[json.loads(line) for line in p.read_text().splitlines()];old=deepcopy(ds)
    ds[1]['operation_index']=3;put(p,ds,journal=True)
    with pytest.raises(ValueError,match='dispatch'):replay_episode(records.parent,a,EpisodeProgress(v2=True))
    put(p,old,journal=True)
    (ep.parent/'desktop/observations/observation_00003.png').write_bytes(b'broken')
    with pytest.raises(ValueError,match='bytes changed'):replay_episode(records.parent,a,EpisodeProgress(v2=True))


def test_provenance_preregistration_and_joint_gate():
    assert RULE_SHA==visual_rule_sha256_v2()
    def ok(n=29,p=14,u=0,k=2):return all(qualifies(n,p,u,{'hotkey':k}).values())
    assert ok() and not ok(p=13) and not ok(n=28) and not ok(u=1) and not ok(k=1)
    assert not any(e['proportion'] for e in ExportCounts([]).summary()['retained_units_distribution'].values())
    for key in ('progress_source','visual_evidence','a11y_progress','visual_progress','rule_sha256','changed_ratio'):
        with pytest.raises(ValueError,match='Private field'):
            reject_private_fields({'student_memory':[{'child':{key:False}}]})
