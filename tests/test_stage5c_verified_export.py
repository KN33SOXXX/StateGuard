import hashlib
import json
from copy import deepcopy
from pathlib import Path
from zipfile import ZipFile

import pytest

from scripts.stage4_supervision import export
from scripts.stage5c_verified_export import task_semantics
from stateguard.dagger.data import export_record
from stateguard.dagger.training import fresh_training_config
from tests.test_stage4_dagger_export import record


def put(p, value, *, journal=False):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(''.join(json.dumps(r)+'\n' for r in value) if journal else json.dumps(value))
    return p


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def takeover(root, decision=0, flags=(True,)):
    r=record(root,decision,'ACT','button\tTarget')
    image=r['student_input']['observation']['image_sha256']
    ops=[dict(op='press',key=k) for k in ('tab','enter','escape')]
    r['teacher_target']['action']['actions']=ops
    r.update(progress_observed=any(flags),takeover_reason='guided',
             verified_takeover=dict(complete=True,landed_actions=len(flags),progress_actions=sum(flags)))
    for i,flag in enumerate(flags):
        following=hashlib.sha256(str(i).encode()).hexdigest()
        r['execution'].append(dict(executed_by='teacher_takeover',operation_index=i,
            executed_action=dict(mode='ACT',actions=[ops[i]]),before_ref=image,after_ref=following,
            receipt=dict(executed=True),progress_observed=flag,
            progress_evidence=dict(complete=True,before_ref=image,after_ref=following,progress_observed=flag,
                status='progress_observed' if flag else 'no_verified_progress')))
        image=following
    return r


def test_verified_teacher_burst_exports_only_executed_prefix(tmp_path):
    r=takeover(tmp_path,flags=(False,True))
    ex,reason=export_record(r,require_verified_progress=True)
    assert not reason and ex['target']['actions']==r['teacher_target']['action']['actions'][:2]
    assert ex['student_input']==r['student_input']
    assert export_record(r)[0]['target']['actions']==r['teacher_target']['action']['actions']


@pytest.mark.parametrize('change', ['missing','string','int','incomplete','wrong_ref','unbound','wrong_actor','no_dispatch'])
def test_unknown_or_malformed_progress_cannot_enter_strict_dataset(tmp_path,change):
    r=takeover(tmp_path)
    e=r['execution'][0]
    if change=='missing':del e['progress_observed']
    if change=='string':e['progress_observed']='true'
    if change=='int':e['progress_observed']=1
    if change=='incomplete':e['progress_evidence']['complete']=False
    if change=='wrong_ref':e['progress_evidence']['after_ref']='other'
    if change=='unbound':e['executed_action']['actions']=[{'op':'wait','seconds':1}]
    if change=='wrong_actor':e['executed_by']='student'
    if change=='no_dispatch':r['execution']=[]
    assert export_record(r,require_verified_progress=True)[0] is None


def collection(tmp, recs, score=1, disposition='ledger_deferred_wait'):
    root=tmp/'collection'
    attempt=root/'attempts/t/a'
    roll=attempt/'rollout_a'
    ep=roll/'episode'
    desk=roll/'desktop'
    spec=put(tmp/'native/task.json',{'evaluator':{'func':'check_include_exclude'}})
    manifest=put(tmp/'manifest.json',{'split':'train','task_ids':['t'],'tasks':[{
        'id':'t','split':'train','task_path':'task.json','task_sha256':sha(spec)}]})
    stamp=dict(run_commit='abc',manifest_sha256=sha(manifest))
    put(root/'run_config.json',dict(stamp,verified_teacher_progress=True,run_stage='5C'))
    put(root/'canonical_attempts.json',dict(stamp,attempts=[dict(run_commit='abc',task_id='t',attempt_id='a',
        canonical=True,native_score=score,episode_dir=str(ep.relative_to(root)))]))
    put(ep/'decisions.jsonl',recs,journal=True)
    put(ep/'decisions_started.jsonl',[dict(decision_id=d['decision_id']) for d in recs],journal=True)
    put(ep/'transitions.jsonl',[e for d in recs for e in d['execution']],journal=True)
    put(ep/'episode.json',dict(native_score=score,task_success=(score==1)))
    obs=recs[-1]['student_input']['observation']
    f=put(desk/'observations/observation_00001.json',obs)
    f.with_suffix('.png').write_bytes(Path(obs['image']).read_bytes())
    put(desk/'00003_finish.request.json',dict(request_id='id',method='finish'))
    put(desk/'00003_finish.response.json',dict(response=dict(request_id='id',ok=True,
        value=dict(status='native_scored',native_score=score))))
    for d in recs:
        if d['teacher_target']['action']['mode'] != 'PROBE':continue
        o=d['student_input']['observation'];sid=d['snapshot_id']
        put(roll/'teacher/labels'/sid/'label.json',dict(snapshot_id=sid,label=d['teacher_target'],
            environment_access='snapshot_only',student_candidate_supplied=False,
            terminal_proposal=dict(source='native_task_planner',mode='DONE',snapshot_id=sid,
                image_sha256=o['image_sha256'],sequence=o['sequence'],disposition=disposition)))
    return put(root/'export_input.jsonl',recs,journal=True),manifest


def test_official_strict_export_writes_negative_and_terminal_proof(tmp_path):
    a=takeover(tmp_path,0,(False,));b=record(tmp_path,1,'PROBE','button\tTarget',recovery_wait=True)
    records,manifest=collection(tmp_path,[a,b])
    out=tmp_path/'out'
    stats=export(records,manifest,out,require_verified_progress=True,native_root=tmp_path/'native')
    assert stats['total_examples']==1 and stats['retained_modes']['FINISH']==1
    assert stats['excluded']=={'takeover_no_progress_excluded':1}
    assert json.loads((out/'rejected_samples.jsonl').read_text())['reason']=='takeover_no_progress_excluded'
    ex=json.loads((out/'examples.jsonl').read_text())
    assert ex['student_input']==b['student_input'] and 'terminal_proof' not in ex and 'native_score' not in json.dumps(ex)
    receipt=json.loads((out/'export_decisions.jsonl').read_text().splitlines()[1])
    assert receipt['terminal_proof']['raw_teacher_disposition']=='ledger_deferred_wait'


@pytest.mark.parametrize('cause',['zero','early','new_frame','no_ipc','other_source','old_run','foreign_record'])
def test_no_retrospective_credit_to_unconfirmed_endpoints(tmp_path,cause):
    r=record(tmp_path,0,'PROBE','button\tTarget',recovery_wait=True)
    recs=[r,takeover(tmp_path,1)] if cause=='early' else [r]
    p,m=collection(tmp_path,recs,score=0 if cause=='zero' else 1,
                   disposition='replanned' if cause=='other_source' else 'ledger_deferred_wait')
    desk=p.parent/'attempts/t/a/rollout_a/desktop'
    if cause=='new_frame':
        f=desk/'observations/observation_00001.json'
        put(f,dict(json.loads(f.read_text()),controls='text\tlater'))
    if cause=='no_ipc':(desk/'00003_finish.response.json').unlink()
    if cause=='old_run':
        f=p.parent/'run_config.json';put(f,dict(json.loads(f.read_text()),run_stage='5B'))
    if cause=='foreign_record':
        tampered=deepcopy(recs);tampered[0]['teacher_query']['queried']=False;put(p,tampered,journal=True)
    if cause in ('old_run','foreign_record'):
        with pytest.raises(ValueError):export(p,m,tmp_path/'out',require_verified_progress=True,native_root=tmp_path/'native')
    else:
        out=export(p,m,tmp_path/'out',require_verified_progress=True,native_root=tmp_path/'native')
        assert out['retained_modes']['FINISH']==0


def test_empty_or_changed_word_table_cannot_certify_finish(tmp_path):
    spec=put(tmp_path/'task.json',{'evaluator':dict(func='evaluate_colored_words_in_tables',
        expected={'dest':'gold.docx'},result={'dest':'result.docx'})})
    cache=tmp_path/'desktop/cache/t';cache.mkdir(parents=True)
    def write(name,text):
        with ZipFile(cache/name,'w') as z:
            z.writestr('word/document.xml','<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>'
                '<w:tbl><w:tr><w:tc><w:p><w:r><w:t>'+text+'</w:t></w:r></w:p></w:tc></w:tr></w:tbl></w:body></w:document>')
    write('gold.docx','word')
    task=dict(task_path='task.json',task_sha256=sha(spec),offline_assets=[dict(
        role='evaluator_reference',cache_name='gold.docx',sha256=sha(cache/'gold.docx'))])
    for text in ('','different','word'):
        write('result.docx',text)
        result=task_semantics(task,{'task_id':'t'},tmp_path/'desktop',tmp_path)
        assert bool(result)==(text=='word')


@pytest.mark.parametrize('n,steps,accum',[(60,15,4),(99,25,4),(100,13,8)])
def test_5c_one_epoch_recipe(n,steps,accum):
    cfg=fresh_training_config(n,'/S0',epochs=1.,learning_rate=1e-5)
    assert cfg['target_epochs']==1. and cfg['learning_rate']==1e-5 and cfg['effective_batch_size']==accum
    assert cfg['max_updates_per_round']==steps and cfg['resume_from_previous_adapter'] is False
