"""Replay only recorded GUI transitions of the original 5C pilot with the frozen production v2 rule."""
import argparse
from collections import Counter
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from uuid import uuid4

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(CODE))
from stateguard.dagger.contracts import Observation, Progress, Scope, canonical, digest

OLD_HEAD = '7d06e993486d16c23361302e6ffcdad27cbcd03e'
TRAIN_SHA = '13eb6f2d3167fce2fee2aef8ceaed0f7447288df041ed277c5acf41090b9f841'
PILOT = ('adf5e2c3-64c7-4644-b7b6-d2f0167927e7','12382c62-0cd1-4bf2-bdc8-1d20bf9b2371',
         '57242fad-77ca-454f-b71b-f187181a9f23','13584542-872b-42d8-b299-866967b5c3ef',
         'bb5e4c0d-f964-439c-97b6-bdb9747de3f4','81c425f5-78f3-4771-afd6-3d2973825947')
KEYS = ('write','press','hotkey')
RULE_SHA = '9c7a17eee69a059854adc715b8431e2ad21bf4b97fc04578929e0ac1383db1ec'
GUARD_SHA = '654abfc24671638369272fca6d8ff481c96587eaeccb7ebb537e5612b79f69fa'


def check(condition,msg):
    if not condition:
        raise ValueError(msg)


def read(p):
    return json.loads(p.read_bytes())


def lines(p):
    if not p.is_file():
        return []
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()


def save(p,data):
    tmp=p.with_name(p.name+'.new_'+uuid4().hex)
    with tmp.open('x') as f:
        json.dump(data,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
    tmp.replace(p)


def install_offline_guard(paper,train):
    expected=paper/'stage4_pipeline/qa_guard/sitecustomize.py'
    loaded=getattr(sys.modules.get('sitecustomize'),'__file__',None)
    check(loaded and Path(loaded).resolve()==expected.resolve() and sha(expected)==GUARD_SHA,
          'Both offline interpreters must start with the pinned sitecustomize guard first on PYTHONPATH')
    counters=dict(endpoint_requests=0,model_calls=0,vm_launches=0)
    def observe(event,args):
        if event in ('socket.connect','socket.sendto','socket.getaddrinfo'):
            counters['endpoint_requests']+=1
            raise RuntimeError('Offline replay attempted a network operation')
        if event=='subprocess.Popen':
            argv=args[1]
            allowed=(isinstance(argv,(list,tuple)) and (argv[:3]==['git','-C',str(CODE)] or
                     list(argv[:4])==[str(train/'bin/python'),'-B',str(Path(__file__).resolve()),'--trial-export']))
            if not allowed:
                raise RuntimeError('Unexpected subprocess in offline replay')
    sys.addaudithook(observe)
    return counters


def thresholds():
    return dict(minimum_progress_numerator_percent=45,required_unknown_decisions=0,
                minimum_retained_keyboard_atoms=2,expected_landed_decisions=29)


def qualifies(n,positive,unknown,ops):
    return dict(decision_progress_45=n==29 and 100*positive>=45*n,
                no_unknown=unknown==0,retained_keyboard=sum(ops.get(k,0) for k in KEYS)>=2)


def identity(collection,manifest):
    cfg=read(collection/'run_config.json');idx=read(collection/'canonical_attempts.json')
    gate=read(collection/'batches/batch_00_gate.json')
    check(cfg['run_commit']==idx['run_commit']==gate['run_commit']==OLD_HEAD and cfg['run_stage']=='5C'
          and cfg.get('verified_teacher_progress') is True and tuple(gate['task_ids'])==PILOT
          and idx['manifest_sha256']==cfg['manifest_sha256']==sha(manifest)==TRAIN_SHA
          and gate['canonical_index_sha256']==sha(collection/'canonical_attempts.json')
          and set(a['task_id'] for a in idx['attempts'])==set(PILOT)
          and {a['task_id'] for a in idx['attempts'] if a['canonical']}==set(PILOT),
          'Original verified pilot identity or ownership differs')
    return dict(original_run_commit=OLD_HEAD,pilot_task_ids=list(PILOT),manifest_sha256=TRAIN_SHA,
                source_sha256=sha(collection/'export_input.jsonl'),original_pilot_gate_sha256=sha(collection/'batches/batch_00_gate.json'),
                canonical_index_sha256=sha(collection/'canonical_attempts.json'),run_config_sha256=sha(collection/'run_config.json'))


def frame_reader(directory):
    cache={}
    def get(seq,ref):
        if ref is None:return None
        if seq not in cache:
            p=directory/f'observation_{seq:05d}.json';o=Observation(**read(p))
            check(o.sequence==seq and Path(o.image).resolve()==p.with_suffix('.png').resolve(),'Frame sequence/path changed')
            o.verify()
            cache[seq]=o
        o=cache[seq]
        check(o.image_sha256==ref,'Frame digest differs from executed transition')
        return o
    return get


def operation_view(op):
    # Private evidence keeps key names and units; never duplicate actual typed text in summaries.
    if op['op']=='write':
        return dict(op='write',text_length=len(op['text']),text_sha256=hashlib.sha256(op['text'].encode()).hexdigest())
    return {k:v for k,v in op.items() if k in ('op','key','keys','x','y')}


def replay_episode(root,a,tracker):
    from dataclasses import asdict
    ep=(root/a['episode_dir']).resolve()
    desktop=ep.parent/'desktop/observations'
    check(ep.is_relative_to(root.resolve()) and ep.parent.name=='rollout_'+a['attempt_id'],'Episode not owned by attempt')
    decisions=lines(ep/'decisions.jsonl');transitions=lines(ep/'transitions.jsonl')
    dispatch=lines(ep/'takeover_dispatches.jsonl')
    dispatched={x['event']:x for x in dispatch}
    check(len(dispatch)==len(dispatched) and transitions==[t for r in decisions for t in r['execution']],
          'Ambiguous dispatch or incomplete native transition journal')
    signals={s['event']:s for r in decisions for s in r['post_action_signal'] if isinstance(s.get('action'),dict)}
    get=frame_reader(desktop);out=[];tails=[];seen=set()
    for r in decisions:
        inp=r['student_input'];obs=inp['observation'];before=get(obs['sequence'],obs['image_sha256'])
        check(asdict(before)==obs and digest(inp)==r['snapshot_id'],'Initial observation or snapshot changed')
        tid,aid=a['task_id'],a['attempt_id'];step=int(r['decision_id'].rsplit(':',1)[1])
        check(inp['task_id']==tid and inp['scope']['episode_id']=='rollout_'+aid,'Snapshot attempt mismatch')
        changed=[];actual=[]
        for tr in r['execution']:
            event=tr['event']
            check(event not in seen and before and before.image_sha256==tr['before_ref'],'Broken physical transition order')
            seen.add(event)
            after=get(tr['observation_sequence'],tr['after_ref'])
            op,=tr['executed_action']['actions']
            landed=tr['receipt'].get('executed') is True;teacher=tr['executed_by']=='teacher_takeover'
            if teacher:
                ds=dispatched[event]
                check(ds['decision_id']==r['decision_id'] and ds['snapshot_id']==r['snapshot_id'] and ds['before_ref']==tr['before_ref']
                      and ds['intended_action']==tr['executed_action'] and ds['operation_index']==tr['operation_index'],
                      'Teacher dispatch and execution differ')
                actual.append(op)
            if landed:
                signal=signals.get(event)
                if signal:
                    check(signal['action']==op and signal['scope']==inp['scope'],'Different checkpoint action/scope')
                    checkpoint=Progress(**signal['progress'])
                else:
                    # A missing observation is scored as incomplete by the tracker.
                    check(after is None or tr['receipt'].get('terminal') is True,'Executed event lacks native checkpoint')
                    checkpoint=Progress()
                ev=tracker.transition(op,before,after,checkpoint,Scope(**inp['scope']),teacher=teacher)
                if teacher:
                    old=tr.get('progress_evidence') or {}
                    old_flag=tr.get('progress_observed') if old.get('complete') is True else None
                    changed.append(dict(event=event,operation_index=tr['operation_index'],executed_action_sha256=digest(tr['executed_action']),
                                        public_operation=operation_view(op),old_progress=old_flag,progress_evidence=ev))
            before=after
        if not changed:continue
        target=(r.get('teacher_target') or {}).get('action') or {}
        proposed=target.get('actions',[])
        check(proposed[:len(actual)]==actual,'Executed teacher prefix differs from the target')
        for i,op in enumerate(proposed[len(actual):],len(actual)):
            if op['op'] in KEYS:
                tails.append(dict(task_id=tid,attempt_id=aid,decision_id=r['decision_id'],step=step,
                                  operation_index=i,operation=operation_view(op),executed=False,eligible=False))
        out.append(dict(task_id=tid,attempt_id=aid,decision_id=r['decision_id'],step=step,canonical=a['canonical'],
                        snapshot_id=r['snapshot_id'],execution_sha256=digest(r['execution']),events=changed))
    return out,tails


def projected(record,row):
    check((record['task_id'],record['attempt_id'],record['snapshot_id'],record['decision_id'])==
          (row['task_id'],row['attempt_id'],row['snapshot_id'],row['decision_id']) and
          digest(record['execution'])==row['execution_sha256'],'Overlay differs from physical source')
    by={v['event']:v for v in row['events']}
    execution=[];positive=0;known=True;mapped=set()
    for t in record['execution']:
        if t.get('executed_by')=='teacher_takeover' and t['receipt'].get('executed') is True:
            x=by[t['event']];v=x['progress_evidence'];mapped.add(t['event'])
            check(x['operation_index']==t['operation_index'] and x['executed_action_sha256']==digest(t['executed_action'])
                  and v['before_ref']==t['before_ref'] and v['after_ref']==t['after_ref']
                  and type(v['progress_observed']) is bool and type(v['complete']) is bool,'Bad projected transition')
            t=dict(t,progress_observed=v['progress_observed'],progress_source=v['progress_source'],progress_evidence=v)
            positive+=int(v['progress_observed']);known &= v['complete']
        execution.append(t)
    check(len(mapped)==len(by)==len(row['events']) and mapped,'Overlay is not a bijection on landed actions')
    return dict(record,execution=execution,progress_observed=positive>0,
                verified_takeover=dict(landed_actions=len(mapped),progress_actions=positive,complete=known))


class ExportCounts:
    """Additional v2 partitions for the *retained* labels, after the shared cluster cap."""
    def __init__(self,tasks):
        self.domains=Counter({r['domain']:0 for r in tasks}); self.depth=Counter()
        self.atoms=Counter();self.sources=Counter();self.decisions=Counter();self.clicks=Counter();self.by_input=Counter()

    def add(self,r,target,context,overlay):
        from stateguard.dagger.geometry import boxes_path
        from stateguard.dagger.public_progress import visual_rule_sha256_v2
        inp=r['student_input']; self.domains[inp['domain']]+=1
        step=int(r['decision_id'].rsplit(':',1)[1]);self.depth['0-4' if step<5 else '5+']+=1
        self.by_input['pilot_replay' if overlay else 'online_v2']+=1
        if target['mode']=='FINISH':
            self.atoms['FINISH']+=1;self.decisions['verified_terminal']+=1
            return 'verified_terminal'
        transitions=r['execution'][:len(target['actions'])]
        kinds=set()
        for t,op in zip(transitions,target['actions']):
            v=t['progress_evidence'];kind=v['progress_source']
            check(t['receipt'].get('executed') is True and t['executed_by']=='teacher_takeover'
                  and t['executed_action']['actions']==[op] and v['complete'] is True
                  and kind in ('none','a11y','visual','a11y+visual')
                  and v['progress_observed'] is (kind!='none'),'Unverified v2 atom')
            if v.get('visual_evidence'):
                check(v['visual_evidence']['rule_sha256']==visual_rule_sha256_v2(),'Online rule differs from registered replay')
            self.atoms[op['op']]+=1;self.sources[kind]+=1;kinds.update(kind.split('+'))
            if op['op'] not in ('click','doubleClick','rightClick'):continue
            self.clicks['total']+=1
            p=boxes_path(context.rollout/'desktop/observations'/f"observation_{v['before_sequence']:05d}.png")
            if not p.is_file():self.clicks['missing']+=1;continue
            geo=read(p)
            check(geo['image_sha256']==t['before_ref'] and geo['sequence']==v['before_sequence'],'Click joined to another frame')
            if geo['status']!='observed':self.clicks['missing']+=1;continue
            self.clicks['measured']+=1
            self.clicks['hits']+=int(any(z['bbox'][0]<=op['x']<z['bbox'][2] and z['bbox'][1]<=op['y']<z['bbox'][3] for z in geo['boxes']))
        kinds.discard('none');source='+'.join(sorted(kinds));check(source,'Retained teacher decision lacks progress')
        self.decisions[source]+=1
        return source

    def summary(self):
        total=sum(self.atoms.values())
        rate=lambda n,d:dict(n=n,denominator=d,proportion=n/d if d else None)
        return dict(domains=dict(self.domains),decision_depth={k:self.depth[k] for k in ('0-4','5+')},
                    retained_decision_progress_sources=dict(self.decisions),retained_atom_progress_sources=dict(self.sources),
                    retained_primitives_and_finish=dict(self.atoms),retained_input_sources=dict(self.by_input),
                    retained_units_distribution={k:rate(self.atoms[k],total) for k in sorted(set(self.atoms)|
                        {'click','write','press','hotkey','scroll','FINISH'})},
                    click_hit_rate=rate(self.clicks['hits'],self.clicks['measured']),
                    retained_click_geometry={k:self.clicks[k] for k in ('total','measured','missing','hits')})


def seal(directory,meta):
    summary_path=directory/'trial_export/export_summary.json'
    ex=sha(directory/'trial_export/examples.jsonl')
    summary=read(summary_path)
    checks=qualifies(meta['landed_decisions'],meta['positive_decisions'],meta['unknown_decisions'],summary['ops'])
    keyboard={k:summary['ops'].get(k,0) for k in KEYS}
    selected=('run_commit','original_run_commit','pilot_task_ids','manifest_sha256','source_sha256',
              'original_pilot_gate_sha256','canonical_index_sha256','run_config_sha256','overlay_sha256',
              'landed_decisions','positive_decisions','unknown_decisions','thresholds','visual_rule_sha256',
              'endpoint_requests','model_calls','vm_launches')
    child=read(directory/'trial_export/offline_receipt.json')
    check(all(meta[k]==child[k]==0 for k in ('endpoint_requests','model_calls','vm_launches'))
          and child['guard_sha256']==meta['guard_sha256']==GUARD_SHA and child['run_commit']==meta['run_commit']
          and child['python_version']=='3.11.15','Offline export subprocess guard receipt differs')
    return dict(**{k:meta[k] for k in selected},passed=all(checks.values()),checks=checks,
                rule_sha256=meta['visual_rule_sha256'],old_positive_decisions=meta['old_positive'],
                old_unknown_decisions=meta['old_unknown'],retained_examples=summary['total_examples'],
                retained_keyboard=keyboard,retained_keyboard_atoms=sum(keyboard.values()),
                examples_sha256=ex,trial_examples_sha256=ex,trial_summary_sha256=sha(summary_path),
                replay_metrics_sha256=sha(directory/'replay_metrics.json'),
                source_artifacts_sha256=digest(meta['input_artifacts_sha256']),
                trial_offline_receipt_sha256=sha(directory/'trial_export/offline_receipt.json'))


class PilotOverlay:
    def __init__(self, directory, original, manifest, *, passed):
        from stateguard.dagger.public_progress import visual_rule_sha256_v2
        self.directory=Path(directory);self.original=Path(original);self.seen=set()
        self.identity=identity(self.original,manifest)
        meta=read(self.directory/'replay_metrics.json')
        check(all(meta.get(k)==v for k,v in self.identity.items()) and meta['visual_rule_sha256']==visual_rule_sha256_v2()==RULE_SHA
              and meta['overlay_sha256']==sha(self.directory/'replayed_decisions.jsonl'),
              'Unbound historical evidence overlay')
        self.meta=meta
        if passed:
            gate=read(self.directory/'replay_gate.json')
            check(gate['passed'] is True and gate==seal(self.directory,meta),
                  'Cannot admit an unsealed or failed historical pilot')
        rows=[r for r in lines(self.directory/'replayed_decisions.jsonl') if r['canonical']]
        self.by={r['decision_id']:r for r in rows}
        check(len(self.by)==len(rows),'Repeated overlay decision')

    def apply(self,r):
        key=r['decision_id']
        if key in self.by:
            self.seen.add(key);return projected(r,self.by[key])
        check(not any(t['executed_by']=='teacher_takeover' and t['receipt'].get('executed') is True for t in r['execution']),
              'Landed canonical decision missing from overlay')
        return r

    def finish(self):
        check(self.seen==set(self.by),'Historical replay rows were omitted')


def dispatch_trial(collection,manifest,output,head,counters):
    from stage4_supervision import export
    from stage4_runtime import TRAIN,isolate
    isolate(TRAIN,'')
    overlay=PilotOverlay(output,collection,manifest,passed=False)
    check(overlay.meta['run_commit']==head,'Commit changed between v2 replay and trial export')
    export(collection/'export_input.jsonl',manifest,output/'trial_export',require_verified_progress=True,
           trial_overlay=overlay)
    save(output/'trial_export/offline_receipt.json',dict(counters,run_commit=head,guard_sha256=GUARD_SHA,
         python_version='.'.join(map(str,sys.version_info[:3]))))


def run(collection,manifest,directory,head,counters):
    from stateguard.dagger.public_progress import EpisodeProgress,visual_rule_v2,visual_rule_sha256_v2
    from stage4_runtime import TRAIN,PAPER
    binding=identity(collection,manifest); original=read(collection/'batches/batch_00_gate.json')
    check(visual_rule_sha256_v2()==RULE_SHA,'Preregistered visual rule changed')
    directory.mkdir(parents=True,exist_ok=False)
    sources=Counter();per={};rows=[];tails=[];key_deltas=[];artifacts={}
    attempts=read(collection/'canonical_attempts.json')['attempts'];old_n=old_pos=old_unknown=pos=unknown=0
    for a in attempts:
        ep=collection/a['episode_dir']
        observations=ep.parent/'desktop/observations'
        files=(ep/'decisions.jsonl',ep/'transitions.jsonl',ep/'takeover_dispatches.jsonl',
               ep.parent.parent/'attempt.json')
        artifacts[a['attempt_id']]={str(p.relative_to(collection)):sha(p) for p in files if p.is_file()}
        artifacts[a['attempt_id']]['public_frame_metadata_index_sha256']=digest([
            (p.name,sha(p)) for p in sorted(observations.glob('observation_*.json'))])
        d,unexecuted=replay_episode(collection,a,EpisodeProgress(v2=True));rows.extend(d);tails.extend(unexecuted)
        m=per.setdefault(a['task_id'],Counter())
        for x in d:
            flags=[v['progress_evidence'] for v in x['events']];olds=[v['old_progress'] for v in x['events']]
            known=all(v['complete'] for v in flags);positive=known and any(v['progress_observed'] for v in flags)
            old_known=None not in olds;old_positive=old_known and any(olds)
            m.update(decisions=1,old_positive=int(old_positive),old_unknown=int(not old_known),positive=int(positive),unknown=int(not known))
            old_n+=1;old_pos+=int(old_positive);old_unknown+=int(not old_known);pos+=int(positive);unknown+=int(not known)
            for item in x['events']:
                src=item['progress_evidence']['progress_source'];sources[src]+=1
                if item['public_operation']['op'] in KEYS:
                    key_deltas.append(dict(task_id=x['task_id'],attempt_id=x['attempt_id'],decision_id=x['decision_id'],step=x['step'],**item))
    check(old_n==29 and old_pos==original['cumulative']['positive_decisions']==10
          and old_unknown==original['cumulative']['unknown_decisions'],'Pilot size or original progress denominator changed')
    with (directory/'replayed_decisions.jsonl').open('x') as f:
        for r in rows:f.write(canonical(r)+'\n')
    old_trial=collection/'batches/batch_00_export'
    old_summary=read(old_trial/'export_summary.json')
    check(sha(old_trial/'examples.jsonl')==original['examples_sha256'],'Original trial examples changed')
    meta=dict(**binding,**counters,guard_sha256=GUARD_SHA,run_commit=head,thresholds=thresholds(),visual_rule=visual_rule_v2(),
              input_artifacts_sha256=artifacts,old_trial_summary=dict(total_examples=old_summary['total_examples'],
                 modes=old_summary['modes'],ops=old_summary['ops'],examples_sha256=original['examples_sha256'],
                 summary_sha256=sha(old_trial/'export_summary.json')),
              visual_rule_sha256=visual_rule_sha256_v2(),overlay_sha256=sha(directory/'replayed_decisions.jsonl'),
              old_positive=old_pos,old_unknown=old_unknown,landed_decisions=old_n,positive_decisions=pos,unknown_decisions=unknown,
              per_task=per,writer_decisions=[r for r in rows if r['task_id']==PILOT[0]],landed_keyboard=key_deltas,
              unexecuted_keyboard=tails,atom_progress_sources=dict(sources))
    save(directory/'replay_metrics.json',meta)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONPATH=os.pathsep.join(map(str,(
        PAPER/'stage4_pipeline/qa_guard',CODE,CODE/'scripts'))))
    subprocess.run([str(TRAIN/'bin/python'),'-B',str(Path(__file__).resolve()),'--trial-export','--collection',str(collection),
        '--manifest',str(manifest),'--output',str(directory),'--run-commit',head],env=env,check=True)
    decision=seal(directory,meta)
    save(directory/'replay_gate.json',decision)
    return decision


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--collection',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--manifest',type=Path,default=CODE/'manifests/osworld_v1/train_manifest.json')
    ap.add_argument('--run-commit',required=True);ap.add_argument('--trial-export',action='store_true',help=argparse.SUPPRESS)
    a=ap.parse_args();src=a.collection.resolve();out=a.output.resolve();manifest=a.manifest.resolve()
    from stage4_runtime import PAPER, GUI,TRAIN, isolate
    counters=install_offline_guard(PAPER,TRAIN)
    isolate(TRAIN if a.trial_export else GUI,'')
    check(src==PAPER/'stage5c_verified_dagger/collection' and out.is_relative_to(src.parent)
          and not out.is_relative_to(src) and out!=src.parent,'Replay output must be separate from original evidence')
    git=lambda *args: subprocess.check_output(['git','-C',str(CODE),*args],text=True,env=dict(os.environ,GIT_OPTIONAL_LOCKS='0')).strip()
    check(git('rev-parse','HEAD')==a.run_commit and not git('status','--porcelain','--untracked-files=no')
          and manifest==CODE/'manifests/osworld_v1/train_manifest.json','Unpublished or changed replay checkout')
    if a.trial_export:
        dispatch_trial(src,manifest,out,a.run_commit,counters);return 0
    with (src.parent/'.replay_v2.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if out.exists():
            gate=read(out/'replay_gate.json');ov=PilotOverlay(out,src,manifest,passed=False)
            check(gate['run_commit']==a.run_commit==ov.meta['run_commit'] and gate==seal(out,ov.meta),'Completed replay identity changed')
        else:
            temp=out.with_name(out.name+'.building_'+uuid4().hex)
            gate=run(src,manifest,temp,a.run_commit,counters);temp.rename(out)
    print(json.dumps(gate,allow_nan=False));return 0 if gate['passed'] else 42


if __name__=='__main__':
    raise SystemExit(main())
