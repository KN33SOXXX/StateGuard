"""Registered Stage 6B paired OSWorld evaluation. Use the GUI Python with -B."""
import argparse
from collections import Counter
from contextlib import ExitStack, contextmanager, redirect_stdout
import gzip
import hashlib
import importlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch


BASE='421a9a0e3f6630d3d1b34e205c6a6d3fcd879dcd'
PAPER=Path(os.environ.get('SG_PAPER_ROOT') or Path.cwd()).resolve()
ROOT=PAPER/'stage6b_paired20'
CODE=ROOT/'code'
OLD=PAPER/'stage6a_pivot_probe'
MAN=CODE/'manifests/osworld_v1/test_manifest.json'
SELECTION=PAPER/'stage5c_verified_dagger/canary_s1_v3_20tasks/canary_manifest_20.json'
SELF=Path(__file__).resolve()
SCRIPT='scripts/stage6b_queue.py'
PROTO='stateguard/probes/stage6b_protocol.py'
ADAPTER='stateguard/probes/stage6b_adapter.py'
GROUP={'A':'probe_a_plus_20','B':'probe_b_plus_20'}
SOURCES={
    'probe_queue.py':'09a807f2c3122b4c50b8d4761332c79d3f2b1d700c5b36807d64a99bd0e3c2b7',
    'probe_policy.py':'dfef6b23254eb85bd35ac31034c54568a0a71b925e9b275c81533e7ce05597f7',
    'probe_tools.py':'cfb5b295fe52d0d883dbd73cdf724b157e628027e9d761e4c3d5cb1e886ca5a1',
    'probe_guest_net.py':'432448333a26a02c454d977e8e508da2920bde0054d397898728b7cd2d792550',
    'probe_protocol.py':'450e35d3941e9127effafb460cccdcb955b130df36f4f3c436adb1c068f9e8e6',
}
CAPABILITY='d0dce5c6b9a3ee2da68a64fcd9d286c8961338d9e50b51b9a0840052b66aef57'


def require(ok,message):
    if not ok:raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def git(*args):
    return subprocess.check_output(['git','-C',str(CODE),*args],env=dict(os.environ,GIT_OPTIONAL_LOCKS='0'))


def verify_release(head):
    require(re.fullmatch('[0-9a-f]{40}',head) and head!=BASE and git('rev-parse','HEAD').decode().strip()==head
            and not git('status','--porcelain'),'Unexpected Stage 6B checkout')
    git('merge-base','--is-ancestor',BASE,head)
    require(sha(SELF)==hashlib.sha256(git('show',head+':'+SCRIPT)).hexdigest(),'Running queue differs from published source')
    reg=read(ROOT/'regression.json')
    require(reg['run_commit']==head and reg['source_tree']==git('rev-parse','HEAD^{tree}').decode().strip()
            and reg['passed'] is True,'Unbound Stage 6B QA receipt')
    for version in ('3.10.22','3.11.15'):
        a=reg['checks'][version]
        require(a['historical_passed']>=579 and a['probe6a_passed']>=82 and a['new_passed']>0 and
                a['exit_code']==a['skipped']==0,'Incomplete dual-Python regression')
    require(all(sha(OLD/'tools'/k)==v for k,v in SOURCES.items()),'Frozen Stage 6A dependency changed')
    capability=OLD/'thinking_capability.json'
    require(sha(capability)==CAPABILITY and read(capability)['mode']=='native','Lost verified resident native protocol')
    require(isinstance(read(ROOT/'failure_breakdown.json'),dict),'Missing Stage 6A failure audit')


def initialize(worker,head):
    require(os.environ.get('PROBE6B_ROOT')==str(ROOT) and os.environ.get('SG_PAPER_ROOT')==str(PAPER)
            and SELF in (CODE/SCRIPT,ROOT/'tools/queue6b.py'),'Wrong Stage 6B deployment')
    verify_release(head)
    sys.path[:0]=[str(OLD/'tools'),str(CODE/'scripts')]
    if not worker:sys.path.insert(0,str(CODE))
    gui=importlib.import_module('stage4_collect')
    require(gui.CODE==CODE and gui.PAPER==PAPER,'Native GUI runner imported from a different checkout')
    gui.native.activate_cpu_profile('16');gui.host.isolate(gui.GUI,'')
    if worker:
        # Extend the installed MAS package before importing any checkout stateguard.* submodule.
        with redirect_stdout(sys.stderr):importlib.import_module('integrations.structagent.dagger_worker')
    q=importlib.import_module('probe_queue')
    base_policy=importlib.import_module('probe_policy')
    api=importlib.import_module('stateguard.probes.stage6b_protocol')
    require(Path(api.__file__).resolve()==CODE/PROTO,'Unexpected published probe implementation')
    for name in SOURCES:
        module=importlib.import_module(name[:-3])
        require(Path(module.__file__).resolve()==OLD/'tools'/name,'Unexpected 6A module resolution')
    return q,gui,base_policy,api


def configuration(q,gui,api,head,group):
    require(q.sha(MAN)==q.MAN_SHA and q.sha(SELECTION)==q.SEL_SHA,'Frozen cohort changed')
    sel=q.read(SELECTION)
    ids=q.task_ids(sel,'B')+q.task_ids(sel,'A')
    require(ids==sel['task_ids'] and len(set(ids))==20,'Expected the registered original+added cohorts')
    tasks=gui.registered(SimpleNamespace(command='eval',smoke=False,manifest=MAN,task_id=ids))
    sample=api.sampling('native')
    require(sample==dict(enable_thinking=True,temperature=0.,top_p=1.,seed=0,max_tokens=2048),'Changed sampling')
    require((api.SERVED_CONTEXT_TOKENS,api.MAX_PROMPT_TOKENS,api.MAX_COMPLETION_TOKENS)==(32768,30720,2048),
            'Changed shared 9B context allocation')
    limits=gui.settings('eval',False,False)
    require(limits==dict(decisions=25,environment_attempts=30,seconds=1200,teacher_queries=0,takeover_events=0,
                         takeover_actions=0,reobservations=1,max_actions_per_burst=5),'Changed budgets')
    root=ROOT/GROUP[group]
    cfg=dict(group=group,mode='eval',round_id=0,smoke=False,concurrency=2,thread_profile='16',run_commit=head,
        manifest=str(MAN),manifest_sha256=q.MAN_SHA,selection_sha256=q.SEL_SHA,task_ids=ids,
        teacher_enabled=False,teacher_takeover=False,teacher_config=None,teacher_http_per_task=0,teacher_http_total=0,
        student_port=8110,model='Qwen/Qwen3.5-9B',endpoint='http://127.0.0.1:8110/v1',detector_mode='off',
        threshold=None,sampling=sample,limits=limits,ledger=str(root/'teacher_http_ledger.jsonl'),
        served_context_tokens=api.SERVED_CONTEXT_TOKENS,max_prompt_tokens=api.MAX_PROMPT_TOKENS,
        calibration_sha256=q.sha(gui.MAN/'calibration_v3_official.json'),policy='native',initial_adapter=None,
        max_attempts=2,capability_sha256=CAPABILITY,regression_sha256=q.sha(ROOT/'regression.json'),
        audit_sha256=q.sha(ROOT/'failure_breakdown.json'),
        modules_sha256={**SOURCES,'stage6b_queue.py':sha(SELF),'stage6b_protocol.py':sha(CODE/PROTO),
                        'stage6b_adapter.py':sha(CODE/ADAPTER)},
        stage='6B',length_limit=0.20,minimum_schema=0.80,stop_schema_below=0.70,max_tool_rejection=0.10)
    return cfg,tasks


def require_containment(q,directory,head,dispatch_times):
    if not dispatch_times:return
    path=directory/'guest_containment.json'
    require(path.is_file(),'No guest isolation proof before student request')
    proof=read(path)
    require(proof.get('passed') is True and proof.get('attempt_id')==directory.name
            and proof.get('run_commit')==head and proof['guest_probe_drop_delta']['4']>0,
            'Guest isolation proof does not belong to this attempt')
    started=[r for r in q.rows(directory/'vm_lifecycle.jsonl') if r['event']=='start']
    require(len(started)==1 and started[0]['container_id']==proof['container_id'] and
            started[0]['unix']<=proof['verified_unix']<=min(dispatch_times),
            'Student dispatch lacks prior isolation on its running VM')


def desktop_worker(q,gui,base,api,head,directory):
    from probe_guest_net import checker
    root,c,meta=gui.direction(directory)
    group=c['group']
    require(group in GROUP and root==ROOT/GROUP[group] and c==q.config(gui,group)[0]
            and directory.resolve()==directory,'Bad probe desktop attempt binding')
    fw=gui.RoleFirewall('desktop',8110)
    fw.violation=directory/'boundary.json'
    sys.addaudithook(fw.audit)
    with api.install_desktop(base,group,domain=meta['domain'],task_id=meta['task_id'],
                             check_containment=checker(directory,head,fw.deny)):
        return gui.worker('desktop',directory,fw)


def runtime_context(config,native_config,api):
    require(config['max_prompt_tokens']==api.MAX_PROMPT_TOKENS and
            config['served_context_tokens']==api.SERVED_CONTEXT_TOKENS and
            config['sampling']['max_tokens']==api.MAX_COMPLETION_TOKENS and
            config['max_prompt_tokens']+config['sampling']['max_tokens']==config['served_context_tokens'],
            'Stage 6B prompt and completion limits differ from the registered service context')
    result=native_config(config)
    result['training'].update(max_prompt_length=config['max_prompt_tokens'],max_completion_length=config['sampling']['max_tokens'])
    return result


@contextmanager
def binding(q,gui,base,api,head,directory=None):
    # Bind process-local hooks on this private entry point only. 6A files/results remain immutable.
    with ExitStack() as stack:
        profile=SimpleNamespace(MODEL=q.protocol.MODEL,sampling=api.sampling)
        for key,val in dict(ROOT=ROOT,CODE=CODE,HEAD=head,SELF=SELF,GROUP=GROUP,protocol=profile,
                            config=lambda gui,group:configuration(q,gui,api,head,group)).items():
            stack.enter_context(patch.object(q,key,val))
        if directory:
            meta=read(directory/'attempt.json')
            require(meta['run_commit']==head,'Attempt and published revision disagree')
            identity=dict(task_id=meta['task_id'],domain=meta['domain'])
            def install_student(group,d,*,reasoning_mode):
                return api.install_student(base,group,d,reasoning_mode=reasoning_mode,**identity)
            original_wire=q.check_wire
            def check_wire(body,mode):
                original_wire(body,mode)
                require_containment(q,directory,head,[time.time()])
            stack.enter_context(patch.object(q,'check_wire',check_wire))
            original_runtime=gui.runtime_config
            stack.enter_context(patch.object(gui,'runtime_config',lambda c:runtime_context(c,original_runtime,api)))
            proxy=SimpleNamespace(install_student=install_student,public_response=api.public_response)
            stack.enter_context(patch.dict(sys.modules,{'probe_policy':proxy}))
        yield


def rate(n,d):
    return dict(numerator=n,denominator=d,rate=n/d if d else None)


def gate_math(group,c):
    n=c['started'];v=c['schema_valid'];returned=c['returned'];length=c['length']
    proposed=c['tool_proposal_decisions'];rejected=c['tool_semantic_rejected']
    require(0<=v<=n and 0<=length<=returned and 0<=rejected<=proposed,'Contradictory gate counts')
    reasons=[]
    if not n:reasons.append('no_started_decisions')
    elif v*100<80*n:reasons.append('schema_below_80_percent')
    if not returned:reasons.append('no_returned_decisions')
    elif length*100>20*returned:reasons.append('length_above_20_percent')
    if c['unclassified_returns']:reasons.append('returned_decision_without_policy_receipt')
    if group=='B':
        if not proposed:reasons.append('no_observed_tool_proposal')
        elif rejected*100>10*proposed:reasons.append('tool_semantic_rejection_above_10_percent')
    status='stop' if n and v*100<70*n else ('hold' if reasons else 'pass')
    return dict(status=status,passed=status=='pass',reasons=reasons,
                schema_valid_rate=rate(v,n),length_rate=rate(length,returned),
                tool_semantic_rejection_rate=rate(rejected,proposed),
                tool_rejections_per_returned=rate(rejected,returned),
                tool_rejections_per_valid_envelope=rate(c['tool_rejected_valid_envelope'],c['envelope_valid']))


def gate_counts(q,root,attempt):
    d=root/attempt['attempt_dir'];ep=root/attempt['episode_dir']
    if attempt.get('native_status')!='interrupted':q.policy_accounting(d,ep,attempt['group'] if 'group' in attempt else read(root/'run_config.json')['group'])
    counts=q.decision_evidence(d,ep)
    policies=q.rows(d/'probe_policy.jsonl');wire=q.rows(d/'student_http.jsonl')
    require_containment(q,d,attempt['run_commit'],[r['unix'] for r in wire if r['event']=='dispatch'])
    returns=[x for x in wire if x['event']=='returned']
    finish_reasons=[]
    for response in returns:
        body=(d/response['response_path']).resolve()
        require(body.is_relative_to(d.resolve()),'Response archive escaped attempt scope')
        with gzip.open(body,'rb') as handle:public=handle.read()
        require(hashlib.sha256(public).hexdigest()==response['response_sha256'],'Changed final-answer receipt')
        choice=json.loads(public)['choices'][0]
        finish_reasons.append(choice.get('finish_reason'))
    if len(policies)==len(returns):
        require(finish_reasons==[x['finish_reason'] for x in policies],'Policy and wire stop reasons disagree')
    accepted=sum(x['response'].get('valid_schema') is True for x in q.rows(ep/'student_calls.jsonl'))
    require(len({x['decision_id'] for x in wire if x['event']=='dispatch'})==sum(x['event']=='dispatch' for x in wire),
            'More than one 9B request for a started decision')
    out=Counter(started=counts['started_decisions'],schema_valid=accepted,returned=len(returns),
                dispatched=sum(x['event']=='dispatch' for x in wire),unclassified_returns=counts['returned_without_policy_row'],
                length=finish_reasons.count('length'),envelope_valid=sum(x['envelope_valid'] for x in policies),
                prompt_tokens_observed=sum(x['prompt_tokens'] or 0 for x in returns),
                completion_tokens_observed=sum(x['completion_tokens'] or 0 for x in returns),
                returned_missing_usage=sum(x['prompt_tokens'] is None or x['completion_tokens'] is None for x in returns))
    for reason in finish_reasons:
        out['finish_reason_'+(reason if reason in ('stop','length','content_filter','tool_calls') else 'other_or_missing')]+=1
    for row in policies:
        proposal=bool(row['proposed_tools']);reject=row['tool_semantic_rejected']
        require(type(reject) is bool and (not reject or proposal and not row['valid_schema']),'Unbound tool rejection')
        out['tool_proposal_decisions']+=proposal;out['tool_semantic_rejected']+=reject
        out['tool_rejected_valid_envelope']+=bool(reject and row['envelope_valid'])
    return out


def diagnostics(q,root,index):
    scopes={'canonical':Counter(),'all_attempts':Counter()}
    per_task={}
    for a in index['attempts']:
        r=gate_counts(q,root,a)
        tid=a['task_id']
        item=per_task.setdefault(tid,{'all_attempts':Counter(),'canonical':Counter()})
        item['all_attempts'].update(r);scopes['all_attempts'].update(r)
        if a['canonical']:
            item['canonical'].update(r);scopes['canonical'].update(r)
    return dict(scopes=scopes,per_task=per_task)


def next_wave(ids,hist,limit):
    scope=ids[:limit]
    if limit==2:
        # Gate first tries are independently registered, and are never replayed to improve this gate.
        new=[t for t in scope if not hist[t]]
        return new[:2]
    new=[t for t in scope if not hist[t]]
    if new:return new[:2]
    retries=[t for t in scope if len(hist[t])==1 and hist[t][0]['status']=='unscored']
    return retries[:2]


def group_gate(q,root,c,hist):
    tids=c['task_ids'][:2]
    require(all(hist[t] and hist[t][0]['status'] in ('scored','unscored') for t in tids),'First attempts still running')
    per={};total=Counter()
    for t in tids:
        a=hist[t][0];m=gate_counts(q,root,a);total.update(m)
        d=root/a['attempt_dir']
        per[t]=dict(counts=dict(m),attempt_id=a['attempt_id'],native_score=a['native_score'],
                    receipt_sha256={k:sha(d/k) for k in ('attempt.json','student_http.jsonl','probe_policy.jsonl') if (d/k).exists()})
    return dict(group=c['group'],run_commit=c['run_commit'],first_attempts_only=True,task_ids=tids,
                counts=dict(total),per_task=per,thresholds=dict(schema_pass=0.8,schema_stop_below=.7,
                length_max=.2,tool_semantic_max=.1),**gate_math(c['group'],total))


def snapshot(gui):
    out=dict(unix=time.time())
    try:out['resources']=gui.host.host_sample()
    except Exception as exc:out['resource_error']=str(exc)
    try:out['inventory']=gui.host.clean_inventory()
    except Exception as exc:out['inventory_error']=str(exc)
    return out


def partial(q,gui,root,c,reason):
    import osworld_test_metrics as metrics
    hist,index=q.reindex(root,c)
    view={};attempt_count=0
    for t,versions in hist.items():
        if not versions:continue
        last=versions[-1];attempt_count+=len(versions)
        entry=dict(native_score=last.get('native_score'),status=last['status'],attempt_count=len(versions),
                   attempt_ids=[x['attempt_id'] for x in versions],
                   http_8110=sum(x.get('http_8110',0) for x in versions),
                   teacher_http_calls=sum(x.get('teacher_http_calls',0) for x in versions))
        costs=Counter(tasks=1,attempts=len(versions))
        try:
            for a in versions:
                d=root/a['attempt_dir']
                costs.update(q.transport(d,metrics,'native'))
                costs['vm_seconds']+=metrics.vm_seconds(q.rows(d/'vm_lifecycle.jsonl'))
                if a.get('ended_unix') is None or a.get('started_unix') is None:costs['missing_wall']+=1
                else:costs['wall_seconds']+=a['ended_unix']-a['started_unix']
            entry['all_attempts_cost']=q.cost_view(costs)
        except (ValueError,KeyError,OSError) as exc:
            entry['all_attempts_cost']=None
            entry['cost_receipt_error']=str(exc)
        view[t]=entry
    p=dict(status='stopped',reason=reason,group=c['group'],run_commit=c['run_commit'],scheduled_task_count=len(view),
           canonical_task_count=len(index['finished_task_ids']),attempt_count=attempt_count,
           per_task=view,canonical_index_sha256=sha(root/'canonical_attempts.json'),host_release=snapshot(gui))
    gate=root/'gate_02.json'
    if gate.is_file():p['gate_sha256']=sha(gate)
    q.save(root/'partial_report.json',p)
    return p


def combined(q,c,index,subsets,released):
    import osworld_test_metrics as metrics
    parts=list(subsets.values());canon=Counter();total=Counter()
    ids=c['task_ids'];per={k:v for s in parts for k,v in s['per_task'].items()}
    for s in parts:canon.update(s['raw_counts'])
    for t in ids:
        w=per[t]['cost'];total.update(tasks=1,attempts=w['attempts'],wall_seconds=w['all_attempt_wall_seconds'],
                 vm_seconds=w['vm_minutes']*60,known_both_calls=0)
        n=w['http_8110'];total['8110_calls']+=n;total['8110_returned']+=w['returned_calls']
        total['8110_missing_terminal']+=w['missing_terminal'];total['8110_error']+=w['errored_calls']
        total['8110_interrupted']+=w['interrupted_calls'];total['missing_wall']+=int(not w['mean_wall_seconds_per_task']['complete'])
        total['8110_prompt_tokens']+=w['prompt_tokens_observed'];total['8110_completion_tokens']+=w['completion_tokens_observed']
        total['observed_prompt_calls']+=n-w['missing_prompt_calls'];total['observed_completion_calls']+=n-w['missing_completion_calls']
        # cost_view only needs to know whether *all* requests have both token counts.
        if w['mean_tokens_per_task']['complete']:total['known_both_calls']+=n
    def sum_map(path):
        out=Counter()
        for s in parts:
            item=s
            for k in path:item=item[k]
            out.update(item)
        return dict(out)
    def merge_rate(key):
        items=[s[key] for s in parts]
        return q.ratio(sum(i['numerator'] for i in items),sum(i['denominator'] for i in items),all(i['complete'] for i in items))
    report=dict(status='complete',group=c['group'],run_commit=c['run_commit'],task_ids=ids,
        outcomes=metrics.performance([a for a in index['attempts'] if a['canonical']]),
        true_full=sum(s['true_full'] for s in parts),writer_full_removed=sum(s['writer_full_removed'] for s in parts),
        native_scores={t:per[t]['native_score'] for t in ids},per_task=per,raw_counts=dict(canon),
        action_frequency=sum_map(['action_frequency']),cost=q.cost_view(total),http_8110=total['8110_calls'],
        http_8112=0,http_8114=0,teacher_http_calls=0,teacher_enabled=False,teacher_takeover=False,
        host_release=released,policy_evidence={k:sum_map(['policy_evidence',k]) for k in ('canonical','all_attempts')},
        tool_frequency={k:sum_map(['tool_frequency',k]) for k in parts[0]['tool_frequency']},
        provenance=parts[0]['provenance'],subgroups=subsets)
    for key in ('adjacent_repeat_rate','visible_progress_rate','schema_valid_rate','canonical_completion_tokens_per_step'):
        report[key]=merge_rate(key)
    return report


def write_checkpoint(q,root,c,limit,hist,released):
    name=root/f'checkpoint_{limit:02d}.json'
    known=[a for t in c['task_ids'][:limit] for a in hist[t]]
    ids=[a['attempt_id'] for a in known]
    receipt=dict(group=c['group'],run_commit=c['run_commit'],task_count=limit,task_ids=c['task_ids'][:limit],
                 attempt_ids=ids,host_release=released,
                 attempt_meta_sha256={a['attempt_id']:sha(root/a['attempt_dir']/'attempt.json') for a in known})
    if name.exists():
        prior=read(name)
        require(prior['task_ids']==receipt['task_ids'] and prior['attempt_meta_sha256']==receipt['attempt_meta_sha256'],
                'Sealed checkpoint attempts have changed')
    else:q.save(name,receipt)


def check_inputs(q,gui,tasks):
    require(not gui.native.docker_mount()['shares_root_partition'],'VM layer store must reside on the data disk')
    for row in tasks:
        gui.shadow.checked_task(row,split='test')
        for asset in row['offline_assets']:
            p=gui.shadow.checked_path(gui.native.ASSETS,asset['asset_path'])
            require(p.is_file() and p.stat().st_size==asset['size'] and q.sha(p)==asset['sha256'],'Unverified offline task asset')


def run_group(q,gui,base,api,head,group,client):
    root=ROOT/GROUP[group]
    root.mkdir(exist_ok=True)
    c,tasks=configuration(q,gui,api,head,group)
    cfg=root/'run_config.json'
    if cfg.exists():require(read(cfg)==c,'Existing group configuration differs')
    else:q.save(cfg,c)
    by={row['id']:row for row in tasks}
    report_path=root/'report.json'
    if report_path.exists():
        r=read(report_path)
        require(r['status']=='complete' and r['run_commit']==head and r['task_ids']==c['task_ids']
                and r['provenance']['run_config_sha256']==sha(cfg) and
                r['provenance']['canonical_index_sha256']==sha(root/'canonical_attempts.json'),
                'Completed group report changed')
        q.boundary(gui)
        return r
    try:
        start=q.recover(gui,client,root,c)
        if not (root/'initial_host.json').is_file():q.save(root/'initial_host.json',start)
        check_inputs(q,gui,tasks)
        for limit in (2,10,20):
            gate=root/'gate_02.json'
            if limit==2 and gate.exists():
                hist,_=q.reindex(root,c)
                sealed=read(gate)
                require(group_gate(q,root,c,hist)==sealed,'Previously sealed first attempts changed')
                if not sealed['passed']:return partial(q,gui,root,c,'gate_'+sealed['status'])
                continue
            if limit!=2:
                require(read(gate)['passed'] is True,'Cannot start later tasks before a passed gate')
                if (root/f'checkpoint_{limit:02d}.json').exists():
                    hist,_=q.reindex(root,c)
                    require(not q.pending(hist,c['task_ids'][:limit]),'Checkpoint incomplete after resume')
                    write_checkpoint(q,root,c,limit,hist,q.boundary(gui))
                    continue
            before=q.boundary(gui)
            q.append(root/'batch_checks.jsonl',dict(before=before,cumulative_task_count=limit))
            while True:
                hist,index=q.reindex(root,c)
                # Validate all existing attempt status before consuming a retry.
                q.pending(hist,c['task_ids'])
                todo=next_wave(c['task_ids'],hist,limit)
                if not todo:break
                q.boundary(gui)
                q.append(root/'wave_decisions.jsonl',dict(unix=time.time(),task_ids=todo,
                        prior_attempt_counts=[len(hist[t]) for t in todo],cumulative_task_count=limit))
                with patch.object(gui,'SCRIPT',SELF):
                    gui.wave(root,c,[by[t] for t in todo],client)
                for tid in todo:
                    a=q.histories(root,[tid])[tid][-1]
                    attempted=root/a['attempt_dir']
                    q.policy_accounting(attempted,root/a['episode_dir'],group)
                    require_containment(q,attempted,head,[r['unix'] for r in q.rows(attempted/'student_http.jsonl')
                                                          if r['event']=='dispatch'])
            released=q.boundary(gui)
            if limit==2:
                first={t:[hist[t][0]] for t in c['task_ids'][:2]}
                write_checkpoint(q,root,c,limit,first,released)
                outcome=group_gate(q,root,c,hist)
                q.save(gate,outcome)
                if not outcome['passed']:return partial(q,gui,root,c,'gate_'+outcome['status'])
            else:
                require(set(c['task_ids'][:limit])<=set(index['finished_task_ids']),'Missing canonical tasks')
                write_checkpoint(q,root,c,limit,hist,released)
        _,index=q.reindex(root,c)
        released=q.boundary(gui)
        q.save(root/'release_host.json',released)
        cohorts={}
        for slug,ids in [('original',c['task_ids'][:10]),('added',c['task_ids'][10:])]:
            subset=dict(index,task_ids=ids,finished_task_ids=ids,attempts=[a for a in index['attempts'] if a['task_id'] in ids])
            cohorts[slug]=q.build_report(root,dict(c,task_ids=ids),subset,released)
            cohorts[slug]['decision_diagnostics']=diagnostics(q,root,subset)
        result=combined(q,c,index,cohorts,released)
        merged={scope:Counter() for scope in ('canonical','all_attempts')}
        for sub in cohorts.values():
            for scope,dist in merged.items():dist.update(sub['decision_diagnostics']['scopes'][scope])
        result['decision_diagnostics']=dict(scopes=merged,per_task={t:row for sub in cohorts.values()
                            for t,row in sub['decision_diagnostics']['per_task'].items()})
        result['gate_sha256']=sha(root/'gate_02.json')
        result['checkpoints_sha256']={str(n):sha(root/f'checkpoint_{n:02d}.json') for n in (2,10,20)}
        q.save(report_path,result)
        return result
    except BaseException as exc:
        partial(q,gui,root,c,type(exc).__name__+': '+str(exc))
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest='command',required=True)
    for name in ('preflight','run'):
        commands.add_parser(name).add_argument('--published-commit',required=True)
    ep=commands.add_parser('episode');ep.add_argument('directory',type=Path);ep.add_argument('peers')
    wk=commands.add_parser('worker');wk.add_argument('role',choices=['desktop']);wk.add_argument('directory',type=Path)
    args=parser.parse_args()
    role=getattr(args,'role',None)
    d=getattr(args,'directory',None)
    head=getattr(args,'published_commit',None) or os.environ['STAGE6B_PUBLISHED_COMMIT']
    q,gui,base,api=initialize(role=='desktop',head)
    os.environ['STAGE6B_PUBLISHED_COMMIT']=head
    def stopped(signum,frame):raise SystemExit(128+signum)
    signal.signal(signal.SIGTERM,stopped)
    with binding(q,gui,base,api,head,d):
        if role=='desktop':
            return desktop_worker(q,gui,base,api,head,d)
        if d is not None:
            return q.private_process(gui,'episode',d,json.loads(args.peers))
        sys.addaudithook(gui.RoleFirewall('eval',8110).audit)
        if args.command=='preflight':
            for group in GROUP:
                cfg,tasks=configuration(q,gui,api,head,group)
                check_inputs(q,gui,tasks)
                require(len(tasks)==20 and all(t['split']=='test' for t in tasks),'Unexpected enrollment')
            print(json.dumps(dict(run_commit=head,selection_sha256=q.SEL_SHA,host=q.boundary(gui),student_calls=0)),flush=True)
            return 0
        import docker
        with q.exclusive(PAPER/'stage4_pipeline/collect.lock'),q.exclusive(ROOT/'queue6b.lock'):
            client=docker.from_env()
            status=ROOT/'paired_queue.json'
            try:
                for group in GROUP:
                    q.save(status,dict(status='running',group=group,run_commit=head,unix=time.time()))
                    result=run_group(q,gui,base,api,head,group,client)
                    if result['status']!='complete':
                        q.save(status,dict(status='stopped',group=group,reason=result['reason'],run_commit=head,
                               partial_report_sha256=sha(ROOT/GROUP[group]/'partial_report.json'),host_release=result['host_release']))
                        return 2
                q.save(status,dict(status='complete',run_commit=head,unix=time.time(),host_release=q.boundary(gui),
                       reports_sha256={g:sha(ROOT/dest/'report.json') for g,dest in GROUP.items()}))
                return 0
            except BaseException as exc:
                q.save(status,dict(status='stopped',group=group,run_commit=head,reason=type(exc).__name__+': '+str(exc),
                                   host_release=snapshot(gui),unix=time.time()))
                raise
            finally:client.close()


if __name__=='__main__':
    sys.exit(main())
