"""Stage 6C structured OSWorld evaluation. Launch with the registered GUI Python and -B."""
import argparse
from collections import Counter
from contextlib import redirect_stdout
import importlib
import json
import os
from pathlib import Path
import re
import signal
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

import stage6b_queue as previous
from stage6b_queue import read, require, sha

BASE = '24fa61333a6d7190b42774c0a1eae2b9a3e0fbb0'
PAPER = previous.PAPER
ROOT = PAPER / 'stage6c_structured_cot'
CODE = ROOT / 'code'
SELF = Path(__file__).resolve()
SCRIPT = 'scripts/stage6c_queue.py'
MAN = CODE / 'manifests/osworld_v1/test_manifest.json'
GROUPS = {'B': 'b_struct_20', 'A': 'a_struct_new10'}
LIMITS = dict(decisions=25, environment_attempts=30, seconds=1200, teacher_queries=0, takeover_events=0,
              takeover_actions=0, reobservations=1, max_actions_per_burst=5)
MODES = ('json_object', 'prompt_only')


def micro_mode(data):
    require(data['status'] == 'complete' and data['base_commit'] == BASE and data['selected_mode'] in MODES
            and type(data['http_8110']) is int and 1 <= data['http_8110'] <= 5
            and isinstance(data['probes'], list) and len(data['probes']) == data['http_8110']
            and data['teacher_http_calls'] == data['http_8114'] == data['vm_episodes'] == 0,
            'Missing completed, separately metered format selection')
    return data['selected_mode']


def cohort(q, selection, group):
    original, added = q.task_ids(selection, 'B'), q.task_ids(selection, 'A')
    require(len(original) == len(added) == 10 and len(set(original + added)) == 20
            and original + added == selection['task_ids'] and original[0].startswith('8472fece-')
            and original[1].startswith('510f64c8-'), 'Changed registered B gate or cohort')
    return original + added if group == 'B' else added


def configuration(q, gui, api, head, group):
    require(sha(MAN) == q.MAN_SHA and sha(previous.SELECTION) == q.SEL_SHA, 'Frozen task manifest changed')
    ids = cohort(q, read(previous.SELECTION), group)
    tasks = gui.registered(SimpleNamespace(command='eval', smoke=False, manifest=MAN, task_id=ids))
    require([r['id'] for r in tasks] == ids and all(r['split'] == 'test' for r in tasks), 'Changed task enrollment')
    micro = ROOT / 'micro_probe.json'
    mode = micro_mode(read(micro))
    samp = api.sampling(mode)
    require(samp == dict(enable_thinking=False, temperature=0., top_p=1., seed=0, max_tokens=640)
            and (api.SERVED_CONTEXT_TOKENS, api.MAX_PROMPT_TOKENS, api.MAX_COMPLETION_TOKENS) == (32768, 32128, 640),
            'Changed structured protocol allocation')
    require(gui.settings('eval', False, False) == LIMITS, 'Changed episode budget')
    sources = dict(previous.SOURCES)
    for p in [SELF, CODE/'scripts/stage6b_queue.py', *(CODE/'stateguard/probes').glob('stage6[bc]_*.py')]:
        sources[p.name] = sha(p)
    return dict(group=group, mode='eval', round_id=0, smoke=False, concurrency=2, thread_profile='16',
                run_commit=head, stage='6C', manifest=str(MAN), manifest_sha256=q.MAN_SHA, selection_sha256=q.SEL_SHA,
                task_ids=ids, teacher_enabled=False, teacher_takeover=False, teacher_config=None,
                teacher_http_per_task=0, teacher_http_total=0, detector_mode='off', threshold=None,
                model='Qwen/Qwen3.5-9B', student_port=8110, endpoint='http://127.0.0.1:8110/v1',
                served_context_tokens=api.SERVED_CONTEXT_TOKENS, max_prompt_tokens=api.MAX_PROMPT_TOKENS,
                sampling=samp, policy=mode, response_format=({'type':'json_object'} if mode == 'json_object' else None),
                limits=LIMITS, max_attempts=2, initial_adapter=None,
                ledger=str(ROOT/GROUPS[group]/'teacher_http_ledger.jsonl'), modules_sha256=sources,
                regression_sha256=sha(ROOT/'regression.json'), audit_sha256=sha(micro), capability_sha256=sha(micro),
                micro_probe_sha256=sha(micro), calibration_sha256=sha(gui.MAN/'calibration_v3_official.json'),
                minimum_schema=.90, stop_schema_below=.80, length_limit=.05, max_tool_rejection=.10,
                systematic_syntax_error_minimum=2), tasks


def check_wire(req, mode):
    require(mode in MODES and req.get('model') == 'Qwen/Qwen3.5-9B' and not req.get('stream')
            and req.get('chat_template_kwargs') == {'enable_thinking':False}
            and req.get('max_tokens') == 640 and req.get('temperature') == 0 and req.get('top_p') == 1 and req.get('seed') == 0
            and (req.get('response_format') == {'type':'json_object'} if mode == 'json_object' else 'response_format' not in req),
            'Actual request differs from selected Protocol V2')


def initialize(worker, head):
    require(os.environ.get('SG_PAPER_ROOT') == str(PAPER) and os.environ.get('PROBE6C_ROOT') == str(ROOT)
            and SELF == CODE/SCRIPT, 'Incorrect experiment root or entry point')
    git = previous.git
    require(re.fullmatch(r'[0-9a-f]{40}', head) and head != BASE and git('rev-parse','HEAD').decode().strip() == head
            and not git('status','--porcelain'), 'Unexpected Stage 6C checkout')
    git('merge-base','--is-ancestor',BASE,head)
    reg = read(ROOT/'regression.json')
    require(reg['passed'] is True and reg['run_commit'] == head
            and reg['source_tree'] == git('rev-parse','HEAD^{tree}').decode().strip(), 'Unbound regression receipt')
    for version in ('3.10.22','3.11.15'):
        a = reg['checks'][version]
        require(a['historical_passed'] >= 579 and a['probe6a_passed'] >= 82 and a['probe6b_passed'] >= 83
                and a['new_passed'] > 0 and a['exit_code'] == a['skipped'] == 0, 'Incomplete dual regression')
    require(all(sha(previous.OLD/'tools'/k) == v for k,v in previous.SOURCES.items()), 'Frozen runtime changed')
    sys.path[:0] = [str(previous.OLD/'tools'),str(CODE/'scripts')]
    if not worker:
        sys.path.insert(0,str(CODE))
    gui = importlib.import_module('stage4_collect')
    require(gui.CODE == CODE and gui.PAPER == PAPER, 'Wrong GUI runtime imported')
    gui.native.activate_cpu_profile('16')
    gui.host.isolate(gui.GUI,'')
    if worker:
        with redirect_stdout(sys.stderr):
            importlib.import_module('integrations.structagent.dagger_worker')
    base = importlib.import_module('probe_policy')
    api = importlib.import_module('stateguard.probes.stage6c_protocol')
    require(Path(api.__file__).resolve() == CODE/'stateguard/probes/stage6c_protocol.py','Wrong protocol source')
    for name in previous.SOURCES:
        require(Path(importlib.import_module(name[:-3]).__file__).resolve() == previous.OLD/'tools'/name,'Wrong frozen runtime import')
    return importlib.import_module('probe_queue'), gui, base, api


def counts(q, root, attempt):
    c = previous.gate_counts(q, root, attempt)
    for row in q.rows(root/attempt['attempt_dir']/'probe_policy.jsonl'):
        if row['parse_diagnostic'] == 'invalid_json':
            code = row['json_error_msg']
            require(isinstance(code,str) and re.fullmatch('[a-z][a-z0-9_]{0,63}',code),
                    'Missing registered JSON syntax diagnostic')
            c['json_syntax_'+code] += 1
    return c


def diagnostics(q,root,index):
    scopes = {'canonical':Counter(),'all_attempts':Counter()}
    per_task = {}
    for attempt in index['attempts']:
        tally = counts(q,root,attempt)
        item = per_task.setdefault(attempt['task_id'],{'canonical':Counter(),'all_attempts':Counter()})
        item['all_attempts'].update(tally)
        scopes['all_attempts'].update(tally)
        if attempt['canonical']:
            item['canonical'].update(tally)
            scopes['canonical'].update(tally)
    return dict(scopes=scopes,per_task=per_task)


def gate_math(c):
    n,v,r = c['started'],c['schema_valid'],c['returned']
    length,prop,rej = c['length'],c['tool_proposal_decisions'],c['tool_semantic_rejected']
    require(0 <= v <= n and 0 <= length <= r and 0 <= rej <= prop,'Contradictory gate counts')
    syntax = {k[len('json_syntax_'):]: x for k,x in c.items() if k.startswith('json_syntax_')}
    systematic = sorted(k for k,num in syntax.items() if num >= 2)
    reasons = []
    if not n or not r: reasons.append('insufficient_returned_decisions')
    if n and v*100 < 80*n: reasons.append('schema_below_80_percent')
    elif n and v*100 < 90*n and (length or systematic): reasons.append('borderline_schema_with_length_or_systematic_syntax')
    if length*100 > 5*r: reasons.append('length_above_5_percent')
    if c['unclassified_returns']: reasons.append('returned_decision_without_policy_receipt')
    if not prop: reasons.append('no_observed_tool_proposal')
    elif rej*100 > 10*prop: reasons.append('tool_semantic_rejection_above_10_percent')
    status = ('stop' if n and v*100 < 80*n else 'hold') if reasons else 'pass'
    return dict(status=status,passed=status=='pass',reasons=reasons,json_syntax_counts=syntax,systematic_syntax_codes=systematic,
                schema_valid_rate=previous.rate(v,n),length_rate=previous.rate(length,r),
                tool_semantic_rejection_rate=previous.rate(rej,prop))


def group_gate(q, root, c, hist):
    per = {}; total = Counter()
    for tid in c['task_ids'][:2]:
        a = hist[tid][0]
        require(a['status'] in ('scored','unscored'),'Unfinished gate attempt')
        tally = counts(q,root,a)
        total.update(tally)
        d = root/a['attempt_dir']
        per[tid] = dict(attempt_id=a['attempt_id'],native_score=a['native_score'],counts=dict(tally),
                        receipt_sha256={k:sha(d/k) for k in ('attempt.json','probe_policy.jsonl','student_http.jsonl') if (d/k).is_file()})
    return dict(group='B',run_commit=c['run_commit'],task_ids=c['task_ids'][:2],first_attempts_only=True,
                thresholds=dict(schema_pass=.9,schema_stop_below=.8,length_max=.05,tool_semantic_max=.1,systematic_syntax_count=2),
                counts=dict(total),per_task=per,**gate_math(total))


def partial(q,gui,root,c,reason):
    # 6B's partial-report helper names its historical sampling mode internally.
    # Preserve every cost receipt while validating the registered 6C mode for those bytes.
    transport = q.transport
    with patch.object(q,'transport',lambda d,metrics,_:transport(d,metrics,c['policy'])):
        return previous.partial(q,gui,root,c,reason)


def group_report(q, root, c, index, released):
    ids = c['task_ids']
    subsets = [('original',ids[:10]),('added',ids[10:])] if c['group']=='B' else [('added',ids)]
    parts = {}
    merged = {k:Counter() for k in ('canonical','all_attempts')}
    for slug, tids in subsets:
        sub = dict(index,task_ids=tids,finished_task_ids=tids,attempts=[a for a in index['attempts'] if a['task_id'] in tids])
        parts[slug] = q.build_report(root,dict(c,task_ids=tids),sub,released)
        detail = diagnostics(q,root,sub)
        parts[slug]['decision_diagnostics'] = detail
        for k in merged: merged[k].update(detail['scopes'][k])
    result = previous.combined(q,c,index,parts,released)
    result['decision_diagnostics'] = dict(scopes=merged,per_task={t:x for part in parts.values()
                                              for t,x in part['decision_diagnostics']['per_task'].items()})
    if c['group']=='B': result['gate_sha256'] = sha(root/'gate_02.json')
    result['checkpoints_sha256'] = {str(k):sha(root/f'checkpoint_{k:02d}.json') for k in batch_limits(c['group'])}
    result['micro_probe_sha256'] = c['micro_probe_sha256']
    result['selected_mode'] = c['policy']
    return result


def batch_limits(group):
    return (2,10,20) if group=='B' else (10,)


def run_group(q,gui,api,head,group,client):
    root = ROOT/GROUPS[group]
    root.mkdir(exist_ok=True)
    c,tasks = configuration(q,gui,api,head,group)
    cfg = root/'run_config.json'
    if cfg.exists(): require(read(cfg)==c,'Changed group configuration')
    else: q.save(cfg,c)
    by = {r['id']:r for r in tasks}
    if (root/'report.json').exists():
        report = read(root/'report.json')
        require(report['status']=='complete' and report['run_commit']==head and report['task_ids']==c['task_ids']
                and report['provenance']['run_config_sha256']==sha(cfg)
                and report['provenance']['canonical_index_sha256']==sha(root/'canonical_attempts.json'),'Unbound completed report')
        q.boundary(gui)
        return report
    try:
        released = q.recover(gui,client,root,c)
        if not (root/'initial_host.json').exists(): q.save(root/'initial_host.json',released)
        previous.check_inputs(q,gui,tasks)
        for limit in batch_limits(group):
            hist,index = q.reindex(root,c)
            gate = root/'gate_02.json'
            if limit==2 and gate.exists():
                outcome = group_gate(q,root,c,hist)
                require(read(gate)==outcome and (root/'checkpoint_02.json').exists(),'Changed gate binding')
                if not outcome['passed']: return partial(q,gui,root,c,'gate_'+outcome['status'])
                continue
            if group=='B' and limit>2: require(read(gate)['passed'] is True,'B gate did not pass')
            if limit!=2 and (root/f'checkpoint_{limit:02d}.json').exists():
                require(not q.pending(hist,c['task_ids'][:limit]),'Incomplete sealed batch')
                previous.write_checkpoint(q,root,c,limit,hist,q.boundary(gui))
                continue
            q.append(root/'batch_checks.jsonl',dict(before=q.boundary(gui),cumulative_task_count=limit))
            while True:
                q.pending(hist,c['task_ids'])
                todo = previous.next_wave(c['task_ids'],hist,limit)
                if not todo: break
                q.append(root/'wave_decisions.jsonl',dict(before=q.boundary(gui),unix=time.time(),task_ids=todo,
                         prior_attempt_counts=[len(hist[t]) for t in todo],cumulative_task_count=limit))
                with patch.object(gui,'SCRIPT',SELF): gui.wave(root,c,[by[t] for t in todo],client)
                hist,index = q.reindex(root,c)
                for t in todo:
                    a = hist[t][-1]
                    q.policy_accounting(root/a['attempt_dir'],root/a['episode_dir'],group)
                    counts(q,root,a)
            released = q.boundary(gui)
            if limit==2:
                previous.write_checkpoint(q,root,c,2,{t:[hist[t][0]] for t in c['task_ids'][:2]},released)
                outcome = group_gate(q,root,c,hist)
                q.save(gate,outcome)
                if not outcome['passed']: return partial(q,gui,root,c,'gate_'+outcome['status'])
            else:
                require(set(c['task_ids'][:limit]) <= set(index['finished_task_ids']),'Missing canonical outcome')
                previous.write_checkpoint(q,root,c,limit,hist,released)
        q.save(root/'release_host.json',released)
        _,index = q.reindex(root,c)
        report = group_report(q,root,c,index,released)
        q.save(root/'report.json',report)
        return report
    except BaseException as exc:
        partial(q,gui,root,c,type(exc).__name__+': '+str(exc))
        raise


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest='command',required=True)
    for name in ('preflight','run'):sub.add_parser(name).add_argument('--published-commit',required=True)
    ep = sub.add_parser('episode')
    ep.add_argument('directory',type=Path); ep.add_argument('peers')
    wk = sub.add_parser('worker')
    wk.add_argument('role',choices=['desktop']); wk.add_argument('directory',type=Path)
    args = ap.parse_args()
    directory = getattr(args,'directory',None)
    worker = args.command=='worker'
    head = getattr(args,'published_commit',None) or os.environ['STAGE6C_PUBLISHED_COMMIT']
    os.environ['STAGE6C_PUBLISHED_COMMIT'] = head
    def interrupted(signum,frame): raise SystemExit(128+signum)
    signal.signal(signal.SIGTERM,interrupted)
    with patch.multiple(previous,ROOT=ROOT,CODE=CODE,MAN=MAN,SELF=SELF,GROUP=GROUPS,configuration=configuration):
        q,gui,base,api = initialize(worker,head)
        with patch.object(q,'check_wire',check_wire), previous.binding(q,gui,base,api,head,directory):
            if worker: return previous.desktop_worker(q,gui,base,api,head,directory)
            if directory: return q.private_process(gui,'episode',directory,json.loads(args.peers))
            sys.addaudithook(gui.RoleFirewall('eval',8110).audit)
            if args.command=='preflight':
                for group in GROUPS:
                    _,tasks = configuration(q,gui,api,head,group)
                    previous.check_inputs(q,gui,tasks)
                print(json.dumps(dict(run_commit=head,host=q.boundary(gui),student_calls=0)),flush=True)
                return 0
            import docker
            status = ROOT/'paired_queue.json'
            with q.exclusive(PAPER/'stage4_pipeline/collect.lock'), q.exclusive(ROOT/'queue6c.lock'):
                client = docker.from_env()
                try:
                    for group in GROUPS:
                        q.save(status,dict(status='running',group=group,run_commit=head,unix=time.time()))
                        res = run_group(q,gui,api,head,group,client)
                        if res['status']!='complete':
                            q.save(status,dict(status='stopped',group=group,reason=res['reason'],run_commit=head,
                                   partial_report_sha256=sha(ROOT/GROUPS[group]/'partial_report.json'),host_release=res['host_release']))
                            return 2
                    q.save(status,dict(status='complete',run_commit=head,unix=time.time(),host_release=q.boundary(gui),
                           reports_sha256={g:sha(ROOT/d/'report.json') for g,d in GROUPS.items()}))
                    return 0
                except BaseException as exc:
                    q.save(status,dict(status='stopped',group=group,run_commit=head,reason=type(exc).__name__+': '+str(exc),
                                       host_release=previous.snapshot(gui),unix=time.time()))
                    raise
                finally: client.close()


if __name__ == '__main__':
    sys.exit(main())
