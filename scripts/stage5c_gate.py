"""File-only hard gate for the preregistered verified DAgger pilot."""
from collections import Counter, defaultdict
import argparse
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.stage5b1_collect import check, events, read, save, sha
from stateguard.dagger.geometry import boxes_path

# Reuse the frozen, independently reconciled meters used by the preceding rounds.
METERS = {
    'stage5a_dagger_r0/tools/r0_gate.py': 'a868860176ceaa49d268b949963a070e28fe8b065ac53e6e46e9185c37ae2148',
    'stage5a_dagger_r0/tools/r0_gate_receipts.py': 'b0ecbe700cdca8498519ca45c1628a45b2f61ff720217a3e4d6660c64cd5e572',
    'stage5b1_dagger_guided/tools/guided_gate.py': 'b1ad180ab3b9c691c9fc9dcf58b8c5444b2aaa3d90f45192fcfd9287e01735a7',
}


def meters(paper):
    for relative, expected in METERS.items():
        path = paper/relative
        check(sha(path) == expected, 'Archived meter changed: '+path.name)
        sys.path.append(str(path.parent))
    import guided_gate
    import r0_gate
    import r0_gate_receipts
    return guided_gate, r0_gate, r0_gate_receipts


def progress(ep, decisions):
    dispatch = {r['event']:r for r in events(ep/'takeover_dispatches.jsonl')}
    by_decision = defaultdict(list)
    for row in events(ep/'transitions.jsonl'):
        if row['executed_by'] == 'teacher_takeover' and row['receipt'].get('executed') is True:
            by_decision[dispatch[row['event']]['decision_id']].append(row)
    ends = {r['decision_id']:r for r in decisions}
    c = Counter(landed_decisions=len(by_decision))
    for decision_id, landed in by_decision.items():
        known = True
        positive = 0
        for row in landed:
            p = row.get('progress_evidence') or {}
            value = row.get('progress_observed')
            valid = (type(value) is bool and p.get('complete') is True and p.get('progress_observed') is value
                     and p.get('before_ref') == row['before_ref'] and p.get('after_ref') == row['after_ref']
                     and p.get('status') == ('progress_observed' if value else 'no_verified_progress'))
            known &= valid
            positive += int(valid and value)
            c['landed_actions'] += 1
            c['unknown_actions'] += int(not valid)
        d = ends.get(decision_id, {})
        aligned = (d.get('progress_observed') is bool(positive) and
                   d.get('verified_takeover') == dict(landed_actions=len(landed), progress_actions=positive, complete=known))
        c['unknown_decisions'] += int(not known or not aligned)
        c['positive_decisions'] += int(bool(positive) and aligned and known)
        c['positive_actions'] += positive
    return c


def keyboard(d, ep):
    from integrations.structagent.gui_keyboard import actor_response_evidence
    logs = list(events(d/'keyboard_compile.jsonl'))
    starts = {r['call_id']:r for r in logs if r['event']=='actor_response'}
    check(len(starts)==sum(r['event']=='actor_response' for r in logs), 'Duplicate actor answer')
    counts = Counter()
    raw = {}
    actor_ids = set()
    transport = ep.parent/'teacher/labels/transport_meter'
    for wire in events(d/'teacher_http.jsonl'):
        if wire['event'] != 'dispatch':
            continue
        cid = wire['call_id']
        req = read(transport/(cid+'.request.json'))
        prompts = [m['content'] for m in req.get('messages',[]) if m['role']=='system' and isinstance(m.get('content'),str)]
        if not any('[GUI-ONLY] Emit exactly one JSON object' in p for p in prompts):
            counts['non_actor_http'] += 1
            continue
        actor_ids.add(cid)
        receipt_file = transport/(cid+'.response.json')
        if not receipt_file.exists() or cid not in starts:
            counts['missing_actor_evidence'] += 1
            continue
        receipt = read(receipt_file)
        choices = (receipt.get('raw') or {}).get('choices') or []
        msg = (choices[0].get('message') or {}).get('content') if choices else None
        source = actor_response_evidence(msg)
        check(starts[cid]['snapshot_id']==wire['snapshot_id'] and starts[cid]['http_status']==receipt['status']
              and all(starts[cid][k]==v for k,v in source.items()), 'Actor meter differs from wire answer')
        counts['ambiguous_keyboard'] += int(source['unparsed_keyboard_marker'])
        for intent in source['raw_intents']:
            raw[cid,intent['index']] = intent['op']
    check(set(starts)<=actor_ids,'Actor answer outside transport')
    compiled = set()
    for row in logs:
        if row['event'] == 'compiled':
            key = row['call_id'],row['index']
            check(raw.get(key)==row['raw_op'] and key not in compiled and row['compiled_op'] in ('press','hotkey')
                  and row['snapshot_id']==starts[key[0]]['snapshot_id'], 'Unbound keyboard compilation')
            compiled.add(key)
    counts.update(actor_http=len(actor_ids), raw_keys=len(raw), compiled_keys=len(compiled),
                  failed_keys=len(raw)-len(compiled))
    return counts


def click_counts(operations, observation):
    clicks = [o for o in operations if o['op'] in ('click','double_click','doubleClick','right_click','rightClick')]
    c = Counter(clicks=len(clicks))
    if not clicks:
        return c
    p = boxes_path(observation['image'])
    if not p.is_file():
        c['click_frame_missing'] = len(clicks)
        return c
    frame = read(p)
    check(frame['sequence']==observation['sequence'] and frame['image_sha256']==observation['image_sha256'],
          'Click geometry belongs to another frame')
    if frame['status'] != 'observed':
        c['click_frame_missing'] = len(clicks)
        return c
    for op in clicks:
        x,y = op['x'],op['y']
        c['click_hits'] += any(box['bbox'][0]<=x<box['bbox'][2] and box['bbox'][1]<=y<box['bbox'][3]
                               for box in frame['boxes'])
    return c


def clean(root, code, batch):
    from stage4_supervision import export
    check(platform.python_version()=='3.11.15', 'Unexpected export interpreter')
    path = root/'batches'/f'batch_{batch:02}_export'
    source = root/'export_input.jsonl'
    if not path.exists():
        temp = path.with_name(path.name+'.building_'+uuid4().hex)
        export(source,code/'manifests/osworld_v1/train_manifest.json',temp,require_verified_progress=True)
        temp.rename(path)
    summary = read(path/'export_summary.json')
    check(summary.get('require_verified_progress') is True and summary['source_sha256']==sha(source)
          and summary['canonical_index_sha256']==sha(root/'canonical_attempts.json')
          and summary['retained_probe_with_nonempty_controls']==0 and summary['max_per_cluster']==2,
          'Invalid strict export')
    per_task = defaultdict(Counter)
    canonical = {a['task_id']:a for a in read(root/'canonical_attempts.json')['attempts'] if a['canonical']}
    last_task, decisions = None, {}
    for row in events(path/'examples.jsonl'):
        tid = row['student_input']['task_id']
        c = per_task[tid]
        target = row['target']
        c['exported'] += 1
        c['mode_'+target['mode']] += 1
        obs = row['student_input']['observation']
        if last_task != tid:
            ep = root/canonical[tid]['episode_dir']
            decisions = {r['decision_id']:r for r in events(ep/'decisions.jsonl')}
            last_task = tid
        execution = decisions[row['example_id']]['execution']
        for i,op in enumerate(target['actions']):
            c['op_'+op['op']] += 1
            step = execution[i]
            check(step['executed_action']['actions']==[op] and step['receipt']['executed'] is True,
                  'Exported atom differs from landed teacher action')
            seq = step['progress_evidence']['before_sequence']
            image = Path(obs['image']).with_name(f'observation_{seq:05d}.png')
            before = dict(image=str(image),sequence=seq,image_sha256=step['before_ref'])
            c.update(click_counts([op],before))
        for key,value in click_counts(target['actions'],obs).items():
            c['export_decision_frame_'+key] += value
    check(sum(c['exported'] for c in per_task.values())==summary['total_examples'],'Export count differs')
    return dict(per_task=per_task,excluded=summary['excluded'],examples_sha256=sha(path/'examples.jsonl'))


def pilot_checks(c, wall):
    return dict(
        takeover_progress=c['landed_decisions']>0 and not c['unknown_decisions'] and not c['unknown_actions']
            and 5*c['positive_decisions']>=2*c['landed_decisions'],
        keyboard_compilation=c['raw_keys']>0 and 20*c['failed_keys']<=c['raw_keys']
            and not c['ambiguous_keyboard'] and not c['missing_actor_evidence']
            and c['op_press']+c['op_hotkey']>0,
        efficiency=c['unscored']<=1 and c['steady_calls']>0 and c['steady_ms']<=1800*c['steady_calls']
            and c['physical_calls']<=300 and c['logical_queries']>0 and c['physical_calls']<=8*c['logical_queries']
            and c['slow_tasks']==0 and 9*wall<36000)


def gate(root, code, batch):
    old, cpu, transport = meters(root.parents[1])
    cfg, host, attempts, scope, current = old.stage(root,code,batch)
    check(platform.python_version()=='3.10.22' and cfg['verified_teacher_progress']
          and cfg['teacher_config']==dict(gui_only=True,cache_ledger=True,perceiver_enabled=True), 'Wrong collection')
    boundary = cpu.host_evidence(host)
    args = [cfg['train_python'],'-B',str(Path(__file__).resolve()),'--clean','--collection',str(root),
            '--checkout',str(code),'--batch',str(batch)]
    data = json.loads(subprocess.check_output(args,text=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',
                  TRANSFORMERS_OFFLINE='1',HF_HUB_OFFLINE='1')))
    per_task = defaultdict(Counter)
    scores = {}
    errors = set()
    processes = set()
    for a in attempts:
        tid = a['task_id']
        c = per_task[tid]
        ep,d = root/a['episode_dir'],root/a['attempt_dir']
        decisions = list(events(ep/'decisions.jsonl'))
        for label_path in (ep.parent/'teacher/labels').glob('*/label.json'):
            label = read(label_path)
            cost = label['label']['query_cost']
            calls = label.get('perceiver_calls',[])
            check(cost.get('perceiver_enabled') is True and cost.get('gui_only') is True
                  and cost.get('perceiver_invocations')==len(calls)
                  and cost.get('perceiver_http_calls')==sum(v['http_calls'] for v in calls)
                  and cost.get('perceiver_returned_snapshots')==sum(v['returned_snapshot'] for v in calls),
                  'Perceiver meter differs from native calls')
            for key in ('perceiver_invocations','perceiver_http_calls','perceiver_returned_snapshots'):
                c[key] += cost[key]
        actual = old.takeovers(ep,decisions)
        seen = progress(ep,decisions)
        for decision in decisions:
            obs = decision['student_input']['observation']
            label_ops = ((decision.get('teacher_target') or {}).get('action') or {}).get('actions',[])
            for key, value in click_counts(label_ops,obs).items():
                c['proposed_'+key] += value
            for step in decision['execution']:
                if step['executed_by']!='teacher_takeover' or step['receipt'].get('executed') is not True:
                    continue
                seq = (step.get('progress_evidence') or {}).get('before_sequence')
                if seq is None:
                    continue
                before_image = Path(obs['image']).with_name(f'observation_{seq:05d}.png')
                before = dict(image=str(before_image),image_sha256=step['before_ref'],sequence=seq)
                for key, value in click_counts(step['executed_action']['actions'],before).items():
                    c['landed_'+key] += value
        check(actual['takeover_landed_decisions']==seen['landed_decisions']
              and actual['takeover_returned_actions']==seen['landed_actions'], 'Takeover identity mismatch')
        c.update(seen)
        c.update(keyboard(d,ep))
        rec = transport.receipt_metrics(d,a,decisions)
        c.update(rec['counts'])
        errors.update(rec['coverage_errors'])
        sc, err, pid = cpu.score_metrics(d,a,cfg['run_commit'],decisions)
        c.update(sc)
        errors.update(err)
        check(not processes.intersection(pid),'Shared worker process identity')
        processes.update(pid)
        c['attempts'] += 1
        end = a.get('ended_unix')
        if end is None:
            errors.add('attempt_wall_time_missing')
        else:
            c['wall_seconds'] += end-a['created_unix']
        if a['canonical']:
            scores[tid] = a['native_score']
            c['unscored'] += int(a['native_score'] is None)
    total = Counter()
    for tid in scope:
        c = per_task[tid]
        c.update(data['per_task'].get(tid,{}))
        c['slow_tasks'] = int(c['wall_seconds']>900)
        check(c['physical_reservations']<=55 and c['logical_queries']<=6, 'Task budget exceeded')
        total.update(c)
    check(total['logical_queries']==host['logical_queries_reserved']
          and total['physical_calls']==host['teacher_http_dispatched']
          and total['physical_reservations']==host['teacher_http_reserved'], 'Budget receipts differ')
    wall = host['ended_unix']-host['started_unix']
    checks = dict(receipts_complete=not errors,total_limits=total['logical_queries']<=324 and total['physical_reservations']<=2400)
    if batch==0:
        checks.update(pilot_checks(total,wall))
    reasons = [k for k,v in checks.items() if not v] + sorted(errors)
    return dict(batch=batch,passed=not reasons,reason_codes=reasons,checks=checks,run_commit=cfg['run_commit'],
                task_ids=current,native_scores=scores,per_task=per_task,cumulative=total,
                batch_wall_seconds=wall,projected_54_seconds=9*wall if batch==0 else None,
                excluded=data['excluded'],examples_sha256=data['examples_sha256'],host_boundary=boundary,
                canonical_index_sha256=sha(root/'canonical_attempts.json'))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--collection',required=True,type=Path)
    ap.add_argument('--checkout',required=True,type=Path)
    ap.add_argument('--batch',required=True,type=int,choices=range(6))
    ap.add_argument('--clean',action='store_true')
    a = ap.parse_args()
    if a.clean:
        print(json.dumps(clean(a.collection,a.checkout,a.batch),allow_nan=False))
        return 0
    result = gate(a.collection,a.checkout,a.batch)
    save(a.collection/'batches'/f'batch_{a.batch:02}_gate.json',result)
    print(json.dumps({k:result[k] for k in ('batch','passed','reason_codes')}),flush=True)
    return 0 if result['passed'] else 42


if __name__=='__main__':
    raise SystemExit(main())
