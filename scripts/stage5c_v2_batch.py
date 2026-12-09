"""Bind the immutable pilot replay and reconcile each 5C-v2 continuation batch."""
from collections import Counter, defaultdict
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.stage5b1_collect import PILOT_IDS, check, events, read, save, sha
from scripts.stage5c_gate import meters, progress

OLD_RUNTIME = '7d06e993486d16c23361302e6ffcdad27cbcd03e'


def pilot_binding(root, code, revision, ids=PILOT_IDS):
    from stateguard.dagger.public_progress import visual_rule_sha256_v2
    source = root.parent
    replay = source.parent/'replay_v2'
    gate = read(replay/'replay_gate.json')
    check(gate['run_commit']==revision and gate['original_run_commit']==OLD_RUNTIME
          and gate['pilot_task_ids']==list(ids) and gate['rule_sha256']==visual_rule_sha256_v2()
          and gate['examples_sha256']==sha(replay/'trial_export/examples.jsonl'),
          'Replay provenance differs from this continuation')
    check(gate['passed'] is True and gate['landed_decisions']==29 and gate['unknown_decisions']==0
          and 100*gate['positive_decisions']>=45*29 and gate['retained_keyboard_atoms']>=2,
          'Offline pilot did not pass')
    published = read(code/'manifests/osworld_v1/stage5c_verified_dagger_report.json')['evidence_sha256']
    original = source/'batches/batch_00_gate.json'
    for p,key in ((original,'gate'),(source/'canonical_attempts.json','canonical_index'),(source/'run_config.json','run_config')):
        check(sha(p)==published[key], 'Archived pilot has changed')
    charges = read(original)['cumulative']
    result = dict(task_ids=list(ids),run_commit=OLD_RUNTIME,replay_gate_sha256=sha(replay/'replay_gate.json'),
                  teacher_http_dispatched=charges['physical_calls'],prompt_tokens_observed=charges['prompt_tokens_observed'],
                  completion_tokens_observed=charges['completion_tokens_observed'])
    for name,key,metric,digest in (
            ('teacher_query_ledger.jsonl','logical_queries_reserved','logical_queries','db0ff91929afac3439cbdd1182152406a7132a5a07ff3303184062a6d81349e0'),
            ('teacher_http_ledger.jsonl','teacher_http_reserved','physical_reservations','b6de6008d1d51985d0990f88d67d3bf3170dbc8a19d091666bae492172fd1ec8')):
        ledger=source/name
        rows=list(events(ledger))
        check(sha(ledger)==digest and len(rows)==len({r['call_id'] for r in rows})==charges[metric]
              and set(r['task_id'] for r in rows)==set(ids), 'Historical charges changed')
        result[key]=len(rows)
    return result


def batch_receipt(root,code,batch):
    cfg=read(root/'run_config.json')
    inherited=pilot_binding(root,code,cfg['run_commit'])
    check(cfg['inherited_pilot']==inherited and cfg['verified_progress_version']==2, 'Inherited budget changed')
    _,cpu,wire=meters(root.parents[2])
    host=read(root/'batches'/f'batch_{batch:02d}.json')
    idx=read(root/'canonical_attempts.json')
    scope=[t for group in cfg['batches'][1:batch+1] for t in group]
    attempts=idx['attempts']
    canonical=[a['task_id'] for a in attempts if a['canonical']]
    check(canonical==scope and idx['run_commit']==cfg['run_commit']==host['run_commit']
          and host['task_ids']==cfg['batches'][batch] and host['status']=='collected','Unsealed batch scope')
    per_task=defaultdict(Counter)
    errors=set()
    seen=set()
    for a in attempts:
        tid,aid=a['task_id'],a['attempt_id']
        check(tid in scope and aid not in seen and a['run_commit']==cfg['run_commit']
              and a['attempt_dir']==f'attempts/{tid}/{aid}' and a['episode_dir']==f'attempts/{tid}/{aid}/rollout_{aid}/episode',
              'Unbound continuation attempt')
        seen.add(aid)
        ep,d=root/a['episode_dir'],root/a['attempt_dir']
        dec=list(events(ep/'decisions.jsonl'))
        ds=list(events(ep/'takeover_dispatches.jsonl'))
        decision_numbers=defaultdict(set)
        for v in ds:
            decision_numbers[v['decision_id']].add(v['takeover_decision_number'])
        check(list(decision_numbers.values())==[{i} for i in range(1,len(decision_numbers)+1)]
              and len(decision_numbers)<=6 and max(Counter(v['decision_id'] for v in ds).values(),default=0)<=5
              and len(ds)<=25, 'Takeover decision/burst budget exceeded')
        c=per_task[tid]
        r=wire.receipt_metrics(d,a,dec)
        errors.update(r['coverage_errors'])
        c.update(r['counts'])
        c.update(progress(ep,dec))
        c['attempts']+=1
        c['unscored']+=int(a['canonical'] and a['native_score'] is None)
    check(all(v['attempts']<=2 and v['logical_queries']<=6 and v['physical_reservations']<=55
              for v in per_task.values()), 'Task allowance exceeded')
    count=Counter()
    for c in per_task.values():
        count.update(c)
    total=dict(logical_queries_reserved=count['logical_queries']+inherited['logical_queries_reserved'],
               teacher_http_reserved=count['physical_reservations']+inherited['teacher_http_reserved'],
               teacher_http_dispatched=count['physical_calls']+inherited['teacher_http_dispatched'])
    check(all(host[k]==v for k,v in total.items()) and total['logical_queries_reserved']<=324
          and total['teacher_http_dispatched']<=total['teacher_http_reserved']<=2400,'Cumulative wire budget differs')
    for k in ('prompt_tokens_observed','completion_tokens_observed'):
        total[k]=count[k]+inherited[k]
    return dict(batch=batch,task_ids=host['task_ids'],run_commit=cfg['run_commit'],passed=not errors,
                reason_codes=sorted(errors),per_task=per_task,cumulative_including_pilot=total,
                host_boundary=cpu.host_evidence(host),replay_gate_sha256=inherited['replay_gate_sha256'],
                canonical_index_sha256=sha(root/'canonical_attempts.json'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--collection',type=Path,required=True)
    p.add_argument('--checkout',type=Path,required=True)
    p.add_argument('--batch',type=int,choices=range(1,6),required=True)
    a=p.parse_args()
    receipt=batch_receipt(a.collection,a.checkout,a.batch)
    save(a.collection/'batches'/f'batch_{a.batch:02d}_gate.json',receipt)
    return 0 if receipt['passed'] else 42


if __name__=='__main__':
    raise SystemExit(main())
