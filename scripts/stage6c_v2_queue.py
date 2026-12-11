"""Opt-in Stage 6C-v2 evaluator using the frozen 6C schedule, scorer and isolated VM workers."""
from collections import Counter
from contextlib import contextmanager
import importlib
import os
from pathlib import Path
from unittest.mock import patch

import stage6c_queue as legacy
from stage6b_queue import read, require, sha


BASE = '49eb8f6fd805f97652796b995a784f98c41941b8'
ROOT = legacy.PAPER/'stage6c_v2_structured_cot'
CODE = ROOT/'code'
SELF = Path(__file__).resolve()
SCRIPT = 'scripts/stage6c_v2_queue.py'
PROTOCOL = 'stateguard.probes.stage6c_v2_protocol'
INHERITED_MICRO = '258af0c1acc16144a4958e1e5eadcd24c88fc980b8319cd73fed04368fd95ad5'
INHERITED_TEMPLATE = '0b27feb20f41eaf56da4c5267fd584829b9a1fb9e033b69db4d4ee3a6536b18a'
KINDS = ('gui','cli_run','open_app','office_tool','edit_json')
INITIALIZE, CONFIGURATION, COUNTS, GATE = legacy.initialize, legacy.configuration, legacy.counts, legacy.gate_math


def inherited_mode(doc):
    # The old receipt contains the 6C micro-test base, not this run's base.
    require(doc['status']=='complete' and doc['selected_mode']=='json_object' and doc['http_8110']==5
            and len(doc['probes'])==5 and doc['teacher_http_calls']==doc['vm_episodes']==doc['http_8114']==0,
            'Expected the frozen 6C json_object capability')
    return 'json_object'


def configuration(q,gui,api,head,group):
    require(sha(ROOT/'micro_probe.json')==INHERITED_MICRO and sha(ROOT/'template_parity.json')==INHERITED_TEMPLATE,
            'Historical capability or template parity receipt differs')
    binding = read(ROOT/'inherited_evidence.json')
    require(binding['prior_report_commit']==BASE and binding['source_stage']=='6C'
            and binding['source_sha256']=={'micro_probe.json':INHERITED_MICRO,'template_parity.json':INHERITED_TEMPLATE}
            and binding['new_micro_http_8110']==binding['new_template_checks']==binding['teacher_http_calls']==binding['vm_episodes']==0,
            'Historical evidence reuse differs from the no-rerun registration')
    cfg,tasks = CONFIGURATION(q,gui,api,head,group)
    require(cfg['policy']=='json_object' and cfg['response_format']=={'type':'json_object'},'Wrong 6C-v2 format')
    cfg.update(stage='6C-v2',inherited_evidence_sha256=sha(ROOT/'inherited_evidence.json'),
               inherited_template_sha256=INHERITED_TEMPLATE,new_micro_http_8110=0,
               new_template_runs=0,zero_tool_proposals_gate='not_applicable_pass',thought_size_policy='observe_only')
    cfg['modules_sha256']['stage6c_queue.py'] = sha(CODE/'scripts/stage6c_queue.py')
    return cfg,tasks


def initialize(worker,head):
    q,gui,base,_ = INITIALIZE(worker,head)
    reg = read(ROOT/'regression.json')
    for version in ('3.10.22','3.11.15'):
        require(reg['checks'][version]['probe6c_passed'] >= 66,'Missing 6C baseline regression')
    api = importlib.import_module(PROTOCOL)
    require(Path(api.__file__).resolve()==CODE/(PROTOCOL.replace('.','/')+'.py'),'Wrong opt-in protocol code')
    return q,gui,base,api


def gate_math(c):
    outcome = GATE(c)
    n, rejected = c['tool_proposal_decisions'],c['tool_semantic_rejected']
    if n == 0:
        require(rejected==0 and 'no_observed_tool_proposal' in outcome['reasons'],'Inconsistent empty tool evidence')
        outcome['reasons'].remove('no_observed_tool_proposal')
        if not outcome['reasons']:
            outcome.update(status='pass',passed=True)
    passed = not n or rejected*100 <= n*10
    outcome['tool_semantic_gate'] = dict(status=('not_applicable_pass' if not n else 'pass' if passed else 'hold'),
                                         passed=passed)
    return outcome


def observe_decision(row):
    out = Counter()
    measured = row['thought_soft_budget_exceeded']
    counts = [row['thought_'+x+'_count'] for x in ('word','char','sentence')]
    if measured is None:
        require(all(x is None for x in counts),'Incomplete thought metrics')
        out['thought_unobserved'] += 1
    else:
        require(type(measured) is bool and all(type(x) is int and x>=0 for x in counts),'Invalid soft metrics')
        out.update(thought_observed=1,thought_soft_budget_exceeded=int(measured))
        if row['valid_schema']:
            out.update(accepted_thought_observed=1,accepted_thought_soft_budget_exceeded=int(measured))
        for name,value in zip(('word','char','sentence'),counts):
            out['thought_'+name+'_count_sum'] += value
    if row['reason']=='thought_size_limit':
        out['thought_size_limit_rejections'] += 1
    evidence=row['proposal_evidence']
    require(evidence in ('complete','partial','unavailable'),'Unknown proposal evidence')
    out['proposal_evidence_'+evidence] += 1
    proposed=Counter(x['kind'] for x in row['proposed_ops'])
    rejected=Counter(x['kind'] for x in row['semantic_rejected_ops'])
    require(set(proposed)<=set(KINDS) and all(count<=proposed[k] for k,count in rejected.items())
            and (evidence!='unavailable' or not proposed),'Conflicting per-operation evidence')
    for kind in KINDS:
        for name,items in [('proposed',proposed),('semantic_rejected',rejected)]:
            out[kind+'_'+name+'_atoms'] += items[kind]
            out[kind+'_'+name+'_decisions'] += int(items[kind]>0)
    return out


def counts(q,root,attempt):
    tally=COUNTS(q,root,attempt)
    for row in q.rows(root/attempt['attempt_dir']/'probe_policy.jsonl'):
        tally.update(observe_decision(row))
    require(tally['thought_observed']+tally['thought_unobserved']+tally['unclassified_returns']==tally['returned'],
            'Soft metric coverage differs from actual returned calls')
    return tally


@contextmanager
def installation():
    require(os.environ.get('PROBE6CV2_ROOT')==str(ROOT) and os.environ.get('SG_PAPER_ROOT')==str(legacy.PAPER)
            and SELF==CODE/SCRIPT,'Incorrect 6C-v2 deployment')
    # The frozen 6C entry point uses its private variable to validate the checkout root in each child.
    with patch.dict(os.environ,{'PROBE6C_ROOT':str(ROOT)}), patch.multiple(
            legacy,BASE=BASE,ROOT=ROOT,CODE=CODE,SELF=SELF,SCRIPT=SCRIPT,MAN=CODE/'manifests/osworld_v1/test_manifest.json',
            initialize=initialize,configuration=configuration,micro_mode=inherited_mode,gate_math=gate_math,counts=counts):
        yield


def main():
    with installation():
        return legacy.main()


if __name__=='__main__':
    raise SystemExit(main())
