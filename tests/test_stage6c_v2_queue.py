from collections import Counter
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import stage6c_v2_queue as q


def numbers(**kw):
    return Counter(dict(dict(started=100,schema_valid=95,returned=100,length=0,
                             tool_proposal_decisions=0,tool_semantic_rejected=0),**kw))


@pytest.mark.parametrize('delta,overall,tool',[
    ({},'pass','not_applicable_pass'),({'schema_valid':80},'pass','not_applicable_pass'),
    ({'schema_valid':79},'stop','not_applicable_pass'),
    ({'schema_valid':89,'length':1},'hold','not_applicable_pass'),
    ({'schema_valid':85,'json_syntax_unquoted_key':2},'hold','not_applicable_pass'),
    ({'length':6},'hold','not_applicable_pass'),
    ({'tool_proposal_decisions':10,'tool_semantic_rejected':1},'pass','pass'),
    ({'tool_proposal_decisions':9,'tool_semantic_rejected':1},'hold','hold'),
    ({'unclassified_returns':1},'hold','not_applicable_pass')])
def test_zero_proposals_only_changes_tool_subgate(delta,overall,tool):
    out=q.gate_math(numbers(**delta))
    assert out['status']==overall
    assert out['tool_semantic_gate']==dict(status=tool,passed=tool!='hold')
    if tool=='not_applicable_pass':
        assert out['tool_semantic_rejection_rate']==dict(numerator=0,denominator=0,rate=None)
    assert q.legacy.gate_math(numbers())['status']=='hold'


def structured_row(**kw):
    op=lambda name:dict(op=name,kind='gui' if name=='click' else name)
    return dict(dict(reason=None,valid_schema=False,thought_word_count=45,thought_char_count=160,thought_sentence_count=3,
        thought_soft_budget_exceeded=True,proposal_evidence='complete',proposed_ops=list(map(op,['click','cli_run','cli_run','open_app'])),
        semantic_rejected_ops=[op('cli_run')]),**kw)


def test_soft_thought_and_per_kind_frequencies_count_atoms_and_distinct_decisions():
    measure=q.observe_decision(structured_row())
    assert measure['thought_observed']==measure['thought_soft_budget_exceeded']==1
    assert measure['thought_word_count_sum']==45
    assert measure['cli_run_proposed_atoms']==2 and measure['cli_run_proposed_decisions']==1
    assert measure['open_app_proposed_atoms']==measure['gui_proposed_atoms']==1
    assert measure['cli_run_semantic_rejected_atoms']==measure['cli_run_semantic_rejected_decisions']==1
    assert measure['open_app_semantic_rejected_atoms']==measure['gui_semantic_rejected_atoms']==0


def test_unknown_invalid_and_empty_are_separate_from_hard_rejection():
    unavailable=structured_row(thought_word_count=None,thought_char_count=None,thought_sentence_count=None,
        thought_soft_budget_exceeded=None,proposal_evidence='unavailable',proposed_ops=[],semantic_rejected_ops=[],reason='invalid_json')
    row=q.observe_decision(unavailable)
    assert row['thought_unobserved']==row['proposal_evidence_unavailable']==1
    assert row['thought_soft_budget_exceeded']==row['thought_size_limit_rejections']==0
    measured=q.observe_decision(structured_row(thought_word_count=0,thought_char_count=0,thought_sentence_count=0,
                                               thought_soft_budget_exceeded=False))
    assert measured['thought_observed']==1 and measured['thought_soft_budget_exceeded']==0
    with pytest.raises(ValueError):
        q.observe_decision(dict(unavailable,semantic_rejected_ops=[dict(op='open_app',kind='open_app')]))


def test_same_frozen_scope_and_registration_only_in_v2_entry(monkeypatch,tmp_path):
    code=tmp_path/'code'
    monkeypatch.setattr(q,'ROOT',tmp_path);monkeypatch.setattr(q,'CODE',code)
    monkeypatch.setattr(q,'SELF',code/q.SCRIPT)
    monkeypatch.setenv('PROBE6CV2_ROOT',str(tmp_path));monkeypatch.setenv('SG_PAPER_ROOT',str(q.legacy.PAPER))
    old_root=q.legacy.ROOT
    with q.installation():
        assert q.legacy.ROOT==tmp_path and q.legacy.SCRIPT==q.SCRIPT
        assert q.legacy.batch_limits('B')==(2,10,20) and q.legacy.batch_limits('A')==(10,)
        assert q.legacy.gate_math(numbers())['passed'] is True
    assert q.legacy.ROOT==old_root and q.legacy.gate_math(numbers())['passed'] is False


def test_frozen_capability_and_template_cannot_be_replaced(tmp_path,monkeypatch):
    files={k:tmp_path/k for k in ('micro_probe.json','template_parity.json')}
    data=dict(status='complete',selected_mode='json_object',http_8110=5,probes=[{}]*5,vm_episodes=0,http_8114=0,teacher_http_calls=0)
    files['micro_probe.json'].write_text(json.dumps(data));files['template_parity.json'].write_text('{}')
    assert q.inherited_mode(data)=='json_object'
    with pytest.raises(ValueError):q.inherited_mode(dict(data,selected_mode='prompt_only'))
    monkeypatch.setattr(q,'ROOT',tmp_path)
    with pytest.raises(ValueError,match='Historical capability'):
        q.configuration(None,None,None,'head','B')
