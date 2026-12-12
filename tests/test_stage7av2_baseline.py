"""Gate thresholds use the stated denominators and a confirmed tool execution."""
from collections import Counter
from pathlib import Path
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import stage7av2_baseline as stage


def test_gate_schedule_keeps_group_membership():
    roster=[f"{prefix}-task" for prefix in reversed(stage.GATE)]+[str(i) for i in range(16)]
    assert stage.schedule(roster)==[p+"-task" for p in stage.GATE]+roster[4:]


@pytest.mark.parametrize("key,value,expected", [
    ("schema_valid",85,True),("schema_valid",84,False),("length",6,False),
    ("tool_semantic_rejected",4,False),("tool_proposal_decisions",0,False),
])
def test_four_task_gate_boundaries(key,value,expected):
    c=Counter(started=100,schema_valid=85,returned=100,length=5,tool_semantic_rejected=3,tool_proposal_decisions=20)
    if key=="tool_proposal_decisions" and value==0: c["tool_semantic_rejected"]=0
    c[key]=value
    assert stage.gate_outcome(c,Counter(office_tool=1),2)["passed"]==expected


def test_score_and_tool_landing_are_independent():
    c=Counter(started=4,schema_valid=4,returned=4,tool_proposal_decisions=1)
    assert not stage.gate_outcome(c,Counter(open_app=1),4)["passed"]
    assert not stage.gate_outcome(c,Counter(cli_run=1),1)["passed"]
    assert stage.gate_outcome(c,Counter(cli_run=1),2)["passed"]


@pytest.mark.parametrize("field", ["teacher_http_calls","http_8112","http_8114"])
def test_forbidden_attempt_ledger_at_gate(tmp_path, field):
    from types import SimpleNamespace
    attempt=dict(teacher_http_calls=0,http_8112=0,http_8114=0,http_8110=0,attempt_dir="attempt")
    q=SimpleNamespace(rows=lambda _: [])
    stage.validate_attempt(q,tmp_path,attempt)
    attempt[field]=1
    with pytest.raises(ValueError): stage.validate_attempt(q,tmp_path,attempt)
