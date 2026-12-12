"""Stage 7A-v3 gate accounting from independent dispatch and feedback evidence."""
from collections import Counter
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import stage7av3_baseline as stage


def test_gate_requires_all_five_checks_at_inclusive_thresholds():
    counts = Counter(started=100, returned=100, schema_valid=80, length=5,
                     tool_proposal_decisions=10, tool_semantic_rejected=2)
    landed = Counter(office_tool=1)
    assert stage.gate_outcome(counts, landed, 2)["passed"]
    for field, value in (("schema_valid", 79), ("length", 6), ("tool_semantic_rejected", 3)):
        assert not stage.gate_outcome(Counter(dict(counts, **{field: value})), landed, 2)["passed"]
    assert not stage.gate_outcome(counts, landed, 1)["passed"]
    assert not stage.gate_outcome(counts, Counter(open_app=2), 2)["passed"]


def evidence(responses):
    started, wire, policy, feedback = [], [], [], []
    for i, value in enumerate(responses, 1):
        decision = f"decision-{i}"
        started.append(dict(decision_id=decision))
        if value is None:
            continue
        valid, digest = value
        wire.extend(dict(decision_id=decision, snapshot_id="same-frame", event=event)
                    for event in ("dispatch", "returned"))
        policy.append(dict(policy_call=i, valid_schema=valid, snapshot_id="same-frame"))
        feedback.append(dict(policy_call=i, feedback_for_policy_call=i-1 if i>1 and responses[i-2]
                             and not responses[i-2][0] else None, valid_schema=valid,
                             action_sha256=digest * 64 if digest else None, reason_code=None if valid else "test_error"))
    return started, wire, policy, feedback


def test_first_rejection_matches_the_immediate_step_despite_snapshot_reuse():
    args = evidence([(True,"a"),(False,"b"),(True,"c"),(False,"b")])
    first = stage.first_rejection(*args)
    assert (first["first_decision"], first["next_policy_call"], first["next_valid"], first["action_changed"]) == (2,3,True,True)
    args[3][2]["feedback_for_policy_call"] = None
    with pytest.raises(ValueError, match="lacks rejection feedback"):
        stage.first_rejection(*args)


def test_correction_denominators_exclude_terminal_missing_and_unparseable_separately():
    records = [
        [(True,"a")], [(False,"a")], [(False,"a"),None,(True,"b")],
        [(False,"a"),(True,"b")], [(False,"a"),(False,"a")], [(False,None),(True,"a")],
    ]
    result = stage.correction_summary([stage.first_rejection(*evidence(r)) for r in records])
    assert result["first_rejections"] == 5 and result["classified_next"] == 3
    assert result["no_rejection"] == result["no_next_decision"] == result["next_unobserved"] == 1
    assert result["next_valid"] == stage.rate(2,3)
    assert result["next_valid_per_started"] == stage.rate(2,4)
    assert result["changed"] == result["changed_and_valid"] == stage.rate(1,2)


def test_boundary_without_rejections_has_no_self_correction_rate():
    result = stage.correction_summary([stage.first_rejection(*evidence([(True,"a")]))])
    assert result["first_rejections"] == 0 and result["next_valid"] == stage.rate(0,0)


def test_out_of_order_response_evidence_rejected():
    started, wire, policies, receipts = evidence([(True,"a"),(True,"a")])
    with pytest.raises(ValueError, match="decision order"):
        stage.first_rejection(started, wire[2:]+wire[:2], policies, receipts)
