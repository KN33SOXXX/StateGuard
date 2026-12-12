"""Exercise the actual four-task gate, escalation accounting, and live capture gate."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT)]
import stage7av4_baseline as baseline
from scripts import stage7av4_native as native
from tests import test_stage7av2_native_export as fixture


def feedback(call, streak, digest, previous=None, valid=False):
    return dict(policy_call=call, rejected_streak=streak, action_sha256=digest, valid_schema=valid,
                escalation_for_policy_call=previous, escalation_repeats=2 if previous else 0)


def test_escalation_uses_following_actual_call_not_the_second_rejection_itself():
    rows=[feedback(1,1,"a"), feedback(2,2,"a"), feedback(3,0,"b",2,True)]
    counts=baseline.escalation_counts(rows)
    assert counts == dict(shown=1,next_valid=baseline.rate(1,1),action_changed=baseline.rate(1,1))
    assert baseline.escalation_counts(rows[:2])["shown"] == 0
    rows[-1]["escalation_for_policy_call"] = None
    with pytest.raises(ValueError,match="Escalation receipt"):
        baseline.escalation_counts(rows)


def test_v4_dispatcher_binds_frozen_gate_and_protocol_without_touching_v3(tmp_path, monkeypatch):
    code=tmp_path/"code"
    entry=code/baseline.SCRIPT
    monkeypatch.setenv("R7AV4_ROOT", str(tmp_path))
    with patch.multiple(baseline, ROOT=tmp_path, CODE=code, SELF=entry), baseline.installation():
        assert baseline.v2.structured.initialize is baseline.initialize
        assert baseline.v2.gate_outcome is baseline.v3.gate_outcome
        assert baseline.v2.gate_report is baseline.gate_report
        assert baseline.v2.structured.run_group is baseline.v2.run_group
        assert baseline.v2.schedule([x+"-x" for x in baseline.v2.GATE]+[str(i) for i in range(16)])[:4] == [
            x+"-x" for x in baseline.v2.GATE]
    assert baseline.v2.ROOT != tmp_path


@pytest.mark.parametrize("actions,expect", [
    ((fixture.CODE,fixture.CODE,"unrepresentable"),True),
    ((fixture.CODE,"unrepresentable","unrepresentable"),False),
])
def test_live_two_task_gate_changes_only_the_compilation_minimum(actions,expect):
    from stateguard.probes import stage7av4_protocol
    case=fixture.Export7av2()
    case.setUp()
    try:
        case.episode("alpha",codes=actions)
        case.episode("beta")
        assert not case.smoke()["passed"]
        cfg=case.source/"run_config.json"
        fixture.write(cfg,dict(json.loads(cfg.read_bytes()),stage="7A-v4"))
        with native.export_binding() as (exporter,protocol):
            assert protocol is exporter.Renderer(None,protocol=protocol).protocol is stage7av4_protocol
            result=case.smoke()
            assert result["passed"] is expect and result["binding_rate"]==1
            assert result["action_compilation_rate"] == (.75 if expect else .5)
            assert result["missing_bound_pre_action_observation"]==result["training_samples_written"]==0
            assert result["random_real_frame"]["image_tokens"]==2040
        assert not case.dest.exists()
        assert fixture.export.STAGE_NAME=="7A-v2" and fixture.export.SMOKE_COMPILE_PERCENT==80
    finally:
        case.doCleanups()
