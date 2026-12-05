import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import stage4_failure_audit as audit


def records(operations, indexes, effects):
    events, transitions = [], []
    for n, (op, di, effect) in enumerate(zip(operations, indexes, effects), 1):
        ref = f"frame{n}"
        ev = dict(record_index=n-1, event=n, scope={"node_id":"task_root"}, decision_id=f"d{di}",
                  decision_index=di-1, action=op, kind="update",
                  progress=dict(status=effect, target="task_root", reasonable_wait=False, recovery_in_progress=False,
                                evidence_refs=[ref,ref] if effect == "no_effect_supported" else []))
        tr = dict(event=n, executed_by="student", executed_action={"actions":[op]}, before_ref=ref, after_ref=ref,
                  receipt={"executed":True})
        events.append(ev)
        transitions.append(tr)
    return events, transitions, {f"d{i}":i for i in indexes}


def test_independent_burst_depth_and_two_different_ineffective_operations():
    inputs = records([{"op":"click","x":1,"y":2},{"op":"click","x":2,"y":3},{"op":"press","key":"space"}],
                     [4,4,5], ["progress_unknown", "no_effect_supported", "no_effect_supported"])
    s = audit.first_hits(*inputs)
    assert s["repeat_or_two_no_effect"] == [4,2]
    assert s["two_no_effect"] == [5,3]
    assert "repeat_and_two_no_effect" not in s


@pytest.mark.parametrize("separator", ["probe", "reset_counts"])
def test_separators_end_repeat_chains(separator):
    events, tr, ids = records([{"op":"press","key":"x"}]*2, [1,3], ["no_effect_supported"]*2)
    sep=dict(record_index=1, event=1, kind=separator, scope=events[0]["scope"], decision_id="d2",
             decision_index=1, consecutive_probes=2)
    events[1]["record_index"]=2
    found=audit.first_hits([events[0],sep,events[1]],tr,dict(ids,d2=2))
    assert "repeat_or_two_no_effect" not in found
    assert found.get("repeated_probe_decision") == (2 if separator=="probe" else None)


def test_adjacent_scroll_wait_are_not_stalls_and_hashes_are_verified():
    for name in ("wait","scroll"):
        assert "repeat" not in audit.first_hits(*records([{"op":name}]*2,[1,2],["progress_unknown"]*2))
    ev,tr,ids=records([{"op":"click","x":1,"y":2}],[1],["no_effect_supported"])
    tr[0]["after_ref"]="different"
    with pytest.raises(ValueError, match="image references"):
        audit.first_hits(ev,tr,ids)


def test_native_gui_parser_counts_real_operations_and_privileged_dispatch():
    assert audit.classify("import pyautogui\npyautogui.click(1,2)", "click")==("gui_atomic",1,False)
    seq="import pyautogui\npyautogui.moveTo(1,2)\npyautogui.dragTo(5,6)"
    assert audit.classify(seq, "drag")==("gui_sequence",2,False)
    assert audit.classify("WAIT","click")[0]=="native_wait"
    assert audit.classify(seq,"open_app")[0]=="open_app"
    assert audit.classify("import subprocess","cli_run")[0]=="cli_run"
    assert audit.classify("# __cli_run_uno_wrapped__\nimport subprocess","calc_set_cell")[0]=="libreoffice_wrapper"
    assert audit.classify("import subprocess","")[0]=="unknown"
    assert audit.op_name({"op":"click","button":"right"})=="right_click"


def test_native_journals_join_duplicate_steps_and_exclude_unexecuted_done(tmp_path):
    code="import pyautogui\npyautogui.click(1,2)"
    traj=[dict(step_num=1,action=code,response="Action: click(x=1,y=2)") for _ in range(2)]
    traj.append(dict(step_num=2,action="DONE",response="Planner decided DONE"))
    env=[]
    for i,c,src in ((1,code,"main_loop"),(2,code,"main_loop"),(3,"WAIT","internal")):
        for phase in ("attempt","returned"):
            env.append(dict(attempt=i,action=c,source=src,stage=phase,decision=1))
    for filename, data in (("traj.jsonl",traj),("environment_actions.jsonl",env)):
        (tmp_path/filename).write_text("".join(json.dumps(r)+"\n" for r in data))
    r=audit.mas_episode(tmp_path,{"executed_actions":3,"environment_attempts":3},tmp_path)
    assert r["returned"]=={"gui_atomic":2,"native_wait":1}
    assert r["all_gui_wait"]
