"""Cover the counted timepoints, exact compiler witnesses and rejected ambiguities."""
from contextlib import nullcontext
import json
from types import SimpleNamespace

import pytest

from scripts import stage7av2_action_audit as audit
from stateguard.dagger.actions import action_schema


def test_program_equivalence_checks_every_statement():
    assert audit.same_program("import time\ntime.sleep(1)", "# generated\nimport time; time.sleep(1)")
    assert not audit.same_program("time.sleep(1)", "import time; time.sleep(1)")


def test_frozen_office_shim_replacement_is_exact(monkeypatch):
    lib = "def op_edit(x): return x\n"
    shim = "import _native_0123456789ab as office\n"
    monkeypatch.setattr(audit, "office_library_forms", lambda family: (lib, shim))
    def script(body):
        return "_script = " + repr("setup\n" + body + "op_edit(1)\n") + "\nrun(_script)"
    assert audit.match_office_program(script(lib), script(shim), "calc")
    assert not audit.match_office_program(script(lib), script(shim).replace("789ab", "000ab"), "calc")
    assert not audit.match_office_program(script(lib), script(shim).replace("op_edit(1)", "op_edit(2)"), "calc")
    assert not audit.match_office_program(script(lib), script(shim) + "\nother()", "calc")
    assert not audit.match_office_program(script(lib + lib), script(shim), "calc")


@pytest.mark.parametrize("old,new,reason", [
    ("find . -type f", "find /work -type f", "cli_current_directory_not_witnessed"),
    ("find /work -type f -exec cp {} /work/dir/ \\;", "find /work -type f -exec cp {} /work/dir ';'",
     "cli_copy_destination_directory_not_proven"),
    ("pwd", "ls", "native_cli_arguments_differ"),
])
def test_unproven_cli_semantics_are_excluded(old,new,reason):
    assert audit.cli_comparison("_cmd="+repr(old),"_cmd="+repr(new)) == (None,reason)


def test_explicit_root_redundant_filter_content_count():
    old = "cd /work && find . -name '*.txt' -type f -exec cat {} \\; | wc -l"
    new = "cd /work && find /work -name '*.txt' -type f -type f -exec cat '{}' ';' | wc -l"
    assert audit.cli_comparison("_cmd="+repr(old),"_cmd="+repr(new)) == ("cli_explicit_root_count",None)
    for alt in (new.replace("/work -name", "/else -name"), new.replace(" -type f -type f ", " -type d -type f "),
                new.replace(" | ", " '|' ")):
        assert audit.cli_comparison("_cmd="+repr(old),"_cmd="+repr(alt))[0] is None


def test_gui_actual_program_not_actor_description(monkeypatch):
    fake = SimpleNamespace(schema=lambda *args: action_schema())
    monkeypatch.setattr(audit.protocol, "binding", lambda *args: nullcontext((None,set())))
    task={"id":"registered", "domain":"os"}
    code="import pyautogui\npyautogui.click(42, 19)"
    result,reason=audit.compile_step(fake,task,code,"Action: click(x=99,y=99)")
    assert result=={"mode":"ACT","actions":[{"op":"click","x":42,"y":19}]} and reason is None
    for invalid in (code+"\nunknown()", "pass\n"+code, code+"\nimport os", "\n".join([code]*6)):
        assert audit.compile_step(fake,task,invalid)[0] is None


def test_stale_tool_witness_cannot_validate_a_different_program(monkeypatch):
    def schema(*args):
        obj=action_schema()
        obj["properties"]["actions"]["items"]["anyOf"].append({
            "type":"object","properties":{"op":{"const":"cli_run"},"command":{"type":"string"}},
            "required":["op","command"],"additionalProperties":False})
        return obj
    fake=SimpleNamespace(schema=schema,normalize_tool=lambda *args: None)
    tools=SimpleNamespace(restrictions=lambda *args: (None,[]),checked_guest_program=lambda code,paths:code,
                          compile_tool=lambda *args:"_cmd='pwd'\ncall(_cmd)")
    monkeypatch.setattr(audit.protocol, "binding", lambda *args:nullcontext((tools,{"cli_run"})))
    task={"id":"registered","domain":"os"}
    actor="Action: cli_run(command='pwd')"
    decision,reason=audit.compile_step(fake,task,"_cmd='pwd'\ncall(_cmd)",actor)
    assert decision["actions"] == [{"op":"cli_run","command":"pwd"}] and reason is None
    assert audit.compile_step(fake,task,"_cmd='pwd'\ncall(_cmd)",actor,{"op":"cli_run","cmd":"pwd"})==(decision,None)
    assert audit.compile_step(fake,task,"_cmd='pwd'\ncall(_cmd)",actor,
                              {"op":"cli_run","command":"ls"})==(None,"conflicting_tool_witnesses")
    assert audit.compile_step(fake,task,"call(_cmd)",actor)[0] is None
    assert audit.compile_step(fake,task,"_cmd='ls'\ncall(_cmd)",actor)[0] is None


def test_returned_order_wait_filter_and_duplicate_trajectory_actions(tmp_path):
    event = dict(source="main_loop",action="A",decision=1)
    events = [{**event,"attempt":i,"action":code,"stage":op} for i,code in enumerate(["A","A","WAIT"],1)
              for op in ("attempt","returned")]
    (tmp_path/"environment_actions.jsonl").write_text("".join(json.dumps(x)+"\n" for x in events))
    (tmp_path/"traj.jsonl").write_text("".join(json.dumps(dict(step_num=1,action=code,response=desc))+"\n"
                                             for code,desc in [("A","one"),("A","two"),("WAIT","three")]))
    observed=[]
    def compile_mock(task,code,description):
        observed.append((code,description))
        return {"actions":[{"op":"click"}]},None,"fixture_proof"
    result=audit.audit_episode({"domain":"os"},tmp_path,tmp_path,compile_mock)
    assert result["nonwait"]==result["compilable"]==2 and result["ignored_waits"]==1
    assert observed==[("A","one"),("A","two")] and result["compilation_proof"]=={"fixture_proof":2}
    (tmp_path/"traj.jsonl").write_text("")
    with pytest.raises(ValueError,match="Unmatched"):
        audit.audit_episode({"domain":"os"},tmp_path,tmp_path,compile_mock)


def test_wait_no_decision_and_extract_info_never_synthesized():
    assert audit.compile_step(None, {},"WAIT")== (None,"native_wait")
    assert audit.compile_step(None,{},"some_unregistered_call()","Action: extract_info(summary='summary')")==(None,"extract_info")
