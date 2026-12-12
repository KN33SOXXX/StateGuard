"""Exercise the actual Full MAS Budget boundary without a VM, HTTP, or model."""
import ast
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import textwrap
import time
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image
import pytest

from scripts import stage7av2_bound_capture as cap
from scripts import stage7av2_native_export as export


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def native_budget():
    paper=Path(os.environ["SG_PAPER_ROOT"])
    native=Path(os.environ["STATEGUARD_FROZEN_AGENT"])
    p=Path(os.environ.get("STAGE7AV2_NATIVE_BUDGET_SOURCE",paper/"m2_tools/native_task.py"))
    assert hashlib.sha256(p.read_bytes()).hexdigest()=="eacd76c908fa0e4242ee6a4d89917d2bdc48fe1cbba2413e7168ab6deae65286"
    loop=native/"lib_run_single.py"
    assert hashlib.sha256(loop.read_bytes()).hexdigest()=="aa989f82171eeb7981b7af05ecdb0b5717ed1b9869fb171bfe1f1ce7c6575c4a"
    def extract(path,name):
        source=path.read_text()
        return ast.get_source_segment(source,next(n for n in ast.parse(source).body if getattr(n,"name",None)==name))
    namespace=dict(time=time,sys=sys,json=json,ast=ast,textwrap=textwrap,ACTIONS=30,DECISIONS=25,
                   EnvironmentCap=type("EnvironmentCap",(BaseException,),{}))
    exec(extract(p,"Budget")+"\n"+extract(p,"bounded_source"),namespace)
    return SimpleNamespace(Budget=namespace["Budget"],bounded_source=namespace["bounded_source"]),extract(loop,"run_single_example")


@pytest.fixture
def fixture(tmp_path,monkeypatch):
    native,loop=native_budget()
    task=next(t for t in cap.manifest("train").values() if t["domain"]=="os")
    directory=tmp_path/"native_mas_train_54/attempts"/task["id"]/("a"*32)
    directory.mkdir(parents=True)
    monkeypatch.setenv("R7AV2_ROOT",str(tmp_path))
    def png(color):
        buf=io.BytesIO()
        Image.new("RGB",(1920,1080),color).save(buf,"PNG")
        return buf.getvalue()
    pre,post=png("green"),png("blue")
    calls=[]
    class Controller:
        image=pre
        def get_screenshot(self):
            calls.append("image")
            return self.image
        def get_accessibility_tree(self):
            calls.append("xml")
            return "<desktop/>"
        def execute_python_command(self,code):
            return {"status":"success","returncode":0,"output":"public result"}
    controller=Controller()
    env=SimpleNamespace(controller=controller)
    native_module="mm_agents.structagent.utils.a11y_tree.accessibility_tree_handle"
    monkeypatch.setitem(sys.modules,native_module,SimpleNamespace(linearize_accessibility_tree=lambda xml,platform:"button Save"))
    def geo(source,xml,sha,sequence,size):
        assert source is cap.frame_boxes and xml=="<desktop/>"
        return dict(sequence=sequence,image_sha256=sha,width=size[0],height=size[1],status="observed",
                    boxes=[dict(role="button",name="Save",bbox=[10,20,30,40])])
    policy=SimpleNamespace(captioned_boxes=geo,
        visible_boxes=lambda obs:("observed",1,[["button","Save",[10,20,30,40],[19,29]]]),
        result_info=lambda kind,r:("returned",r["output"]) if r else ("unknown",""))
    def compiler(base,task,code,response,tool_hint=None):
        if code=="opaque":return None,"unrepresented_program"
        if code=="office":
            return {"mode":"ACT","actions":[dict(op="open_app",app="writer")]},None
        return {"mode":"ACT","actions":[dict(op="click",x=10,y=20)]},None
    monkeypatch.setattr(cap,"compile_step",compiler)
    return SimpleNamespace(native=native,loop=loop,task=task,folder=directory,policy=policy,
                           env=env,pre=pre,post=post,calls=calls,compiler=compiler)


def enter(f):
    return cap.install_capture(f.native,f.task,f.folder,enabled=True,policy=f.policy)


def test_real_native_boundary_and_export_roundtrip(fixture):
    f=fixture
    evidence=f.folder/"bound_capture_journal.jsonl"
    def dispatch(env,code,pause):
        prepared=rows(evidence)[-1]
        assert prepared["stage"]=="prepared" and f.calls==["image","xml"]
        assert not rows(f.folder/"bound_capture_rows.jsonl")
        assert Path(prepared["snapshot"]["observation"]["image"]).read_bytes()==f.pre
        f.calls.clear()
        env.controller.image=f.post
        return ({"screenshot":f.post},0,False,{})
    response="Thought: A button is visible.\nAction: click(10,20)"
    before=f.native.Budget
    with enter(f):
        source=f.native.bounded_source(f.loop)
        compile(source,"native-runner","exec")
        assert source.count("_budget.planner_done(env, step_idx + 1)")==1
        assert source.count("_budget.outer_with_response")==1
        b=f.native.Budget(f.folder/"environment_actions.jsonl")
        f.env.step=lambda code,pause:b.meter_steps(dispatch)(f.env,code,pause)
        assert b.next_decision()
        b.outer_with_response(f.env,"click",0,response)
        assert b.next_decision()
        b.planner_done(f.env,2)
        assert [r["event"] for r in rows(f.folder/"bound_capture_rows.jsonl")]==[1]
        b.begin_scoring()
    assert before is f.native.Budget
    bound=rows(f.folder/"bound_capture_rows.jsonl")
    assert [r["event"] for r in bound]==[1,"FINISH"]
    assert bound[0]["control_rows"]==[["button","Save",[10,20,30,40],[19,29]]]
    assert bound[1]["observed_ns"]>=bound[0]["returned_ns"]
    assert bound[0]["intent_source"]=="native_public_projection"
    assert bound[1]["captured_intent"]==cap.FINAL
    assert bound[1]["snapshot"]["actual_history"][0]["after_ref"]==hashlib.sha256(f.post).hexdigest()
    (f.folder/"traj.jsonl").write_text(json.dumps(dict(step_num=1,action="click",response=response,done=False))+
        "\n"+json.dumps(dict(step_num=2,action="DONE (terminate)",response="",done=True))+"\n")
    accepted=[]
    result=export.inspect_attempt(f.folder,f.folder,f.task,1,lambda *a:f.compiler(f.policy,*a),accepted.append,
                                  f.policy.visible_boxes)
    assert result["bound_non_wait"]==result["compiled_non_wait"]==result["terminal_candidates"]==1
    assert [v.decision["mode"] for v in accepted]==["ACT","FINISH"]


def test_internal_command_and_tool_receipt_use_original_return(fixture):
    f=fixture
    with enter(f):
        b=f.native.Budget(f.folder/"environment_actions.jsonl")
        b.next_decision()
        def dispatch(env,code,pause):
            env.controller.execute_python_command(code)
            return ({"screenshot":f.post},0,False,{})
        f.env.step=lambda code,pause:b.meter_steps(dispatch)(f.env,code,pause)
        f.env.step("office",0)
        f.env.step("opaque",0)
        b.planner_done(f.env,1)
        b.begin_scoring()
    transitions=rows(f.folder/"episode/transitions.jsonl")
    assert transitions[0]["receipt"]==dict(probe_tool=dict(name="open_app",outcome="returned"),public_tool_result="public result")
    data=rows(f.folder/"bound_capture_rows.jsonl")
    assert data[0]["intent_source"]=="action_projection"
    assert data[2]["snapshot"]["actual_history"][-1]["status"]=="executed_outside_student_schema"
    assert rows(f.folder/"environment_actions.jsonl")[0]["source"]!="main_loop"


def test_raised_dispatch_has_prepared_and_error_but_no_completed_capture(fixture):
    f=fixture
    with enter(f):
        b=f.native.Budget(f.folder/"environment_actions.jsonl")
        b.next_decision()
        def error(*_): raise RuntimeError("native execution unavailable")
        with pytest.raises(RuntimeError):
            b.meter_steps(error)(f.env,"opaque",0)
    assert [r["stage"] for r in rows(f.folder/"bound_capture_journal.jsonl")]==["prepared","error"]
    assert not rows(f.folder/"bound_capture_rows.jsonl")
    assert [r["stage"] for r in rows(f.folder/"environment_actions.jsonl")]==["attempt","error"]


def test_later_native_dispatch_revokes_pending_done(fixture):
    f=fixture
    with enter(f):
        b=f.native.Budget(f.folder/"environment_actions.jsonl")
        b.next_decision()
        b.planner_done(f.env,1)
        b.meter_steps(lambda *_: ({"screenshot":f.pre},0,False,{}))(f.env,"WAIT",0)
        b.begin_scoring()
    entries=rows(f.folder/"bound_capture_rows.jsonl")
    assert [r["event"] for r in entries]==[1]
    assert "terminal_revoked" in [r["stage"] for r in rows(f.folder/"bound_capture_journal.jsonl")]


def test_disabled_context_has_no_effect_and_train_path_enforced(tmp_path):
    module=SimpleNamespace(Budget=object)
    with cap.install_capture(module,{},tmp_path,enabled=False) as unused:
        assert unused is None and module.Budget is object
    assert not list(tmp_path.iterdir())
    task=next(iter(cap.manifest("test").values()))
    with patch.dict(os.environ,{"R7AV2_ROOT":str(tmp_path)}),pytest.raises(ValueError):
        with cap.install_capture(module,task,tmp_path,enabled=True):
            pass
