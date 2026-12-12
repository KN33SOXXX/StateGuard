"""Opt-in causal Full MAS observation capture. The native actor and executor are unchanged."""
from collections import deque
from contextlib import contextmanager, nullcontext
import hashlib
import io
import os
from pathlib import Path
import re
import time
from unittest.mock import patch

from PIL import Image

from stateguard.dagger.contracts import Observation, Scope, Snapshot, canonical
from stateguard.dagger.geometry import boxes_path, frame_boxes
from scripts.stage7a_native_mas_to_v2_export import FINAL, TOOLS, manifest, public_intent
from scripts.stage7av2_action_audit import compile_step, load_base


def _sha(body):
    return hashlib.sha256(body).hexdigest()


def _persist(path, body, *, append=False):
    with path.open("ab" if append else "xb") as out:
        out.write(body)
        out.flush()
        os.fsync(out.fileno())


def _append(path, row):
    _persist(path, (canonical(row) + "\n").encode(), append=True)


def public_frame(env, policy, path, sequence):
    """Collect screenshot and AT-SPI in the same read-only observation before dispatch."""
    from mm_agents.structagent.utils.a11y_tree.accessibility_tree_handle import linearize_accessibility_tree

    # DesktopAdapter.observe uses these same two controller calls and the same
    # captioned frame_boxes. Do not feed these extra observations to the actor.
    image = env.controller.get_screenshot()
    xml = env.controller.get_accessibility_tree()
    if isinstance(xml, dict):
        xml = xml.get("AT_SPI", xml.get("accessibility_tree"))
    if not isinstance(image, bytes) or not isinstance(xml, str):
        raise ValueError("Missing raw desktop or AT-SPI observation")
    with Image.open(io.BytesIO(image)) as im:
        if im.format != "PNG" or im.size != (1920,1080):
            raise ValueError("Expected unannotated native 1920x1080 PNG")
        im.verify()
    digest = _sha(image)
    boxes = policy.captioned_boxes(frame_boxes, xml, digest, sequence, (1920,1080))
    if boxes["status"] != "observed":
        raise ValueError("Missing observed AT-SPI geometry")
    controls = linearize_accessibility_tree(xml, platform="Ubuntu")
    sidecar = boxes_path(path)
    _persist(path, image)
    blob = canonical(boxes).encode()
    _persist(sidecar, blob)
    obs = Observation(sequence, str(path), digest, controls)
    # Surface the exact capped and sorted geometry selected by the student.
    _, _, rows = policy.visible_boxes(vars(obs))
    return obs, _sha(blob), rows


def public_description(response, target, controls):
    if not target or not target["actions"]:
        return None, "unavailable"
    atoms = target["actions"]
    value = public_intent(response, atoms, controls)
    if value:
        return value, "native_public_projection"
    ops = [a["op"].replace("_"," ") for a in atoms]
    return "Perform the recorded " + ", ".join(ops) + " action.", "action_projection"


class BoundRecorder:
    def __init__(self, directory, task, policy):
        self.directory = directory
        self.task = task
        self.policy = policy
        self.frames = directory/"episode/observations"
        self.frames.mkdir(parents=True, exist_ok=False)
        (self.frames/"control_boxes").mkdir()
        self.canonical = directory/"bound_capture_rows.jsonl"
        self.journal = directory/"bound_capture_journal.jsonl"
        self.transitions = directory/"episode/transitions.jsonl"
        for p in (self.journal,self.canonical,self.transitions):
            p.touch(exist_ok=False)
        self.history = deque(maxlen=8)
        self.pending = {}
        self.sequence = 0
        self.terminal = None

    def prepare(self, env, event, number, code, response, *, is_terminal=False):
        if not isinstance(code,str):
            raise ValueError("The native pyautogui action must be text")
        self.sequence += 1
        observed, geo, rows = public_frame(env,self.policy,self.frames/f"observation_{self.sequence:05d}.png",
                                          self.sequence)
        observed_ns = time.monotonic_ns()
        history = list(self.history)
        memory = (dict(last_event=history[-1]["event"],last_execution_status=history[-1]["status"])
                  if history else {})
        snapshot = Snapshot.build(task_id=self.task["id"],domain=self.task["domain"],
                 instruction=self.task["instruction"],scope=Scope(self.directory.name),observation=observed,
                 history=history,memory=memory,progress_alert=None,round_id=0,student_version="S0",split="train")
        if is_terminal:
            target, reason = {"mode":"FINISH","actions":[]}, None
            intent, source = FINAL, "terminal"
        elif code in ("WAIT","DONE","FAIL"):
            target = {"mode":{"WAIT":"PROBE","DONE":"FINISH","FAIL":"ABSTAIN"}[code],"actions":[]}
            reason, intent, source = None, None, "unavailable"
        else:
            target,reason = compile_step(self.policy,self.task,code,response)
            intent,source = public_description(response,target,observed.controls)
        row=dict(event=event,decision=number,frame_phase="terminal" if is_terminal else "pre_action",
                 native_action_sha256=_sha(code.encode()),snapshot_id=snapshot.id,snapshot=snapshot.data(),
                 geometry_sha256=geo,control_rows=rows,observed_ns=observed_ns,
                 decision_dispatched_ns=time.monotonic_ns(),captured_intent=intent,intent_source=source,
                 compile_reason=reason)
        if target and target["actions"] and target["actions"][0]["op"] in TOOLS:
            row["native_tool_atom"] = target["actions"][0]
        _append(self.journal, dict(stage="prepared",**row))
        return row,target

    def invalidate_terminal(self):
        if self.terminal:
            row=self.terminal
            _append(self.journal,dict(stage="terminal_revoked",snapshot_id=row["snapshot_id"],
                                     event="FINISH",decision=row["decision"]))
            self.terminal=None

    def terminal_before_score(self, env, number, code):
        self.invalidate_terminal()
        row,_ = self.prepare(env,"FINISH",number,code,None,is_terminal=True)
        self.terminal = row

    def seal_terminal(self):
        if self.terminal:
            row=self.terminal
            self.commit(dict(row,returned_ns=time.monotonic_ns(),after_ref=row["snapshot"]["observation"]["image_sha256"]))
            self.terminal=None

    def commit(self, row):
        _append(self.canonical,row)
        _append(self.journal,dict(stage="committed",event=row["event"],decision=row["decision"],
                                 snapshot_id=row["snapshot_id"],returned_ns=row["returned_ns"]))

    def wrapped(self, budget, original):
        def step(env, code, *args, **kwargs):
            if not budget.collecting:
                return original(env,code,*args,**kwargs)
            self.invalidate_terminal()
            event = budget.attempts
            response = budget.public_response_for_outer if budget.outer else None
            row,target = self.prepare(env,event,budget.decisions,code,response)
            tool = row.get("native_tool_atom")
            raw_returns=[]
            def observing(func):
                def observe(*a,**kw):
                    result=func(*a,**kw)
                    raw_returns.append(result)
                    return result
                return observe
            context = (patch.object(env.controller,"execute_python_command",
                          observing(env.controller.execute_python_command)) if tool else nullcontext())
            try:
                with context:
                    result=original(env,code,*args,**kwargs)
            except BaseException as exc:
                _append(self.journal,dict(stage="error",event=event,decision=row["decision"],
                                         snapshot_id=row["snapshot_id"],error_type=type(exc).__name__))
                raise
            returned_ns=time.monotonic_ns()
            raw=result[0].get("screenshot") if isinstance(result[0],dict) else None
            ref=_sha(raw) if isinstance(raw,bytes) else None
            receipt={}
            if tool:
                outcome,visible=self.policy.result_info(tool["op"],raw_returns[0] if len(raw_returns)==1 else None)
                receipt=dict(probe_tool=dict(name=tool.get("name",tool["op"]),outcome=outcome),
                             public_tool_result=visible[:700])
            self.pending[event]=(dict(row,after_ref=ref,returned_ns=returned_ns),target,receipt)
            return result
        return step

    def returned(self, event):
        row,target,receipt=self.pending.pop(event)
        hist=dict(event=event,decision=target if target else {"actions":[]},executed_by="full_mas",
                  status="executed" if target else "executed_outside_student_schema",after_ref=row["after_ref"],
                  observation_sequence=row["snapshot"]["observation"]["sequence"])
        _append(self.transitions,dict(event=event,executed_action=hist["decision"],after_ref=hist["after_ref"],
                                     observation_sequence=hist["observation_sequence"],receipt=receipt))
        self.commit(row)
        self.history.append(hist)


def capture_source(bounded):
    """Instrument only the two named sites in the already budgeted native loop."""
    old = "_budget.outer_step(env, action, args.sleep_after_execution)"
    done = "_budget.done_claimed = True"
    if bounded.count(old)!=1 or bounded.count(done)!=1:
        raise ValueError("Unknown native runner source")
    bounded=bounded.replace(old,"_budget.outer_with_response(env, action, args.sleep_after_execution, response)")
    return bounded.replace(done,done+"\n                _budget.planner_done(env, step_idx + 1)")


@contextmanager
def install_capture(native, task, attempt_dir, *, enabled, policy=None, stage_root=None):
    """Bind to the native Budget and original env.step for this training attempt."""
    if not enabled:
        yield
        return
    registered=manifest("train").get(task["id"])
    stage_root = Path(os.environ["R7AV2_ROOT"]) if stage_root is None else stage_root
    base=stage_root/"native_mas_train_54/attempts"/task["id"]
    directory=Path(attempt_dir)
    if (not registered or (registered["instruction"],registered["domain"])!=(task["instruction"],task["domain"])
            or directory.resolve()!=directory or directory.parent!=base or not re.fullmatch(r"[a-f0-9]{32}",directory.name)):
        raise ValueError("Bound observations require a registered new training attempt")
    recorder=BoundRecorder(directory,registered,policy or load_base())
    original_source=native.bounded_source

    class CapturingBudget(native.Budget):
        public_response_for_outer=None

        def outer_with_response(self, env, code, pause, response):
            self.public_response_for_outer=response
            try:
                returned=super().outer_step(env,code,pause)
            finally:
                self.public_response_for_outer=None
            if code=="DONE" and returned[2] is True:
                recorder.terminal_before_score(env,self.decisions,"DONE")
            return returned

        def planner_done(self, env, decision):
            if decision!=self.decisions:
                raise ValueError("Planner DONE and native decision count disagree")
            recorder.terminal_before_score(env,decision,"DONE (terminate)")

        def meter_steps(self, original):
            return super().meter_steps(recorder.wrapped(self,original))

        def record(self, row):
            super().record(row)
            if row["stage"]=="returned":
                recorder.returned(row["attempt"])

        def begin_scoring(self):
            recorder.seal_terminal()
            return super().begin_scoring()

    with patch.object(native,"Budget",CapturingBudget),patch.object(
            native,"bounded_source",lambda source:capture_source(original_source(source))):
        yield recorder
