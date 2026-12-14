"""Exercise the live capture -> export boundary without a VM or a model call."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from PIL import Image
from scripts import stage7av2_native_export as export
from scripts import stage7av2_bound_capture as capture
from stateguard.dagger.contracts import Observation, canonical

CLICK = {"mode":"ACT","actions":[{"op":"click","x":16,"y":18}]}
CODE = "pyautogui.click(16, 18)"
RESPONSE = "Thought: A button is visible.\nAction: click()"


def write(path, value):
    path.write_text(json.dumps(value))


def jsonl(path, rows):
    path.write_text("".join(canonical(value)+"\n" for value in rows))


def fake_frame(env, policy, path, sequence):
    Image.new("RGB", (1920,1080), (sequence%255,0,0)).save(path, format="PNG")
    digest = export.old.sha(path.read_bytes())
    box={"role":"button","name":"OK","bbox":[10,10,22,22]}
    geo=export.old.boxes_path(path)
    write(geo,dict(sequence=sequence,image_sha256=digest,width=1920,height=1080,status="observed",boxes=[box]))
    return Observation(sequence,str(path),digest,"button"),export.old.sha(geo.read_bytes()),visible({})[-1]


def visible(obs):
    return "observed",1,[["button","OK",[10,10,22,22],[15,15]]]


def compiler(task, code, response, hint=None):
    return (CLICK,None) if code==CODE else (None,"unrepresentable_returned_program")


def render(c):
    snap=c.snapshot.data()
    return dict(task_id=c.task["id"],domain=c.task["domain"],event=c.event,snapshot_id=c.snapshot.id,
                native_decision=c.native_decision,attempt_id=c.attempt,image=snap["observation"]["image"],
                image_sha256=snap["observation"]["image_sha256"],labels_sha256="a"*64,
                template_prefix_sha256="b"*64,prompt_tokens=2500,target_tokens=24,total_tokens=2524,
                image_tokens=2040,target=canonical(dict(thought=c.description,**c.decision)),
                messages=[{"role":"system","content":"protocol"},{"role":"user","content":[
                    {"type":"image"},{"type":"text","text":"public controls"}]}])


class Export7av2(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name).resolve()
        self.source=self.root/"native"
        self.source.mkdir()
        self.dest=self.root/"dataset"
        self.tasks={"alpha":dict(id="alpha",domain="os",split="train",instruction="Select OK."),
                    "beta":dict(id="beta",domain="libreoffice_calc",split="train",instruction="Open the cell.")}
        write(self.source/"run_config.json",dict(stage="7A-v2",train_manifest_sha256=export.old.DIGESTS["train"],
                                               gui_only=False,capture_bound_observations=True))

    def episode(self, tid, score=0, codes=(CODE,), terminal=False, num=1):
        task=self.tasks[tid]
        folder=self.source/"attempts"/tid/f"{num:032x}"
        native=folder/"native"
        native.mkdir(parents=True)
        info=dict(task_id=tid,domain=task["domain"],attempt_id=folder.name,attempt_number=num,native_score=score,
                  status="scored" if score is not None else "unscored",native_result_dir="native")
        write(folder/"attempt.json",info)
        if score is not None:
            (native/"result.txt").write_text(str(score))
        recorder=capture.BoundRecorder(folder,task,None)
        env=SimpleNamespace(controller=SimpleNamespace())
        meter=SimpleNamespace(collecting=True,attempts=0,decisions=0,public_response_for_outer=RESPONSE,outer=True)
        def dispatch(*args):
            return {"screenshot":b"returned screenshot"},0,False,{}
        history,traj=[],[]
        with patch.object(capture,"public_frame",fake_frame), patch.object(capture,"compile_step",lambda _p,*args:compiler(*args)):
            for i,code in enumerate(codes,1):
                meter.attempts=meter.decisions=i
                meta=dict(attempt=i,decision=i,action=code,source="main_loop")
                history.append(dict(**meta,stage="attempt"))
                recorder.wrapped(meter,dispatch)(env,code)
                history.append(dict(**meta,stage="returned"))
                recorder.returned(i)
                traj.append(dict(step_num=i,action=code,response=RESPONSE,done=False))
            if terminal:
                recorder.terminal_before_score(env,len(codes)+1,"DONE (terminate)")
                recorder.seal_terminal()
                traj.append(dict(step_num=len(codes)+1,action="DONE (terminate)",done=True))
        jsonl(folder/"environment_actions.jsonl",history)
        jsonl(native/"traj.jsonl",traj)
        return folder,native

    def smoke(self, renderer=render):
        return export.run(self.source,self.dest,self.tasks,True,compiler,renderer,visible)

    def test_zero_and_full_episodes_render_from_real_recorder_without_training_file(self):
        self.episode("alpha",0,(CODE,"WAIT"))
        self.episode("beta",1,(CODE,),True)
        input_paths={p for p in self.source.rglob("*")}
        before_refs=[]
        def verify(candidate):
            before_refs.append((candidate.task["id"],candidate.event,str(candidate.snapshot.data()["observation"]["image"])))
            return render(candidate)
        result=self.smoke(verify)
        self.assertTrue(result["passed"])
        self.assertEqual(result["totals"],dict(returned_env_steps=3,native_wait=1,non_wait=2,bound_non_wait=2,
                         compiled_non_wait=2,terminal_required=1,terminal_candidates=1))
        self.assertEqual(result["random_act_pool"],2)
        self.assertEqual(result["random_real_frame"]["image_tokens"],2040)
        self.assertEqual(result["training_samples_written"],0)
        self.assertEqual(len(before_refs),2)
        self.assertTrue(all(Path(p).is_file() for _,_,p in before_refs))
        self.assertFalse(self.dest.exists())
        self.assertEqual(input_paths,{p for p in self.source.rglob("*")})

    def test_capture_rate_is_independent_of_compilation_rate(self):
        self.episode("alpha",0,(CODE,"unknown non-GUI"))
        self.episode("beta",0)
        data=self.smoke()
        self.assertFalse(data["passed"])
        self.assertEqual((data["totals"]["bound_non_wait"],data["totals"]["compiled_non_wait"]),(3,2))
        self.assertEqual(data["missing_bound_pre_action_observation"],0)

    def test_missing_frame_binding_does_not_reduce_action_only_numerator(self):
        f,_=self.episode("alpha")
        self.episode("beta")
        jsonl(f/"bound_capture_rows.jsonl",[])
        jsonl(f/"bound_capture_journal.jsonl",[])
        data=self.smoke()
        self.assertFalse(data["passed"])
        self.assertEqual((data["totals"]["bound_non_wait"],data["totals"]["compiled_non_wait"]),(1,2))
        self.assertEqual(data["missing_bound_pre_action_observation"],1)

    def test_terminal_full_requires_actual_final_bound_frame(self):
        self.episode("alpha")
        f,_=self.episode("beta",1,(CODE,),True)
        for filename in ("bound_capture_rows.jsonl","bound_capture_journal.jsonl"):
            path=f/filename
            jsonl(path,[r for r in export.old.lines(path) if r["event"]!="FINISH"])
        data=self.smoke()
        self.assertFalse(data["passed"])
        self.assertEqual(data["totals"]["terminal_required"],1)
        self.assertEqual(data["modes"]["FINISH"],0)

    def test_zero_score_terminal_never_becomes_supervision(self):
        self.episode("alpha",0,(CODE,),True)
        self.episode("beta",0,(CODE,),True)
        data=self.smoke()
        self.assertTrue(data["passed"])
        self.assertEqual((data["totals"]["terminal_required"],data["modes"]["FINISH"]),(0,0))

    def test_live_gate_uses_all_attempts_including_retried_non_scored(self):
        self.episode("alpha",None,num=1)
        self.episode("alpha",1,num=2)
        self.episode("beta",0)
        data=self.smoke()
        self.assertEqual(data["totals"]["non_wait"],3)
        self.assertEqual(len(data["tasks"]["alpha"]),2)

    def test_sha_and_precommit_binding_detect_modified_geometry(self):
        f,_=self.episode("alpha")
        self.episode("beta")
        path=next((f/"episode/observations/control_boxes").glob("*.json"))
        path.write_text(path.read_text()+" ")
        with self.assertRaisesRegex(ValueError,"Geometry contents changed"):
            self.smoke()

    def test_missing_or_outside_smoke_task_is_rejected(self):
        self.episode("alpha")
        with self.assertRaisesRegex(ValueError,"smoke cohort"):
            self.smoke()

    def test_score_disagree_with_native_evaluator(self):
        self.episode("alpha")
        _,native=self.episode("beta",1)
        (native/"result.txt").write_text("0")
        with self.assertRaisesRegex(ValueError,"Native evaluator"):
            self.smoke()

    def test_failed_sequence_limit_prevents_smoke_pass(self):
        self.episode("alpha")
        self.episode("beta")
        data=self.smoke(lambda c:None)
        self.assertFalse(data["passed"])
        self.assertEqual(data["over_8192_exclusions"],1)
        self.assertIsNone(data["random_real_frame"])

    def test_train_reads_only_sealed_full_scores_and_removes_staging_on_shortfall(self):
        self.episode("alpha",0)
        self.episode("beta",1,(CODE,),True)
        scores=dict(alpha=0,beta=1)
        write(self.source/"report.json",dict(tasks={t:dict(domain=self.tasks[t]["domain"],native_score=v,
              history=[dict(number=1,native_score=v)]) for t,v in scores.items()}))
        data=export.run(self.source,self.dest,self.tasks,False,compiler,render,visible)
        self.assertEqual(set(data["tasks"]),{"beta"})
        self.assertEqual((data["modes"]["ACT"],data["modes"]["FINISH"]),(1,1))
        self.assertFalse(data["passed"])
        self.assertFalse(self.dest.exists())
        self.assertFalse(list(self.root.glob(".export-*")))

    def test_full_collection_commits_only_audited_examples_and_digest(self):
        self.tasks={str(i):dict(self.tasks["beta"],id=str(i)) for i in range(9)}
        scores={t:int(t!="8") for t in self.tasks}
        for tid,score in scores.items():
            self.episode(tid,score,(CODE,)*6,True)
        write(self.source/"report.json",dict(tasks={t:dict(domain=self.tasks[t]["domain"],native_score=v,
              history=[dict(number=1,native_score=v)]) for t,v in scores.items()}))
        result=export.run(self.source,self.dest,self.tasks,False,compiler,render,visible)
        self.assertTrue(result["passed"])
        self.assertEqual((result["training_samples_written"],result["modes"]),(56,{"ACT":48,"FINISH":8}))
        path=self.dest/"train.jsonl"
        self.assertEqual(result["train_sha256"],export.old.sha(path.read_bytes()))
        self.assertEqual(set(r["task_id"] for r in export.old.lines(path)),set(self.tasks)-{"8"})
        self.assertEqual(len(result["domains"]),9)
        self.assertEqual(json.loads((self.dest/"export_audit.json").read_bytes()),result)

    def test_v5_full_export_excludes_long_rows_but_requires_terminal_evidence(self):
        self.tasks={str(i):dict(self.tasks["beta"], id=str(i)) for i in range(8)}
        write(self.source/"run_config.json", dict(stage="7A-v5", train_manifest_sha256=export.old.DIGESTS["train"],
                                                  gui_only=False, capture_bound_observations=True))
        folders = {tid:self.episode(tid, 1, (CODE,)*6, True)[0] for tid in self.tasks}
        write(self.source/"report.json",dict(tasks={t:dict(domain=self.tasks[t]["domain"], native_score=1,
              history=[dict(number=1,native_score=1)]) for t in self.tasks}))

        def limited(c):
            if c.task["id"] == "0" and c.event in ("FINISH", 2):
                return None
            return render(c)

        with patch.object(export, "STAGE_NAME", "7A-v5"):
            result = export.run(self.source, self.dest, self.tasks, False, compiler, limited, visible)
            self.assertTrue(result["passed"])
            self.assertEqual(result["training_samples_written"], 54)
            self.assertEqual(result["modes"], {"ACT":47, "FINISH":7})
            self.assertEqual(result["totals"]["terminal_candidates"], 8)
            self.assertEqual([item["event"] for item in result["excluded_over_context"]], [2, "FINISH"])
            for filename in ("bound_capture_rows.jsonl", "bound_capture_journal.jsonl"):
                path = folders["1"] / filename
                jsonl(path, [r for r in export.old.lines(path) if r["event"] != "FINISH"])
            other = self.root / "no_terminal"
            failed = export.run(self.source, other, self.tasks, False, compiler, limited, visible)
            self.assertFalse(failed["passed"])
            self.assertFalse(other.exists())

    def test_supervision_refuses_private_fields(self):
        self.episode("alpha")
        self.episode("beta")
        with self.assertRaisesRegex(ValueError,"private supervision"):
            self.smoke(lambda c:dict(render(c),private_planning_hint="private"))

    def test_truthful_unsupported_event_can_precede_verified_terminal(self):
        self.episode("alpha",0,(CODE,)*4)
        self.episode("beta",1,("unknown native action",CODE),True)
        result=self.smoke()
        self.assertTrue(result["passed"])
        self.assertEqual(result["totals"]["terminal_required"],1)
        self.assertEqual(result["modes"]["FINISH"],1)
