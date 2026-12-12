"""Split isolation, stage3B input semantics and strict terminal/provenance regressions."""
from pathlib import Path
import hashlib
import json
import tempfile
import unittest
from unittest.mock import Mock, patch

from scripts import stage7a_native_mas_to_v2_export as exp


def log(path, rows):
    path.write_text("".join(json.dumps(r)+"\n" for r in rows))


def physical(n, action, decision=None):
    base = dict(attempt=n, decision=decision or n, source="main_loop", action=action)
    return [dict(**base, stage="attempt"), dict(**base, stage="returned")]


class ExportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.native = self.root / "native"
        self.native.mkdir()
        self.task = dict(id="sample", domain="os", instruction="Select the button.", split="train")
        self.click = "pyautogui.click(12, 15)"
        self.done = "DONE (terminate)"
        self.trajectory = [dict(step_num=1, action=self.click, response="Thought: The button is visible.\nAction: click()", done=False),
                           dict(step_num=2, action="WAIT", response="", done=False),
                           dict(step_num=3, action=self.done, done=True)]
        log(self.native / "traj.jsonl", self.trajectory)
        log(self.root / "environment_actions.jsonl", physical(1,self.click)+physical(2,"WAIT"))

    def frame(self, event, decision, action):
        from PIL import Image
        from stateguard.dagger.contracts import canonical, Snapshot
        seq = decision
        frame = self.root / ("observation_"+str(seq)+".png")
        Image.new("RGB", (1920, 1080)).save(frame)
        digest = exp.sha(frame.read_bytes())
        geo = exp.boxes_path(frame)
        geo.parent.mkdir(exist_ok=True)
        geo.write_text(json.dumps(dict(status="observed",image_sha256=digest,sequence=seq,width=1920,height=1080,boxes=[])))
        data = dict(task_id="sample", domain="os", split="train", instruction=self.task["instruction"],
                    scope={"episode_id": self.root.name}, actual_history=[], student_memory={}, progress_alert=None,
                    observation=dict(sequence=seq,image=str(frame),image_sha256=digest, controls="button"))
        snap = Snapshot(canonical(data))
        return dict(event=event, decision=decision, native_action_sha256=exp.sha(action.encode()),
                    frame_phase="terminal" if event=="FINISH" else "pre_action", observed_ns=decision*10,
                    decision_dispatched_ns=decision*10+1, snapshot_id=snap.id, snapshot=data)

    def test_frozen_split_hashes_and_gimp_exclusion(self):
        a,b=exp.manifest("train"),exp.manifest("test")
        self.assertEqual((len(a),len(b)),(54,80))
        self.assertFalse(a.keys() & b.keys())
        self.assertNotIn("gimp",{t["domain"] for t in a.values()})

    def test_raw_legacy_trajectory_cannot_become_training_data(self):
        (self.native/"trajectory.html").write_text("<img src='annotated'>")
        initial = sorted(p.relative_to(self.root) for p in self.root.rglob("*"))
        build, emit = Mock(), Mock()
        stats = exp.task_samples(self.root,self.native,self.task,build,emit)
        self.assertEqual(stats["returned_environment_steps"],2)
        self.assertEqual(stats["excluded"],{"missing_bound_pre_action_observation":1,"native_wait":1})
        self.assertEqual(stats["finish_exclusion"],"missing_bound_terminal_observation")
        build.assert_not_called()
        emit.assert_not_called()
        self.assertEqual(initial,sorted(p.relative_to(self.root) for p in self.root.rglob("*")))

    def test_mismatched_return_fails(self):
        physical_rows = physical(1,self.click)
        physical_rows[-1]["action"] = "WAIT"
        log(self.root/"environment_actions.jsonl",physical_rows)
        with self.assertRaisesRegex(ValueError,"disagree"):
            exp.returned_steps(self.root)

    def test_orphan_capture_fails(self):
        log(self.root/"v2_public_steps.jsonl",[{"event":9}])
        with self.assertRaisesRegex(ValueError,"without returned"):
            exp.task_samples(self.root,self.native,self.task,Mock(),Mock())

    def test_future_observation_clock_fails(self):
        cap=self.frame(1,1,self.click)
        cap["observed_ns"]=100
        with self.assertRaisesRegex(ValueError,"clock"):
            exp.public_snapshot(self.root,self.task,cap,1,1,self.click)

    def test_cross_frame_geometry_fails(self):
        cap=self.frame(1,1,self.click)
        path=exp.boxes_path(cap["snapshot"]["observation"]["image"])
        data=exp.read(path); data["sequence"]=11;path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError,"geometry"):
            exp.public_snapshot(self.root,self.task,cap,1,1,self.click)

    def test_terminal_has_own_last_frame_and_cannot_raise_action_coverage(self):
        cap=self.frame("FINISH",3,self.done)
        # A valid terminal-only episode can occur when the target state already holds.
        log(self.root/"environment_actions.jsonl",[])
        log(self.native/"traj.jsonl",[self.trajectory[-1]])
        log(self.root/"v2_public_steps.jsonl",[cap])
        accepted=[]
        build=lambda task,snap,decision,thought,code: (dict(target=decision,thought=thought),None)
        record=exp.task_samples(self.root,self.native,self.task,build,accepted.append)
        self.assertEqual((record["accepted_act"],record["accepted_finish"]),(0,1))
        self.assertEqual(accepted[0]["target"],{"mode":"FINISH","actions":[]})
        report=exp.summarize({"sample":dict(domain="os",**record)},True)
        self.assertIsNone(report["action_coverage"])
        self.assertFalse(report["passed"])

    def test_nonterminal_score_does_not_invent_finish(self):
        log(self.native/"traj.jsonl",self.trajectory[:-1])
        stats=exp.task_samples(self.root,self.native,self.task,Mock(),Mock())
        self.assertEqual(stats["finish_exclusion"],"no_final_native_done")

    def test_bad_attempt_id_or_source_fails(self):
        other=self.root/"other"
        other.mkdir()
        (other/"file").write_text("x")
        enlace=self.native/"file"
        enlace.symlink_to(other/"file")
        with self.assertRaisesRegex(ValueError,"outside"):
            exp.contained(self.native,enlace)
        data=self.frame(1,1,self.click)
        with self.assertRaisesRegex(ValueError,"bind"):
            exp.public_snapshot(self.root,self.task,data,1,2,self.click)

    def test_unknown_teacher_text_cannot_enter_public_description(self):
        response="Thought: My private trace contains a secret and the button.\nAction: click()"
        self.assertEqual(exp.public_intent(response,[{"op":"click"}],"button"), "The button is visible. Select the visible control.")
        self.assertNotIn("secret",exp.public_intent(response,[{"op":"click"}],""))
        self.assertIsNone(exp.public_intent("Action: click()",[{"op":"click"}],"button"))

    def test_unknown_source_path_cannot_be_exported_as_train(self):
        with patch.object(exp.sys,"addaudithook"), patch.dict(exp.os.environ,CUDA_VISIBLE_DEVICES=""):
            with self.assertRaisesRegex(ValueError,"Unregistered source"):
                exp.main(["--run",str(self.root)])
            with self.assertRaisesRegex(ValueError,"Unregistered source"):
                exp.main(["--run",str(self.root),"--dry-run-audit-only"])

    def test_non_full_score_or_missing_registry_cannot_yield(self):
        task=self.task
        conf={"stage":"7A","gui_only":False,"train_manifest_sha256":exp.DIGESTS["train"]}
        (self.root/"run_config.json").write_text(json.dumps(conf))
        (self.root/"report.json").write_text(json.dumps({"tasks":{"sample":{"domain":"os","native_score":0.5}}}))
        self.assertEqual(list(exp.canonical_successes(self.root,{"sample":task},False)),[])
        with self.assertRaisesRegex(ValueError,"foreign"):
            list(exp.canonical_successes(self.root,{"sample":task,"different":task},False))

    def test_score_must_agree_with_native_result_and_attempt_number(self):
        success=dict(domain="os",native_score=1,history=[dict(number=1,native_score=None),dict(number=2,native_score=1)])
        (self.root/"report.json").write_text(json.dumps({"tasks":{"sample":success}}))
        (self.root/"run_config.json").write_text(json.dumps(dict(stage="7A",gui_only=False,train_manifest_sha256=exp.DIGESTS["train"])))
        for num in (1,2):
            folder=self.root/"attempts/sample"/str(num)
            folder.mkdir(parents=True)
            (folder/"attempt.json").write_text(json.dumps(dict(task_id="sample",attempt_id=str(num),attempt_number=num,
                        native_result_dir="native",status="scored" if num==2 else "unscored",native_score=1 if num==2 else None)))
        native=folder/"native"; native.mkdir()
        (native/"result.txt").write_text("0.0")
        with self.assertRaisesRegex(ValueError,"native score"):
            list(exp.canonical_successes(self.root,{"sample":self.task},False))
        (native/"result.txt").write_text("1.0")
        found=list(exp.canonical_successes(self.root,{"sample":self.task},False))
        self.assertEqual(found,[(self.task,folder,native)])

    def test_native_tool_decode_is_literal_and_single(self):
        self.assertEqual(exp.recorded_tool("Thought: Select this window.\nAction: open_app(app='libreoffice_calc')"),
                         {"op":"open_app","app":"libreoffice_calc"})
        office=exp.recorded_tool("Action: calc_set_cell(sheet='Sheet1', row=1)")
        self.assertEqual((office["name"],json.loads(office["arguments"])),("calc_set_cell",{"sheet":"Sheet1","row":1}))
        for inp in ("Action: open_app(app=x())", "Action: open_app(**args)", "Action: open_app(app='x'); click()"):
            self.assertIsNone(exp.recorded_tool(inp))

    def test_action_bound_to_a_real_return_is_emitted_once(self):
        response="Thought: The window is visible.\nAction: open_app(app='libreoffice_calc')"
        log(self.root/"environment_actions.jsonl",physical(1,"native launch"))
        log(self.native/"traj.jsonl",[dict(step_num=1,action="native launch",response=response)])
        cap=self.frame(1,1,"native launch")
        log(self.root/"v2_public_steps.jsonl",[cap])
        build=Mock(return_value=(dict(target="validated"),None))
        rows=[]
        detail=exp.task_samples(self.root,self.native,self.task,build,rows.append)
        self.assertEqual((len(rows), detail["accepted_act"],detail["atom_types"]),(1,1,{"open_app":1}))
        self.assertEqual(build.call_args.args[2],{"mode":"ACT","actions":[{"op":"open_app","app":"libreoffice_calc"}]})
        self.assertEqual(build.call_args.args[4],"native launch")

    def test_absent_geometry_is_excluded_and_reported(self):
        cap=self.frame(1,1,self.click)
        exp.boxes_path(cap["snapshot"]["observation"]["image"]).unlink()
        log(self.root/"v2_public_steps.jsonl",[cap])
        build,emit=Mock(),Mock()
        detail=exp.task_samples(self.root,self.native,self.task,build,emit)
        self.assertEqual(detail["excluded"],{"missing_frame_geometry":1,"native_wait":1})
        build.assert_not_called()
        emit.assert_not_called()

    def test_forged_prior_native_history_is_rejected(self):
        cap=self.frame(2,2,self.click)
        with self.assertRaisesRegex(ValueError,"omits"):
            exp.public_snapshot(self.root,self.task,cap,2,2,self.click,{1:{"mode":"PROBE","actions":[]}})
