"""Native training worker. Imports Docker and the deployed MAS only inside the live entry."""
from collections import Counter
from contextlib import ExitStack, contextmanager
import hashlib
import io
import json
import os
from pathlib import Path
import re
import signal
import sqlite3
import sys
import time
import traceback
from types import SimpleNamespace
from unittest.mock import patch

from integrations.structagent.overlay import lib_episode_budget as collection_episode
from stage4_offline import CODE, LIMITS, OFFICIAL_TRAIN_SHA256, PAPER, TASK_ID, digest, jsonl, read, registered_rows, require, write
from stage4_offline_export import source_operations, target_from_code
from stateguard.dagger.export_filter import recovery_wait_response


def append(path,row):
    with path.open("a") as out:
        out.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+"\n")


def gui_environment(env):
    """Expose UI observations and metered desktop steps to the GUI-only native policy."""
    controller=SimpleNamespace(get_screenshot=env.controller.get_screenshot,
                               get_accessibility_tree=env.controller.get_accessibility_tree)
    def observe():
        return dict(screenshot=controller.get_screenshot(),accessibility_tree=controller.get_accessibility_tree(),terminal=None)
    return SimpleNamespace(controller=controller,_get_obs=observe,step=env.step)


class Allowance:
    """COUNT of committed tickets is a crash-safe upper bound even between SDK reservation and send."""
    def __init__(self,root):
        self.path=root/"teacher_allowance.sqlite"

    @contextmanager
    def database(self):
        db=sqlite3.connect(self.path,timeout=30,isolation_level=None)
        try:
            yield db
        finally:
            db.close()

    def initialize(self):
        with self.database() as db:
            db.execute("CREATE TABLE IF NOT EXISTS tickets (id INTEGER PRIMARY KEY, attempt_id TEXT NOT NULL, "
                       "request_sha256 TEXT NOT NULL, reserved_unix REAL NOT NULL)")

    def used(self):
        with self.database() as db:
            return db.execute("SELECT COUNT(*) FROM tickets").fetchone()[0]

    def reserve(self,attempt_id,request_sha,limit):
        with self.database() as db:
            db.execute("BEGIN IMMEDIATE")
            count=db.execute("SELECT COUNT(*) FROM tickets").fetchone()[0]
            if limit is not None and count >= limit:
                db.rollback()
                return False
            db.execute("INSERT INTO tickets(attempt_id,request_sha256,reserved_unix) VALUES(?,?,?)",
                       (attempt_id,request_sha,time.time()))
            db.commit()
            return True


class Recorder:
    def __init__(self,directory,task,gui_only,budget):
        self.directory,self.task,self.gui_only,self.budget=directory,task,gui_only,budget
        self.frames=directory/"public_frames"
        self.frames.mkdir()
        self.history=[]
        self.seq=0
        self.operations=[]
        self.recovery_wait=None

    def snapshot(self,raw,history):
        from PIL import Image
        from stateguard.dagger.contracts import Snapshot,Observation,Scope
        image=raw.get("screenshot")
        if not isinstance(image,(bytes,bytearray)) or not image:
            return None
        try:
            with Image.open(io.BytesIO(image)) as frame:
                if frame.format!="PNG" or frame.size!=(1920,1080):
                    return None
                frame.verify()
        except (OSError,ValueError,SyntaxError):
            return None
        controls=raw.get("accessibility_tree") or ""
        if isinstance(controls,dict):
            controls=controls.get("AT_SPI",controls.get("accessibility_tree",""))
        if isinstance(controls,str) and controls.lstrip().startswith("<"):
            from mm_agents.structagent.utils.a11y_tree.accessibility_tree_handle import linearize_accessibility_tree
            try:
                controls=linearize_accessibility_tree(controls,platform="Ubuntu")
            except Exception:
                controls=""
        self.seq+=1
        frame=self.frames/f"{self.seq:05d}.png"
        frame.write_bytes(image)
        observation=Observation(self.seq,str(frame),hashlib.sha256(image).hexdigest(),
                                controls if isinstance(controls,str) else "")
        memory={} if not history else dict(last_event=history[-1]["event"],last_execution_status=history[-1]["status"])
        return Snapshot.build(task_id=self.task["id"],domain=self.task["domain"],instruction=self.task["instruction"],
                scope=Scope(self.directory.name),observation=observation,history=history,memory=memory,progress_alert=None,
                round_id=0,student_version="S0",split="train")

    def observe_public(self,raw,env):
        # The native policy uses observation_type=screenshot. S0 also observes
        # public control rows; retrieve them at this same pre-action boundary.
        raw=dict(raw)
        if raw.get("accessibility_tree") is None and env is not None:
            try:
                raw["accessibility_tree"]=env.controller.get_accessibility_tree()
            except Exception as exc:
                append(self.directory/"public_observation_errors.jsonl",
                       dict(decision=self.budget.decisions,environment_attempt=self.budget.attempts,
                            a11y_error=type(exc).__name__))
        return raw

    def record(self,key,snapshot,action,source,status,attempt=None,operations=()):
        entry=dict(step_id=self.directory.name+"-"+key,environment_attempt=attempt,decision=self.budget.decisions,
                   source=source,status=status,action=action,snapshot_id=snapshot.id if snapshot else None,
                   student_input=snapshot.data() if snapshot else None,source_operations=list(operations))
        if source=="main_loop" and action=="WAIT":
            entry["recovery_wait"]=self.recovery_wait
        append(self.directory/"offline_steps.jsonl",entry)

    def record_policy_stop(self, stop):
        reason = stop.reason
        if reason == "verification_budget" and str(stop.details.get("explanation", "")).startswith(
                "Progressive verification unknown: JSONDecodeError:"):
            reason = "progressive_verifier_json_exhausted"
        elif reason != "empty_type_compiled_without_action":
            return False
        self.budget.reason = reason
        write(self.directory/"policy_stop.json", dict(reason=reason, native_reason=stop.reason,
              details=stop.details, decision=self.budget.decisions, environment_attempt=self.budget.attempts))
        return True

    def wrap_env(self,original):
        def step(env,action,*args,**kwargs):
            if not self.budget.collecting:
                return original(env,action,*args,**kwargs)
            number=self.budget.attempts
            source="main_loop" if self.budget.outer else "internal"
            operations=self.operations if self.budget.outer else ()
            target,reason=target_from_code(action,operations)
            if self.gui_only and reason:
                self.record(str(number),None,action,source,"gui_rejected",number,operations)
                if (reason == "outside_student_action_schema" and "type" in operations
                        and isinstance(action, str) and action.strip() == "import pyautogui\nimport time"):
                    raise collection_episode.EpisodeStopped("empty_type_compiled_without_action",
                                                            source_operations=list(operations))
                # Never pass the compiled script to DesktopEnv. Native task handling retains the failure.
                raise ValueError("GUI-only training policy proposed a non-student action")
            before=None
            try:
                before=self.snapshot(self.observe_public(env._get_obs(),env),self.history[-8:])
                result=original(env,action,*args,**kwargs)
            except BaseException:
                self.record(str(number),before,action,source,"error",number,operations)
                raise
            self.record(str(number),before,action,source,"returned",number,operations)
            raw=result[0].get("screenshot") if isinstance(result[0],dict) else None
            event=f"env_{number}"
            history=dict(event=event,executed_by="full_mas",status="executed" if target else "executed_outside_student_schema",
                         after_ref=hashlib.sha256(raw).hexdigest() if isinstance(raw,bytes) else None,
                         observation_sequence=self.seq)
            if target is not None:
                history["decision"]=target
            self.history.append(history)
            return result
        return step

    def agent(self,base):
        from integrations.structagent.dagger import FusionTeacherBackend,GUI_ONLY_PLANNER_NOTICE
        if self.gui_only:
            base=FusionTeacherBackend._make_label_agent(SimpleNamespace(gui_only=True),base,[])
        recorder=self
        class RecordingAgent(base):
            def predict(self,instruction,obs,*args,**kwargs):
                # Save only existing public input to handle native planner DONE, which can bypass env.step.
                n=recorder.budget.attempts
                recorder.operations=[]
                recorder.recovery_wait=None
                history=recorder.history[-8:]
                env=kwargs.get("env",args[0] if args else None)
                raw=recorder.observe_public(dict(screenshot=obs.get("screenshot"),accessibility_tree=obs.get("accessibility_tree")),env)
                if recorder.gui_only:
                    instruction=instruction+GUI_ONLY_PLANNER_NOTICE
                    if env is not None:
                        public=gui_environment(env)
                        if "env" in kwargs:
                            kwargs=dict(kwargs,env=public)
                        else:
                            args=(public,*args[1:])
                result=super().predict(instruction,obs,*args,**kwargs)
                recorder.operations=source_operations(result[0])
                recorder.recovery_wait=recovery_wait_response(result[0])
                if getattr(self,"all_done_after_step",False):
                    same=(n==recorder.budget.attempts)
                    before=recorder.snapshot(raw,history) if same else None
                    recorder.record("done-"+str(recorder.budget.decisions),before,"DONE","planner_done",
                                    "returned" if same else "ambiguous_after_internal_action")
                return result
        return RecordingAgent


def protected_run(path):
    root=Path(path).resolve()
    require(root.is_relative_to((PAPER/"stage4_pipeline").resolve()) and root!=PAPER/"stage4_pipeline",
            "Use a dedicated collection under SG_PAPER_ROOT/stage4_pipeline")
    return root


def run_episode(run,directory,task,cfg,row,client,native,core,guard,meter):
    from mm_agents.structagent.utils.llm_client import LLMClient
    import full_mas_sampling as sampling
    import official_provider_lock as lock
    import official_test_receipts as receipts
    import osworld_assets
    import watch_calibration_host as watcher
    from full_mas_table import tally_http,token_summary

    budget=native.Budget(directory/"environment_actions.jsonl")
    recorder=Recorder(directory,task,cfg["gui_only"],budget)
    quota=Allowance(run)
    denied=Counter()
    verify=sampling.verify_body
    def price(*args,**kwargs):
        result=verify(*args,**kwargs)
        if result["port"]==8112 and not quota.reserve(directory.name,result["request_sha256"],cfg["max_teacher_http"]):
            denied["8112"]+=1
            raise native.WallStop("collection teacher HTTP quota")
        return result

    peers=row["peer_attempt_ids"]
    receipt=directory/"native_http.jsonl"
    wires=directory/"native_sampling.jsonl"
    result=directory/row["native_result_dir"]
    try:
        with lock.read_only_flock(lock.SHARED_LOCK,180):
            core.inventory(client,guard,peers)
            require(Path(client.info()["DockerRootDir"]).resolve().is_relative_to("/data"),"Docker root outside data")
        health=core.sample_host(guard,watcher)
        assets=osworld_assets.stage_task(run/"train_manifest.json",task["id"],PAPER/"stage1_resources/files",directory/"cache")
        (directory/"logs").mkdir()
        (directory/"evaluation_examples").symlink_to(core.NATIVE/"evaluation_examples",target_is_directory=True)
        write(directory/"selected_tasks.json",{task["domain"]:[task["id"]]})
        os.environ["FUSION_RUN_DIR"]=str(directory)
        if cfg["gui_only"]:
            os.environ["DOMAIN_CODING_GATE"]="1"
        transport=meter.verify_installed_sdk(directory)  # installed SDK MockTransport, outside policy receipts
        settings=native.load_module(core.NATIVE/"scripts/run_fusion_local60.py","offline_native_settings")
        lib,one,cmd,entry,opts=core.bounded_loop(native,budget,directory,settings,
                policy_stop=(collection_episode.EpisodeStopped, recorder.record_policy_stop))
        write(directory/"config.json",dict(gui_only=cfg["gui_only"],assets=assets,sdk=transport,command=cmd,
                                          limits=LIMITS,host=health,manifest_sha256=cfg["manifest_sha256"]))
        runner=entry["run_env_tasks"]
        env=entry["DesktopEnv"]
        with ExitStack() as hooks:
            hooks.enter_context(meter.meter_native_http(receipt,task["id"]))
            hooks.enter_context(patch.object(sampling,"verify_body",price))
            hooks.enter_context(sampling.lock_sampling(wires,LLMClient))
            if cfg["gui_only"]:
                from stage4_collect_guard import gui_policy
                def rejected(names):
                    append(directory/"gui_rejections.jsonl",dict(decision=budget.decisions,operations=names))
                hooks.enter_context(gui_policy(entry["StructAgent"],rejection_sink=rejected,instruction=task["instruction"]))
            hooks.enter_context(lock.native_provider_lock())
            hooks.enter_context(core.enforce_container(client,peers,directory,cfg["run_commit"],guard,receipts,native))
            hooks.enter_context(patch.object(env,"step",budget.meter_steps(recorder.wrap_env(env.step))))
            hooks.enter_context(patch.dict(runner.__globals__,{"StructAgent":recorder.agent(entry["StructAgent"])}))
            hooks.enter_context(patch.object(lib,"run_single_example",one))
            hooks.enter_context(native.deadline(LIMITS["seconds"],budget))
            row["native_policy_started"]=True
            write(directory/"attempt.json",row)
            runner(native.OneTask(task),opts,[])
    except native.WallStop:
        budget.reason="seconds"
    except native.ScoreTimeout:
        row["scoring_cleanup_timeout"]=True
    finally:
        try:
            with lock.read_only_flock(lock.SHARED_LOCK,180):
                receipts.cleanup_attempt(client,directory,cfg["run_commit"])
                core.inventory(client,guard,peers)
        except BaseException as exc:
            raise sampling.Boundary("Failed to verify training attempt VM cleanup: "+repr(exc)) from exc
        finally:
            row.update(decisions=budget.decisions,environment_attempts=budget.attempts,executed_actions=budget.executed,
                       budget_reason="teacher_http_limit" if denied else budget.reason,teacher_denied=denied["8112"])
        if not row["native_policy_started"]:
            receipt.touch(exist_ok=True)
            wires.touch(exist_ok=True)
        try:
            counts=meter.summarize_native_http([receipt])
            seen=Counter(str(e["port"]) for e in jsonl(wires))
            logical=native.check_episode_meter(receipt,result/"runtime.log",decisions=0)["logical_calls_in_runtime_log"]
            require(all(counts[p]["http_calls"]==seen[p] and logical[p]<=seen[p]+denied[p] for p in counts),
                    "Native wire/SDK/log receipt coverage differs")
            usage=tally_http(receipt,task["id"])
            row.update(http_dispatch_count_complete=True,service_usage={p:token_summary(c) for p,c in usage.items()},
                       interrupted_requests_count=sum(c["interrupted_requests_count"] for c in usage.values()))
        except Exception as exc:
            raise sampling.Boundary("Missing native metering evidence: "+repr(exc)) from exc
    row["native_score"]=core.native_score(result/"result.txt")
    if row["native_score"] is None:
        row["error"]=core.reason_for_missing(result)


def worker(opts):
    import fcntl
    import full_mas_task as core
    import official_shadow_guard as guard

    guard.require_host()
    run=protected_run(opts.run)
    cfg=read(run/"run_config.json")
    require(cfg["manifest_sha256"]==digest(run/"train_manifest.json"),"Worker manifest changed")
    require(TASK_ID.fullmatch(opts.task_id) and re.fullmatch("[0-9a-f]{32}",opts.attempt_id),"Invalid attempt ID")
    d=run/"attempts"/opts.task_id/opts.attempt_id
    require(d.resolve()==d,"Unsafe attempt directory")
    row=read(d/"attempt.json")
    task,=[t for t in registered_rows(run,cfg) if t["id"]==opts.task_id]
    expected=dict(task_id=task["id"],domain=task["domain"],attempt_id=d.name,status="queued",run_commit=cfg["run_commit"],
                  manifest_sha256=cfg["manifest_sha256"])
    require(all(row.get(k)==v for k,v in expected.items()),"Training worker registration differs")
    peers=row["peer_attempt_ids"]
    require(len(peers)==len(set(peers)) and 1<=len(peers)<=2 and d.name in peers
            and all(re.fullmatch("[0-9a-f]{32}",a) for a in peers), "Invalid training peers")
    os.umask(0o027)
    os.chdir(d)
    with (d/"worker.lock").open("a") as owner:
        fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
        require(read(d/"attempt.json")["status"]=="queued","Training attempt already started")
        write(d/"pid.json",dict(pid=os.getpid(),start_ticks=int(Path("/proc/self/stat").read_text().rsplit(")",1)[1].split()[19]),
                               process_group=os.getpgrp(),attempt_id=d.name))
        row.update(started_unix=time.time(),status="running",native_policy_started=False,http_dispatch_count_complete=False,
                   native_result_dir=str(Path("results/pyautogui/screenshot")/("vllm_qwen35-vl_planner_"+d.name)/task["domain"]/task["id"]))
        write(d/"attempt.json",row)
        def stop(signum,frame):
            raise SystemExit(f"Training worker interrupted: {signum}")
        signal.signal(signal.SIGTERM,stop)
        try:
            require(PAPER.stat().st_dev!=Path("/").stat().st_dev and guard.PAPER==PAPER,"Expected data volume")
            core.verify_files(core.M2,core.M2_HASHES)
            core.verify_files(core.NATIVE,core.NATIVE_HASHES)
            task_path=core.NATIVE/task["task_path"]
            require(task_path.resolve()==task_path and digest(task_path)==task["task_sha256"],"Native task bytes differ")
            if cfg["training_universe_sha256"]!=OFFICIAL_TRAIN_SHA256:
                from osworld_offline_split import exported,task_info
                from osworld_assets import load_index
                spec=read(task_path)
                require((spec["id"],spec["instruction"])==(task["id"],task["instruction"]),"Native task metadata differs")
                evaluators=core.NATIVE/"desktop_env/evaluators"
                _,assets=task_info(spec,task["domain"],load_index(CODE/"manifests/osworld_v1/hf_index.json"),
                                   exported(evaluators/"getters/__init__.py"),exported(evaluators/"metrics/__init__.py"))
                require(assets==[{k:v for k,v in a.items() if k!="sha256"} for a in task["offline_assets"]],
                        "Declared cache differs from native setup and evaluator")
            sys.path[:0]=[str(core.M2),str(core.NATIVE),str(core.NATIVE/"vendor")]
            # The native strategy imports this top-level name. Bind the checked-in
            # episode boundary before loading the deployed agent in this one-task process.
            require(sys.modules.setdefault("lib_episode_budget", collection_episode) is collection_episode,
                    "A different native episode boundary was already imported")
            import native_task as native
            import native_http_meter as meter
            require(native.VM.is_file() and native.PAPER==PAPER,"Missing frozen native VM base")
            sys.addaudithook(native.guard_workspace)
            def offline_network(event,args):
                if event in ("socket.connect","socket.sendto") and isinstance(args[1],tuple):
                    port=args[1][1]
                elif event=="socket.getaddrinfo":
                    port=args[1]
                else:
                    return
                if str(port)=="8114":
                    raise core.Boundary("Offline Full MAS cannot access the isolated LoRA endpoint")
                core.enforce_network(event,args)
            sys.addaudithook(offline_network)
            guard.isolate(calibration_threads=False)
            settings=native.load_module(core.NATIVE/"scripts/run_fusion_local60.py","offline_settings")
            native.set_environment(settings)
            home=d/"home";home.mkdir()
            os.environ.update(HOME=str(home),XDG_CONFIG_HOME=str(home/".config"),XDG_DATA_HOME=str(home/".local/share"),
                              HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",NO_PROXY="*",TOKENIZERS_PARALLELISM="false",
                              OMP_NUM_THREADS="16",MKL_NUM_THREADS="16",OPENBLAS_NUM_THREADS="16",SG_DETECTOR_TORCH_THREADS="16")
            import docker
            client=docker.from_env()
            try:
                run_episode(run,d,task,cfg,row,client,native,core,guard,meter)
            finally:
                client.close()
        except BaseException as exc:
            row["error"]=type(exc).__name__+": "+str(exc)
            (d/"exception.txt").write_text(traceback.format_exc())
            if not row["native_policy_started"] or isinstance(exc,(core.Boundary,guard.Stop)) or type(exc).__name__=="IsolationStop":
                row["status"]="boundary_stop"
        if row["status"]!="boundary_stop":
            row["status"]="scored" if row.get("native_score") is not None else "unscored"
        row["ended_unix"]=time.time()
        write(d/"attempt.json",row)
        return 2 if row["status"]=="boundary_stop" else 0
