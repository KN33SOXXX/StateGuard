"""Run one charged Stage 3B native Full MAS attempt on the frozen official test split."""
import argparse
from collections import Counter
from contextlib import ExitStack, contextmanager
import fcntl
import hashlib
import inspect
import ipaddress
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import traceback
from unittest.mock import patch

from full_mas_sampling import Boundary, MODELS, WIRE, lock_sampling, sampling_profile

PAPER = Path("/data/qin/projects/StructAgent-opd-pilot-20261125/paper_runs/osworld_v1")
OFFICIAL = PAPER / "official_v1_code"
MAS = PAPER / "official_test/full_mas"
M2 = PAPER / "m2_tools"
NATIVE = Path("/data/qin/projects/StructAgent-base26-stagnation60-20261123/agent")
MANIFEST = OFFICIAL / "manifests/osworld_v1/test_manifest.json"
PUBLISHED = "83a479f0fb55ec960fc6966080975fd267c77b82"
TEST_SHA = "dc734dce1fadb5f8aefe90e73c04d7b3b7dfd3c0967da89e08784260a8a876bd"
M2_HASHES = {
    "native_task.py": "eacd76c908fa0e4242ee6a4d89917d2bdc48fe1cbba2413e7168ab6deae65286",
    "native_http_meter.py": "93d53567fa1c3e36f1377f1b520b0f6c28dc91ef08975a5f63d9bf9b33b69fd5",
    "provider_lock.py": "6e4171ed532149f903717350cc8824bbb662f247220cfa827b6943415ac4b1d6",
}
NATIVE_HASHES = {
    "lib_run_single.py": "aa989f82171eeb7981b7af05ecdb0b5717ed1b9869fb171bfe1f1ce7c6575c4a",
    "desktop_env/providers/docker/provider.py": "591112a63304e9b8bc0dba751cf5516db816a05bf4c4abb75f41c590a131047e",
    "scripts/run_fusion_local60.py": "88fa1875e0ebc00b6cff6b5315f83e3cd3026ce7310b633099aed9f1e30f3836",
    "scripts/run_structagent.py": "2fe9fcb32a8b83d068aed3cb48d5f0b2d917fcb0d67d2c87268316450aae1366",
    "lib_episode_budget.py": "612b78f6fe8ad7551784c5894ed250e6dd2f4bc2216cfd5405ec6a290a9da532",
    "desktop_env/desktop_env.py": "b8075f18ba8d3ceb033a555df59a98078f2740d48478d78f8c5ebcdbf2c092e0",
    "mm_agents/structagent/loop.py": "1ba1b0c8a5ebca08ca323c90980fb0d8caee5367c2594e1c6a2dd76676fa227d",
}
LIMITS = dict(decisions=25, environment_attempts=30, seconds=1200, native_scoring_cleanup_seconds=120)
HELPERS = ("full_mas_task.py", "full_mas_sampling.py", "full_mas_role_profile.json")


def require(condition, message):
    if not condition:
        raise Boundary(message)


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    temp = path.with_suffix(".worker-new")
    temp.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")
    temp.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def locked_profile():
    here = Path(__file__).resolve().parent
    return dict(**sampling_profile(), limits=LIMITS.copy(), native_source_sha256=NATIVE_HASHES.copy(),
                m2_source_sha256=M2_HASHES.copy(), controller_source_sha256={n:sha(here/n) for n in HELPERS},
                action_space="native_pyautogui_and_tools", training=False, detector=False,
                agent="StructAgent", native_entry="scripts/run_structagent.py:run_env_tasks",
                features=["planner","actor","verifier","done_auditor","perceiver","feasibility_verdict",
                          "ledger","failure_attribution","stuck_diagnosis","progressive_fusion"])


def verify_files(root, hashes):
    for name, expected in hashes.items():
        require(sha(root / name) == expected, "Source SHA-256 changed: " + name)


def verify_commit(root, commit, paths):
    actual = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    require(actual == commit, "Checkout differs from requested commit")
    for name in paths:
        stored = subprocess.check_output(["git", "-C", str(root), "show", commit+":"+name])
        require((root/name).read_bytes() == stored, "Source differs from Git: " + name)


def selected_task(manifest, task_id, native_root, batch):
    require(sha(manifest) == TEST_SHA, "Frozen official test manifest differs")
    pool = read(manifest)
    ids = [r["id"] for r in pool["tasks"]]
    require(len(ids) == len(set(ids)) == 80 and pool["split"] == "test"
            and pool["task_ids"] == ids, "Expected the ordered official 80")
    require(task_id in ids, "Task outside frozen test split")
    index = ids.index(task_id)
    task = pool["tasks"][index]
    require(index // 10 + 1 == batch, "Task outside registered logical batch")
    expected = Path("evaluation_examples/examples") / task["domain"] / (task_id + ".json")
    require(task["split"] == "test" and Path(task["task_path"]) == expected
            and sha(native_root/expected) == task["task_sha256"], "Native task file differs")
    return task


def registration(args, task, directory):
    require(re.fullmatch("[0-9a-f]{32}", args.attempt_id) and 1 <= args.attempt_number <= 3,
            "Invalid attempt identity or retry number")
    identity = dict(group="Full MAS", domain=task["domain"], task_id=task["id"],
                    attempt_id=args.attempt_id, attempt_number=args.attempt_number, logical_batch=args.batch,
                    run_commit=args.published_commit, test_manifest_sha256=TEST_SHA, controller_commit=args.controller_commit)
    path = directory/"attempt.json"
    if path.exists():
        row = read(path)
        require(all(row.get(k) == v for k,v in identity.items())
                and row.get("status") in {"queued","pending"} and not row.get("started_unix"),
                "Charged attempt is not the matching fresh registration")
    else:
        row = dict(identity, status="queued", created_unix=time.time(), peer_attempt_ids=[directory.name],
                   attempt_dir=str(Path("attempts")/task["id"]/directory.name))
    peers = row["peer_attempt_ids"]
    require(type(peers) is list and 1 <= len(set(peers)) == len(peers) <= 2
            and directory.name in peers and all(re.fullmatch("[0-9a-f]{32}", x) for x in peers),
            "Unexpected worker concurrency grant")
    return row


def native_score(path):
    if not path.is_file():
        return None
    try:
        value = float(path.read_text().strip())
    except ValueError as exc:
        raise Boundary("Malformed native evaluator result") from exc
    require(math.isfinite(value) and 0 <= value <= 1, "Native evaluator result outside [0,1]")
    return value


def enforce_network(event, args):
    if event in ("socket.connect", "socket.sendto") and isinstance(args[1], tuple):
        host, port = args[1][:2]
    elif event == "socket.getaddrinfo":
        host, port = args[:2]
    else:
        return
    if str(port) in ("8110","8112"):
        wire = WIRE.get()
        require(host == "127.0.0.1" and wire is not None and str(wire.url.port) == str(port),
                "Unverified model socket access")
    if host in ("localhost", "", None):
        return
    try:
        loopback = ipaddress.ip_address(host).is_loopback
    except ValueError:
        loopback = False
    require(loopback, "External host forbidden in frozen offline test")


def reconcile(meter, receipt, sampling_path, runtime_log, decisions, native):
    counts = meter.summarize_native_http([receipt])
    seen = Counter(str(json.loads(s)["port"]) for s in sampling_path.read_text().splitlines())
    require(all(seen[p] == row["http_calls"] for p,row in counts.items()), "Wire/usage receipt counts differ")
    # A decision can genuinely terminate locally before sending an HTTP request.
    # The native runtime log independently detects missed logical inference.
    check = native.check_episode_meter(receipt, runtime_log, decisions=0)
    require(check["ok"], "Native runtime contains unmeasured model requests")
    check.update(decisions=decisions, wire_counts={p: seen[p] for p in counts})
    return counts, check


def sample_host(guard, watcher):
    health = watcher.sample(*guard.baseline())
    issues = watcher.violations(health, boundary=False)
    require(not issues, "Host hard boundary: " + ", ".join(issues))
    return health


def inventory(client, guard, peers):
    # Docker may list the peer just before its owned removal. The signed
    # original IDs and statuses are still checked against every returned row.
    containers = client.containers.list(all=True, ignore_removed=True)
    return guard.split_inventory(containers, guard.baseline(), set(peers))


def enforce_container(client, peers, directory, commit, guard, receipts, native):
    from docker.models.containers import Container, ContainerCollection
    start_container = ContainerCollection.run

    def owned_start(collection, *args, **kwargs):
        # Native provider holds the shared port flock around this call.
        active = inventory(client, guard, peers)
        require(len(active) < 2 and not any(c.labels[guard.LABEL] == directory.name for c in active),
                "Native VM count or ownership differs")
        guard.resource_check()
        require(kwargs.get("devices") == ["/dev/kvm"] and not kwargs.get("device_requests")
                and kwargs.get("volumes") == {str(native.VM): {"bind":"/System.qcow2", "mode":"ro"}},
                "Native KVM devices or read-only base image differs")
        kwargs["labels"] = {**(kwargs.get("labels") or {}), guard.LABEL: directory.name}
        return start_container(collection, *args, **kwargs)

    @contextmanager
    def leases():
        with receipts.own_provider_lifecycle(directory, commit, ContainerCollection, Container), \
                patch.object(ContainerCollection, "run", owned_start):
            yield
    return leases()


def bounded_loop(native, budget, directory, settings, *, policy_stop=None):
    import lib_run_single
    require(Path(lib_run_single.__file__).resolve() == NATIVE/"lib_run_single.py", "Unexpected native loop")
    scope = dict(vars(lib_run_single), _budget=budget, _action_cap=native.ACTIONS,
                 _WallStop=native.WallStop, _EnvironmentCap=native.EnvironmentCap)
    source = native.bounded_source(inspect.getsource(lib_run_single.run_single_example))
    if policy_stop is not None:
        stop_type, record_stop = policy_stop
        scope.update(_PolicyStop=stop_type, _record_stop=record_stop)
        score = "    _budget.begin_scoring()\n"
        require(source.count(score) == 1, "Native scoring boundary changed")
        source = source.replace(score, "    except _PolicyStop as stop:\n"
                                "        if not _record_stop(stop):\n            raise\n" + score)
    exec(compile(source, str(NATIVE/"lib_run_single.py"), "exec"), scope)
    cmd, entry, args = native.native_entry(settings, directory)
    require((args.temperature, args.top_p, args.max_tokens, args.screen_width, args.screen_height,
             args.provider_name, args.observation_type) == (0, 0.9, 1500, 1920, 1080, "docker", "screenshot"),
            "Native profile differs from comparison configuration")
    return lib_run_single, scope["run_single_example"], cmd, entry, args


def reason_for_missing(native_dir):
    path = native_dir/"termination.json"
    if path.is_file():
        term = read(path)
        return str(term.get("details", {}).get("error") or term.get("reason") or "evaluator_no_score")
    path = native_dir/"traj.jsonl"
    if path.is_file():
        for line in reversed(path.read_text().splitlines()):
            row = json.loads(line)
            if row.get("Error"):
                return str(row["Error"])
    return "native_result_missing"


def episode(args, task, directory, row, native, guard, meter, receipts, watcher, lock, assets):
    import docker
    from mm_agents.structagent.utils.llm_client import LLMClient
    client = docker.from_env()
    budget = native.Budget(directory/"environment_actions.jsonl")
    native_dir = directory/row["native_result_dir"]
    pending = None
    clean_error = None
    try:
        with lock.read_only_flock(lock.SHARED_LOCK, 180):
            inventory(client, guard, row["peer_attempt_ids"])
            require(Path(client.info()["DockerRootDir"]).resolve().is_relative_to("/data"), "Docker root outside data")
        health = sample_host(guard, watcher)
        try:
            asset_count = assets.stage_task(MANIFEST, task["id"], PAPER/"stage1_resources/files", directory/"cache")
        except Exception as exc:
            raise Boundary("Frozen static material failed local verification: "+str(exc)) from exc
        (directory/"logs").mkdir()
        (directory/"evaluation_examples").symlink_to(NATIVE/"evaluation_examples", target_is_directory=True)
        write(directory/"selected_tasks.json", {task["domain"]: [task["id"]]})
        os.environ["FUSION_RUN_DIR"] = str(directory)
        try:
            sdk = meter.verify_installed_sdk(directory)
        except Exception as exc:
            raise Boundary("Installed SDK did not pass the offline transport check: "+str(exc)) from exc
        settings = native.load_module(NATIVE/"scripts/run_fusion_local60.py", "full_mas_native_settings")
        lib, run_one, command, entry, opts = bounded_loop(native, budget, directory, settings)
        write(directory/"run_config.json", dict(**locked_profile(), run_commit=PUBLISHED,
              controller_commit=args.controller_commit, test_manifest_sha256=TEST_SHA, task_sha256=task["task_sha256"],
              offline_asset_count=asset_count, native_cli=command, sdk_transport=sdk, preflight=health))
        with ExitStack() as scope:
            scope.enter_context(meter.meter_native_http(directory/"native_http.jsonl",task["id"]))
            scope.enter_context(lock_sampling(directory/"native_sampling.jsonl", LLMClient))
            scope.enter_context(lock.native_provider_lock())
            scope.enter_context(enforce_container(client, row["peer_attempt_ids"], directory, PUBLISHED, guard, receipts, native))
            scope.enter_context(patch.object(entry["DesktopEnv"],"step",budget.meter_steps(entry["DesktopEnv"].step)))
            scope.enter_context(patch.object(lib,"run_single_example",run_one))
            scope.enter_context(native.deadline(native.SECONDS, budget))
            row["native_policy_started"] = True
            write(directory/"attempt.json",row)
            entry["run_env_tasks"](native.OneTask(task), opts, [])
    except native.WallStop:
        budget.reason = "seconds"
    except native.ScoreTimeout:
        row["scoring_cleanup_timeout"] = True
    except BaseException as exc:
        pending = exc
    finally:
        try:
            with lock.read_only_flock(lock.SHARED_LOCK, 180):
                receipts.cleanup_attempt(client,directory,PUBLISHED)
                inventory(client, guard, row["peer_attempt_ids"])
            row["baseline_preserved"] = True
        except BaseException as exc:
            clean_error = exc
        finally:
            client.close()
        row.update(decisions=budget.decisions,environment_attempts=budget.attempts,executed_actions=budget.executed,
                   repeated_actions=budget.repeats,done_claimed=budget.done_claimed,budget_reason=budget.reason,
                   scoring_started_unix=budget.scoring_started_unix,action_sources=budget.sources)
        http, sampling = directory/"native_http.jsonl", directory/"native_sampling.jsonl"
        if not row["native_policy_started"]:
            # Native task dispatch was never entered. The isolated SDK probe uses a different receipt.
            for journal in (http,sampling):
                journal.touch(exist_ok=True)
        require(http.is_file() and sampling.is_file(), "Missing native transport evidence")
        try:
            row["service_usage"], row["meter_guard"] = reconcile(meter,http,sampling,native_dir/"runtime.log",
                                                                 budget.decisions,native)
            row["http_dispatch_count_complete"] = True
        except Exception as exc:
            raise Boundary("Cannot reconcile native request evidence: "+repr(exc)) from exc
        if clean_error:
            raise Boundary("Unable to validate owned VM cleanup: "+repr(clean_error)) from clean_error
    row["native_score"] = native_score(native_dir/"result.txt")
    if pending:
        raise pending
    if row["native_score"] is None:
        row["error"] = reason_for_missing(native_dir)


def run(args):
    require(args.published_commit == PUBLISHED and re.fullmatch("[a-f0-9]{40}",args.controller_commit),
            "Invalid official or controller revision")
    sys.path.insert(0, str(OFFICIAL/"scripts"))
    import official_shadow_guard as guard
    guard.require_host()
    require(PAPER == guard.PAPER and PAPER.stat().st_dev != Path("/").stat().st_dev,
            "Unexpected paper data filesystem")
    require(re.fullmatch("[a-f0-9]{32}",args.attempt_id), "Invalid attempt ID")
    task = selected_task(MANIFEST, args.task_id, NATIVE, args.batch)
    directory = MAS/"attempts"/task["id"]/args.attempt_id
    require(directory.resolve() == directory and directory.is_relative_to(PAPER), "Attempt path crosses a link")
    directory.mkdir(parents=True, exist_ok=True)
    os.chdir(directory)
    with (directory/"worker.lock").open("a") as owner:
        fcntl.flock(owner,fcntl.LOCK_EX | fcntl.LOCK_NB)
        row = registration(args, task, directory)
        start_ticks = Path("/proc/self/stat").read_text().rsplit(")",1)[1].split()[19]
        write(directory/"pid.json", dict(pid=os.getpid(),start_ticks=int(start_ticks),
              process_group=os.getpgrp(),attempt_id=args.attempt_id))
        native_dir = Path("results/pyautogui/screenshot")/("vllm_qwen35-vl_planner_"+args.attempt_id)/task["domain"]/task["id"]
        row.update(started_unix=time.time(), ended_unix=None, status="running", limits=LIMITS,
                   native_result_dir=str(native_dir), native_score=None, native_policy_started=False,
                   http_dispatch_count_complete=False, decisions=0, environment_attempts=0,
                   executed_actions=0,repeated_actions=0,done_claimed=False,budget_reason=None)
        write(directory/"attempt.json",row)
        try:
            ctrl_root = Path(__file__).resolve().parents[1]
            verify_commit(ctrl_root,args.controller_commit,["scripts/"+n for n in HELPERS])
            official_files = ["scripts/"+n for n in ("official_shadow_guard.py","official_test_receipts.py",
                              "official_provider_lock.py","watch_calibration_host.py","osworld_assets.py")]
            verify_commit(OFFICIAL,PUBLISHED,official_files)
            verify_files(M2,M2_HASHES)
            verify_files(NATIVE,NATIVE_HASHES)
            sys.path[:0] = [str(M2),str(NATIVE),str(NATIVE/"vendor")]
            import native_task as native
            import native_http_meter as meter
            import official_test_receipts as receipts
            import official_provider_lock as lock
            import watch_calibration_host as watcher
            import osworld_assets as assets
            require(native.VM.is_file() and native.REPO == NATIVE and native.PAPER == PAPER, "Native roots differ")
            sys.addaudithook(native.guard_workspace)
            sys.addaudithook(enforce_network)
            settings = native.load_module(NATIVE/"scripts/run_fusion_local60.py","full_mas_setup")
            guard.isolate(calibration_threads=False)
            native.set_environment(settings)
            home = directory/"home"
            home.mkdir()
            os.environ.update(HOME=str(home), XDG_CONFIG_HOME=str(home/".config"), XDG_DATA_HOME=str(home/".local/share"),
                              HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1", NO_PROXY="*",OMP_NUM_THREADS="16",
                              MKL_NUM_THREADS="16",OPENBLAS_NUM_THREADS="16")
            episode(args,task,directory,row,native,guard,meter,receipts,watcher,lock,assets)
        except BaseException as exc:
            row["error"] = type(exc).__name__+": "+str(exc)
            (directory/"exception.txt").write_text(traceback.format_exc())
            if not row["native_policy_started"] or isinstance(exc,(Boundary,guard.Stop)) or type(exc).__name__ == "IsolationStop":
                row["status"] = "boundary_stop"
        if row.get("error"):
            row["error_fingerprint"] = hashlib.sha256(row["error"].encode()).hexdigest()
        if row["status"] != "boundary_stop":
            row["status"] = "scored" if row["native_score"] is not None else "unscored"
        row["ended_unix"] = time.time()
        write(directory/"attempt.json",row)
        if row["status"] == "boundary_stop":
            write(directory/"boundary.json",dict(error=row["error"],unix=row["ended_unix"]))
            return 2
        return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["task-id","attempt-id","published-commit","controller-commit"]:
        parser.add_argument("--"+name,required=True)
    for name in ["attempt-number","batch"]:
        parser.add_argument("--"+name,type=int,required=True)
    args = parser.parse_args()
    os.umask(0o027)
    def stop(signum, frame):
        raise SystemExit("worker interrupted by signal "+str(signum))
    signal.signal(signal.SIGTERM,stop)
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
