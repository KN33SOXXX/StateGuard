"""Resume the authorized B run, then execute the pinned native Full MAS release."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

BASE = "83a479f0fb55ec960fc6966080975fd267c77b82"
PAPER = Path(os.environ["SG_PAPER_ROOT"]).resolve()
STAGE = PAPER / "stage3b_continuation"
CODE = PAPER / "official_v1_code"
OFFICIAL = PAPER / "official_test"
PYTHON = sys.executable


def load(path):
    return json.loads(path.read_text())


def set_status(status, **fields):
    receipt = dict(status=status, run_commit=BASE, unix=time.time(), pid=os.getpid(), **fields)
    target = STAGE / "chain_status.json"
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(receipt, indent=2) + "\n")
    tmp.replace(target)
    print(json.dumps(receipt), flush=True)


def watched(phase, command):
    argv = [PYTHON, "-B", str(CODE / "scripts/watch_calibration_host.py"),
            "--log", str(STAGE / (phase + "_host.jsonl")), "--", *command]
    child = subprocess.Popen(argv, cwd=STAGE)
    try:
        rc = child.wait()
        if rc:
            raise RuntimeError(f"{phase} exited with status {rc}")
    finally:
        if child.poll() is None:
            child.terminate()
            child.wait()


def run():
    def stop(*_):
        raise SystemExit(143)
    signal.signal(signal.SIGTERM, stop)
    with (STAGE / "chain.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            b = STAGE / "scripts/continue_group_b.py"
            set_status("group_b_continuation", script_sha256=hashlib.sha256(b.read_bytes()).hexdigest())
            watched("group_b", [PYTHON, "-B", "-u", str(b), "run"])
            for group in ("group_a", "group_b"):
                report = load(OFFICIAL / group / "report.json")
                if (report["status"], report["run_commit"], report["task_count"],
                    report["all_attempt_metrics"]["http_8112"]["calls"]) != ("complete", BASE, 80, 0):
                    raise RuntimeError(f"Incomplete or out-of-scope {group} report")
            set_status("group_b_complete_waiting_for_mas_release")
            release = STAGE / "mas_release.json"
            while not release.exists():
                time.sleep(15)
            controller = load(release)["controller_commit"]
            if not re.fullmatch("[a-f0-9]{40}", controller):
                raise ValueError("Invalid native controller release")
            folder = STAGE / ("code_" + controller)
            if subprocess.check_output(["git", "-C", str(folder), "rev-parse", "HEAD"], text=True).strip() != controller:
                raise ValueError("Native controller checkout differs from release")
            subprocess.run(["git", "-C", str(folder), "diff", "--quiet", "HEAD", "--", "scripts"], check=True)
            set_status("full_mas", controller_commit=controller)
            watched("full_mas", [PYTHON, "-B", "-u", str(folder / "scripts/full_mas_queue.py"),
                                 "--published-commit", BASE, "--controller-commit", controller])
            table = OFFICIAL / "week1_table1_mas_a_b.json"
            if not table.is_file() or not (OFFICIAL / "full_mas/report.json").is_file():
                raise RuntimeError("Full MAS returned without the final report and joint table")
            set_status("complete", controller_commit=controller, table_sha256=hashlib.sha256(table.read_bytes()).hexdigest())
        except BaseException as exc:
            set_status("stopped", error=repr(exc))
            raise


if __name__ == "__main__":
    run()
