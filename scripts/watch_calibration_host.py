"""Run the calibration batch with passive host telemetry and preserve its exit status."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time


def output(*args):
    try:
        return subprocess.check_output(args, text=True, timeout=12)
    except (subprocess.TimeoutExpired, subprocess.CalledProcessError):
        time.sleep(1)
        return subprocess.check_output(args, text=True, timeout=20)


def docker_inventory():
    lines = output("docker", "ps", "-a", "--no-trunc", "--format", "{{.ID}} {{.State}}").splitlines()
    state = dict(line.split() for line in lines)
    return set(state), {cid for cid, status in state.items() if status == "running"}


def sample(baseline, baseline_running):
    all_ids, running = docker_inventory()
    memory = next(x for x in Path("/proc/meminfo").read_text().splitlines() if x.startswith("MemAvailable:"))
    rows = output("nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits").splitlines()
    gpu = {int(i): int(m) for i, m in (line.split(",") for line in rows) if 3 <= int(i) <= 7}
    listeners = output("ss", "-H", "-ltn", "( sport = :8110 or sport = :8112 )")
    addresses = {l.split()[3] for l in listeners.splitlines()}
    return {
        "root_free_bytes": shutil.disk_usage("/").free,
        "available_ram_bytes": int(memory.split()[1]) * 1024,
        "gpu_memory_mib": gpu,
        "listener_8110": "127.0.0.1:8110" in addresses,
        "listener_8112": "127.0.0.1:8112" in addresses,
        "baseline_all_present": baseline <= all_ids,
        "baseline_states_match": (running & baseline) == baseline_running,
        "original_ids_sha256": hashlib.sha256("".join(x + "\n" for x in sorted(all_ids & baseline)).encode()).hexdigest(),
        "running_count": len(running),
        "total_count": len(all_ids),
        "additional_containers": len(all_ids - baseline),
        "additional_running": len(running - baseline),
    }


def violations(s, boundary):
    checks = {
        "root free below 4 GiB": s["root_free_bytes"] >= 4 * 2**30,
        "available memory below 15 GiB": s["available_ram_bytes"] >= 15 * 2**30,
        "protected GPU memory in use or inventory incomplete": s["gpu_memory_mib"] == dict.fromkeys(range(3, 8), 0),
        "missing pre-existing container or running state changed": s["baseline_all_present"] and s["baseline_states_match"],
        "additional container count exceeds boundary": s["additional_containers"] <= (0 if boundary else 2),
        "model service stopped listening": s["listener_8110"] and s["listener_8112"],
    }
    return [reason for reason, ok in checks.items() if not ok]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    root = Path(os.environ["SG_PAPER_ROOT"]).resolve(strict=True)
    log = args.log.resolve()
    if root not in log.parents:
        raise ValueError("Telemetry must stay in the paper data directory")
    base = root / "alignment"
    original = set((base / "initial_container_ids.txt").read_text().splitlines())
    original_running = set((base / "initial_running_ids.txt").read_text().splitlines())
    if len(original) != 40 or len(original_running) != 37 or not original_running <= original:
        raise ValueError("Unexpected protected container inventory")
    log.parent.mkdir(parents=True, exist_ok=True)
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    with log.open("a", encoding="utf-8", buffering=1) as out:
        def check(phase):
            s = sample(original, original_running)
            issues = violations(s, phase != "running")
            out.write(json.dumps(dict(time_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                                  host=socket.gethostname(), phase=phase, issues=issues, **s)) + "\n")
            if issues:
                raise RuntimeError(", ".join(issues))

        check("before" if command else "snapshot")
        if not command:
            return 0
        child = subprocess.Popen(command)
        def terminate(signum, frame):
            if child.poll() is None:
                child.send_signal(signum)
        signal.signal(signal.SIGTERM, terminate)
        signal.signal(signal.SIGINT, terminate)
        try:
            while True:
                try:
                    status = child.wait(timeout=30)
                    break
                except subprocess.TimeoutExpired:
                    check("running")
        finally:
            if child.poll() is None:
                child.terminate()
                child.wait(timeout=210)
            check("after")
    return status


if __name__ == "__main__":
    sys.exit(main())
