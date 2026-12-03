"""Schedule the two fresh OSWorld test groups from verified VM probe results."""

import argparse
from collections import defaultdict
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

import osworld_test_metrics as analysis


# Published together in manifests/osworld_v1/stage3a_vm_probe_summary.json.
BRANCH1_PROBE_COMMIT = "759136eea3079c3c31725ef7a2e4d202a42d66ef"
BRANCH1_PROBE_SHA256 = "79b1b345d59852db37ed7686cbc24d180ec4407a22f6ab24012703310c68f7cf"


def probe_receipt(path, checkout, head):
    """Bind the original measurement to a repaired checkout without relabeling its commit."""
    raw = path.read_bytes()
    probe = json.loads(raw)
    digest = hashlib.sha256(raw).hexdigest()
    source = probe["run_commit"]
    if source != head:
        analysis.check(
            source == BRANCH1_PROBE_COMMIT
            and digest == BRANCH1_PROBE_SHA256
            and measured_profile(probe, source) == (2, "16"),
            "Only the frozen Branch 1 VM receipt may be reused on the repaired checkout",
        )
        git = ["git", "-C", str(checkout)]
        subprocess.run([*git, "merge-base", "--is-ancestor", source, head], check=True)
        subprocess.run(
            [*git, "diff", "--exit-code", "--quiet", source, head, "--",
             "stateguard/dagger/frozen_detector.py", "stateguard/dagger/detector_threads.py",
             "stateguard/dagger/stagnation.py", "manifests/osworld_v1/cal_manifest.json",
             "manifests/osworld_v1/calibration_v3_official.json"],
            check=True,
        )
    return probe, digest


def measured_profile(probe, head):
    """Recompute the ordered CPU decision with full-precision all-window means."""
    require = analysis.check
    require(
        probe.get("run_commit") == head
        and probe.get("status") == "decided"
        and probe.get("limit_ms") == 1500,
        "Incomplete or stale VM latency probe",
    )
    means = []
    for profile in ("config1", "config2"):
        steady = probe[profile]["steady"]
        value = steady["mean_ms"]
        require(
            type(steady["count"]) is int
            and steady["count"] > 0
            and type(value) in (int, float)
            and math.isfinite(value)
            and value > 0,
            "Missing steady-state scoring measurements",
        )
        means.append(value)
    branch = 1 if means[1] <= 1500 else 2 if means[0] <= 1500 else 3
    require(probe["branch"] == branch, "Recorded CPU branch differs from measured means")
    require(
        branch != 3 and probe.get("run_queues_allowed") is True,
        "Measured CPU latency gate stopped both test groups",
    )
    expected = (2, "16") if branch == 1 else (1, "default")
    require(
        (probe["concurrency"], str(probe["threads"])) == expected,
        "Probe concurrency or thread profile differs from its selected branch",
    )
    return expected


def index_by_task(root, tasks, head, manifest_hash):
    index = analysis.read(root / "canonical_attempts.json")
    analysis.check(
        index["run_commit"] == head and index["test_manifest_sha256"] == manifest_hash,
        "Canonical index is from another run",
    )
    order = {task["id"]: pos for pos, task in enumerate(tasks)}
    attempts = defaultdict(list)
    for row in index["attempts"]:
        tid = row["task_id"]
        analysis.check(
            tid in order
            and row["logical_batch"] == order[tid] // 10 + 1
            and row["run_commit"] == head
            and row["test_manifest_sha256"] == manifest_hash,
            "Unexpected task, batch or commit in attempt index",
        )
        analysis.check(
            row["status"] not in {"queued", "running", "interrupted", "boundary_stop"},
            "Native attempt requires recovery or boundary review",
        )
        attempts[tid].append(row)
    for past in attempts.values():
        past.sort(key=lambda row: row["attempt_number"])
        analysis.check(
            [row["attempt_number"] for row in past] == list(range(1, len(past) + 1)) and len(past) <= 3,
            "Invalid retry sequence",
        )
        analysis.check(
            not any(analysis.checked_score(row) is not None for row in past[:-1]), "A scored task was retried"
        )
        final = past[-1]
        if analysis.checked_score(final) is None:
            analysis.check(
                (final["status"] == "env_unrecoverable") == (len(past) == 3),
                "Retry exhaustion differs from native outcome",
            )
        else:
            analysis.check(final["status"] == "scored", "Score has no corresponding scored terminal")
    return attempts


def next_wave(ids, histories, number, concurrency):
    """Run a retry round only after every task has received its earlier attempts."""
    ready = []
    for tid in ids:
        past = histories.get(tid, [])
        if len(past) != number - 1 or (past and analysis.checked_score(past[-1]) is not None):
            continue
        ready.append(tid)
    return ready[:concurrency]


def schedule_group(root, group, tasks, head, manifest, checkout, profile, native, probe_hash, probe_commit):
    concurrency, threads = profile
    cfg = analysis.read(root / "run_config.json")
    if probe_commit != head:
        analysis.check(
            cfg.get("vm_probe_run_commit") == probe_commit and cfg.get("vm_probe_report_sha256") == probe_hash,
            "Group configuration does not identify the original VM measurement",
        )
    manifest_hash = analysis.sha(manifest)
    analysis.check(
        (
            cfg["group"],
            cfg["run_commit"],
            cfg["test_manifest_sha256"],
            cfg["concurrency"],
            cfg["thread_profile"],
        )
        == (group, head, manifest_hash, concurrency, threads),
        "Runtime differs from pinned task set or measured CPU configuration",
    )

    def attempts():
        return index_by_task(root, tasks, head, manifest_hash)

    def assess(stage):
        report = analysis.make_report(root, manifest, checkout, stage)
        report["vm_probe_run_commit"] = probe_commit
        report["vm_probe_report_sha256"] = probe_hash
        analysis.save(root / (stage + ".json"), report)
        return report

    for batch in range(1, 9):
        ids = [task["id"] for task in tasks[(batch - 1) * 10 : batch * 10]]
        batch_attempts = attempts()
        for number in range(1, 4):
            while True:
                ready = next_wave(ids, batch_attempts, number, concurrency)
                if not ready:
                    break
                flags = [arg for tid in ready for arg in ("--task-id", tid)]
                native("test-wave", "--group", group, "--batch", str(batch), *flags)
                batch_attempts = attempts()
                analysis.check(
                    all(len(batch_attempts[tid]) == number for tid in ready),
                    "Native wave did not register the selected attempts",
                )
                receipt = analysis.rows(root / "waves.jsonl")[-1]
                analysis.check(
                    (
                        receipt["run_commit"],
                        receipt["group"],
                        receipt["batch"],
                        receipt["task_ids"],
                        receipt["concurrency"],
                        receipt["thread_profile"],
                    )
                    == (head, group, batch, ready, concurrency, threads)
                    and receipt["after"]["host"]
                    and receipt["after"]["resources"],
                    "Missing post-cleanup health receipt for completed wave",
                )
            if batch == 1 and number == 1:
                canary = assess("canary")
                analysis.check(
                    canary["passed"],
                    f"Group {group} first-ten canary stopped the queue: {root / 'canary.json'}",
                )
        terminal = [batch_attempts[tid][-1] for tid in ids]
        analysis.check(
            all(row["status"] in {"scored", "env_unrecoverable"} for row in terminal),
            "Logical checkpoint is missing terminal tasks",
        )
        analysis.save(
            root / "checkpoints" / f"batch_{batch:02d}.json",
            {
                "group": group,
                "run_commit": head,
                "test_manifest_sha256": manifest_hash,
                "vm_probe_report_sha256": probe_hash,
                "vm_probe_run_commit": probe_commit,
                "batch": batch,
                "task_ids": ids,
                "final_attempts": [row["attempt_id"] for row in terminal],
                "outcomes": analysis.performance(terminal),
            },
        )
    return assess("report")


def run_queues(paper, checkout, head):
    require = analysis.check
    require(re.fullmatch("[0-9a-f]{40}", head), "Expected full published commit")
    decision_path = paper / "stage3a_vm_latency_probe/vm_probe_report.json"
    decision, probe_hash = probe_receipt(decision_path, checkout, head)
    probe_commit = decision["run_commit"]
    profile = measured_profile(decision, probe_commit)
    manifest = checkout / "manifests/osworld_v1/test_manifest.json"
    require(
        analysis.sha(manifest) == "dc734dce1fadb5f8aefe90e73c04d7b3b7dfd3c0967da89e08784260a8a876bd",
        "Frozen task manifest mismatch",
    )
    tasks = analysis.read(manifest)["tasks"]
    base = paper / "official_test"
    base.mkdir(exist_ok=True)
    runner = checkout / "scripts/official_test_runner.py"

    def native(command, *args):
        require(analysis.sha(decision_path) == probe_hash, "CPU probe changed during queues")
        subprocess.run(
            [sys.executable, "-B", str(runner), command, "--published-commit", head, *args], check=True
        )

    with (base / "queues.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # A dead controller may leave a registered owned VM. Recover its group before preflight inventories.
        for group in ("A", "B"):
            group_root = base / ("group_" + group.lower())
            if (group_root / "attempts").exists():
                files = (group_root / "attempts").glob("*/*/attempt.json")
                incomplete = False
                for path in files:
                    meta = analysis.read(path)
                    life = analysis.optional_rows(path.parent / "vm_lifecycle.jsonl")
                    created = {r["container_id"] for r in life if r["event"] == "created"}
                    removed = {r["container_id"] for r in life if r["event"] == "removed"}
                    if (
                        meta["status"] in {"queued", "running", "interrupted", "boundary_stop"}
                        or created != removed
                    ):
                        incomplete = True
                        break
                if incomplete:
                    native("recover", "--group", group)
        native("check")
        roots = {g: base / ("group_" + g.lower()) for g in ("A", "B")}
        by_group = {g: index_by_task(r, tasks, head, analysis.sha(manifest)) for g, r in roots.items()}
        if by_group["B"]:
            a_ready = len(by_group["A"]) == 80 and all(
                rows[-1]["status"] in {"scored", "env_unrecoverable"} for rows in by_group["A"].values()
            )
            require(a_ready and (roots["A"] / "report.json").is_file(), "Group B preceded completed Group A")
        reports = {}
        for group in ("A", "B"):
            reports[group] = schedule_group(
                roots[group], group, tasks, head, manifest, checkout, profile, native, probe_hash, probe_commit
            )
        analysis.save(base / "b_vs_a_80tasks_summary.md", analysis.comparison(reports["A"], reports["B"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--published-commit", required=True)
    args = parser.parse_args()
    from official_shadow_guard import CODE, GUI, PAPER

    analysis.check(
        Path(__file__).resolve().parent.parent == CODE
        and os.environ.get("SG_PAPER_ROOT") == str(PAPER)
        and Path(sys.prefix) == GUI
        and sys.version_info[:3] == (3, 10, 22),
        "Use the pinned server checkout and the isolated GUI Python 3.10.22 environment",
    )
    run_queues(PAPER, CODE, args.published_commit)


if __name__ == "__main__":
    main()
