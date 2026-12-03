"""Select two calibration tasks, run real VM waves and measure the frozen CPU detector."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import threading
import time


CAL_HASH = "afe685d5f2248ca1f565bb5936896e9b03e56de78302a0ed329b77cc638a23af"
INVENTORY_HASH = "e5cd87db2c02d203935cd151124263584b1e42a73c5fc78cfe29affbdc932d76"
CALIBRATION_HASH = "9b0288e7a37e768572835b4782ab98d2ae21482105380da7beda3262d419a4af"
LOW, HIGH = 800, 1300
LIMIT_MS = 1500
POLICY = (
    "Require both historical p50 and p90 of actual model input lengths in the inclusive interval "
    "[800,1300]. Rank all tasks by descending p50, then descending p90, then ascending task UUID. "
    "This prioritizes consistently long typical windows; max alone cannot select a task. Keep all "
    "tasks in the ranking, with the reason when ineligible. Use no scores, labels or outcomes."
)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def jsonl(path):
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


def percentile(values, p):
    a = sorted(values)
    if not a:
        return None
    pos = (len(a) - 1) * p
    i = math.floor(pos)
    return a[i] + (pos - i) * (a[math.ceil(pos)] - a[i])


def lengths(values):
    return dict(
        n=len(values),
        p50=percentile(values, 0.5),
        p90=percentile(values, 0.9),
        maximum=max(values, default=None),
    )


def select_tasks(manifest, inventory):
    tasks = {r["id"]: r["domain"] for r in manifest["tasks"]}
    check(
        len(tasks) == len(manifest["tasks"]) and list(tasks) == manifest["task_ids"],
        "Calibration manifest identity",
    )
    counts = defaultdict(list)
    windows = set()
    for r in inventory:
        task = r["task_id"]
        key = (task, r["window_id"])
        check(
            task in tasks and r["domain"] == tasks[task] and key not in windows,
            "Cross-task or duplicate calibration window",
        )
        check(type(r["tokens"]) is int and r["tokens"] > 0, "Expected actual positive input token count")
        counts[task].append(r["tokens"])
        windows.add(key)
    ranking = []
    for task, domain in tasks.items():
        stats = lengths(counts[task])
        p50, p90 = stats["p50"], stats["p90"]
        failures = (
            ["no_scored_windows"]
            if p50 is None
            else [
                f"{q}_{sgn}_{edge}"
                for q, value in [("p50", p50), ("p90", p90)]
                for sgn, edge, mismatch in [("below", LOW, value < LOW), ("above", HIGH, value > HIGH)]
                if mismatch
            ]
        )
        ranking.append(
            dict(
                task_id=task,
                domain=domain,
                **stats,
                eligible=not failures,
                reasons=failures,
                individual_windows_in_band=sum(LOW <= n <= HIGH for n in counts[task]),
            )
        )
    ranking.sort(key=lambda r: (-(r["p50"] or 0), -(r["p90"] or 0), r["task_id"]))
    selected = []
    eligible_rank = 0
    for i, r in enumerate(ranking, 1):
        r["overall_rank"] = i
        r["eligible_rank"] = None
        if r["eligible"]:
            eligible_rank += 1
            r["eligible_rank"] = eligible_rank
            if len(selected) < 2:
                selected.append(r["task_id"])
    check(len(selected) == 2, "Fewer than two task distributions satisfy the target range")
    return dict(
        task_ids=selected,
        ranking=ranking,
        policy=POLICY,
        number_of_source_windows=len(windows),
        input_split="calibration",
    )


def frozen_selection(manifest, inventory):
    check(
        sha(manifest) == CAL_HASH and sha(inventory) == INVENTORY_HASH,
        "Frozen calibration inventory or manifest changed",
    )
    result = select_tasks(read(manifest), read(inventory))
    return dict(result, cal_manifest_sha256=CAL_HASH, window_inventory_sha256=INVENTORY_HASH)


def verified_containers(path, attempt):
    aid = attempt["attempt_id"]
    by_id = defaultdict(dict)
    for event in jsonl(path):
        kind = event["event"]
        if kind not in {"created", "start", "removed"}:
            continue
        cid = event["container_id"]
        check(
            event["attempt_id"] == aid and len(cid) == 64 and kind not in by_id[cid],
            "Duplicate or foreign VM lifecycle receipt",
        )
        by_id[cid][kind] = event
    containers = []
    for cid, events in by_id.items():
        check("created" in events and "removed" in events, "VM creation and cleanup receipts do not match")
        created = events["created"]["unix"]
        removed = events["removed"]["unix"]
        check(
            math.isfinite(created) and math.isfinite(removed) and created <= removed,
            "Invalid VM lifecycle clocks",
        )
        check(
            events["removed"]["command"] == ["docker", "rm", "-f", "-v", cid],
            "VM cleanup omitted owned ID or volume removal",
        )
        started = events["start"]["unix"] if "start" in events else None
        check(started is None or created <= started < removed, "Invalid VM start time")
        containers.append(
            dict(
                attempt_id=aid,
                container_id=cid,
                created_unix=created,
                start_unix=started,
                removed_unix=removed,
            )
        )
    return containers


def score_within(sample, intervals):
    return any(
        v["start_unix"] <= sample["start_unix"] <= sample["end_unix"] <= v["removed_unix"] for v in intervals
    )


def process_key(row):
    ident = row["process_identity"]
    check(
        type(ident["pid"]) is int and str(ident["start"]).isdigit() and ident["pid"] == row["pid"],
        "Invalid process PID/start identity",
    )
    return f"{ident['pid']}:{ident['start']}"


def summary_for_steps(rows):
    def summarize(values):
        return dict(
            count=len(values),
            mean_ms=statistics.fmean(values) if values else None,
            total_ms=math.fsum(values),
        )

    steady = [r for r in rows if not r["first_in_process"]]
    long_steps = [r for r in steady if r["tokens"] >= LOW]
    return dict(
        total_scored_steps=len(rows),
        all_scored_tokens=lengths([r["tokens"] for r in rows]),
        warmup_excluded=sum(r["first_in_process"] for r in rows),
        steady_tokens=lengths([r["tokens"] for r in steady]),
        steady=summarize([r["ms"] for r in steady]),
        steady_ge800=summarize([r["ms"] for r in long_steps]),
        gt1300_steady_steps=sum(r["tokens"] > HIGH for r in steady),
        first_calls_ms=[r["ms"] for r in rows if r["first_in_process"]],
    )


def reduce_samples(samples, expected_profile):
    """Exclude exactly the first successful timed call of each distinct real Linux PID/start pair."""
    workers = defaultdict(list)
    windows = set()
    for sample in samples:
        key = (sample["attempt_id"], sample["window_id"])
        check(key not in windows, "Duplicate score receipt")
        windows.add(key)
        workers[process_key(sample)].append(sample)
    all_rows = []
    pids = {}
    for ident, rows in workers.items():
        ordered = sorted(rows, key=lambda r: r["monotonic"])
        seen_ts = set()
        one_task = {(r["attempt_id"], r["task_id"]) for r in rows}
        check(len(one_task) == 1, "Collector PID/start identity spans separate probe attempts")
        for i, r in enumerate(ordered):
            check(
                str(r["thread_profile"]) == str(expected_profile)
                and (expected_profile == "default" or r["torch_threads"] == 16),
                "Wrong CPU profile",
            )
            check(
                type(r["first_in_process"]) is bool and r["first_in_process"] == (i == 0),
                "Missing or incorrect first-in-process flag",
            )
            check(
                math.isfinite(r["monotonic"]) and r["monotonic"] not in seen_ts, "Invalid score clock order"
            )
            seen_ts.add(r["monotonic"])
            check(
                type(r["tokens"]) is int
                and r["tokens"] > 0
                and math.isfinite(r["model_score_seconds"])
                and r["model_score_seconds"] >= 0,
                "Invalid scored window",
            )
            check(
                r["torch_threads"] > 0 and r["torch_interop_threads"] > 0, "Missing realized PyTorch settings"
            )
            all_rows.append(
                dict(
                    task_id=r["task_id"],
                    attempt_id=r["attempt_id"],
                    window_id=r["window_id"],
                    process_identity=ident,
                    unix=r["unix"],
                    tokens=r["tokens"],
                    ms=1000 * r["model_score_seconds"],
                    first_in_process=(i == 0),
                    torch_threads=r["torch_threads"],
                    torch_interop_threads=r["torch_interop_threads"],
                )
            )
        pids[ident] = dict(
            task_id=ordered[0]["task_id"],
            attempt_id=ordered[0]["attempt_id"],
            count=len(ordered),
            warmup_window_id=ordered[0]["window_id"],
            torch_threads=ordered[0]["torch_threads"],
            torch_interop_threads=ordered[0]["torch_interop_threads"],
        )
    return dict(
        summary_for_steps(all_rows),
        by_process=pids,
        by_task={
            tid: summary_for_steps([r for r in all_rows if r["task_id"] == tid])
            for tid in sorted({r["task_id"] for r in all_rows})
        },
        steps=all_rows,
    )


def read_attempt(directory, profile, task_id, head):
    a = read(directory / "attempt.json")
    aid = a["attempt_id"]
    check(
        aid == directory.name and a["task_id"] == task_id and a["run_commit"] == head,
        "Probe attempt identity mismatch",
    )
    check(
        a["status"] in {"scored", "unscored"}
        and a["teacher_enabled"] is False
        and a["teacher_http_calls"] == a["http_8112"] == 0,
        "Incomplete probe attempt or teacher activity",
    )
    check(
        a["cost"]["teacher_queries"] == a["cost"]["teacher_http_calls"] == 0,
        "Native episode teacher boundary failed",
    )
    cfg = read(directory / "config.json")
    budget = cfg["episode_limits"]
    det = cfg["detector"]
    check(
        cfg["evaluation"]["teacher_enabled"] is False
        and det["mode"] == "active"
        and det["threshold"] == 0.65
        and det["version"] == "post-action-policy-v3-active"
        and (budget["decisions"], budget["environment_attempts"], budget["seconds"]) == (10, 12, 600),
        "Live probe used unexpected detector or budgets",
    )
    check(str(a["thread_profile"]) == profile, "Mismatched attempt thread profile")
    identity = read(directory / "episode_pid.json")
    containers = verified_containers(directory / "vm_lifecycle.jsonl", a)
    lives = sorted((c for c in containers if c["start_unix"] is not None), key=lambda c: c["start_unix"])
    check(
        lives and all(a["removed_unix"] <= b["start_unix"] for a, b in zip(lives, lives[1:])),
        "Expected non-overlapping real VM intervals within the same attempt",
    )
    windows = jsonl(directory / "replay_events.jsonl")
    receipts = jsonl(directory / "score_samples.jsonl")
    by_id = {s["window_id"]: s for s in windows if s["kind"] == "update" and s["status"] == "scored"}
    check(
        len(by_id) == sum(s["kind"] == "update" and s["status"] == "scored" for s in windows),
        "Duplicate native scored window",
    )
    check(
        {s["window_id"] for s in receipts} == set(by_id) and len(receipts) == len(by_id),
        "Incomplete score journal join",
    )
    for s in receipts:
        r = by_id[s["window_id"]]
        check(
            s["task_id"] == task_id
            and s["attempt_id"] == aid
            and s["run_commit"] == head
            and s["process_identity"] == identity
            and s["scope"] == r["scope"]
            and s["decision_id"] == r["decision_id"]
            and s["model_score_seconds"] == r["model_score_seconds"],
            "Score attribution differs from native event or PID",
        )
        check(
            score_within(s, lives) and s["unix"] == s["end_unix"],
            "Score clock outside its real VM lifetime",
        )
    check(windows, "Missing actual controller audit")
    http = jsonl(directory / "student_http.jsonl")
    calls = [s for s in http if s["event"] == "dispatch"]
    check(
        len(calls) == a["http_8110"] and all(c["endpoint"] == 8110 for c in calls),
        "Model HTTP receipts mismatch",
    )
    return (
        receipts,
        lives,
        dict(
            created_containers=containers,
            task_id=task_id,
            attempt_id=aid,
            status=a["status"],
            native_status=a.get("native_status"),
            native_score=a["native_score"],
            teacher_http_calls=0,
            student_http_calls=len(calls),
            configuration_sha256=sha(directory / "config.json"),
            score_receipt_sha256=sha(directory / "score_samples.jsonl")
            if (directory / "score_samples.jsonl").is_file()
            else None,
            replay_receipt_sha256=sha(directory / "replay_events.jsonl"),
            vm_lifecycle_sha256=sha(directory / "vm_lifecycle.jsonl"),
            detector_statuses=dict(Counter(s["status"] for s in windows if s["kind"] == "update")),
        ),
    )


def collect_config(root, task_ids, head, profile):
    samples = []
    by_task = {}
    attempts = []
    found = {p.parent.parent.name for p in (root / "attempts").glob("*/*/attempt.json")}
    check(found == set(task_ids), "Expected exactly the two selected calibration tasks")
    for task_id in task_ids:
        paths = list((root / "attempts" / task_id).glob("*/attempt.json"))
        check(len(paths) == 1, "Expected one real attempt per probe cell")
        rows, life, info = read_attempt(paths[0].parent, profile, task_id, head)
        samples.extend(rows)
        by_task[task_id] = life
        attempts.append(info)
    first, second = (by_task[k] for k in task_ids)
    overlap = math.fsum(
        max(0, min(a["removed_unix"], b["removed_unix"]) - max(a["start_unix"], b["start_unix"]))
        for a in first
        for b in second
    )
    check(
        (profile == "default" and first[-1]["removed_unix"] <= second[0]["start_unix"])
        or (profile == "16" and overlap > 0),
        "VM lifetimes do not support the specified concurrency",
    )
    peers = {task_ids[0]: second, task_ids[1]: first}
    other_live = [r for r in samples if not r["first_in_process"] and score_within(r, peers[r["task_id"]])]
    data = reduce_samples(samples, profile)
    return dict(
        data,
        profile=profile,
        vm_overlap_seconds=overlap,
        attempts=attempts,
        vm_lifetimes=first + second,
        steady_windows_wholly_with_peer_vm=len(other_live),
        steady_mean_ms_wholly_with_peer_vm=statistics.fmean(
            r["model_score_seconds"] * 1000 for r in other_live
        )
        if other_live
        else None,
    )


def choose(config1, config2):
    one, two = config1["steady"]["mean_ms"], config2["steady"]["mean_ms"]
    for v in (one, two):
        check(v is None or math.isfinite(v) and v >= 0, "Invalid steady latency")
    if one is None or two is None:
        return dict(
            status="incomplete_evidence",
            branch=None,
            concurrency=None,
            threads=None,
            run_queues_allowed=False,
        )
    if two <= LIMIT_MS:
        return dict(status="decided", branch=1, concurrency=2, threads=16, run_queues_allowed=True)
    if one <= LIMIT_MS:
        return dict(status="decided", branch=2, concurrency=1, threads="default", run_queues_allowed=True)
    return dict(status="decided", branch=3, concurrency=None, threads=None, run_queues_allowed=False)


def host_sample():
    memory = {
        k: int(v.split()[0])
        for k, v in (s.split(":", 1) for s in Path("/proc/meminfo").read_text().splitlines())
        if k in {"MemAvailable", "SwapFree", "SwapTotal"}
    }
    swap = {
        s.split()[0]: int(s.split()[1])
        for s in Path("/proc/vmstat").read_text().splitlines()
        if s.startswith(("pswpin ", "pswpout "))
    }
    return dict(unix=time.time(), loadavg=list(os.getloadavg()), swap_pages=swap, memory_kib=memory)


def host_summary(samples):
    check(samples, "Missing host monitor samples")
    a, b = samples[0], samples[-1]
    delta = {k: b["swap_pages"][k] - a["swap_pages"][k] for k in ("pswpin", "pswpout")}
    return dict(
        samples=len(samples),
        unix_first=a["unix"],
        unix_last=b["unix"],
        load_before=a["loadavg"],
        load_after=b["loadavg"],
        load_1m_max=max(s["loadavg"][0] for s in samples),
        min_available_memory_gib=min(s["memory_kib"]["MemAvailable"] for s in samples) / 1024**2,
        swap_pages_delta=delta,
        active_swap=any(v > 0 for v in delta.values()),
    )


def vmstat():
    return subprocess.check_output(["vmstat", "1", "2"], text=True)


@contextmanager
def monitor_wave(path):
    previous = path.with_name(path.stem + "_host_samples.jsonl")
    stop = threading.Event()
    samples = []
    errors = []

    def take():
        row = host_sample()
        samples.append(row)
        with previous.open("a") as f:
            f.write(json.dumps(row) + "\n")

    def loop():
        while not stop.wait(2):
            try:
                take()
            except Exception as exc:
                errors.append(repr(exc))
                return

    before = vmstat()
    take()
    thread = threading.Thread(target=loop, daemon=True)
    thread.start()
    success = False
    try:
        yield
        success = True
    finally:
        stop.set()
        thread.join()
        take()
        after = vmstat()
        write(
            path,
            dict(
                completed=success and not errors,
                errors=errors,
                **host_summary(samples),
                sample_file=previous.name,
                raw_sample_sha256=sha(previous),
                vmstat_before=before,
                vmstat_after=after,
            ),
        )


def expected_waves(task_ids):
    return [
        ("config1_1", "default", task_ids[:1]),
        ("config1_2", "default", task_ids[1:]),
        ("config2_1", "16", task_ids),
    ]


def report(root, selection, head):
    data = dict(
        run_commit=head,
        cal_manifest_sha256=CAL_HASH,
        calibration_sha256=CALIBRATION_HASH,
        threshold=0.65,
        limit_ms=LIMIT_MS,
        task_ids=selection["task_ids"],
        selected_tasks_sha256=sha(root / "selected_tasks.json"),
        teacher_http_calls=None,
        method="Real, newly generated active S0 calibration trajectories. Use measured detector input lengths. Exclude the first scored call per Linux PID+starttime. Weight each remaining window equally, including warm-process windows shorter than 800 and longer than 1300. The >=800 subset and concurrent-VM overlap are descriptive; route on the all-steady mean only.",
    )
    try:
        waves = {
            name: read(root / (name + "_host.json")) for name, _, _ in expected_waves(selection["task_ids"])
        }
        check(all(x["completed"] for x in waves.values()), "Incomplete host/lifecycle wave receipts")
        for name in waves:
            check(
                waves[name]["raw_sample_sha256"] == sha(root / waves[name]["sample_file"]),
                "Host sample hash changed",
            )
        data["host_by_wave"] = waves
        for cfg, profile in [("config1", "default"), ("config2", "16")]:
            data[cfg] = collect_config(root / cfg, selection["task_ids"], head, profile)
        check(
            max(v["removed_unix"] for v in data["config1"]["vm_lifetimes"])
            <= min(v["start_unix"] for v in data["config2"]["vm_lifetimes"]),
            "Config 2 overlapped Config 1",
        )
        data["teacher_http_calls"] = 0
        data.update(choose(data["config1"], data["config2"]))
    except (ValueError, KeyError, TypeError, FileNotFoundError) as exc:
        data.update(
            status="incomplete_evidence",
            error=str(exc),
            branch=None,
            concurrency=None,
            threads=None,
            run_queues_allowed=False,
        )
    write(root / "vm_probe_report.json", data)
    return data


def run(args):
    import re

    paper = Path(os.environ["SG_PAPER_ROOT"]).resolve()
    root = paper / "stage3a_vm_latency_probe"
    code = paper / "official_v1_code"
    head = args.published_commit
    check(
        Path(__file__).resolve().parent.parent == code and re.fullmatch("[0-9a-f]{40}", head),
        "Use pinned server checkout",
    )
    check(
        subprocess.check_output(["git", "-C", str(code), "rev-parse", "HEAD"], text=True).strip() == head,
        "Unexpected run commit",
    )
    cal = code / "manifests/osworld_v1/cal_manifest.json"
    check(
        sha(cal.with_name("calibration_v3_official.json")) == CALIBRATION_HASH, "Frozen calibration changed"
    )
    selection = frozen_selection(cal, paper / "official_test/cpu_diagnostic/window_inventory.json")
    root.mkdir(exist_ok=True)
    target = root / "selected_tasks.json"
    runner = code / "scripts/official_test_runner.py"
    with (root / "orchestration.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if target.exists():
            check(read(target) == selection, "Prior selected calibration sample differs")
        else:
            write(target, selection)
        if args.command == "run":
            for name, profile, tasks in expected_waves(selection["task_ids"]):
                receipt = root / (name + "_host.json")
                intent = root / (name + "_intent.json")
                spec = dict(run_commit=head, task_ids=tasks, thread_profile=profile)
                if receipt.exists():
                    check(
                        receipt.is_file() and read(receipt)["completed"] and read(intent) == spec,
                        "Prior wave incomplete or incompatible",
                    )
                    continue
                check(
                    not intent.exists(),
                    "Interrupted probe wave: retain existing attempt and verify before resuming",
                )
                write(intent, spec)
                command = [
                    sys.executable,
                    "-B",
                    str(runner),
                    "probe-wave",
                    "--profile",
                    profile,
                    "--published-commit",
                    head,
                ]
                for task in tasks:
                    command.extend(["--task-id", task])
                try:
                    with monitor_wave(receipt):
                        subprocess.run(command, check=True)
                except BaseException:
                    report(root, selection, head)
                    raise
        result = report(root, selection, head)
        print(
            json.dumps(
                {k: result[k] for k in ("status", "branch", "concurrency", "threads", "run_queues_allowed")}
            )
        )
        if result["status"] != "decided":
            raise SystemExit(2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    pick = sub.add_parser("select")
    pick.add_argument("--manifest", type=Path, required=True)
    pick.add_argument("--inventory", type=Path, required=True)
    pick.add_argument("--output", type=Path, required=True)
    for action in ("run", "report"):
        p = sub.add_parser(action)
        p.add_argument("--published-commit", required=True)
    args = parser.parse_args()
    if args.command == "select":
        write(args.output, frozen_selection(args.manifest, args.inventory))
    else:
        run(args)


if __name__ == "__main__":
    main()
