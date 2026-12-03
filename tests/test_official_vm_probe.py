"""Exercise selection, actual per-process timing and fail-closed routing without a VM."""

import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import official_vm_probe as probe


def test_selection_uses_both_quantiles_and_keeps_above_band_task():
    values = {
        "barely_above": [1301, 1332, 1333],
        "winner": [1270, 1280, 1290],
        "typical": [995, 1000, 1050],
        "tail": [810, 900, 1300],
        "short": [250, 720, 1308],
        "absent": [],
    }
    manifest = {"task_ids": list(values), "tasks": [{"id": k, "domain": "os"} for k in values]}
    rows = [
        dict(task_id=k, domain="os", window_id=str(i), tokens=v)
        for k, vs in values.items()
        for i, v in enumerate(vs)
    ]
    selected = probe.select_tasks(manifest, rows)
    assert selected["task_ids"] == ["winner", "typical"]
    assert selected["ranking"][0]["overall_rank"] == 1 and selected["ranking"][0]["eligible"] is False
    assert selected["ranking"][-1]["reasons"] == ["no_scored_windows"]
    with pytest.raises(ValueError, match="duplicate"):
        probe.select_tasks(manifest, rows + rows[:1])


def sample(task, attempt, pid, start, event, ms, tokens, profile="16"):
    return dict(
        task_id=task,
        attempt_id=attempt,
        pid=pid,
        process_identity=dict(pid=pid, start=start),
        window_id=f"{task}-{event}",
        monotonic=100 + event,
        unix=200 + event,
        model_score_seconds=ms / 1000,
        first_in_process=event == 0,
        tokens=tokens,
        torch_threads=16,
        torch_interop_threads=96,
        thread_profile=profile,
    )


def test_recycled_linux_pid_warmup_and_window_weighted_mean():
    steps = [
        sample("x", "a", 10, "7", i, v, t)
        for i, (v, t) in enumerate([(9000, 501), (100, 699), (300, 800), (500, 1301)])
    ]
    steps += [sample("y", "b", 10, "8", i, v, t) for i, (v, t) in enumerate([(8000, 555), (1500, 1000)])]
    result = probe.reduce_samples(steps[::-1], "16")
    assert result["warmup_excluded"] == 2
    assert result["steady"]["count"] == 4 and result["steady"]["mean_ms"] == 600
    assert result["steady_ge800"]["count"] == 3 and result["steady_ge800"]["mean_ms"] == pytest.approx(
        2300 / 3
    )
    assert result["by_task"]["y"]["steady"]["mean_ms"] == 1500 and result["gt1300_steady_steps"] == 1
    steps[0]["first_in_process"] = False
    with pytest.raises(ValueError, match="first-in-process"):
        probe.reduce_samples(steps, "16")


@pytest.mark.parametrize(
    "a,b,branch,n,threads",
    [
        (1450, 1500, 1, 2, 16),
        (1500, 1500.001, 2, 1, "default"),
        (1500.001, 1600, 3, None, None),
        (None, 1600, None, None, None),
        (None, None, None, None, None),
    ],
)
def test_routing_exact_threshold_and_missing_evidence(a, b, branch, n, threads):
    decision = probe.choose({"steady": {"mean_ms": a}}, {"steady": {"mean_ms": b}})
    assert (decision["branch"], decision["concurrency"], decision["threads"]) == (branch, n, threads)
    assert decision["run_queues_allowed"] == (branch in (1, 2))


def test_no_long_samples_yields_explicit_zero_and_null():
    data = probe.reduce_samples(
        [sample("x", "a", 9, "7", 0, 9000, 1000), sample("x", "a", 9, "7", 1, 824, 799)], "16"
    )
    assert data["steady_ge800"] == {"count": 0, "mean_ms": None, "total_ms": 0}
    assert data["all_scored_tokens"]["maximum"] == 1000 and data["steady_tokens"]["maximum"] == 799


def put_lines(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def fixture_attempt(root, tid, aid, pid, head, profile, beg, end):
    d = root / "attempts" / tid / aid
    d.mkdir(parents=True)
    cid = f"{pid:064x}"
    ident = {"pid": pid, "start": "71"}
    probe.write(
        d / "attempt.json",
        dict(
            task_id=tid,
            attempt_id=aid,
            run_commit=head,
            thread_profile=profile,
            status="scored",
            teacher_enabled=False,
            teacher_http_calls=0,
            http_8112=0,
            http_8110=1,
            cost={"teacher_queries": 0, "teacher_http_calls": 0},
            native_score=0,
            native_status="budget_stop",
        ),
    )
    probe.write(d / "episode_pid.json", ident)
    probe.write(
        d / "config.json",
        dict(
            detector={"mode": "active", "threshold": 0.65, "version": "post-action-policy-v3-active"},
            evaluation={"teacher_enabled": False},
            episode_limits={"decisions": 10, "environment_attempts": 12, "seconds": 600},
        ),
    )
    put_lines(
        d / "vm_lifecycle.jsonl",
        [
            dict(attempt_id=aid, container_id=cid, event="created", unix=beg - 0.5),
            dict(attempt_id=aid, container_id=cid, event="start", unix=beg),
            dict(
                attempt_id=aid,
                container_id=cid,
                event="removed",
                unix=end,
                command=["docker", "rm", "-f", "-v", cid],
            ),
        ],
    )
    put_lines(d / "student_http.jsonl", [dict(event="dispatch", endpoint=8110)])
    rows = []
    native = []
    for i, seconds in enumerate([3.0, 0.8]):
        r = sample(tid, aid, pid, ident["start"], i, seconds * 1000, 790 + i * 10, profile)
        finish = beg + 5 + i * 3
        r.update(
            unix=finish,
            end_unix=finish,
            start_unix=finish - seconds,
            run_commit=head,
            decision_id=f"d-{i}",
            scope={"episode_id": aid},
        )
        rows.append(r)
        native.append(
            dict(
                kind="update",
                window_id=r["window_id"],
                status="scored",
                scope=r["scope"],
                decision_id=r["decision_id"],
                model_score_seconds=seconds,
            )
        )
    put_lines(d / "score_samples.jsonl", rows)
    put_lines(d / "replay_events.jsonl", native)
    return d


def test_real_vm_overlap_and_native_receipt_attribution(tmp_path):
    fixture_attempt(tmp_path, "a", "aa", 11, "H", "16", 100, 130)
    second = fixture_attempt(tmp_path, "b", "bb", 12, "H", "16", 101, 132)
    x = probe.collect_config(tmp_path, ["a", "b"], "H", "16")
    assert (
        x["vm_overlap_seconds"] == 29
        and x["steady"]["count"] == 2
        and x["steady_windows_wholly_with_peer_vm"] == 2
    )
    raw = probe.jsonl(second / "score_samples.jsonl")
    raw[1]["model_score_seconds"] += 0.001
    put_lines(second / "score_samples.jsonl", raw)
    with pytest.raises(ValueError, match="attribution"):
        probe.collect_config(tmp_path, ["a", "b"], "H", "16")


def test_native_setup_retry_pairs_each_id_and_excludes_gaps(tmp_path):
    first = fixture_attempt(tmp_path, "a", "aa", 11, "H", "16", 110, 129)
    fixture_attempt(tmp_path, "b", "bb", 12, "H", "16", 98, 128)
    path = first / "vm_lifecycle.jsonl"
    current = probe.jsonl(path)
    cid = "a" * 64
    unused = "b" * 64
    old = [
        dict(attempt_id="aa", container_id=cid, event="created", unix=96),
        dict(attempt_id="aa", container_id=cid, event="start", unix=97),
        dict(
            attempt_id="aa",
            container_id=cid,
            event="removed",
            unix=102,
            command=["docker", "rm", "-f", "-v", cid],
        ),
        dict(attempt_id="aa", container_id=unused, event="created", unix=103),
        dict(
            attempt_id="aa",
            container_id=unused,
            event="removed",
            unix=104,
            command=["docker", "rm", "-f", "-v", unused],
        ),
    ]
    put_lines(path, old + current)
    result = probe.collect_config(tmp_path, ["a", "b"], "H", "16")
    assert result["vm_overlap_seconds"] == 22 and result["steady_windows_wholly_with_peer_vm"] == 1
    assert len(result["vm_lifetimes"]) == 3 and len(result["attempts"][0]["created_containers"]) == 3
    receipts = probe.jsonl(first / "score_samples.jsonl")
    receipts[0].update(start_unix=104, end_unix=107, unix=107)
    put_lines(first / "score_samples.jsonl", receipts)
    with pytest.raises(ValueError, match="outside its real VM lifetime"):
        probe.collect_config(tmp_path, ["a", "b"], "H", "16")
    put_lines(path, [r for r in old if (r["container_id"], r["event"]) != (unused, "removed")] + current)
    with pytest.raises(ValueError, match="creation and cleanup"):
        probe.collect_config(tmp_path, ["a", "b"], "H", "16")
