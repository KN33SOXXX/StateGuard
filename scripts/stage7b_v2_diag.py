"""Recompute 7B-Diag consistency checks using only its public JSON and the Python standard library."""
import json
from pathlib import Path
from statistics import median


def require(ok, section):
    if not ok:
        raise ValueError("Diagnostic inconsistency in " + section)


def audit(data):
    frames = data["frames"]["arms"]
    require(len(frames) == 4, "arm count")
    steps = 0
    for name, arm in frames.items():
        cases = arm["six"]
        require(len(cases) == 6, name)
        for case in cases.values():
            seq = case["seq"]
            require([s["step_idx"] for s in seq] == list(range(case["decision_count"])), name)
            require(sum(len(s["executed"]) for s in seq) == case["executed_actions"], name)
            require(sum(sum(s["repeat_atoms"]) for s in seq) == case["repeat_actions"], name)
            steps += len(seq)
        summary = arm["finish"]
        exits = summary["rows"]
        times = [v["step"] for v in exits]
        require(len(times) == summary["n"] and median(times) == summary["median"], name)
        require(min(times) == summary["minimum"] and max(times) == summary["maximum"], name)
        require(sum(x <= 3 for x in times) == summary["le3"], name)
        require(sum(v["executed_actions"] == 0 for v in exits) == summary["without_actions"], name)
        require(sum(v["step"] <= 3 or not v["executed_actions"] for v in exits)
                == summary["le3_or_no_actions"], name)
    require(steps == 272, "six-case trace coverage")
    quality = data["quality"]
    dist = quality["distributions"]
    for label, v in dist.items():
        require(v["count"] == v["act"] + v["finish"] == sum(v["domains"].values()), label)
        require(sum(v["operations"].values()) == v["atom_count"], label)
    require(len(quality["tier2a"]) == 21 and len(quality["tier2b"]) == 23, "non-full samples")
    require(dist["Combined"]["count"] == 212 and dist["Combined"]["finish"] == 16, "labels")
    dyn = data["dynamics"]
    require(dyn["dagger"]["checksums"]["train"] == quality["train_rows_sha256"], "training hash")
    for arm, updates, n, consumed in [("offline", 22, 120, 176), ("dagger", 40, 212, 316)]:
        curve = dyn[arm]["curve"]
        require(len(curve) == updates and all(s["pre"] > 1 and s["post"] <= 1.0001 for s in curve), arm)
        order = [i for s in curve for i in s["estimated_input_rows_1based"]]
        require(len(order) == consumed and sorted(order[:n]) == list(range(1, n + 1)), arm)
        require(data["consumption"]["by_arm"][arm]["samples"] == consumed, arm)
    pairs = data["pairs"]
    require(pairs["provenance"]["eligible_only_train"] and pairs["provenance"]["task_overlap"] == 0,
            "train-only provenance")
    index = pairs["index_by_category"]
    per = pairs["decisions_audit"]
    require(len(per) == 212 and all(r["chosen_total"] <= 8192 for r in per), "context")
    for group, rows in index.items():
        counts = pairs["group_counts"][group]
        require(len(rows) == len(set(rows)) == counts["all"], group)
        require(all(1 <= i <= len(per) for i in rows), group)
        for src in pairs["sources"]:
            require(sum(per[i - 1]["source"] == src for i in rows) == counts[src], group)
    eligible = [r for r in per if r.get("disposition") == "alternate"]
    require({z["line"] for z in eligible if z["trigger_evidence"]} == set(index["A_strict"]), "A")
    require(set(index["A_student_only"]) == set(index["A_strict"]) - set(index["A_previous_teacher_only"]), "A split")
    require(all(z["student_total"] <= 8192 for z in eligible), "rejected context")
    full = [r for r in per if r["source"] in ("D0", "D1-1")]
    require([x["line"] for x in full if x["chosen_op"] != "FINISH"] == index["B_finish"], "B")
    require([x["line"] for x in full if x["chosen_op"] in ("office_tool", "cli_run")] == index["C_anchor"], "C")
    require(max(pairs["token_checks"].values()) <= 8192, "token budget")
    require(all(z["total"] == z["scaffold"] + z["thought_content"] + z["mode_actions"] + z["eos"]
                for z in pairs["token_distribution"].values()), "token attribution")
    return {"verified_decisions": steps, "verified_train_rows": len(per),
            "observed_choices": len(eligible), "same_frame_full_student": len(index["A_reliable_T1"]),
            "controlled_finish": len(index["B_finish"]), "tool_anchors": len(index["C_anchor"])}


if __name__ == "__main__":
    report = Path(__file__).resolve().parents[1] / "manifests/osworld_v1/stage7b_v2_diag_report.json"
    print(json.dumps(audit(json.loads(report.read_bytes())), sort_keys=True))
