"""Check the published 8A summaries without accessing model, image or VM artifacts."""
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean

REPORT = "stage8a_diag_and_ab1_modernbert_report.json"
WRITER = "8472fece-c7dd-4241-8d65-9b3cd1a0b568"


def require(ok, item):
    if not ok:
        raise ValueError("8A evidence mismatch in " + item)


def verify_diagnostics(doc):
    a = doc["training_audit"]
    for arm, n in (("ab1", 22), ("ab2", 28)):
        steps = a["training"][arm]["curve"]
        require([s["step"] for s in steps] == list(range(1, n + 1)), arm)
        require(all(s["pre_grad_norm"] > 1 and 0 < s["post_grad_norm"] <= 1.0001 for s in steps), "clip")
        require(a["training"][arm]["verified_training_labels"] == n * 8, "label binding")
        require(a["sources"][arm]["multi_tool_targets"] == 0, "action contract")
        require(a["label_check"][arm] == 168, "supervision")
    ab2 = a["training"]["ab2"]
    for key, v in ab2["summary"]["loss_by_finish_count"].items():
        losses = [s["loss"] for s in ab2["curve"] if s["finish"] == int(key)]
        require(len(losses) == v["n"] and abs(mean(losses) - v["mean"]) < 1e-6, "batch composition")
    imp = a["impress"]
    require(sorted(imp["double_office_steps"] + imp["truncated_steps"]) == list(range(1, 26)), "Impress")
    require(len(imp["double_office_steps"]) == 19 and not imp["executions"], "double proposal")
    d = a["distribution"]
    for key, n in (("D0", 119), ("D1", 49), ("combined", 168)):
        table = d[key]["rows"]
        require(len(table) == 10 and sum(table["total"].values()) == n, key)
        for op, count in table["total"].items():
            require(sum(r[op] for k, r in table.items() if k != "total") == count, "category")
    for domain, row in d["combined"]["rows"].items():
        for op, count in row.items():
            require(d["D0"]["rows"][domain][op] + d["D1"]["rows"][domain][op] == count, "sources")
    cli = doc["cli_audit"]
    for source, n in (("native_cli", 6), ("teacher_cli", 2)):
        steps = cli[source]["steps"]
        require(len(steps) == n and all(not s["frozen_accept"] for s in steps), "CLI")
        require(dict(Counter(s["reason"] for s in steps)) == cli[source]["reasons"], "rejection counts")
    require(not cli["exporter_only_recoverable"] and not cli["raw_command_execution"], "CLI recovery")
    pool = doc["pool_audit"]
    t = pool["raw_totals"]
    require(t["upstream"] - sum(t[k] for k in ("detector_train_exclude", "cal_manifest",
            "test_manifest", "train_manifest")) == t["idle_before_gimp"], "frozen splits")
    require(not any(pool["pairwise_intersection_counts"].values()) and
            not any(pool["proposed_overlaps"].values()), "candidate exclusions")
    require(t["idle_before_gimp"] - pool["primary_gimp_counts"]["idle_before_gimp"]
            - t["secondary_gimp_excluded"] == t["strict_seen"], "GIMP")
    for col in ("primary_only", "strict_seen", "known_history", "proposed", "left_strict", "without_recorded_history"):
        require(sum(row[col] for row in pool["by_domain"].values()) == t[col], col)
    for k, case in pool["first_n_scenarios"].items():
        require(case["train"] == 54 + int(k) and case["left_strict"] == t["strict_seen"] - int(k)
                and case["left_without_history"] == t["without_recorded_history"] - int(k), "reserve")
    require(t["left_strict"] == t["strict_seen"] - 66 < 100 and not pool["reserve_target_met"], "shortfall")


def verify(doc):
    verify_diagnostics(doc)
    cases = doc["paired_tasks"]
    require(len({x["task_id"] for x in cases}) == len(cases) == 20 and cases[0]["task_id"] == WRITER, "cohort")
    for group, rows in (("original", cases[:10]), ("added", cases[10:]), ("all", cases)):
        for arm in ("off", "active"):
            m = doc["comparison"][group][arm]
            require(m["tasks"] == len(rows), "denominator")
            by_arm = [r[arm] for r in rows]
            require(m["true_full"] == sum(r[arm]["native"] == 1 and r["task_id"] != WRITER for r in rows),
                    "corrected score")
            require(m["unscored"] == sum(r["native"] is None for r in by_arm), "unscored")
            for k in ("decisions", "valid", "actions", "repeat", "progress", "office_landed", "cli_landed",
                      "finish_zero", "finish_total", "attempts", "http_8114"):
                require(sum(v[k] for v in by_arm) == m[k], k)
            for rate, num, den in (("schema_valid_rate", "valid", "decisions"),
                                   ("adjacent_repeat_rate", "repeat", "actions"),
                                   ("visible_progress_rate", "progress", "actions")):
                require(math.isclose(m[rate], m[num] / m[den]), rate)
            alerts = [z for r in by_arm for z in r["detector"]["alerts"] if z["source"] != "burst_guard"]
            delivered = [z for z in alerts if z["delivered_step"] is not None]
            a = m["detector"]
            require(len(alerts) == a["emitted_controller_alerts"], "emission")
            require(len(delivered) == a["k3_recovery"]["denominator"], "delivery")
            require(sum(z["recovered"] for z in delivered) == a["k3_recovery"]["numerator"], "recovery")
            for source, n in a["emitted_by_source"].items():
                if source != "burst_guard":
                    require(sum(z["source"] == source for z in alerts) == n, "source")
            raw = Counter()
            for y in by_arm:
                raw.update(y["detector"]["raw"])
            latency = a["model_ms_steady"]
            require(math.isclose(raw["model_steady_seconds"] * 1000, latency["numerator"], abs_tol=1e-6)
                    and raw["model_steady_steps"] == latency["denominator"], "timing")
            harm = a["protected_false_interrupt_rate"]
            require(raw["reasonable_wait_steps"] + raw["valid_scroll_steps"] == harm["denominator"] and
                    raw["wait_false_interrupts"] + raw["scroll_false_interrupts"] == harm["numerator"], "protected")
    release = doc["release"]
    require(release["http_8110"] == release["http_8112"] == release["teacher_http_calls"] == 0, "HTTP")
    require(release["inventory"]["exact_ids"] and release["port_8114_free"] and
            not any(release["final"]["gpu_memory_mib"].values()), "resources")
    return {arm: doc["comparison"]["all"][arm]["true_full"] for arm in ("off", "active")}


if __name__ == "__main__":
    path = Path(__file__).resolve().parents[1] / "manifests" / "osworld_v1" / REPORT
    print(json.dumps(verify(json.loads(path.read_text(encoding="utf-8")))))
