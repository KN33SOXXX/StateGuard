"""OSWorld A/B reports from native attempt, transport, VM, observation and action journals."""

import argparse
from collections import Counter, defaultdict
import hashlib
import importlib
import json
import math
from pathlib import Path
import re
import sys
import tempfile

SOURCES = {"model", "rule", "model+rule", "consecutive_probe"}
GROUPS = {"A": "off", "B": "active"}
TIME_OR_DECOR = re.compile(r"^(?:\d{1,2}[:∶]\d{2}(?::\d{2})?|--:--|\d+%|\s*)$")
CONTENT = {"paragraph", "heading", "document-text", "table-cell", "list-item", "tree-item", "text", "entry"}
SURFACES = {"dialog", "alert", "document-frame", "document-web", "document-text", "document-presentation"}
DECOR = re.compile(r"\b(?:software updates?|can't update chrome|memory usage|download update)\b", re.I)
SCORED = {"full", "partial", "zero"}


def check(value, reason):
    if not value:
        raise ValueError(reason)


def ratio(num, den):
    return num / den if den else None


def rate(num, den):
    return {"numerator": num, "denominator": den, "rate": ratio(num, den)}


def read(path):
    return json.loads(path.read_text())


def rows(path):
    with path.open() as fp:
        return [json.loads(line) for line in fp if line.strip()]


def optional_rows(path):
    return rows(path) if path.is_file() else []


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    text = (
        obj
        if isinstance(obj, str)
        else json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"
    )
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as fp:
        fp.write(text)
        tmp = Path(fp.name)
    tmp.replace(path)


def local(root, relative):
    path = (root / relative).resolve()
    check(path.is_relative_to(root.resolve()), "Attempt path escapes group directory")
    return path


def unique(rows_, key):
    out = {}
    for row in rows_:
        value = row[key]
        check(value not in out, f"Duplicate {key}: {value}")
        out[value] = row
    return out


def native_functions(checkout):
    sys.path.insert(0, str(checkout.resolve() / "scripts"))
    sys.path.insert(0, str(checkout.resolve()))
    archive = importlib.import_module("analyze_official_calibration")
    native = archive.native_api(checkout)
    return archive, native, importlib.import_module("stateguard.dagger.stagnation").equivalent


def checked_score(d):
    val = d["native_score"]
    if val is None:
        return None
    check(type(val) in (int, float) and math.isfinite(val) and 0 <= val <= 1, "Invalid task score")
    return float(val)


def category(attempt):
    score = checked_score(attempt)
    if score is None:
        return "env_unrecoverable" if attempt["status"] == "env_unrecoverable" else "unscored"
    check(attempt["status"] == "scored", "Scored attempt has non-scored status")
    return "full" if score == 1 else "zero" if score == 0 else "partial"


def transport(events, student_port=8110):
    dispatch, end = {}, {}
    counts = Counter()
    for row in events:
        k = (row["endpoint"], row["call"])
        check(row["endpoint"] in (student_port, 8112), "Unknown endpoint")
        if row["event"] == "dispatch":
            check(k not in dispatch, "Repeated HTTP dispatch")
            dispatch[k] = row
        else:
            check(
                k in dispatch and k not in end and row["request_id"] == dispatch[k]["request_id"],
                "HTTP terminal receipt lacks matching dispatch",
            )
            check(row["event"] in {"returned", "error", "interrupted"}, "Unknown HTTP event")
            end[k] = row
    for key in dispatch:
        port = str(key[0])
        counts[port + "_calls"] += 1
        final = end.get(key)
        if final is None:
            counts[port + "_missing_terminal"] += 1
        elif final["event"] in {"error", "interrupted"}:
            counts[port + "_" + final["event"]] += 1
        if final is None or final["event"] != "returned":
            counts[port + "_tokens_unknown_requests"] += 1
            continue
        counts[port + "_returned"] += 1
        both = True
        for field in ("prompt_tokens", "completion_tokens"):
            value = final.get(field)
            if value is None:
                both = False
            else:
                check(type(value) is int and value >= 0, "Invalid HTTP token count")
                counts[port + "_" + field] += value
        counts[port + "_tokens_unknown_requests"] += int(not both)
    return counts


def vm_seconds(events):
    created, started, removed = {}, {}, {}
    for row in events:
        c, time, event = row["container_id"], row["unix"], row["event"]
        if event == "create_requested":
            continue
        check(isinstance(c, str) and re.fullmatch(r"[0-9a-f]{64}", c), "Invalid container ID")
        check(math.isfinite(time) and event in {"created", "start", "removed"}, "Invalid VM lifecycle event")
        mapping = {"created": created, "start": started, "removed": removed}[event]
        check(c not in mapping, "Duplicate VM event")
        mapping[c] = time
    check(set(started) <= set(created) and set(removed) <= set(created), "VM lifecycle lacks creation")
    check(set(created) == set(removed), "A created VM has no cleanup receipt")
    for k, v in started.items():
        check(created[k] <= v <= removed[k], "Reversed VM lifecycle")
    return sum(removed[k] - v for k, v in started.items())


def semantic_rows(obs, native):
    if not obs or not obs.get("valid") or not obs.get("controls"):
        return set()
    out = set()
    for line in native.control_rows(obs["controls"]):
        parts = line.split("\t", 2)
        if len(parts) < 2:
            continue
        role, text = parts[:2]
        state = parts[2] if len(parts) == 3 else ""
        if text and not TIME_OR_DECOR.fullmatch(text) and not DECOR.search(text):
            out.add((role, text, state))
    return out


def state_evidence(op, before, after, signal, native, seen_states=()):
    p = signal["progress"]
    refs = set(p["evidence_refs"])
    check(
        not refs or refs <= {before["image_sha256"], after["image_sha256"]},
        "Checkpoint cites unrelated observation",
    )
    supported = bool(refs) and p["target"] == signal["scope"]["node_id"]
    explicit = supported and p["status"] == "progress_observed"
    a, b = semantic_rows(before, native), semantic_rows(after, native)
    old = {(r, t) for r, t, _ in a}
    new = {(r, t) for r, t, _ in b}
    op_name = op["op"]
    # Require an oriented change in a named document/view, a named control state
    # or task-facing content. Browser chrome, clocks, and generic redraws are insufficient.
    target_state = bool(
        {
            (r, t, st)
            for r, t, st in b - a
            if (r, t) in old
            and r in {"check-box", "radio-button", "table-cell", "page-tab", "list-item", "tree-item"}
            and set(st.split(",")) & {"selected", "checked"}
        }
    )
    surface = any(r in SURFACES for r, t in old ^ new)
    typed = (
        op_name == "write"
        and bool(op.get("text", "").strip())
        and any(
            role in CONTENT and op["text"].strip().casefold() in text.casefold() for role, text in new - old
        )
    )
    content_change = bool(a and b and (target_state or surface or typed))
    old_content = {pair for pair in old if pair[0] in CONTENT}
    new_content = {pair for pair in new if pair[0] in CONTENT}
    scrolling = op_name == "scroll" and (
        explicit or bool(a and b and new_content - old_content and old_content - new_content)
    )
    fresh = frozenset(b) not in seen_states
    return (
        explicit or fresh and (content_change or scrolling),
        op_name == "wait" and supported and p["reasonable_wait"],
        scrolling and (explicit or fresh),
    )


def protected_step(event, operation, reasonable_wait, advancing_scroll, previous_scroll, controller_alert):
    """Count an eligible protected action once, with any actual native alert on that step."""
    clicks = operation.get("clicks", 0) if operation["op"] == "scroll" else 0
    direction = (clicks > 0) - (clicks < 0)
    continuous = bool(direction and advancing_scroll and previous_scroll == (event - 1, direction))
    counts = Counter(
        reasonable_wait_steps=int(reasonable_wait),
        valid_scroll_steps=int(continuous),
        wait_false_interrupts=int(reasonable_wait and controller_alert),
        scroll_false_interrupts=int(continuous and controller_alert),
    )
    return ((event, direction) if advancing_scroll and direction else None), counts


def count_recovery(actions, emissions, deliveries, equivalent):
    """A unique alert is anchored to its first consuming student call, including invalid calls."""
    c = Counter()
    examples = []
    for wid, first in deliveries.items():
        check(wid in emissions, "Delivered alert lacks a recorded source")
        cause = emissions[wid]
        family = "burst_guard" if cause["source"] == "burst_guard" else "controller"
        before = [a for a in actions if a["decision"] <= cause["decision"] and a["event"] <= cause["event"]]
        prior_ids = cause["recent_steps"]
        pattern = [a["op"] for a in before if a["event"] in prior_ids]
        if not prior_ids and cause["source"] != "consecutive_probe":
            pattern = [a["op"] for a in before[-1:]]
        # Consecutive-PROBE alerts may precede every action; any real action is then a switch from PROBE.
        if not pattern and cause["source"] != "consecutive_probe":
            raise ValueError("Action alert lacks its pre-alert pattern")
        future = [a for a in actions if a["decision"] >= first][:3]
        switched = any(not any(equivalent(a["op"], old) for old in pattern) for a in future)
        recovered = switched and any(a["progress"] for a in future)
        c[family + "_delivered"] += 1
        c[family + "_recovered"] += int(recovered)
        c[family + "_short_followup"] += int(len(future) < 3)
        c[family + "_no_followup"] += int(not future)
        examples.append((wid, recovered, len(future)))
    return c, examples


def terminal_frame_failure(attempt, episode):
    """Use the terminal native cause, including exhausted Collector.fresh_after retries."""
    if checked_score(attempt) is not None:
        return False
    marker = "Native image contract changed"
    result_path = episode / "episode.json"
    result = read(result_path) if result_path.is_file() else {}
    terminal = result.get("status") or attempt.get("native_status")
    if terminal == "observation_failure":
        failures = optional_rows(episode / "observation_failures.jsonl")
        return bool(failures and marker in str(failures[-1].get("error", "")))
    cause = result.get("error") or attempt.get("error")
    if not cause and terminal in (None, "runtime_error"):
        cause = attempt.get("error_key")
    return marker in str(cause)


def attempt_counts(root, a, tools, *, student_port=8110):
    archive, native, equivalent = tools
    output = Counter()
    attempt = local(root, a["attempt_dir"])
    ep = local(root, a["episode_dir"])
    output["terminal_native_image_contract_failures"] = int(terminal_frame_failure(a, ep))
    net = attempt / "student_http.jsonl"
    vm = attempt / "vm_lifecycle.jsonl"
    if not net.exists():
        check(not a.get("http_8110") and checked_score(a) is None, "Missing HTTP journal")
    output.update(transport(optional_rows(net), student_port=student_port))
    check(
        a["teacher_enabled"] is False
        and a["teacher_http_calls"] == 0
        and a["http_8112"] == 0
        and not output["8112_calls"],
        "Teacher firewall failed",
    )
    check(output[f"{student_port}_calls"] == a[f"http_{student_port}"], "HTTP count mismatch")
    output["vm_seconds"] += vm_seconds(optional_rows(vm))
    if checked_score(a) is not None:
        check(output["vm_seconds"] > 0, "Scored episode lacks observed VM time")
    started = optional_rows(ep / "decisions_started.jsonl")
    begins = unique(started, "decision_id")
    positions = {key: i for i, key in enumerate(begins)}
    responses = unique(optional_rows(ep / "student_calls.jsonl"), "decision_id")
    done = unique(optional_rows(ep / "decisions.jsonl"), "decision_id")
    check(set(done) <= set(responses) <= set(begins), "Unmatched decision journal")
    output["student_decisions"] += len(begins)
    output["schema_valid"] += sum(bool(r["response"].get("valid_schema")) for r in responses.values())
    for key, r in done.items():
        check(
            r["student_proposal"] == responses[key]["response"]
            and r["student_input"] == begins[key]["student_input"],
            "Completed decision differs from original call",
        )
        if "burst_truncated" in r:
            output["burst_decisions"] += 1
            output["burst_truncated"] += int(r["burst_truncated"])
            output["burst_clipped_operations"] += r["burst_truncated_count"]
            output["burst_interrupted_actions"] += r["cancelled_remaining_operations"]
            if r["burst_interrupted_reason"]:
                output["burst_interrupted_" + r["burst_interrupted_reason"]] += 1
    check(
        not any(r["teacher_query"]["queried"] or r["teacher_target"] for r in done.values()),
        "Teacher decision present",
    )
    score = checked_score(a)
    finish = any(
        r["response"].get("valid_schema") and (r["response"].get("decision") or {}).get("mode") == "FINISH"
        for r in responses.values()
    )
    output["false_done"] += int(finish and score is not None and score < 1)
    output["unverified_done"] += int(finish and score is None)
    output["budget_exhausted"] += int(a.get("native_status") in ("budget_stop", "resource_budget_stop"))
    recorded = optional_rows(local(root, a["replay_events"]))
    check(
        [r["record_index"] for r in recorded] == list(range(len(recorded))),
        "Incomplete controller receipt order",
    )
    signals = unique([s for s in recorded if s["kind"] != "reset_counts"], "window_id")
    check(all(s["kind"] in {"update", "probe"} for s in signals.values()), "Unknown controller event")
    logged = {s["window_id"]: s for r in done.values() for s in r["post_action_signal"]}
    for wid, s in logged.items():
        check(
            wid in signals and all(signals[wid].get(k) == v for k, v in s.items()), "Native signal mismatch"
        )
    updates = unique([s for s in signals.values() if s["kind"] == "update"], "event")
    all_tr = optional_rows(ep / "transitions.jsonl")
    unique(all_tr, "event")
    by_event = {t["event"]: r["decision_id"] for r in done.values() for t in r["execution"]}
    complete = checked_score(a) is not None
    if complete:
        check(all_tr == [t for d in done.values() for t in d["execution"]], "Execution receipts incomplete")
    obs_dir = local(root, a["observations_dir"])
    observations = archive.frames(obs_dir) if all_tr else {}
    actions, emissions, deliveries = [], {}, {}
    sources = Counter()
    scored_timings = []
    valid_scroll_last = None
    seen_states = set()
    for t in all_tr:
        if not t["receipt"]["executed"]:
            valid_scroll_last = None
            continue
        event = t["event"]
        (one,) = t["executed_action"]["actions"]
        check(t["executed_by"] == "student", "Non-student primitive")
        sig = updates.get(event)
        before = after = None
        if t["after_ref"]:
            after = observations.get(t["observation_sequence"])
            check(after and after["image_sha256"] == t["after_ref"], "Inconsistent post frame")
            if after:
                before = next(
                    (
                        o
                        for i, o in sorted(observations.items(), reverse=True)
                        if i < after["sequence"] and o["image_sha256"] == t["before_ref"]
                    ),
                    None,
                )
                check(before, "Missing pre frame")
        decision_key = sig["decision_id"] if sig else by_event.get(event)
        if decision_key is None and not complete and started:
            decision_key = started[-1]["decision_id"]
        check(decision_key in positions, "No owning decision for execution")
        changed = wait = scroll = False
        if sig:
            check(sig["action"] == one and before and after, "Controller action differs from execution")
            seen_states.add(frozenset(semantic_rows(before, native)))
            changed, wait, scroll = state_evidence(one, before, after, sig, native, seen_states)
            seen_states.add(frozenset(semantic_rows(after, native)))
        elif complete:
            check(t["receipt"].get("terminal") or not t.get("after_ref"), "Missing action detector receipt")
        valid_scroll_last, protected = protected_step(
            event, one, wait, scroll, valid_scroll_last, bool(sig and sig.get("next_alert"))
        )
        output.update(protected)
        actions.append(dict(event=event, op=one, decision=positions[decision_key], progress=changed))
        output["observed_progress_actions"] += int(changed)
        output["executed_actions"] += 1
        if len(actions) > 1 and equivalent(actions[-2]["op"], one):
            output["repeat_actions"] += 1
    for wid, sig in signals.items():
        if sig["kind"] == "update":
            output["detector_action_windows"] += 1
            model_s = sig.get("model_score_seconds", 0)
            check(math.isfinite(model_s) and model_s >= 0, "Invalid detector timing")
            output["model_all_seconds"] += model_s
            if sig["status"] == "scored":
                check(
                    math.isfinite(sig["p_stagnant"]) and 0 <= sig["p_stagnant"] <= 1 and model_s > 0,
                    "Invalid scored evidence",
                )
                scored_timings.append(model_s)
            output["status_" + sig["status"]] += 1
        else:
            output["probe_windows"] += 1
        output["detector_total_seconds"] += sig["elapsed_seconds"]
        alert = sig.get("next_alert")
        if alert:
            src = alert["trigger_source"]
            check(
                src in SOURCES and alert["source_window_id"] == wid and src == sig["trigger_source"],
                "Unknown emitted alert",
            )
            sources[src] += 1
            emissions[wid] = dict(
                source=src,
                event=sig["event"],
                decision=positions[sig["decision_id"]],
                recent_steps=[x["step"] for x in alert.get("recent_attempts", [])],
                alert=alert,
            )
    for key, r in done.items():
        if r.get("burst_interrupted_reason") == "consecutive_no_effect":
            last = r["post_action_signal"][-1]
            wid = last["window_id"]
            check(wid not in emissions, "Burst feedback collides with controller alert")
            emissions[wid] = dict(
                source="burst_guard",
                event=last["event"],
                decision=positions[key],
                recent_steps=[t["event"] for t in r["execution"][-2:]],
            )
            sources["burst_guard"] += 1
    for key, r in begins.items():
        alert = r["student_input"]["progress_alert"]
        if not alert:
            continue
        wid = alert["source_window_id"]
        check(
            wid in emissions
            and emissions[wid]["source"] == alert["trigger_source"]
            and emissions[wid]["decision"] < positions[key],
            "Delivered alert lacks matching prior emission",
        )
        if alert["trigger_source"] in SOURCES:
            check(emissions[wid]["alert"] == alert, "Delivered alert differs from emitted payload")
            output["post_alert_calls"] += 1
            output["post_alert_schema_valid"] += int(
                bool(responses.get(key, {}).get("response", {}).get("valid_schema"))
            )
        deliveries.setdefault(wid, positions[key])
    delivery_rows = [
        (r["decision_id"], r["alert"]["source_window_id"])
        for r in optional_rows(ep / "interventions.jsonl")
        if r.get("event") == "consumed_by_normal_call"
    ]
    check(
        delivery_rows
        == [
            (k, r["student_input"]["progress_alert"]["source_window_id"])
            for k, r in begins.items()
            if r["student_input"]["progress_alert"]
        ],
        "ProgressAlert consumption journal mismatch",
    )
    kcounts, _ = count_recovery(actions, emissions, deliveries, equivalent)
    output.update(kcounts)
    output["detector_scored_steps"] += len(scored_timings)
    output["model_scored_seconds"] += sum(scored_timings)
    output["model_steady_steps"] += max(0, len(scored_timings) - 1)
    output["model_steady_seconds"] += sum(scored_timings[1:])
    for name, v in sources.items():
        output["emit_" + name] += v
    for wid in deliveries:
        output["deliver_" + emissions[wid]["source"]] += 1
    output["undelivered_controller"] += sum(sources[s] for s in SOURCES) - output["controller_delivered"]
    output["environment_attempts"] += len(all_tr)
    return output


def performance(items):
    bins = Counter(category(a) for a in items)
    n = len(items)
    scored = sum(bins[s] for s in SCORED)
    total = sum(checked_score(a) for a in items if checked_score(a) is not None)
    return {
        "tasks": n,
        **{s: bins[s] for s in ("full", "partial", "zero", "unscored", "env_unrecoverable")},
        "unscored_including_unrecoverable": n - scored,
        "scored": scored,
        "native_score_sum": total,
        "binary_sr_all": rate(bins["full"], n),
        "partial_credit_rate_all": rate(bins["partial"], n),
        "continuous_sr_all_missing_as_zero": rate(total, n),
        "binary_sr_scored": rate(bins["full"], scored),
        "continuous_sr_scored": rate(total, scored),
    }


def metrics(c):
    emitted = sum(c["emit_" + s] for s in SOURCES)
    opportunities = c["detector_action_windows"] + c["probe_windows"]
    details = {
        "real_executed_actions": c["executed_actions"],
        "terminal_native_image_contract_failures": c["terminal_native_image_contract_failures"],
        "repeat_rate": rate(c["repeat_actions"], c["executed_actions"]),
        "environment_attempts": c["environment_attempts"],
        "schema_valid_rate": rate(c["schema_valid"], c["student_decisions"]),
        "burst_truncated_rate": rate(c["burst_truncated"], c["burst_decisions"]),
        "operations_clipped_by_length": c["burst_clipped_operations"],
        "cancelled_in_burst": c["burst_interrupted_actions"],
        "burst_guard_interruptions": c["burst_interrupted_consecutive_no_effect"],
        "controller_burst_interruptions": c["burst_interrupted_stagnation_alert"],
        "scored_coverage": rate(c["detector_scored_steps"], c["detector_action_windows"]),
        "detector_all_seconds": c["detector_total_seconds"],
        "model_all_score_call_seconds": c["model_all_seconds"],
        "model_ms_scored_all": rate(c["model_scored_seconds"] * 1000, c["detector_scored_steps"]),
        "model_ms_steady": rate(c["model_steady_seconds"] * 1000, c["model_steady_steps"]),
        "emitted_controller_alerts": emitted,
        "emitted_by_source": {s: c["emit_" + s] for s in sorted(SOURCES | {"burst_guard"})},
        "delivered_by_source": {s: c["deliver_" + s] for s in sorted(SOURCES | {"burst_guard"})},
        "undelivered_controller_alerts": c["undelivered_controller"],
        "probe_windows": c["probe_windows"],
        "alerts_per_controller_opportunity": rate(emitted, opportunities),
        "post_controller_alert_schema": rate(c["post_alert_schema_valid"], c["post_alert_calls"]),
        "k3_recovery": rate(c["controller_recovered"], c["controller_delivered"]),
        "k3_burst_guard_recovery": rate(c["burst_guard_recovered"], c["burst_guard_delivered"]),
        "k3_short_followup": c["controller_short_followup"],
        "k3_without_followup": c["controller_no_followup"],
        "wait_false_interrupt_rate": rate(c["wait_false_interrupts"], c["reasonable_wait_steps"]),
        "scroll_false_interrupt_rate": rate(c["scroll_false_interrupts"], c["valid_scroll_steps"]),
        "false_done": c["false_done"],
        "unverified_done": c["unverified_done"],
        "budget_exhausted": c["budget_exhausted"],
        "vm_minutes": c["vm_seconds"] / 60,
    }
    for port in ("8110", "8112"):
        details["http_" + port] = {
            field: c[port + "_" + field]
            for field in (
                "calls",
                "returned",
                "error",
                "interrupted",
                "missing_terminal",
                "prompt_tokens",
                "completion_tokens",
                "tokens_unknown_requests",
            )
        }
    return details


def check_canary(group, stats, outcomes, n):
    m = metrics(stats)

    def at_least(item, threshold):
        return item["denominator"] > 0 and item["rate"] >= threshold

    def below(item, threshold):
        return item["denominator"] > 0 and item["rate"] < threshold

    gates = {
        "ten_first_attempts": n == 10,
        "teacher_http_zero": not m["http_8112"]["calls"],
        "unscored_at_most_one": outcomes["unscored_including_unrecoverable"] <= 1,
    }
    if group == "A":
        # The qualitative all-task truncation deadlock check has no arbitrary low-SR cutoff.
        # It requires global clipping, no observed progress and budget exhaustion across the batch.
        deadlocked = (
            stats["burst_decisions"] > 0
            and stats["burst_decisions"] == stats["burst_truncated"]
            and not stats["observed_progress_actions"]
            and stats["budget_exhausted"] == n
            and not outcomes["full"]
            and not outcomes["partial"]
        )
        gates.update(
            schema_valid_rate_at_least_90pct=at_least(m["schema_valid_rate"], 0.9),
            no_systematic_native_image_contract_failures=m["terminal_native_image_contract_failures"] < 2,
            no_whole_canary_truncation_deadlock=not deadlocked,
        )
    else:
        gates.update(
            scored_coverage_at_least_95pct=at_least(m["scored_coverage"], 0.95),
            steady_mean_at_most_1800_ms=(
                m["model_ms_steady"]["denominator"] > 0 and m["model_ms_steady"]["rate"] <= 1800
            ),
            controller_alerts_nonzero=m["emitted_controller_alerts"] > 0,
            alert_rate_below_35pct=below(m["alerts_per_controller_opportunity"], 0.35),
            post_alert_schema_at_least_90pct=at_least(m["post_controller_alert_schema"], 0.9),
        )
    return {
        "passed": all(gates.values()),
        "checks": gates,
        "first_attempt_outcomes": outcomes,
        "mean_executed_steps": ratio(stats["executed_actions"], n),
        "metrics": m,
    }


def histories(root, manifest, group, stage, commit, pool_hash):
    index = read(root / "canonical_attempts.json")
    check(
        index["test_manifest_sha256"] == pool_hash and index["run_commit"] == commit,
        "Mixed index/config identity",
    )
    tasks = manifest["tasks"]
    expected = tasks[:10] if stage == "canary" else tasks
    by_task = defaultdict(list)
    ids = {r["id"] for r in expected}
    all_ids = {r["id"] for r in tasks}
    receipts = set()
    for row in index["attempts"]:
        check(
            row["task_id"] in all_ids and row["attempt_id"] not in receipts, "Unexpected/duplicated attempt"
        )
        receipts.add(row["attempt_id"])
        if row["task_id"] not in ids:
            continue
        if stage == "canary" and row["attempt_number"] != 1:
            continue
        path = local(root, row["attempt_dir"]) / "attempt.json"
        data = read(path)
        check(all(k == "canonical" or row[k] == data.get(k) for k in row), "Attempt meta/index mismatch")
        check(row["run_commit"] == commit and row["test_manifest_sha256"] == pool_hash, "Stale task run")
        check(
            row["status"] not in {"queued", "running", "interrupted", "boundary_stop"},
            "Incomplete or boundary-stopped attempt",
        )
        check(row["ended_unix"] >= row["started_unix"], "Attempt timestamps reversed")
        by_task[row["task_id"]].append(row)
    chosen = {}
    for idx, task in enumerate(expected):
        tid = task["id"]
        seq = sorted(by_task[tid], key=lambda a: a["attempt_number"])
        check(
            1 <= len(seq) <= 3 and [a["attempt_number"] for a in seq] == list(range(1, len(seq) + 1)),
            "Missing attempt or retry limit exceeded",
        )
        check(
            all(a["logical_batch"] == idx // 10 + 1 and a["domain"] == task["domain"] for a in seq),
            "Unexpected task or logical batch",
        )
        if stage == "canary":
            chosen[tid] = seq[0]
            continue
        check(not any(checked_score(a) is not None for a in seq[:-1]), "Retried a scored task")
        final = seq[-1]
        check([a for a in seq if a["canonical"]] == [final], "One final canonical attempt required")
        if checked_score(final) is None:
            check(len(seq) == 3, "Unscored final outcome has not exhausted its retry allowance")
            check(final["status"] == "env_unrecoverable", "Missing retry-exhaustion classification")
        chosen[tid] = final
    return expected, by_task, chosen


DEFINITIONS = {
    "frame_contract": "Group A stops for terminal native image contract errors on at least two distinct first-attempt tasks in its first ten. A rejected frame followed by successful reobservation is not a terminal error.",
    "performance": "Independent final attempt per task. Full=1, partial in (0,1), zero=0, and missing outcomes are exclusive. Full/all and continuous/all (missing=0) are shown with observed-score conditional estimates.",
    "cost": "All attempts including retries. Known tokens from returned HTTP responses, unknown requests disclosed separately. VM-minutes sum verified container start-to-removal intervals. End-to-end activity wall clock spans first attempt start to final completion or VM removal.",
    "repeats": "Adjacent actually executed primitives within one attempt; frozen native semantic equivalence, including two-pixel tolerance. Denominator includes the first action.",
    "alerts": "Emissions use next_alert, not raw trigger flags. Delivery requires the same source_window_id in a subsequent student input and consumption journal. Repeated deliveries of one alert after a schema failure count once for k=3; each call counts for post-alert schema.",
    "k3": "From the first delivered decision, examine at most three actually executed actions, skipping failed and PROBE steps. The window must contain both a switch from the pre-alert pattern and observed progress; they may occur on different actions. An initial PROBE guard with no action history uses PROBE as the pre-alert pattern. Short follow-ups remain in the denominator.",
    "protected": "Only emitted controller interruption on the protected action counts. Supported wait uses a scoped public checkpoint. Valid scroll is the second or later same-direction consecutive real scroll with new content on both steps. No protected steps gives a null rate.",
    "burst": "Deterministic burst_guard feedback is distinct from model/rule/controller alerts, even when handed to the same student. Burst length truncation divides by executed student ACT decisions with a recorded burst.",
    "timing": "CPU model times are monotonic wall time inside score(). Steady-state omits the first successful scored call per fresh attempt worker. Overall CPU model and controller times retain startup. PROBEs are alert opportunities but never model scoring calls.",
}


def make_report(root, manifest_path, checkout, stage):
    spec = read(manifest_path)
    mapping = unique(spec["tasks"], "id")
    check(
        len(mapping) == 80 and sum(r["domain"] == "gimp" for r in mapping.values()) == 8,
        "Expected frozen official 80",
    )
    cfg = read(root / "run_config.json")
    group = cfg["group"]
    commit = cfg["run_commit"]
    fingerprint = sha(manifest_path)
    check(
        group in GROUPS and len(commit) == 40 and cfg["test_manifest_sha256"] == fingerprint,
        "Invalid run identity",
    )
    check(
        cfg["detector_mode"] == GROUPS[group] and cfg["evaluation"]["teacher_enabled"] is False,
        "Invalid A/B group configuration",
    )
    if group == "B":
        check(
            cfg["threshold"] == 0.65 and cfg["detector_controller_version"] == "post-action-policy-v3-active",
            "Unfrozen Group B controller",
        )
    task_rows, histories_, chosen = histories(root, spec, group, stage, commit, fingerprint)
    data = Counter()
    canonical = Counter()
    tools = native_functions(checkout)
    cost_of = {}
    for tid, attempts in histories_.items():
        for a in attempts:
            counts = attempt_counts(root, a, tools)
            data.update(counts)
            if a["attempt_id"] == chosen[tid]["attempt_id"]:
                canonical.update(counts)
                cost_of[tid] = counts
    check(
        not (
            group == "A"
            and (
                data["detector_scored_steps"]
                or data["controller_delivered"]
                or any(data["emit_" + s] for s in SOURCES)
            )
        ),
        "Group A produced a detector score/alert",
    )
    common = {
        "group": group,
        "test_manifest_sha256": fingerprint,
        "run_commit": commit,
        "run_config_sha256": sha(root / "run_config.json"),
        "concurrency": cfg["concurrency"],
        "thread_profile": cfg["thread_profile"],
        "calibration_sha256": cfg["calibration_sha256"],
    }
    if "vm_probe_run_commit" in cfg:
        common.update(vm_probe_run_commit=cfg["vm_probe_run_commit"],
                      vm_probe_report_sha256=cfg["vm_probe_report_sha256"])
    result = performance(list(chosen.values()))
    if stage == "canary":
        failures = [tid for tid, counts in cost_of.items() if counts["terminal_native_image_contract_failures"]]
        return dict(common, **check_canary(group, data, result, len(task_rows)),
                    terminal_native_image_contract_task_ids=failures, definitions=DEFINITIONS)
    summaries = {}
    for key in ("domain", "macro_category", "seen"):
        grouped = defaultdict(list)
        for row in task_rows:
            label = ("Unseen" if row["domain"] == "gimp" else "Seen") if key == "seen" else row[key]
            grouped[label].append(chosen[row["id"]])
        summaries[key] = {name: performance(rs) for name, rs in sorted(grouped.items())}
    all_attempts = [a for batch in histories_.values() for a in batch]
    starts = [a["started_unix"] for a in all_attempts]
    ends = [a["ended_unix"] for a in all_attempts]
    for a in all_attempts:
        vmfile = local(root, a["attempt_dir"]) / "vm_lifecycle.jsonl"
        ends.extend(r["unix"] for r in optional_rows(vmfile) if r["event"] == "removed")
    m = metrics(data)
    cost = {
        "vm_minutes": m["vm_minutes"],
        "returned_prompt_tokens": sum(m["http_" + p]["prompt_tokens"] for p in ("8110", "8112")),
        "returned_completion_tokens": sum(m["http_" + p]["completion_tokens"] for p in ("8110", "8112")),
        "http_calls": sum(m["http_" + p]["calls"] for p in ("8110", "8112")),
        "executed_actions": m["real_executed_actions"],
    }
    return dict(
        common,
        status="complete",
        task_count=len(chosen),
        attempt_count=len(all_attempts),
        outcomes=result,
        breakdown=summaries,
        definitions=DEFINITIONS,
        all_attempt_metrics=m,
        canonical_behavior=metrics(canonical),
        wall_seconds=max(ends) - min(starts),
        all_attempt_cost_per_verified_full={k: rate(v, result["full"]) for k, v in cost.items()},
        service_sampling=cfg["service_sampling"],
        episode_limits=cfg["episode_limits"],
        task_results=[
            dict(
                id=tid,
                domain=mapping[tid]["domain"],
                outcome=category(a),
                native_score=checked_score(a),
                attempts=len(histories_[tid]),
                false_done=bool(cost_of[tid]["false_done"]),
                budget_exhausted=bool(cost_of[tid]["budget_exhausted"]),
                failed_attempts=[
                    {
                        "attempt_number": x["attempt_number"],
                        "status": x["status"],
                        "error_fingerprint": x.get("error_fingerprint"),
                    }
                    for x in histories_[tid]
                    if checked_score(x) is None
                ],
            )
            for tid, a in chosen.items()
        ],
    )


def comparison(a, b):
    check(
        a["group"] == "A" and b["group"] == "B" and a["status"] == b["status"] == "complete",
        "Incomplete group pair",
    )
    for key in (
        "test_manifest_sha256",
        "run_commit",
        "episode_limits",
        "service_sampling",
        "task_count",
        "concurrency",
        "thread_profile",
        "calibration_sha256",
    ):
        check(a[key] == b[key], f"Paired condition mismatch: {key}")
    for key in ("vm_probe_run_commit", "vm_probe_report_sha256"):
        check(a.get(key) == b.get(key), f"Paired VM measurement mismatch: {key}")
    pairs = [unique(r["task_results"], "id") for r in (a, b)]
    check(set(pairs[0]) == set(pairs[1]) and len(pairs[0]) == 80, "Unpaired test tasks")

    def fmt(v):
        return "—" if v is None else f"{v:.4f}".rstrip("0").rstrip(".") if isinstance(v, float) else str(v)

    def cell(x):
        if isinstance(x, dict):
            return f"{fmt(x['numerator'])} / {fmt(x['denominator'])} ({fmt(x['rate'])})"
        return fmt(x)

    def table(labels):
        return ["| Metric | A | B |", "|---|---:|---:|"] + [
            f"| {n} | {cell(x)} | {cell(y)} |" for n, x, y in labels
        ]

    x, y = a["outcomes"], b["outcomes"]
    ma, mb = a["all_attempt_metrics"], b["all_attempt_metrics"]
    out = ["# Group B vs Group A on 80 OSWorld tasks", "", f"Run commit `{a['run_commit']}`.", ""]
    if a.get("vm_probe_run_commit"):
        out += [f"VM latency probe commit `{a['vm_probe_run_commit']}`. "
                f"Original receipt SHA-256 `{a['vm_probe_report_sha256']}`.", ""]
    fields = (
        "full",
        "partial",
        "zero",
        "unscored",
        "env_unrecoverable",
        "binary_sr_all",
        "partial_credit_rate_all",
        "continuous_sr_all_missing_as_zero",
        "continuous_sr_scored",
    )
    out += table(
        [(k, x[k], y[k]) for k in fields]
        + [
            (k, a["canonical_behavior"][k], b["canonical_behavior"][k])
            for k in ("false_done", "budget_exhausted")
        ]
        + [
            ("Canonical " + k, a["canonical_behavior"][k], b["canonical_behavior"][k])
            for k in (
                "repeat_rate",
                "burst_truncated_rate",
                "k3_recovery",
                "wait_false_interrupt_rate",
                "scroll_false_interrupt_rate",
                "emitted_controller_alerts",
                "undelivered_controller_alerts",
                "model_ms_steady",
            )
        ]
        + [
            ("All attempts " + k, ma[k], mb[k])
            for k in (
                "real_executed_actions",
                "vm_minutes",
                "model_ms_steady",
                "k3_recovery",
                "wait_false_interrupt_rate",
                "scroll_false_interrupt_rate",
            )
        ]
        + [("wall_seconds", a["wall_seconds"], b["wall_seconds"])]
        + [
            (p + " " + f, ma["http_" + p][f], mb["http_" + p][f])
            for p in ("8110", "8112")
            for f in (
                "calls",
                "prompt_tokens",
                "completion_tokens",
                "interrupted",
                "missing_terminal",
                "tokens_unknown_requests",
            )
        ]
        + [
            (
                "Canonical " + name + " " + k,
                a["canonical_behavior"][name][k],
                b["canonical_behavior"][name][k],
            )
            for name in ("emitted_by_source", "delivered_by_source")
            for k in sorted(SOURCES | {"burst_guard"})
        ]
        + [
            (
                "Cost per verified full, " + k,
                a["all_attempt_cost_per_verified_full"][k],
                b["all_attempt_cost_per_verified_full"][k],
            )
            for k in a["all_attempt_cost_per_verified_full"]
        ]
    )
    for kind in ("domain", "macro_category", "seen"):
        out += [
            "",
            "## " + kind,
            "",
            "| Stratum | n | Full A | Full B | Mean score A (missing=0) | Mean score B (missing=0) |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for k, r in a["breakdown"][kind].items():
            s = b["breakdown"][kind][k]
            out.append(
                f"| {k} | {r['tasks']} | {r['full']} | {s['full']} | {fmt(r['continuous_sr_all_missing_as_zero']['rate'])} | {fmt(s['continuous_sr_all_missing_as_zero']['rate'])} |"
            )
    out += ["", "## Counting rules", ""] + ["- " + value for value in DEFINITIONS.values()]
    return "\n".join(out) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    for name in ("canary", "report"):
        p = sub.add_parser(name)
        for key in ("group-root", "manifest", "code-root"):
            p.add_argument("--" + key, type=Path, required=True)
        p.add_argument("--output", type=Path)
    p = sub.add_parser("compare")
    for key in ("a", "b", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "compare":
        save(args.output, comparison(read(args.a), read(args.b)))
        return
    result = make_report(args.group_root, args.manifest, args.code_root, args.mode)
    save(args.output or args.group_root / (args.mode + ".json"), result)
    if args.mode == "canary" and not result["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
