"""Replay official shadow trajectories. Uses saved public observations and cached probabilities only.

Run under the official GUI Python with --code-root pointing at the frozen StateGuard checkout.
Labels describe observable GUI effects; neither native task outcomes nor model scores enter labeling.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from statistics import fmean

CONTROLLER_SHA = "37598a682dcf901c9ef9d0ea98f27da6268b407ff49432dd5bf6a7e08a61be82"
THRESHOLDS = [i / 100 for i in range(56, 76)]
DOMAINS = {
    "chrome",
    "gimp",
    "libreoffice_calc",
    "libreoffice_impress",
    "libreoffice_writer",
    "multi_apps",
    "os",
    "thunderbird",
    "vlc",
    "vs_code",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def data_hash(value):
    return sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def lines(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(
        value
        if isinstance(value, str)
        else json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    temporary.replace(path)


def ratio(num, den):
    return num / den if den else None


def quantile(ordered, q):
    if not ordered:
        return None
    idx = (len(ordered) - 1) * q
    lower, upper = math.floor(idx), math.ceil(idx)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (idx - lower)


def auc(positive, negative):
    return ratio(
        sum((a > b) + 0.5 * (a == b) for a in positive for b in negative), len(positive) * len(negative)
    )


@dataclass
class Native:
    controller: object
    config: object
    scope: object
    progress: object
    control_rows: object
    preprocessing: str


def native_api(code_root):
    controller_file = code_root / "stateguard/dagger/stagnation.py"
    require(
        file_hash(controller_file) == CONTROLLER_SHA,
        "Controller source differs from the frozen v3 implementation",
    )
    sys.path.insert(0, str(code_root.resolve()))
    s = importlib.import_module("stateguard.dagger.stagnation")
    require(
        Path(s.__file__).resolve() == controller_file.resolve(),
        "Imported Controller comes from a different checkout",
    )
    c = importlib.import_module("stateguard.dagger.contracts")
    return Native(
        s.Controller,
        s.DetectorConfig,
        c.Scope,
        c.Progress,
        importlib.import_module("stateguard.dagger.frozen_detector").control_rows,
        s.PREPROCESS_VERSION,
    )


def visible_rows(obs, native):
    if not obs or not obs.get("valid") or not obs["controls"]:
        return set()
    return {
        tuple(line.split("\t", 2)) for line in native.control_rows(obs["controls"]) if line.count("\t") >= 2
    }


def label(native, sig, action, before, after):
    """Score-blind predicates. A single arbitrary pixel/text change does not establish a useful effect."""
    progress = sig["progress"]
    refs = set(progress["evidence_refs"])
    scoped = progress["target"] == sig["scope"]["node_id"]
    observed_refs = {o["image_sha256"] for o in (before, after) if o}
    require(not refs or refs <= observed_refs, "Progress cites an unrelated public observation")
    op = action["op"] if action else "probe"
    a, b = visible_rows(before, native), visible_rows(after, native)
    if refs and scoped:
        if progress["reasonable_wait"] and op == "wait" and b:
            return "negative", "checkpoint_reasonable_wait"
        if progress["recovery_in_progress"] and op == "scroll":
            if a and b and a != b:
                return "negative", "checkpoint_scroll_changed_normalized_controls"
            return "unknown", "scroll_recovery_without_corroborated_navigation"
        if progress["recovery_in_progress"] and a and b:
            return "negative", "checkpoint_supported_recovery"
        if progress["status"] == "no_effect_supported":
            return "positive", "checkpoint_no_effect"
        if progress["status"] == "progress_observed" and op != "probe":
            return "negative", "checkpoint_progress"
    if not a or not b:
        return "unknown", "insufficient_public_controls"
    if op == "probe":
        if sig["had_substantive_progress"] and a != b:
            return "negative", "probe_observed_control_change"
        if not sig["had_substantive_progress"] and a == b and before["image_sha256"] == after["image_sha256"]:
            return "positive", "probe_identical_screen_and_controls"
        return "unknown", "probe_without_corroborated_effect"
    if not scoped:
        return "unknown", "different_progress_target"
    focus_before = {
        s for s in before["controls"].splitlines() if "focused" in s.rsplit("\t", 1)[-1].split(",")
    }
    focus_after = {s for s in after["controls"].splitlines() if "focused" in s.rsplit("\t", 1)[-1].split(",")}
    if (
        op in {"click", "rightClick", "doubleClick", "press", "hotkey"}
        and a == b
        and focus_before == focus_after
        and before["image_sha256"] == after["image_sha256"]
    ):
        return "positive", "discrete_action_identical_screen_and_normalized_controls"
    # A literal absent before and visible afterwards in an editable or document text control.
    if op == "write":
        literal = action["text"].strip().casefold()
        roles = {
            "entry",
            "text",
            "paragraph",
            "heading",
            "terminal",
            "document-text",
            "table-cell",
            "combo-box",
        }
        if (
            len(literal) >= 2
            and not any(literal in v.casefold() for r, v, _ in a if r in roles)
            and any(literal in v.casefold() for r, v, _ in b - a if r in roles)
        ):
            return "negative", "typed_literal_appeared"
    menu_roles = {"menu-item", "check-menu-item", "radio-menu-item", "popup-menu"}
    if op == "rightClick" and sum(r in menu_roles for r, _, _ in b - a) >= 2:
        return "negative", "context_menu_items_appeared"
    if (
        op == "press"
        and action["key"].casefold() in {"escape", "esc"}
        and (
            any(r in {"dialog", "alert", "popup-menu"} for r, _, _ in a - b)
            or sum(r in menu_roles for r, _, _ in a - b) >= 2
        )
    ):
        return "negative", "escape_closed_dialog_or_menu"
    if op in {"click", "doubleClick", "press"}:
        old = {(r, v) for r, v, _ in a if r in {"check-box", "check-menu-item", "radio-button"} and v}
        for role, name in sorted(old):
            states_a = {("checked" in st.split(",")) for r, v, st in a if (r, v) == (role, name)}
            states_b = {("checked" in st.split(",")) for r, v, st in b if (r, v) == (role, name)}
            if len(states_a) == len(states_b) == 1 and states_a != states_b:
                return "negative", "visible_named_toggle_changed"
    return "unknown", "no_predeclared_corroborated_effect"


def unique(items, key):
    result = {}
    for item in items:
        k = item[key]
        require(k not in result, f"Duplicate {key}: {k}")
        result[k] = item
    return result


def local_path(root, name):
    p = (root / name).resolve()
    require(p.is_relative_to(root.resolve()), f"Path outside stage2: {name}")
    return p


def frames(directory):
    files = sorted(directory.rglob("observation_*.json"))
    result = {}
    for path in files:
        o = load(path)
        seq = o["sequence"]
        require(seq not in result, f"Duplicate observation sequence {seq}")
        require(
            path.with_suffix(".png").is_file() and file_hash(path.with_suffix(".png")) == o["image_sha256"],
            f"Observation hash mismatch: {path.name}",
        )
        result[seq] = o
    return result


def get_frame(observations, seq, expected):
    o = observations.get(seq)
    require(o and o["image_sha256"] == expected, f"Missing or inconsistent public observation {seq}")
    return o


def review_index(path):
    if not path:
        return {}
    d = load(path)
    require(d["blind_to_scores_and_thresholds"] is True, "Review must be blind to scores and thresholds")
    result = {}
    for x in d["windows"]:
        k = (x["task_id"], x["window_id"])
        require(
            k not in result
            and x.get("reviewer")
            and x.get("rationale")
            and x["label"] in {"positive", "negative", "unknown"},
            "Invalid reviewed window",
        )
        result[k] = x
    return result


def canonical_steps(native, root, attempt, reviews, *, expected_split="calibration"):
    ep = local_path(root, attempt["episode_dir"])
    replay = local_path(root, attempt["replay_events"])
    task = attempt["task_id"]
    result = load(ep / "episode.json")
    require(
        result["mode"] in {"eval", "calibration"}
        and result["teacher_enabled"] is False
        and result["cost"]["teacher_http_calls"] == 0
        and result["cost"]["teacher_queries"] == 0,
        "Teacher independence failed",
    )
    decisions = lines(ep / "decisions.jsonl") if (ep / "decisions.jsonl").exists() else []
    signals = {}
    events = {}
    probes = {}
    obs = frames(local_path(root, attempt["observations_dir"]))
    burst = Counter()
    for i, rec in enumerate(decisions):
        state = rec["student_input"]
        require((state["task_id"], state["domain"]) == (task, attempt["domain"]), "Decision task mismatch")
        require(
            state["split"] == expected_split and state["student_version"] == "S0", f"Expected {expected_split} S0"
        )
        require(
            not rec["teacher_query"]["queried"] and not rec["teacher_target"],
            "Teacher data in shadow decision",
        )
        pre = state["observation"]
        current = get_frame(obs, pre["sequence"], pre["image_sha256"])
        if rec.get("burst_truncated"):
            burst["length_cap_decisions"] += 1
        burst["operations_clipped_by_length_cap"] += rec.get("burst_truncated_count", 0)
        if rec.get("burst_interrupted_reason"):
            burst[rec["burst_interrupted_reason"]] += 1
            burst["operations_cancelled_mid_burst"] += rec["cancelled_remaining_operations"]
        for transition in rec["execution"]:
            require(
                transition["event"] not in events and transition["executed_by"] == "student",
                "Duplicate event or non-S0 execution",
            )
            require(
                current["image_sha256"] == transition["before_ref"], "Action lacks matching pre-observation"
            )
            after = (
                get_frame(obs, transition["observation_sequence"], transition["after_ref"])
                if transition["after_ref"]
                else None
            )
            ops = transition["executed_action"]["actions"]
            require(len(ops) == 1, "Expected one operation per transition")
            events[transition["event"]] = (transition, ops[0], current, after)
            current = after
        for signal in rec["post_action_signal"]:
            key = signal["window_id"]
            require(key not in signals, "Duplicate native signal window")
            signals[key] = (signal, rec["decision_id"])
            if signal["status"] == "probe_no_action":
                after_ref = rec["public_probe_ref"]
                next_frames = [
                    o for n, o in obs.items() if n > pre["sequence"] and o["image_sha256"] == after_ref
                ]
                require(next_frames, "Probe post observation missing")
                if i + 1 < len(decisions):
                    next_seq = decisions[i + 1]["student_input"]["observation"]["sequence"]
                    exact_after = get_frame(obs, next_seq, after_ref)
                else:
                    # At end of the episode no later decision exists; the successful
                    # PROBE used the final valid observation before the terminal audit.
                    exact_after = max(next_frames, key=lambda o: o["sequence"])
                probes[key] = (pre, exact_after)
    transitions = lines(ep / "transitions.jsonl") if (ep / "transitions.jsonl").is_file() else []
    require(
        transitions == [v[0] for v in events.values()],
        "Decision journal and committed transition receipts differ",
    )
    trace = lines(replay)
    require([r["record_index"] for r in trace] == list(range(len(trace))), "Missing replay order receipts")
    output = []
    used = set()
    for r in trace:
        kind = r["kind"]
        if kind == "reset_counts":
            output.append({"kind": kind})
            continue
        require(kind in {"probe", "update"}, f"Unexpected controller call {kind}")
        window_id = r["window_id"]
        sig, decision = signals[window_id]
        require(window_id not in used, "Replay window duplicated")
        used.add(window_id)
        require(
            r["event"] == sig["event"] and (r.get("decision_id") in {None, decision}),
            "Receipt/decision mismatch",
        )
        require(
            all(r.get(k) == v for k, v in sig.items()),
            "Controller receipt differs from its committed decision signal",
        )
        if kind == "probe":
            require(sig["status"] == "probe_no_action", "Probe counted as action")
            action = None
            before, after = probes[window_id]
        else:
            tr, action, before, after = events[sig["event"]]
            require(
                tr["receipt"]["executed"] and after and r["action"] == action,
                "Replay action differs from actual execution",
            )
        actual, reason = label(native, sig, action, before, after)
        review = reviews.pop((task, window_id), None)
        if review:
            require(
                actual == "unknown"
                and review["before_ref"] == before["image_sha256"]
                and review["after_ref"] == after["image_sha256"],
                "Blind annotation contradicts or mismatches a public event",
            )
            actual, reason = review["label"], "blind_public_evidence_review"
        output.append(
            {
                "kind": kind,
                "task_id": task,
                "domain": attempt["domain"],
                "window_id": window_id,
                "decision_id": decision,
                "event": sig["event"],
                "action": action,
                "signal": sig,
                "label": actual,
                "label_source": reason,
                "before_ref": before["image_sha256"],
                "after_ref": after["image_sha256"],
                "before_sequence": before["sequence"],
                "after_sequence": after["sequence"],
                "legal_scroll": bool(action and action["op"] == "scroll" and actual == "negative"),
                "reasonable_wait": bool(action and action["op"] == "wait" and actual == "negative"),
                "review": review,
            }
        )
    require(used == set(signals), "A recorded controller window is missing from replay receipts")
    return output, burst, result


class CachedScorer:
    def score(self, instruction, actions, observations, proposal=None):
        if self.signal["status"] != "scored":
            raise ValueError("Original model score unavailable")
        return self.signal["p_stagnant"]


class CachedWindow:
    def __init__(self):
        self.scope = None
        self.actions = []
        self.features_used = None

    def features(self):
        return self.features_used


def assign_segments(steps):
    """Maximal consecutive independently positive windows, partitioned at resets and scope changes."""
    lengths = Counter()
    previous = None
    current = None
    for step in steps:
        if step["kind"] == "reset_counts" or step["label"] != "positive":
            current = None
            continue
        scope = step["signal"]["scope"]
        if current is None or previous != scope:
            current = step["task_id"] + ":" + step["window_id"]
        previous = scope
        step["segment"] = current
        lengths[current] += 1
    return lengths


def run_controller(native, steps, config, mode, threshold):
    scorer = CachedScorer()
    window = CachedWindow()
    provenance = "offline-replay-of-recorded-shadow-scores"
    controller = native.controller(
        native.config(mode=mode, threshold=threshold, threshold_provenance=provenance, **config), scorer
    )
    alerts = {}
    for step in steps:
        if step["kind"] == "reset_counts":
            controller.reset_counts()
            continue
        s = step["signal"]
        window.scope = native.scope(**s["scope"])
        scorer.signal = s
        scorer.version = s["detector_version"]
        scorer.runtime_versions = s["detector_runtime"]
        if step["kind"] == "probe":
            row = controller.record_probe(
                window=window,
                event=step["event"],
                decision_index=s["decision_index"],
                observation_ref=step["after_ref"],
                had_substantive_progress=s["had_substantive_progress"],
            )
        else:
            window.features_used = s["window_features"]
            if window.features_used:
                window.actions = window.features_used[0]
            p = s["progress"]
            progress = native.progress(**{**p, "evidence_refs": tuple(p["evidence_refs"])})
            row = controller.update(
                window_id=step["window_id"],
                window=window,
                instruction="",
                event=step["event"],
                action=step["action"],
                progress=progress,
            )
            if mode == "active":
                require(
                    row and (row["status"], row["p_stagnant"]) == (s["status"], s["p_stagnant"]),
                    "Cached model replay differs from original scoring result",
                )
            if p["status"] == "progress_observed":
                window.actions = []
        require(row and row["window_id"] == step["window_id"], "Controller window reconstruction mismatch")
        if row["next_alert"]:
            alerts[step["window_id"]] = row["next_alert"]["trigger_source"]
    return alerts


def distribution(steps, bursts):
    actions = [s for s in steps if s["kind"] == "update"]
    probes = sum(s["kind"] == "probe" for s in steps)
    statuses = Counter(s["signal"]["status"] for s in actions)
    scored = [s for s in actions if s["signal"]["status"] == "scored"]
    scores = sorted(s["signal"]["p_stagnant"] for s in scored)
    labels = Counter(s["label"] for s in actions)
    pos = [s["signal"]["p_stagnant"] for s in scored if s["label"] == "positive"]
    neg = [s["signal"]["p_stagnant"] for s in scored if s["label"] == "negative"]
    observed = [s["signal"]["model_score_seconds"] * 1000 for s in scored]
    attempted = [
        s["signal"]["model_score_seconds"] * 1000
        for s in actions
        if s["signal"]["status"] in {"scored", "unavailable"}
    ]
    require(all(math.isfinite(x) and x >= 0 for x in observed + attempted), "Invalid detector latency")
    return {
        "action_windows": len(actions),
        "probe_decisions": probes,
        "scored": len(scored),
        "scored_coverage": ratio(len(scored), len(actions)),
        "status_counts": dict(statuses),
        "detector_unavailable_count": statuses["unavailable"] + statuses["insufficient_history"],
        "detector_unavailable_fraction": ratio(
            statuses["unavailable"] + statuses["insufficient_history"], len(actions)
        ),
        "model_failure_fraction": ratio(statuses["unavailable"], len(actions)),
        "cpu_model_ms_per_scored_action": fmean(observed) if observed else None,
        "cpu_model_ms_per_attempted_score": fmean(attempted) if attempted else None,
        "cpu_model_ms_per_action": ratio(sum(attempted), len(actions)),
        "p_stagnant_quantiles": {f"p{q}": quantile(scores, q / 100) for q in [25, 50, 75, 90]},
        "no_effect_true_actions": labels["positive"],
        "no_effect_false_actions": labels["negative"],
        "unknown_actions": labels["unknown"],
        "scored_no_effect_true": len(pos),
        "scored_no_effect_false": len(neg),
        "scored_label_unknown": len(scored) - len(pos) - len(neg),
        "mean_p_no_effect_true": fmean(pos) if pos else None,
        "mean_p_no_effect_false": fmean(neg) if neg else None,
        "auroc_no_effect": auc(pos, neg),
        "burst_length_cap_decisions": bursts["length_cap_decisions"],
        "operations_clipped_by_length_cap": bursts["operations_clipped_by_length_cap"],
        "early_stop_no_effect": bursts["consecutive_no_effect"],
        "early_stop_alert": bursts["stagnation_alert"],
        "operations_cancelled_mid_burst": bursts["operations_cancelled_mid_burst"],
    }


def replay_counts(rows, alerts, baseline, segments):
    evidence = Counter()
    sources = Counter()
    caught = set()
    caught_rule = set()
    model_only = set()
    legal = Counter()
    for s in rows:
        if s["kind"] == "reset_counts":
            continue
        key = (s["task_id"], s["window_id"])
        source = alerts.get(key)
        rule = baseline.get(key)
        evidence[s["label"]] += 1
        for name in ("legal_scroll", "reasonable_wait"):
            if s[name]:
                legal[name] += 1
                legal[name + "_alerts"] += int(source is not None)
        if source:
            evidence["alert_" + s["label"]] += 1
            sources[source] += 1
        if s.get("segment"):
            if source:
                caught.add(s["segment"])
            if rule:
                caught_rule.add(s["segment"])
            if source == "model":
                model_only.add(s["segment"])
    sustained = {k for k, n in segments.items() if n >= 2}
    silent = sorted((model_only - caught_rule) & sustained)
    missed_baseline = sorted((caught_rule - caught) & sustained)
    fp, neg, ua, unk = (evidence[k] for k in ("alert_negative", "negative", "alert_unknown", "unknown"))
    return {
        "alerts": sum(sources.values()),
        "alert_sources": {k: sources[k] for k in ("model", "rule", "model+rule", "consecutive_probe")},
        "rule_including_probe": sources["rule"] + sources["consecutive_probe"],
        "window_labels": {k: evidence[k] for k in ["positive", "negative", "unknown"]},
        "true_positive_alerts": evidence["alert_positive"],
        "false_positive_alerts": fp,
        "unknown_alerts": ua,
        "evidence_fpr": ratio(fp, neg),
        "fpr_sensitivity_lower": ratio(fp, neg + unk - ua),
        "fpr_sensitivity_upper": ratio(fp + ua, neg + ua),
        "unknown_alert_fraction": ratio(ua, unk),
        "segments_any_length": len(segments),
        "caught_any_length": len(caught),
        "recall_any_length": ratio(len(caught), len(segments)),
        "independent_stall_segments": len(sustained),
        "caught_stall_segments": len(caught & sustained),
        "independent_stall_recall": ratio(len(caught & sustained), len(sustained)),
        "rules_only_caught_stall_segments": len(caught_rule & sustained),
        "incremental_confirmed_model_only_stalls": len(silent),
        "incremental_segment_ids": silent,
        "lost_vs_rules_segment_ids": missed_baseline,
        "net_segment_gain": len(caught & sustained) - len(caught_rule & sustained),
        "legitimate_scroll_windows": legal["legal_scroll"],
        "legitimate_scroll_false_alerts": legal["legal_scroll_alerts"],
        "legitimate_scroll_false_alert_rate": ratio(legal["legal_scroll_alerts"], legal["legal_scroll"]),
        "reasonable_wait_windows": legal["reasonable_wait"],
        "reasonable_wait_false_alerts": legal["reasonable_wait_alerts"],
        "reasonable_wait_false_alert_rate": ratio(legal["reasonable_wait_alerts"], legal["reasonable_wait"]),
    }


def passed(row):
    return (
        row["evidence_fpr"] is not None
        and row["evidence_fpr"] <= 0.05
        and row["legitimate_scroll_false_alerts"] == 0
        and row["reasonable_wait_false_alerts"] == 0
        and row["incremental_confirmed_model_only_stalls"] > 0
        and row["net_segment_gain"] > 0
    )


METHOD = {
    "unit": "Fixed observed S0 shadow action/probe windows; ignores counterfactual trajectory changes. Terminal evaluator success is not a window label.",
    "labels": "Threshold- and score-blind public observations. Positive = supported local no-effect, negative = supported local GUI effect, reasonable wait or recovery; no supported change claim = unknown. Exact sources stored per window. Native model probabilities never supply ground truth.",
    "probe": "A no-change PROBE is positive only with matching image hashes and matching nonempty normalized AT-SPI controls; documented normalized control change is an observed local effect. Two consecutive unsuccessful probes may alert from the independent v3 guard even without a model score.",
    "segments": "Maximal contiguous positive windows in the same task and Scope, broken by explicit counts reset or unknown/negative window. Primary sustained stall has at least two windows; counts including singleton runs reported separately.",
    "replay": "Call the byte-verified native Controller.update, record_probe and reset_counts in logged order; use actual executed primitives, original event/window/decision identifiers, Scope, Progress, and stored features with a cached scorer. Rules-only uses the identical trace; consecutive_probe is reported separately from action rule.",
    "fpr": "Primary gate FP/N_known_negative across action and PROBE alert opportunities. Sensitivity interval [FP/(N_known_negative+N_unknown_unalerted), (FP+N_unknown_alerted)/(N_known_negative+N_unknown_alerted)] lets unknown windows take arbitrary labels. Null means denominator zero.",
    "coverage": "Denominator is actual post-action controller windows, excluding PROBE (no scoring call). Detector unavailable includes unavailable and insufficient_history; both statuses are also broken out. Timings are CPU-model monotonic wall times measured during collection, including initial loading when present.",
    "selection": "Eligible: known-evidence FPR <=0.05, zero observed protected-scroll/wait false alerts, at least one confirmed sustained stall newly detected by model-only vs native rules, positive net segment gain. Maximize sustained recall, then newly caught confirmed segments, minimize evidence FPR, then prefer nearest 0.71 and higher threshold. Zero protected examples yield null specific rate.",
    "criterion_scope": "Incremental means model-only fired on a verified positive window of a sustained segment with no rules-only alert anywhere in that segment. Unknown alerts and a loss of baseline segment recall cannot demonstrate a gain.",
}


def fmt(x):
    return "—" if x is None else f"{x:.3f}"


def compact(report):
    lines = [
        "# Official S0 shadow calibration",
        "",
        (
            f"Calibration manifest SHA-256 `{report['cal_manifest_sha256']}`. Controller `{report['controller_version']}`. "
            f"{report['canonical_tasks']} of {report['manifest_tasks']} tasks have a canonical scored attempt. "
            f"Teacher HTTP calls across attempts: {report['teacher_http_calls']}. Threshold decision: {report['gate']['status']}."
        ),
        "",
        "| Domain | Action windows | Scored | Unavailable fraction | CPU ms / scored action | No-effect AUROC | Cap clips | Early stops |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, x in [("All", report["overall"]), *report["by_domain"].items()]:
        lines.append(
            f"| {name} | {x['action_windows']} | {fmt(x['scored_coverage'])} | {fmt(x['detector_unavailable_fraction'])} | {fmt(x['cpu_model_ms_per_scored_action'])} | {fmt(x['auroc_no_effect'])} | {x['burst_length_cap_decisions']} | {x['early_stop_no_effect'] + x['early_stop_alert']} |"
        )
    lines += [
        "",
        "| Threshold | Alerts (model / rule / both / PROBE) | Sustained stalls caught / total | Added verified model stalls | Evidence FPR | Sensitivity range | Scroll FP / exposure | Wait FP / exposure |",
        "| --- | --- | ---: | ---: | ---: | --- | ---: | ---: |",
    ]
    for x in [report["rules_only"], *report["candidates"]]:
        a = x["alert_sources"]
        threshold = x.get("threshold", "rules only")
        lines.append(
            f"| {threshold} | {x['alerts']} ({a['model']} / {a['rule']} / {a['model+rule']} / {a['consecutive_probe']}) | {x['caught_stall_segments']} / {x['independent_stall_segments']} | {x['incremental_confirmed_model_only_stalls']} | {fmt(x['evidence_fpr'])} | {fmt(x['fpr_sensitivity_lower'])}–{fmt(x['fpr_sensitivity_upper'])} | {x['legitimate_scroll_false_alerts']} / {x['legitimate_scroll_windows']} | {x['reasonable_wait_false_alerts']} / {x['reasonable_wait_windows']} |"
        )
    picked = report["gate"]["threshold"]
    desc = (
        f"Selected threshold **{picked:.2f}**." if picked is not None else "No official threshold was frozen."
    )
    lines += [
        "",
        desc + " " + report["gate"]["reason"],
        "",
        "FPR uses verified negative windows. Sensitivity lets unverified windows take either label. A dash denotes an empty denominator. Protected exposures count observed evidence-supported navigation and waits. The replay uses fixed shadow trajectories and measures window alerts, not task completion under intervention.",
        "",
    ]
    return "\n".join(lines)


def analyze(args):
    root = args.stage_root.resolve()
    native = native_api(args.code_root)
    manifest = load(args.manifest)
    mh = file_hash(args.manifest)
    task_rows = unique(manifest["tasks"], "id")
    require(
        manifest["split"] in {"cal", "calibration"}
        and 12 <= len(task_rows) <= 15
        and list(task_rows) == manifest["task_ids"],
        "Official calibration manifest mismatch",
    )
    index_file = root / "canonical_attempts.json"
    index = load(index_file)
    require(
        index["cal_manifest_sha256"] == mh and index["teacher_enabled"] is False, "Canonical index mismatch"
    )
    version = index["controller_version"]
    cfg = index["detector"]
    require(
        version == "post-action-policy-v3-active" and cfg["mode"] == "shadow" and cfg["version"] == version,
        "Expected exact v3 shadow policy",
    )
    settings = {k: cfg[k] for k in ["version", "patience", "cooldown", "recovery_grace"]}
    reviews = review_index(args.blind_reviews)
    attempts = []
    by_task = {}
    task_info = {}
    burst_by_task = {}
    segments = {}
    versions = {}
    canonical_ids = set()
    number_teacher = 0
    telemetry_missing = []
    seen_attempts = set()
    for row in index["attempts"]:
        tid = row["task_id"]
        aid = row["attempt_id"]
        require(
            aid not in seen_attempts and tid in task_rows and row["domain"] == task_rows[tid]["domain"],
            "Unrecognized or duplicate attempt",
        )
        seen_attempts.add(aid)
        require(
            row["cal_manifest_sha256"] == mh
            and row["controller_version"] == version
            and row["teacher_enabled"] is False,
            "Attempt scope mismatch",
        )
        work = local_path(root, row["attempt_dir"])
        meta = load(work / "attempt.json")
        require(
            {k: v for k, v in row.items() if k != "canonical"} == meta,
            "Canonical index disagrees with native attempt receipt",
        )
        for k in ("teacher_http_calls", "http_8112"):
            if meta.get(k) is None:
                telemetry_missing.append(aid + ":" + k)
            else:
                require(meta[k] == 0, "Teacher firewall violation")
        number_teacher += meta.get("teacher_http_calls") or 0
        for evidence in (meta.get("cost", {}), meta.get("budget_usage", {})):
            require(
                not any(
                    evidence.get(k, 0)
                    for k in (
                        "teacher_http_calls",
                        "teacher_queries",
                        "takeover_actions",
                        "takeover_events",
                        "updates",
                    )
                ),
                "Nonzero forbidden activity",
            )
        attempts.append(
            {
                k: row.get(k)
                for k in (
                    "task_id",
                    "domain",
                    "attempt_id",
                    "status",
                    "canonical",
                    "native_score",
                    "native_status",
                    "started_unix",
                    "ended_unix",
                    "http_8110",
                    "http_8112",
                    "teacher_http_calls",
                )
            }
        )
        if not row["canonical"]:
            continue
        require(
            tid not in canonical_ids
            and row["status"] == "scored"
            and isinstance(row["native_score"], (int, float))
            and 0 <= row["native_score"] <= 1,
            "Duplicate or ineligible canonical attempt",
        )
        canonical_ids.add(tid)
        runtime_config = load(work / "config.json")
        require(
            runtime_config["detector"] == cfg and runtime_config["evaluation"]["teacher_enabled"] is False,
            "Shadow runtime settings changed",
        )
        http = lines(work / "student_http.jsonl")
        require(
            all(r.get("endpoint") == 8110 for r in http if r["event"] == "dispatch")
            and sum(r["event"] == "dispatch" for r in http) == meta["http_8110"],
            "Student HTTP receipts differ from canonical attempt",
        )
        budget = runtime_config["episode_limits"]
        require(
            all(
                budget[k] == v
                for k, v in {
                    "max_actions_per_burst": 5,
                    "decisions": 20,
                    "environment_attempts": 25,
                    "seconds": 1200,
                    "teacher_queries": 0,
                }.items()
            ),
            "Unexpected rollout limits",
        )
        steps, bursts, outcome = canonical_steps(native, root, row, reviews)
        by_task[tid] = steps
        burst_by_task[tid] = bursts
        segments.update(assign_segments(steps))
        task_info[tid] = {
            "attempt_id": aid,
            "native_score": row["native_score"],
            "rollout_elapsed_seconds": outcome["elapsed_seconds"],
            "domain": row["domain"],
            "decisions": len(lines(local_path(root, row["episode_dir"]) / "decisions.jsonl"))
            if (local_path(root, row["episode_dir"]) / "decisions.jsonl").exists()
            else 0,
            "execution_attempts": outcome["cost"]["environment_attempts"],
        }
        for s in steps:
            if s["kind"] == "reset_counts":
                continue
            sig = s["signal"]
            require(
                sig["controller_version"] == version
                and sig["preprocessing"] == native.preprocessing
                and sig["detector_version"] == runtime_config["detector_assets"]["version"]
                and sig["next_alert"] is None,
                "Unexpected live detector version, preprocessing or active intervention",
            )
            spec = {k: sig[k] for k in ["detector_version", "detector_runtime", "preprocessing"]}
            versions[data_hash(spec)] = spec
    require(not reviews, "Blind review contains windows outside canonical attempts")
    require(len(versions) <= 1, "Detector assets or runtime differed between canonical windows")
    grouped = defaultdict(list)
    burst_groups = defaultdict(Counter)
    for tid, steps in by_task.items():
        group = task_rows[tid]["domain"]
        grouped[group].extend(steps)
        burst_groups[group].update(burst_by_task[tid])
    all_steps = [s for v in by_task.values() for s in v]
    all_burst = sum(burst_by_task.values(), Counter())
    domains = sorted(DOMAINS | {t["domain"] for t in task_rows.values()})
    overall = distribution(all_steps, all_burst)
    per_domain = {k: distribution(grouped[k], burst_groups[k]) for k in domains}
    for k, v in per_domain.items():
        v.update(
            manifest_task_count=sum(t["domain"] == k for t in task_rows.values()),
            canonical_task_count=sum(t["domain"] == k for t in task_info.values()),
        )

    def all_alerts(mode, t):
        return {
            (tid, k): v
            for tid, seq in by_task.items()
            for k, v in run_controller(native, seq, settings, mode, t).items()
        }

    rules = all_alerts("rules", None)
    rule_detail = replay_counts(all_steps, rules, rules, segments)
    candidates = []
    alert_tables = {}
    for t in THRESHOLDS:
        alerts = all_alerts("active", t)
        row = replay_counts(all_steps, alerts, rules, segments)
        row.update(threshold=t, meets_window_criteria=passed(row))
        candidates.append(row)
        alert_tables[str(t)] = {
            "by_domain": {
                domain: replay_counts(
                    grouped[domain],
                    alerts,
                    rules,
                    {k: n for k, n in segments.items() if task_rows[k.split(":", 1)[0]]["domain"] == domain},
                )
                for domain in domains
            },
            "alerts": [{"task_id": k[0], "window_id": k[1], "source": v} for k, v in alerts.items()],
        }
    eligible = [r for r in candidates if r["meets_window_criteria"]]
    missing = sorted(set(task_rows) - canonical_ids)
    status = "no_passing_threshold"
    selected = None
    if missing or telemetry_missing or not versions:
        status = "incomplete_evidence"
        reason = "Canonical tasks, teacher receipts, or detector provenance are incomplete."
    elif not eligible:
        reason = "No candidate met the evidence-supported false-alert, protected-action, and incremental-stall criteria."
    else:
        selected = max(
            eligible,
            key=lambda r: (
                r["independent_stall_recall"],
                r["incremental_confirmed_model_only_stalls"],
                -r["evidence_fpr"],
                -abs(round(r["threshold"] * 100) - 71),
                r["threshold"],
            ),
        )
        status = "passed"
        reason = "Selection applied the prespecified eligibility criteria and ranking."
    evidence_fields = (
        "kind",
        "task_id",
        "window_id",
        "decision_id",
        "domain",
        "event",
        "label",
        "label_source",
        "before_ref",
        "after_ref",
        "before_sequence",
        "after_sequence",
        "legal_scroll",
        "reasonable_wait",
        "segment",
        "review",
    )
    evidence = []
    blind_windows = []
    for s in all_steps:
        if s["kind"] == "reset_counts":
            continue
        distilled = {k: s[k] for k in evidence_fields if k in s}
        distilled["op"] = s["action"]["op"] if s["action"] else "probe"
        evidence.append(distilled)
        if s["label"] == "unknown":
            blind_windows.append(
                {
                    k: distilled[k]
                    for k in (
                        "task_id",
                        "window_id",
                        "decision_id",
                        "event",
                        "op",
                        "before_sequence",
                        "after_sequence",
                        "before_ref",
                        "after_ref",
                    )
                }
            )
    gate = {
        "status": status,
        "threshold": selected["threshold"] if selected else None,
        "reason": reason,
        "missing_canonical_tasks": missing,
        "missing_teacher_receipts": telemetry_missing,
    }
    provenance = {
        "controller_sha256": CONTROLLER_SHA,
        "cal_manifest_sha256": mh,
        "canonical_index_sha256": file_hash(index_file),
        "analysis_source_sha256": file_hash(Path(__file__)),
        "published_collection_commit": index["published_commit"],
        "controller_parameters": settings,
        "evidence_sha256": data_hash(evidence),
        "blind_reviews_sha256": file_hash(args.blind_reviews) if args.blind_reviews else None,
    }
    report = {
        "cal_manifest_sha256": mh,
        "controller_version": version,
        "provenance": provenance,
        "method": METHOD,
        "manifest_tasks": len(task_rows),
        "canonical_tasks": len(canonical_ids),
        "attempt_count": len(attempts),
        "retry_count": len(attempts) - len({a["task_id"] for a in attempts}),
        "attempts": attempts,
        "teacher_http_calls": None if telemetry_missing else number_teacher,
        "canonical_task_results": task_info,
        "detector": next(iter(versions.values()), None),
        "overall": overall,
        "by_domain": per_domain,
        "gate": gate,
        "rules_only": rule_detail,
        "candidates": candidates,
        "candidate_details": alert_tables,
        "public_evidence": evidence,
        "unknown_windows_for_blind_review": blind_windows,
    }
    official = args.official_config
    if selected is None and official.exists():
        raise ValueError(
            "Pre-existing official configuration conflicts with this non-passing analysis; use a clean output path"
        )
    save(root / "calibration_report.json", report)
    save(args.compact, compact(report))
    if selected:
        artifact = {
            "split": "calibration",
            "task_ids": sorted(task_rows),
            "controller_version": version,
            "threshold": selected["threshold"],
            "cal_manifest_sha256": mh,
            "threshold_provenance": data_hash(provenance),
            "provenance": provenance,
            "false_positive_rate": selected["evidence_fpr"],
            "max_false_positive_rate": 0.05,
            "recall": selected["independent_stall_recall"],
            "detector_runtime": report["detector"]["detector_runtime"],
            "detector_version": report["detector"]["detector_version"],
            "preprocessing": native.preprocessing,
        }
        save(official, artifact)
    return gate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage-root", type=Path, required=True)
    parser.add_argument("--code-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--compact", type=Path, required=True)
    parser.add_argument("--official-config", type=Path, required=True)
    parser.add_argument("--blind-reviews", type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(args), indent=2))


if __name__ == "__main__":
    main()
