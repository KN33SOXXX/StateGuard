"""Offline 7B-v2 teacher replay, tool receipts, GUI noise filtering and anchor aggregation."""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from unittest.mock import patch

RUNTIME = "c4449436c9dc99a17110d72769f4215bef75bf59"
ANCHORS = "42547426c5f5d107f1c42a530498cb8304fc5742642f1563227c75b164289704"
DEPENDENCIES = "9fa7cf86caee88cac0763f8ba829bc39819065a335a48d96519c4e40c11012b5"
TOOLS = ("cli_run", "open_app", "office_tool", "edit_json")
VISUAL = "zero_score_visual_only_excluded"
FINISH = {"mode": "FINISH", "actions": []}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def lines(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def unique(records, field):
    index = {row[field]: row for row in records}
    require(len(index) == len(records), "Duplicated event or call")
    return index


def key(row):
    """No wording, attempt number, score or teacher metadata in the action identity."""
    from stateguard.dagger.contracts import digest

    target = json.loads(row["target"])
    require(set(target) == {"thought", "mode", "actions"}, "Unrecognized supervision target")
    return row["task_id"], row["image_sha256"], digest(dict(mode=target["mode"], actions=target["actions"]))


def tier(score, decision, source, outcome, *, recovery_wait=False):
    """Tier 2(a) admits confirmed tools. The visual-only veto applies exclusively to GUI."""
    require(score is None or type(score) in (float, int) and 0 <= score <= 1, "Invalid score")
    require(source in ("none", "visual", "a11y", "a11y+visual"), "Unknown progress source")
    if score is None:
        return None, "unscored_excluded"
    if recovery_wait:
        return None, "recovery_wait_excluded"
    if decision == FINISH:
        return (1, None) if score == 1 else (None, "nonfull_finish_excluded")
    if not decision or decision.get("mode") != "ACT" or len(decision["actions"]) != 1:
        return None, "uncompilable_or_non_act"
    if score == 1:
        return 1, None
    if decision["actions"][0]["op"] in TOOLS:
        return (2, None) if outcome == "returned" else (None, "tool_success_not_confirmed")
    if source == "visual":
        return None, VISUAL
    if "a11y" in source.split("+"):
        return 2, None
    return None, "no_strict_a11y_progress"


def gate(batch0, landed, bound, compiled, count, visual_leaks):
    require(0 <= bound <= landed and 0 <= compiled <= landed, "Invalid action coverage counts")
    if visual_leaks or count < (4 if batch0 else 40):
        return False
    return not batch0 or (landed > 0 and landed == bound and 4 * compiled >= 3 * landed)


def distribution(rows, domains):
    modes, tools = Counter(), Counter()
    counts = Counter(dict.fromkeys(domains, 0))
    for row in rows:
        target = json.loads(row["target"])
        modes[target["mode"]] += 1
        counts[row["domain"]] += 1
        tools.update(a["op"] if a["op"] in TOOLS else "gui" for a in target["actions"])
    return dict(count=len(rows), modes={m: modes[m] for m in ("ACT", "FINISH")},
                landed_atoms={k: tools[k] for k in ("gui", *TOOLS)}, domains=dict(counts))


def pipeline_revision(root):
    """Bind this writer, the training plan and the green dual-environment receipt."""
    release = root / "release"
    require(Path(__file__).resolve() == release / "scripts/stage7b_export.py", "Wrong writer checkout")
    def git(*args):
        return subprocess.check_output(["git", "-C", str(release), *args], text=True).strip()
    head = git("rev-parse", "HEAD")
    regression = read(root / "regression_7b.json")
    require(regression["passed"] is True and regression["run_commit"] == head
            and regression["source_tree"] == git("rev-parse", "HEAD^{tree}")
            and not git("status", "--porcelain"), "Published release and regression differ")
    return head


def registered_attempts(root, train, batch0, pipeline_commit):
    config = read(root / "run_config.json")
    require(config["pipeline_commit"] == pipeline_commit and config["run_commit"] == RUNTIME,
            "Collection release mismatch")
    plans = config["batches"]
    require([len(p) for p in plans] == [4] + [10] * 5 and set(sum(plans, [])) == set(train),
            "Unregistered DAgger task split")
    folder = root / "attempts"
    selected = plans[:1] if batch0 else plans
    require({p.name for p in folder.iterdir() if p.is_dir()} == set(sum(selected, [])),
            "Foreign or missing task in the collection")
    for i, tids in enumerate(selected):
        checkpoint = read(root / f"checkpoints/batch_{i:02d}.json")
        require(checkpoint["task_ids"] == tids, "Unexpected batch order")
        seen = {}
        for tid in tids:
            entries = []
            for p in (folder / tid).iterdir():
                if not p.is_dir():
                    continue
                require(re.fullmatch("[a-f0-9]{32}", p.name) and p.resolve() == p,
                        "Unregistered attempt directory")
                path = p / "attempt.json"
                a = read(path)
                seen[tid + "/" + p.name] = sha(path)
                require(a["task_id"] == tid and a["domain"] == train[tid]["domain"]
                        and a["run_commit"] == RUNTIME and a["pipeline_commit"] == pipeline_commit
                        and a["attempt_id"] == p.name, "Attempt identity changed")
                score = a["native_score"]
                result = p / "result.txt"
                if score is None:
                    require(a["status"] == "unscored" and not result.exists(), "Ambiguous unscored attempt")
                else:
                    native = p / ("rollout_" + p.name) / "result.json"
                    require(type(score) in (float, int) and 0 <= score <= 1 and a["status"] == "scored"
                            and float(result.read_text().strip()) == score and native.resolve() == native
                            and sha(native) == a["native_result_sha256"] and read(native)["native_score"] == score,
                            "Native result mismatch")
                entries.append((p, a))
            entries.sort(key=lambda e: e[1]["attempt_number"])
            require([e[1]["attempt_number"] for e in entries] in ([1], [1, 2])
                    and all(e[1]["native_score"] is None for e in entries[:-1]), "Invalid scored retry")
            for p, a in entries:
                yield train[tid], p, a
        require(checkpoint["attempt_sha256"] == seen, "Checkpoint attempts changed")


def valid_history(data, task, episode, history):
    require((data["task_id"], data["domain"], data["instruction"], data["split"]) ==
            (task["id"], task["domain"], task["instruction"], "train")
            and data["scope"] == dict(episode_id=episode, node_id="task_root", node_generation=0)
            and data["actual_history"] == history, "Non-causal task or action history")
    memory = data["student_memory"]
    require(set(memory) <= {"last_event", "last_execution_status", "last_parse_error"}
            and memory.get("last_event") == (history[-1]["event"] if history else None)
            and memory.get("last_execution_status") == (history[-1]["status"] if history else None),
            "Non-public memory or future event")
    alert = data["progress_alert"]
    if alert:
        require(set(alert) <= {"status", "level", "target", "scope", "source_window_id", "recent_attempts",
                              "observed_effect", "evidence_refs", "detector_unavailable", "trigger_source",
                              "guidance", "consecutive_no_effect"} and
                all(0 < a["step"] <= len(history) for a in alert.get("recent_attempts", [])),
                "Foreign recovery evidence")


def verify_capture(capture, prepared, event, record, expected, before, history, task, episode, last_clock,
                   base, export):
    from PIL import Image
    from scripts.stage7av2_bound_capture import public_description
    from stateguard.dagger.contracts import Snapshot, canonical
    from stateguard.dagger.geometry import boxes_path
    from stateguard.dagger.policy import student_messages

    require(prepared["stage"] == "prepared" and all(capture[k] == v for k, v in prepared.items() if k != "stage")
            and set(capture) - {"returned_ns", "progress_source", "outcome"} == set(prepared) - {"stage"},
            "Changed teacher pre-dispatch evidence")
    require(capture["event"] == event and capture["decision_id"] == record["decision_id"]
            and capture["frame_phase"] == ("terminal" if event == "FINISH" else "pre_action")
            and capture["decision"] == int(record["decision_id"].rsplit(":", 1)[1])
            and last_clock <= capture["observed_ns"] <= capture["decision_dispatched_ns"] <= capture["returned_ns"],
            "Non-causal teacher dispatch")
    data = capture["snapshot"]
    snap = Snapshot(canonical(data))
    valid_history(data, task, episode, history)
    require(snap.id == capture["snapshot_id"] and data["observation"] == asdict(before)
            and (event != "FINISH" and capture["operation_index"] != 0 or snap.id == record["snapshot_id"]),
            "Pre-action observation differs from the observed desktop")
    student_messages(snap)
    frame = Path(before.image)
    with Image.open(frame) as im:
        require(im.format == "PNG" and im.size == (1920, 1080), "Invalid native frame")
        im.verify()
    status, _, rows = base.visible_boxes(data["observation"])
    require(status == "observed" and sha(boxes_path(frame)) == capture["geometry_sha256"]
            and rows == capture["control_rows"], "Public geometry differs from the inference view")
    if capture["compiled_decision"] is not None:
        require(capture["compiled_decision"] == expected, "Changed teacher target at execution")
        intent = (export.old.FINAL, "terminal") if event == "FINISH" else public_description(None, expected, before.controls)
        require(intent == (capture["captured_intent"], capture["intent_source"]), "Non-public rationale")
    return snap


def valid_target(base, protocol, task, decision, description):
    from stateguard.probes import stage6b_adapter as paired

    tid, domain = task["id"], task["domain"]
    with protocol.binding(base, domain, tid) as (_, offered):
        schema = paired.schemas(base.schema, "B", domain, offered)

        def validate(action, normalized):
            return (*paired.classify(base, "B", action, schema, domain, tid),
                    paired.proposed_tools({"proposed_tools": []}, normalized, schema))

        target = protocol.canonical_target_bytes(description, decision).decode()
        accepted, details = protocol.classify_choice(dict(message={"content": target}, finish_reason="stop"), validate)
        return bool(details["valid_schema"] and accepted and json.loads(accepted) == json.loads(target))


def render_public(renderer, candidate, feedback, expected_prompt):
    """Recreate only prior rejection feedback. A burst tail has no student HTTP call of its own."""
    from stateguard.dagger.contracts import digest

    protocol = renderer.protocol
    original = protocol.messages

    def messages(base, snapshot, *args):
        with feedback.for_prompt(base, snapshot):
            wire, geometry = original(base, snapshot, *args)
        feedback.prepare_prompt(wire)
        if expected_prompt:
            system, user = wire
            public = [system, dict(role="user", content=[{"type": "image"}, user["content"][1]])]
            require(digest(public) == expected_prompt, "Offline replay differs from actual student wire")
        return wire, geometry

    with patch.object(protocol, "messages", messages):
        return renderer(candidate)


class Aggregation:
    def __init__(self, anchors):
        self.d0, self.d1 = [], []
        self.tiers = {1: [], 2: []}
        self.seen, self.clusters = set(), Counter()
        self.rejected, self.retained = [], []
        for row in anchors:
            k = key(row)
            if k in self.seen:
                self.reject(row["task_id"], row["attempt_id"], row["event"], "duplicate_anchor", source="D0")
            else:
                self.d0.append(row)
                self.seen.add(k)

    def reject(self, tid, aid, event, reason, source="D1", **details):
        self.rejected.append(dict(task_id=tid, attempt_id=aid, event=event, reason=reason, source=source, **details))

    def accept(self, row, candidate, category, progress, score, matched_wire, outcome=None):
        from stateguard.dagger.data import cluster_key

        decision = candidate.decision
        op = "FINISH" if decision == FINISH else decision["actions"][0]["op"]
        require(tier(score, decision, progress, outcome) == (category, None), "Ineligible supervision")
        kind = "1" if category == 1 else ("2a" if op in TOOLS else "2b")
        k = key(row)
        if k in self.seen:
            return "duplicate_task_image_action"
        cluster = cluster_key(dict(student_input=candidate.snapshot.data(), target=candidate.decision))
        if self.clusters[cluster] >= 2:
            return "max_per_cluster"
        self.clusters[cluster] += 1
        self.seen.add(k)
        self.d1.append(row)
        self.tiers[category].append(row)
        self.retained.append(dict(task_id=row["task_id"], attempt_id=row["attempt_id"], event=row["event"],
                                  tier=category, tier_name=kind, op=op, tool_outcome=outcome,
                                  progress_source=progress, native_score=score,
                                  matched_student_wire=matched_wire, canonical_action_sha256=k[2],
                                  pre_image_sha256=k[1], labels_sha256=row["labels_sha256"]))
        return None


def count_proposal(output, compilation):
    """Keep the numerator and denominator of both proposal counts, including refusals."""
    n, passed = compilation["proposed"], compilation["compiled"]
    original, raw_passed = compilation["raw_proposed"], compilation["raw_compiled"]
    cut = compilation["teacher_burst_truncated_decisions"]
    require(all(type(v) is int for v in (n, passed, original, raw_passed, cut))
            and 0 <= passed <= n and 0 <= raw_passed <= original
            and ((cut == 0 and (n, passed) == (original, raw_passed))
                 or (cut == 1 and original > 5 and raw_passed == 0 and n == passed == 5)),
            "Invalid teacher compiler receipt")
    output["proposed"] += n
    output["proposed_compiled"] += passed
    output["raw_proposed"] += original
    output["raw_compiled"] += raw_passed
    output["teacher_burst_truncated_decisions"] += cut
    if n != passed:
        output["compile_failures"][compilation.get("reason") or "unclassified"] += n - passed


def confirmed_outcome(base, op, receipt):
    """Verify the backend success marker with the same frozen parser used at dispatch."""
    meta = receipt.get("probe_tool") or {}
    if op not in TOOLS:
        require(not meta, "Unexpected tool receipt on GUI action")
        return None
    require(meta.get("kind") == op and meta.get("dispatched") is True
            and meta.get("outcome") == receipt.get("status") == "returned"
            and base.result_info(op, receipt.get("tool_receipt"))[0] == "returned",
            "Tool receipt differs from successful backend execution")
    return "returned"


def replay_episode(root, task, folder, info, export, renderer, aggregate):
    from scripts.stage5c_v2_replay import frame_reader
    from stateguard.dagger.contracts import Progress, Scope, Snapshot, canonical
    from stateguard.dagger.export_filter import probe_exclusion
    from stateguard.dagger.public_progress import EpisodeProgress
    from stateguard.probes.stage7av4_feedback import EscalatingHistory

    tid, aid, score = task["id"], info["attempt_id"], info["native_score"]
    output = dict(native_score=score, landed=0, bound=0, compiled=0, terminal=0, retained=0,
                  proposed=0, proposed_compiled=0, raw_proposed=0, raw_compiled=0,
                  teacher_burst_truncated_decisions=0, compile_failures=Counter(),
                  teacher_execution_failures=0, missing_bound_capture=0,
                  tier1=0, tier2a=0, tier2b=0)
    ep = folder / ("rollout_" + aid) / "episode"
    if info.get("episode_dir"):
        require(ep == root / info["episode_dir"], "Unexpected rollout location")
    require(ep.resolve() == ep and (ep.is_dir() or score is None), "Missing or foreign episode")
    records = lines(ep / "decisions.jsonl")
    transitions = lines(ep / "transitions.jsonl")
    require(transitions == [e for r in records for e in r["execution"]], "Missing or reordered transition")
    require(score is None or read(ep / "episode.json")["native_score"] == score, "Episode score mismatch")
    labels = unique(lines(ep / "labels.jsonl"), "decision_id")
    started = unique(lines(ep / "decisions_started.jsonl"), "decision_id")
    rows = unique(lines(ep / "bound_capture_rows.jsonl"), "event")
    prep = unique(lines(ep / "bound_capture_journal.jsonl"), "event")
    dispatch = unique(lines(ep / "takeover_dispatches.jsonl"), "event")
    policies = unique(lines(folder / "probe_policy.jsonl"), "policy_call")
    feedbacks = unique(lines(folder / "stage7av3_feedback.jsonl"), "policy_call")
    prompts = unique(lines(folder / "wire_public.jsonl"), "policy_call")
    read_frame = frame_reader(ep.parent / "desktop/observations")
    feedback = EscalatingHistory()
    tracker = EpisodeProgress(v2=True)
    base = renderer.base
    history, last_clock, covered = [], 0, set()

    def reject(event, reason, **details):
        aggregate.reject(tid, aid, event, reason, **details)

    def record_sample(event, expected, before, decision_record, progress="none", outcome=None):
        nonlocal last_clock
        terminal = event == "FINISH"
        output["terminal" if terminal else "landed"] += 1
        row = rows.get(event)
        covered.add(event)
        if not row or event not in prep:
            output["missing_bound_capture"] += 1
            excluded = tier(score, expected, progress, outcome)[1]
            reject(event, VISUAL if excluded == VISUAL else "missing_bound_capture", binding_missing=True)
            return
        snap = verify_capture(row, prep[event], event, decision_record, expected, before, history, task,
                              ep.parent.name, last_clock, base, export)
        last_clock = row["returned_ns"]
        if not terminal:
            require(row["progress_source"] == progress and row["outcome"] == outcome,
                    "Return receipt differs from verified execution")
            output["bound"] += 1
        description = row["captured_intent"]
        decision = row["compiled_decision"]
        if decision is not None and valid_target(base, renderer.protocol, task, decision, description):
            if not terminal:
                output["compiled"] += 1
        else:
            decision = None
        category, reason = tier(score, decision, progress, outcome,
                                recovery_wait=decision_record["teacher_target"].get("recovery_wait") is True)
        if reason:
            reject(event, reason, progress_source=progress)
            return
        candidate = export.Candidate(task, snap, decision, description, event, aid, row["decision"])
        check_wire = terminal or row["operation_index"] == 0
        expected_prompt = prompts[call]["prompt_sha256"] if check_wire else None
        require(not check_wire or re.fullmatch("[0-9a-f]{64}", expected_prompt), "Missing student request proof")
        rendered = render_public(renderer, candidate, deepcopy(feedback), expected_prompt)
        if rendered is None:
            reject(event, "over_8192_excluded", tier=category)
            return
        export.check_supervision(candidate, rendered)
        reason = aggregate.accept(rendered, candidate, category, progress, score, check_wire, outcome)
        if reason:
            reject(event, reason, tier=category)
        else:
            output["retained"] += 1
            output["tier" + aggregate.retained[-1]["tier_name"]] += 1

    for step, rec in enumerate(records):
        call, did = step + 1, rec["decision_id"]
        data = rec["student_input"]
        snap = Snapshot(canonical(data))
        require(did == ep.parent.name + ":" + str(step)
                and started[did]["snapshot_id"] == rec["snapshot_id"] == snap.id
                and started[did]["student_input"] == data and labels[did]["teacher_target"] == rec["teacher_target"]
                and labels[did]["teacher_query"] == rec["teacher_query"], "Decision differs from prepared label")
        valid_history(data, task, ep.parent.name, history)
        obs = data["observation"]
        before = read_frame(obs["sequence"], obs["image_sha256"])
        require(asdict(before) == obs, "Initial public frame differs")
        label = rec["teacher_target"] or {}
        compilation = label.get("query_cost", {}).get("action_compilation")
        if compilation:
            count_proposal(output, compilation)
        target = label.get("action") or {}
        if target:
            if target["mode"] == "ACT":
                require(compilation and 0 < len(target["actions"]) == compilation["compiled"] <= 5
                        and (not compilation["teacher_burst_truncated_decisions"]
                             or all(a["op"] not in TOOLS for a in target["actions"])),
                        "Teacher target differs from its bounded compilation")
            require(rec["teacher_query"]["queried"] and label["snapshot_id"] == snap.id
                    and label["alignment"] == "supported_by_student_input"
                    and label["status"] == "expert_labeled" and not label["uses_additional_observation"]
                    and obs["image_sha256"] in label["evidence_refs"]
                    and set(label["evidence_refs"]) <= snap.evidence_refs(),
                    "Teacher label is not bound to its decision")
            if target["mode"] == "PROBE" or label.get("recovery_wait"):
                reason = probe_exclusion(target, before.controls, recovery_wait=label.get("recovery_wait"))
                reject("decision_" + str(step), reason or "non_act_excluded")
        if rec.get("takeover_reason") == "teacher_done":
            require(step + 1 == len(records) and not rec["execution"] and target == FINISH
                    and rec["outcome_for_audit_only"].get("native_score") == score, "Unverified terminal DONE")
            record_sample("FINISH", FINISH, before, rec)
        signals = {s["event"]: s for s in rec["post_action_signal"] if "event" in s}
        for j, tr in enumerate(rec["execution"]):
            event, action = tr["event"], tr["executed_action"]
            [op] = action["actions"]
            require(event == len(history) + 1 and tr["operation_index"] == j and before
                    and tr["before_sequence"] == before.sequence
                    and tr["before_ref"] == before.image_sha256, "Broken physical execution chain")
            teacher = tr["executed_by"] == "teacher_takeover"
            if teacher:
                d = dispatch[event]
                require(d["decision_id"] == did and d["snapshot_id"] == snap.id
                        and d["before_ref"] == tr["before_ref"] and d["operation_index"] == j
                        and d["intended_action"] == action == dict(mode="ACT", actions=[target["actions"][j]]),
                        "Teacher action differs from its label or dispatch")
            after = read_frame(tr["observation_sequence"], tr["after_ref"])
            require(after is None or after.sequence > before.sequence, "Stale post-action frame")
            receipt = tr["receipt"]
            if receipt.get("executed") is True:
                signal = signals.get(event)
                require((signal and signal["scope"] == data["scope"]) or after is None
                        or receipt.get("terminal"), "Missing public progress checkpoint")
                progress = Progress(**signal["progress"]) if signal else Progress()
                evidence = tracker.transition(op, before, after, progress, Scope(**data["scope"]), teacher=teacher)
                if teacher:
                    require(evidence == tr["progress_evidence"] and evidence["progress_source"] == tr["progress_source"]
                            and evidence["progress_observed"] == tr["progress_observed"],
                            "Replayed AT-SPI/pixel evidence differs")
                    require(event not in rows or rows[event]["operation_index"] == j, "Wrong burst index")
                    outcome = confirmed_outcome(base, op["op"], receipt)
                    record_sample(event, action, before, rec, tr["progress_source"], outcome)
            elif teacher:
                output["teacher_execution_failures"] += 1
                covered.add(event)
                reject(event, "teacher_execution_not_confirmed")
            if after:
                history.append(dict(event=event, decision=action, executed_by=tr["executed_by"],
                                    status=receipt["status"], after_ref=tr["after_ref"],
                                    observation_sequence=after.sequence))
            before = after
        # A rejected student proposal can inform a later decision, never its own target.
        if call in policies:
            policy, evidence = policies[call], feedbacks[call]
            require(policy["snapshot_id"] == evidence["snapshot_id"] == snap.id, "Policy receipt mismatch")
            diagnostic = dict(policy, action_sha256=evidence["action_sha256"])
            replayed = feedback.record(call, snap, diagnostic)
            require(replayed["rejected_streak"] == evidence["rejected_streak"]
                    and replayed["reason_code"] == evidence["reason_code"], "Rejection history mismatch")
    require(set(rows) <= covered and set(prep) <= covered and set(dispatch) == covered - {"FINISH"},
            "Unmatched teacher dispatch or execution")
    return output


def replay_anchors(v5, export, train, renderer, anchors):
    from scripts.stage7av2_action_audit import compile_step

    source = iter(anchors)
    base = renderer.base

    def reproduce(candidate):
        rendered = renderer(candidate)
        if rendered is not None:
            export.check_supervision(candidate, rendered)
            require(rendered == next(source, None), "Anchor differs from independent native-frame replay")

    for task, folder, native, score in export.attempts(v5.RUN, train, False):
        require(score == 1, "Unexpected non-full anchor")
        export.inspect_attempt(folder, native, task, score, lambda *args: compile_step(base, *args),
                               reproduce, base.visible_boxes)
    require(next(source, None) is None, "Incomplete anchor replay")


def summarize(aggregate, anchors, tasks, batch0, domains):
    a = aggregate
    details = [r for attempts in tasks.values() for r in attempts]
    totals = {k: sum(d[k] for d in details) for k in
              ("landed", "bound", "compiled", "proposed", "proposed_compiled", "terminal", "retained",
               "raw_proposed", "raw_compiled", "teacher_burst_truncated_decisions",
               "teacher_execution_failures", "missing_bound_capture", "tier1", "tier2a", "tier2b")}
    n, bound, compiled = totals["landed"], totals["bound"], totals["compiled"]
    proposed, compiled_proposals = totals["proposed"], totals["proposed_compiled"]
    raw_n, raw_compiled = totals["raw_proposed"], totals["raw_compiled"]
    merged = a.d0 + a.d1
    leaks = sum(x["native_score"] < 1 and x["progress_source"] == "visual" and x["op"] not in TOOLS
                for x in a.retained)
    tiers = {k: [row for row, proof in zip(a.d1, a.retained) if proof["tier_name"] == k]
             for k in ("1", "2a", "2b")}
    require(len(a.d1) == totals["retained"] == len(a.retained)
            and len(a.d1) == sum(map(len, tiers.values()))
            and all(len(group) == totals["tier" + k] for k, group in tiers.items())
            and len(merged) == len({key(x) for x in merged}), "Unaccounted or duplicated exported row")
    checked = a.d1 if batch0 else merged
    # All checked rows reached this point via public causal replay, template equality,
    # frozen protocol validation and check_supervision. Empty probes have no evidence.
    template_ok = bool(checked) and all(row["image_tokens"] == 2040 and 0 < row["total_tokens"] <= 8192
                                        for row in checked)
    proposal_ok = proposed > 0 and 4 * compiled_proposals >= 3 * proposed
    passed = (gate(batch0, n, bound, compiled, len(a.d1), leaks) and template_ok
              and (not batch0 or proposal_ok))
    report = distribution(checked, domains)
    tokens = {prefix + "_" + field: fn((r[field] for r in checked), default=None)
              for prefix, fn in (("min", min), ("max", max)) for field in ("image_tokens", "total_tokens")}
    rejections = Counter(r["reason"] for r in a.rejected)
    return dict(stage="7B-v2", run_commit=RUNTIME, batch0=batch0, passed=passed,
                template_and_causal_audit_passed=template_ok, raw_action_compilation_passed=proposal_ok,
                status="passed" if passed else "stopped", tasks=tasks, totals=totals,
                binding_rate=bound/n if n else None,
                landed_compilation_rate=compiled/n if n else None,
                action_compilation_rate=compiled_proposals/proposed if proposed else None,
                untruncated_action_compilation_rate=raw_compiled/raw_n if raw_n else None,
                teacher_burst_truncated_decisions=totals["teacher_burst_truncated_decisions"],
                D0_in=distribution(anchors, domains), D0=distribution(a.d0, domains),
                D1=dict(**distribution(a.d1, domains),
                        tier1=distribution(tiers["1"], domains), tier2=distribution(a.tiers[2], domains),
                        tier2a=distribution(tiers["2a"], domains), tier2b=distribution(tiers["2b"], domains)),
                merged_count=len(merged), anchor_sha256=ANCHORS, max_per_cluster=2,
                verified_token_ranges=tokens, verified_student_requests=sum(x["matched_student_wire"] for x in a.retained),
                zero_score_gui_visual_only_written=leaks, zero_score_visual_only_written=leaks,
                zero_score_visual_only_excluded=rejections[VISUAL],
                tier2a_visual_only_retained=sum(x["tier_name"] == "2a" and x["progress_source"] == "visual"
                                               for x in a.retained),
                over_8192_exclusions=rejections["over_8192_excluded"], rejections=dict(rejections),
                replayed_samples=len(checked), validated_templates=len(checked),
                full_anchor_replays=0 if batch0 else len(anchors),
                supervision_audit=dict(accepted_samples=len(checked), image_truncations=0, prompt_mask_anomalies=0,
                                       private_fields_in_accepted_rows=0, heldout_tasks=0, gimp=0),
                training_samples_written=0, train_sha256=None, model_http_calls=0, **report)


def save(destination, aggregate, report):
    require(not destination.exists(), "Will not overwrite exported evidence")
    with tempfile.TemporaryDirectory(prefix=".export7b-", dir=destination.parent) as temp:
        staging = Path(temp)
        def dump(name, records):
            with (staging / name).open("x", encoding="utf-8") as stream:
                for row in records:
                    stream.write(json.dumps(row, allow_nan=False) + "\n")

        dump("rejected_samples.jsonl", aggregate.rejected)
        dump("accepted_index.jsonl", aggregate.retained)
        if report["passed"] and not report["batch0"]:
            merged = aggregate.d0 + aggregate.d1
            dump("train.jsonl", merged)
            require(lines(staging / "train.jsonl") == merged, "Persisted training examples differ")
            report.update(train_sha256=sha(staging / "train.jsonl"), training_samples_written=len(merged))
        report["rejected_sha256"] = sha(staging / "rejected_samples.jsonl")
        report["accepted_index_sha256"] = sha(staging / "accepted_index.jsonl")
        (staging / "export_audit.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
        os.rename(staging, destination)


def offline(event, args):
    if event == "socket.getaddrinfo" or event in ("socket.connect", "socket.sendto") and isinstance(args[1], tuple):
        raise RuntimeError("Network access forbidden during offline replay")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch0", action="store_true")
    args = parser.parse_args(argv)
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and sys.version_info[:3] == (3, 11, 15),
            "Use the CPU-only training environment")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", GIT_OPTIONAL_LOCKS="0")
    sys.dont_write_bytecode = True
    sys.addaudithook(offline)
    import stage7av5_export as v5

    root = Path(os.environ["R7BV2_ROOT"])
    require(root == v5.PAPER / "stage7b_v2_protocol_v2_dagger" and root.resolve() == root,
            "Unexpected 7B-v2 output directory")
    pipeline_commit = pipeline_revision(root)
    runtime = root / "code"
    head = subprocess.check_output(["git", "-C", str(runtime), "rev-parse", "HEAD"], text=True).strip()
    require(head == RUNTIME and not subprocess.check_output(["git", "-C", str(runtime), "status", "--porcelain"]),
            "Frozen protocol changed")
    dependencies = v5.DEPS.parent / "export_deps_receipt.json"
    require(sha(dependencies) == DEPENDENCIES, "Unexpected dependency manifest")
    for name, item in read(dependencies).items():
        folder = v5.DEPS / "backoff" if name == "backoff" else v5.DEPS
        require(all(sha(folder / file) == value for file, value in item["sources"].items()),
                "Modified offline dependencies")
    data = v5.ROOT / "dataset_sft_v2/train.jsonl"
    require(sha(data) == ANCHORS, "Anchor dataset changed")
    anchors = lines(data)
    aggregate = Aggregation(anchors)
    require(len(anchors) == 120 and len(aggregate.d0) == 119, "Unexpected anchor deduplication")
    # The existing replay context pins both the original 7A-v5 source folders
    # and the identical c4449436 compiler, policy and public prompt renderer.
    with v5.export_binding() as (export, protocol):
        from scripts.stage7av2_action_audit import load_base

        train = export.old.manifest("train")
        require(not train.keys() & export.old.manifest("test").keys() and "gimp" not in export.DOMAIN_SET
                and {x["domain"] for x in train.values()} == set(export.DOMAIN_SET)
                and all(row["task_id"] in train for row in anchors), "Invalid training split")
        renderer = export.Renderer(load_base(), protocol=protocol)
        if not args.batch0:
            replay_anchors(v5, export, train, renderer, anchors)
        collection = root / "collection_54"
        tasks = {}
        for task, folder, info in registered_attempts(collection, train, args.batch0, pipeline_commit):
            result = replay_episode(collection, task, folder, info, export, renderer, aggregate)
            tasks.setdefault(task["id"], []).append(result)
        report = summarize(aggregate, anchors, tasks, args.batch0, export.DOMAIN_SET)
        require(pipeline_revision(root) == pipeline_commit, "Release changed during export")
        report["pipeline_commit"] = pipeline_commit
        destination = root / ("batch0_export" if args.batch0 else "dataset_dagger_s1_v2")
        save(destination, aggregate, report)
        print(json.dumps(report, allow_nan=False))
        return 0 if report["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
