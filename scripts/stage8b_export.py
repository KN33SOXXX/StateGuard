"""Stage 8B and 8B-v2. CPU-only gate replay and full-credit, causal OEC export."""
from __future__ import annotations

import argparse
import base64
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import asdict
import gzip
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile


def local_script(name):
    # Keep the frozen runtime's scripts package independent of this release.
    path = Path(os.environ.get("SG_CODE_ROOT", Path(__file__).resolve().parents[1])) / "scripts"
    spec = importlib.util.spec_from_file_location(name, path / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


b = local_script("stage7b_export")
ab = local_script("stage7b_ablation_data")
require, read, lines = b.require, b.read, b.lines
OFFICE = ("libreoffice_calc", "libreoffice_impress", "libreoffice_writer")
NEW = ("native", "oec")
ALERT = "\nExisting recovery feedback:\n"
OEC_25_SHA = "99d68f42d8ff21ddbb7391f48868e7ffc4574e53c9834ffc110e9d2a868e3cbe"
TRAIN_89_SHA = "05724970eb75c7ebf806bc4260705aa0871ec3ab354d38f1b4bcb7d9be54e1ab"
INTENTS = {
    "click": "Select the indicated control.", "doubleClick": "Open the indicated item.",
    "rightClick": "Reveal the context menu.", "moveTo": "Position the pointer at the target.",
    "dragTo": "Drag the item to its destination.", "press": "Press the selected key.",
    "hotkey": "Use the requested keyboard shortcut.", "write": "Enter the requested text.",
    "scroll": "Scroll the current view.", "wait": "Let the current view settle.",
    "open_app": "Open the selected application.", "cli_run": "Perform the local workspace operation.",
    "office_tool": "Apply the current document edit.", "edit_json": "Update the workspace setting.",
}


POINT_OPS = frozenset({"click", "doubleClick", "rightClick", "moveTo", "dragTo"})
ROLES = {"push button": "button", "button": "button", "toggle button": "toggle button",
         "radio button": "radio button", "check box": "check box", "page tab": "tab",
         "menu item": "menu item", "menu": "menu", "list item": "list item", "link": "link",
         "entry": "text field", "text": "text field", "table cell": "table cell",
         "combo box": "combo box", "tree item": "tree item", "scroll bar": "scroll bar",
         "tool bar": "toolbar", "table": "table", "slider": "slider"}


def target_role(op, controls):
    """Ground the current point on the pre-action frame. Never read a control's name.

    Adapted at the method level from xlang-ai/OpenCUA dfc91ba8, data/cot-generate/utils.py
    and evaluation/agentnetbench/eval.py. This environment uses absolute xyxy rectangles.
    """
    x, y = op.get("x"), op.get("y")
    if (op["op"] not in POINT_OPS or type(x) not in (int, float) or type(y) not in (int, float)
            or not (0 <= x < 1920 and 0 <= y < 1080)):
        return None
    hits = []
    for row in controls:
        if not isinstance(row, (list, tuple)) or len(row) != 4:
            continue
        box = row[2]
        if (not isinstance(box, (list, tuple)) or len(box) != 4
                or any(type(v) not in (int, float) for v in box)):
            continue
        left, top, right, bottom = box
        if 0 <= left <= x < right <= 1920 and 0 <= top <= y < bottom <= 1080:
            role = ROLES.get(" ".join(re.split(r"[ _-]+", str(row[0]).lower().strip())))
            if role:
                hits.append(((right-left)*(bottom-top), role))
    if hits:
        area = min(a for a, _ in hits)
        roles = {r for a, r in hits if a == area}
        if len(roles) == 1:
            return roles.pop()
    return None


def short_reason(choice, controls, alert=None, counts=None):
    """One public, local observation and the first immediate intent only."""
    if choice == b.FINISH:
        return "The requested work appears complete."
    ops = choice["actions"]
    require(choice["mode"] == "ACT" and 1 <= len(ops) <= 5, "Unexpected label")
    op = ops[0]
    if op["op"] in POINT_OPS:
        role = target_role(op, controls)
        prefix = ("The target is on a " + role + ". ") if role else "The desktop is visible. "
        if counts is not None:
            counts["point_role" if role else "point_neutral"] += 1
    else:
        roles = [r[0] for r in controls if r]
        prefix = "The desktop is visible. "
        for role in ("dialog", "menu", "table", "document", "button", "window"):
            if any(role in str(s).lower().replace("-", " ").split() for s in roles):
                prefix = "A " + role + " is visible. "
                break
    if alert and alert.get("trigger_source") in ("model", "model+rule"):
        prefix = "Progress is uncertain. " + prefix
        if counts is not None:
            counts["alert_context"] += 1
    intent = INTENTS[op["op"]]
    if op["op"] == "office_tool":
        intent = ab.OFFICE.get(op["name"], intent)
    if op["op"] == "scroll":
        intent = "Scroll down the current view." if op["clicks"] < 0 else "Scroll up the current view."
    return prefix + intent


def clean_wire(row, expected_alert, traps):
    text = row["messages"][1]["content"][1]["text"]
    require(text.count(ALERT) == 1, "Ambiguous recovery field")
    raw = text.split(ALERT)[1].partition("\n")[0]
    require(json.loads(raw) == expected_alert, "Wrong recovery alert on public wire")
    payload = json.dumps([row["messages"], row["target"]], ensure_ascii=False).casefold()
    require(not re.search(r"failure[ _-]*traps?|\bsgcd\b|teacher_target|outcome_for_audit_only|native_score"
                          r"|oec_cli_rule|oec_rejection", payload)
            and all(s.casefold() not in payload for s in traps), "Privileged content on student wire")


def op_key(entry):
    label = json.loads(entry["row"]["target"])
    return label["actions"][0]["op"] if label["actions"] else label["mode"]


def distribution(items, domains):
    modes = Counter(op_key(x) for x in items)
    matrix = {dom: Counter({k: 0 for k in (*INTENTS, "FINISH")}) for dom in domains}
    for x in items:
        matrix[x["row"]["domain"]][op_key(x)] += 1
    office = sum(x["row"]["domain"] in OFFICE for x in items)
    return dict(count=len(items), office=office, non_office=len(items)-office,
                office_ratio=office / len(items) if items else None,
                domains={k: sum(v.values()) for k, v in matrix.items()}, by_first_op=matrix, actions=modes,
                sources=Counter(x["source"] for x in items), alerts=sum(x["alert"] for x in items),
                unique_thoughts=len({json.loads(x["row"]["target"])["thought"] for x in items}))


def quota(items, *, v2=False):
    """Prefer diverse operations and terminal labels. Stable three-key tie breaks."""
    keep = set()
    for domain in OFFICE:
        pool = {i for i, x in enumerate(items) if x["row"]["domain"] == domain}
        kinds, tasks = Counter(), Counter()

        def priority(i):
            x = items[i]
            op = op_key(x)
            multi = v2 and len(json.loads(x["row"]["target"])["actions"]) > 1
            return (not x["alert"], op != "FINISH", not multi, kinds[op], x["source"] != "oec",
                    tasks[x["row"]["task_id"]], ab.identity(x["row"]))

        for _ in range(min(len(pool), 30)):
            i = min(pool, key=priority)
            keep.add(i)
            pool.remove(i)
            kinds[op_key(items[i])] += 1
            tasks[items[i]["row"]["task_id"]] += 1
    return {i for i, x in enumerate(items) if x["row"]["domain"] not in OFFICE} | keep


def exclusions(items):
    """Use physical neighbors, never compare unrelated attempts or bridge dropped steps."""
    reasons, trajectories = {}, defaultdict(dict)
    for i, item in enumerate(items):
        row = item["row"]
        if row["event"] == "FINISH":
            continue
        trajectory = trajectories[row["task_id"], row["attempt_id"]]
        require(row["event"] not in trajectory, "Duplicate physical step")
        trajectory[row["event"]] = i
    seen = set()
    for stream in trajectories.values():
        for event, i in stream.items():
            x, prev = items[i], stream.get(event-1)
            if prev is not None and ab.identity(x["row"])[2] == ab.identity(items[prev]["row"])[2]:
                reasons[i] = "adjacent_repeat"
            if prev is not None and x["idle"] and items[prev]["idle"]:
                reasons.setdefault(prev, "idle_scroll_move_run")
                reasons.setdefault(i, "idle_scroll_move_run")
    for i, x in enumerate(items):
        if i in reasons:
            continue
        k = ab.identity(x["row"])
        if k in seen:
            reasons[i] = "duplicate_task_image_action"
        seen.add(k)
    return reasons


def idle_move(choice, unchanged):
    return unchanged and bool(choice["actions"]) and all(
        op["op"] in {"scroll", "moveTo"} for op in choice["actions"])


def handoff(call, handed, alert, actor, *, v2=False):
    """Only a model signal starts recovery. Prefix rule alerts remain valid student context."""
    model = (alert or {}).get("trigger_source") in ("model", "model+rule")
    trigger = actor["trigger"]
    fallback = 8 if v2 else 6
    expected = None if handed else "modernbert" if model else "explore" if call == fallback else None
    require(trigger == expected and actor["alert"] == alert and (handed or call <= fallback)
            and (not (handed or trigger) or bool(alert) == (trigger == "modernbert"))
            and actor["shadow_only"] is bool(trigger), "Illegal handoff")
    require(actor["controller"] == ("teacher" if handed or trigger else "student"), "Controller changed")
    return trigger


def gate_check(counts, usage):
    n, p = counts["landed"], counts["proposed"]
    return dict(bound=n > 0 and counts["bound"] == n and not counts["missing_bound_capture"],
                compiled=n > 0 and 4*counts["compiled"] >= 3*n,
                proposals=p > 0 and 4*counts["proposed_compiled"] >= 3*p,
                alert_binding=counts["alert_bound"] == counts["alert_handoff"],
                causal=counts["templates"] == counts["compiled"] + counts["terminal"],
                serialization=usage["np_bool_failures"] == 0,
                latency=usage["steady_ms"] is not None and 0 < usage["steady_ms"] <= 1800,
                http=usage["http_8110"] == 0 and 0 < usage["teacher"]["http"] <= 220)


def length_summary(counts):
    """Count template-eligible, compiled frames before the native score filter.

    A committed terminal frame is a supervised sample, not a GUI action. Keep
    both denominators explicit; a proposal that never landed counts in neither.
    """
    total = counts["compiled"] + counts["terminal"]
    usable = counts["templates"]
    return dict(compiled_landed=total, exportable=usable, over_8192=counts["over_8192"],
                exportable_ratio=usable / total if total else None)


def v2_gate_check(counts, usage, entries):
    checks = gate_check(counts, usage)
    lengths = length_summary(counts)
    usable, total = lengths["exportable"], lengths["compiled_landed"]
    unscored = [rows for rows in entries.values() if rows[-1]["native_score"] is None]
    # A first-step rejection has no teacher action to bind. A long alert
    # frame is verified on its own capture even when omitted from training.
    checks.update(
        alert_binding=counts["alert_landed"] == counts["alert_bound"] + counts["alert_over_8192"],
        causal=usable + lengths["over_8192"] == total,
        length=total > 0 and 5 * usable >= 3 * total,
        minimum_samples=usable >= 3,
        unscored=len(entries) == 4 and len(unscored) <= 1 and all(
            len(rows) == 2 and rows[-1]["at_spi_500_exhausted"] for rows in unscored))
    return checks


def quality(items, *, v2=False):
    added = sum(x["source"] in NEW for x in items)
    non_office = sum(x["row"]["domain"] not in OFFICE for x in items)
    passed = (added >= 25 and non_office >= 50) if v2 else (added >= 60 and non_office > 70)
    return dict(new_clean=added, non_office=non_office, passed=passed)


def pair_reason(choice, rejected, current, previous):
    """Require positive evidence of a student stall, not just disagreement on exploration."""
    if choice["mode"] != "ACT" or rejected["mode"] != "ACT":
        return "non_act"
    first = rejected["actions"][0]
    if first == choice["actions"][0]:
        return "same_first_action"
    if current["student_input"]["progress_alert"]:
        return "alert"
    if previous:
        last = previous[-1]
        if last["executed_by"] == "student" and last["receipt"]["executed"]:
            action = last["executed_action"]["actions"][-1]
            if first == action:
                return "proposed_repeat"
            if len(previous) >= 2 and previous[-2]["executed_action"] == last["executed_action"]:
                return "prior_repeat"
            if last.get("no_effect") or (last.get("progress_observed") is False
                                         and (last.get("progress_evidence") or {}).get("complete")):
                return "prior_no_progress"
    return "no_student_stall_evidence"


def inventory(folder, row, rec, previous, tok, pairs, source):
    """Verify actual student HTTP evidence in memory, emit only aggregate pair counts."""
    pp = rec["student_proposal"]
    if not pp["valid_schema"]:
        pairs[source]["unavailable_proposal"] += 1
        return
    did = rec["decision_id"]
    dispatch, = (x for x in lines(folder / "student_http.jsonl")
                 if x["event"] == "dispatch" and x["decision_id"] == did)
    prefix = folder / "http_io" / f'{dispatch["call"]:03d}'
    request = gzip.decompress(Path(str(prefix)+".request.json.gz").read_bytes())
    response = json.loads(gzip.decompress(Path(str(prefix)+".public.response.json.gz").read_bytes()))
    system, user = json.loads(request)["messages"]
    image, text = user["content"]
    require(ab.sha(request) == dispatch["request_sha256"] and
            dispatch["snapshot_id"] == rec["snapshot_id"] == row["snapshot_id"] and
            ab.sha(base64.b64decode(image["image_url"]["url"].split(",", 1)[1], validate=True)) == row["image_sha256"]
            and row["messages"] == [system, dict(role="user", content=[{"type": "image"}, text])]
            and pp["text"] == response["choices"][0]["message"]["content"]
            and row["prompt_tokens"] == response["usage"]["prompt_tokens"], "Foreign student proposal")
    raw = json.loads(pp["text"])
    require(dict(mode=raw["mode"], actions=raw["actions"]) == pp["decision"], "Changed student choice")
    kind = pair_reason(json.loads(row["target"]), pp["decision"], rec, previous)
    if row["prompt_tokens"] + len(tok.encode(pp["text"]+"<|im_end|>\n", add_special_tokens=False)) > 8192:
        kind = "over_8192"
    pairs[source][kind] += 1
    if kind in ("alert", "proposed_repeat", "prior_repeat", "prior_no_progress"):
        digest = ab.digest([row["messages"], ab.identity(row), pp["decision"]])
        if digest not in pairs["seen"]:
            pairs["seen"].add(digest)
            pairs[source]["eligible"] += 1
        return digest


def v2_plan(plan, tasks, sizes):
    batches = plan["batches"]
    ids = sum(batches, [])
    require(list(map(len, batches)) == sizes and len(ids) == len(tasks) and set(ids) == tasks.keys()
            and ids == plan["task_ids"] and plan["tasks"] == [tasks[k] for k in ids],
            "Wrong 8B-v2 subset, order or batch size")
    if sizes == [4, 10, 11]:
        domains = {tasks[k]["domain"] for k in batches[0]}
        require(domains in ({"os", "vs_code", "multi_apps", "vlc"},
                            {"os", "vs_code", "multi_apps", "thunderbird"}), "OEC gate lacks domain diversity")
    return batches


def task_plan(root, export, *, v2=False):
    frozen = export.old.manifest("train")
    heldout = set(export.old.manifest("test"))
    for key in ("cal_manifest", "detector_train_exclude"):
        heldout.update(read(export.old.CODE / "manifests/osworld_v1" / (key + ".json"))["task_ids"])
    docs = [read(root / "manifests" / (name + ".json")) for name in ("train_ext_35", "train_89", "oec_25")]
    ext, train, oec = [{x["id"]: x for x in d["tasks"]} for d in docs]
    for tasks, doc in zip((ext, train, oec), docs):
        require(list(tasks) == doc["task_ids"] and len(tasks) == len(doc["tasks"]), "Manifest identity")
    require(len(ext) == 35 and train == {**frozen, **ext} and len(train) == 89
            and not train.keys() & heldout and set(export.DOMAIN_SET) == {t["domain"] for t in train.values()}
            and all(t["split"] == "train" and "gimp" not in str(t["related_apps"]).lower()
                    for t in train.values()), "Heldout or GIMP task in training")
    batches = docs[-1]["batches"]
    require(len(batches[0]) == 4 and set(batches[0]) <= ext.keys() and len(oec) <= 25
            and sum(batches, []) == list(oec)
            and all(train[k] == t and t["domain"] not in OFFICE for k, t in oec.items()), "OEC registration")
    if v2:
        manifests = root / "manifests"
        require(b.sha(manifests / "oec_25.json") == OEC_25_SHA and
                b.sha(manifests / "train_89.json") == TRAIN_89_SHA, "Changed 8B training pool")
        batches = v2_plan(read(manifests / "oec_plan.json"), oec, [4, 10, 11])
        ext = {k: t for k, t in ext.items() if t["domain"] == "multi_apps"}
        v2_plan(read(manifests / "native_5.json"), ext, [5])
    return frozen, ext, oec, batches


def attempts(root, tasks, batches, head, native=False):
    reserve = root / "attempts"
    require({d.name for d in reserve.iterdir() if d.is_dir()} == set(sum(batches, [])), "Task count")
    for number, tids in enumerate(batches):
        checkpoint = read(root / f"checkpoints/batch_{number:02d}.json")
        require(checkpoint["task_ids"] == tids, "Unexpected checkpoint tasks")
        seen = {}
        for tid in tids:
            paths = list((reserve / tid).glob("*/attempt.json"))
            paths.sort(key=lambda path: read(path)["attempt_number"])
            require(len(paths) in (1, 2), "Unexpected attempt count")
            for n, path in enumerate(paths, 1):
                info, folder = read(path), path.parent
                task, aid, score = tasks[tid], folder.name, info["native_score"]
                require(path.resolve() == path and info["task_id"] == tid and info["domain"] == task["domain"]
                        and info["attempt_id"] == aid and info["attempt_number"] == n and info["run_commit"] == head,
                        "Unregistered attempt")
                seen[aid if native else tid + "/" + aid] = b.sha(path)
                result = folder / info["native_result_dir"] if native else folder
                require(result.resolve() == result and result.is_relative_to(folder), "Foreign result")
                file = result / "result.txt"
                if score is None:
                    require(info["status"] == "unscored" and not file.exists(), "Ambiguous missing score")
                else:
                    require(n == len(paths) and type(score) in (float, int) and 0 <= score <= 1
                            and info["status"] == "scored" and float(file.read_text().strip()) == score,
                            "Score mismatch")
                    if not native:
                        path = folder / ("rollout_" + aid) / "result.json"
                        require(b.sha(path) == info["native_result_sha256"] and read(path)["native_score"] == score,
                                "OEC evaluator identity")
                yield task, folder, result, score
        require(checkpoint["attempt_sha256"] == seen, "Changed attempt receipts")


def interrupted_tail(decisions, started, labels, control, transitions, score):
    """Inspect one interrupted decision in memory only. Never invent actions.

    AT-SPI can fail in prepare(), after a label or even after some earlier
    burst atoms have landed. Account for the proposal and every saved atom
    from these attempts too, without making them eligible for supervision.
    """
    ids = [r["decision_id"] for r in decisions]
    n = len(ids)
    committed = [t for r in decisions for t in r["execution"]]
    require(all(list(stream)[:n] == ids and len(stream) <= n + 1 for stream in (started, labels, control))
            and transitions[:len(committed)] == committed, "Broken decision or transition prefix")
    if len(started) == n:
        require(len(labels) == len(control) == n and transitions == committed, "Unowned OEC tail")
        return None
    did = list(started)[n]
    require(score is None and (len(labels) == n or did in labels)
            and (len(control) == n or did in control), "Unexpected interrupted decision")
    tail = transitions[len(committed):]
    if did not in control:
        require(did not in labels and not tail, "Action without OEC route")
        return None
    actor = control[did]
    require(not tail or (did in labels and len(tail) <= 5), "Unlabeled partial execution")
    return dict(started[did], teacher_target=labels.get(did, {}).get("teacher_target"),
                teacher_query=labels.get(did, {}).get("teacher_query"), execution=tail,
                oec_suffix=actor["controller"] == "teacher", post_action_signal=[])


class Replay:
    def __init__(self, export, renderer, traps, gate, *, v2=False):
        self.export = export
        self.renderer = renderer
        self.traps = traps
        self.gate = gate
        self.v2 = v2
        self.pool, self.dropped = [], []
        self.pairs = {"seen": set(), "D1": Counter(), "oec": Counter()}
        self.historical = {}

    @staticmethod
    def identity(row):
        return row["task_id"], row["attempt_id"], row["event"]

    @staticmethod
    def switch_mask(decisions, control):
        """Independently reconstruct the zero-based switch from the pre-query log.

        OEC's assistant-turn mask (Lauffer et al., arXiv:2512.14895, traj_mgr/utils.py)
        is applied to decision indices. A shadow query and a burst of GUI atoms
        still occupy one turn. No handoff means every decision stays masked.
        """
        ids = [r["decision_id"] for r in decisions]
        require(ids == list(control), "Incomplete or reordered OEC controller log")
        switch = next((i for i, did in enumerate(ids) if control[did]["controller"] == "teacher"), None)
        for i, rec in enumerate(decisions):
            actor = control[ids[i]]
            suffix = switch is not None and i >= switch
            first = i == switch
            proposal = rec["student_proposal"]
            require(actor["controller"] == ("teacher" if suffix else "student")
                    and rec["oec_suffix"] is suffix and rec["oec_trigger"] == actor["trigger"]
                    and bool(actor["trigger"]) == first and actor["shadow_only"] is first
                    and proposal.get("shadow_only", False) is first
                    and proposal.get("shadow_skipped", False) is (suffix and not first),
                    "OEC switch differs from the decision or shadow log")
            expected = "teacher_takeover" if suffix else "student"
            require(all(t["executed_by"] == expected for t in rec["execution"])
                    and (suffix or (not rec["teacher_query"]["queried"] and not rec["teacher_target"]
                                    and rec["takeover_reason"] is None)), "OEC execution crosses the switch")
        return dict(model_switch_idx=switch,
                    masked_prefix_decisions=len(ids) if switch is None else switch,
                    suffix_decisions=0 if switch is None else len(ids)-switch,
                    shadow_queries=sum(r["student_proposal"].get("shadow_only", False) for r in decisions))

    @staticmethod
    def label_mask(step, cap, actor, switch):
        require(type(cap["decision"]) is int and cap["decision"] == step
                and cap["decision_id"] == actor["decision_id"]
                and actor["controller"] == "teacher" and type(switch) is int and 0 <= switch <= step,
                "Masked OEC decision cannot supply a label")
        return dict(decision_idx=step, model_switch_idx=switch, controller=actor["controller"])

    def add(self, row, choice, source, alert, unchanged, mask=None, pair=None):
        if source not in NEW:
            old = self.historical.pop(self.identity(row))
            require(ab.identity(old) == ab.identity(row)
                    and all(old[k] == row[k] for k in old if k not in
                            ("labels_sha256", "target", "target_tokens", "total_tokens")), "Historical drift")
        item = dict(row=row, source=source, alert=bool(alert), idle=idle_move(choice, unchanged), **(mask or {}))
        if self.v2:
            if source == "oec" and alert:
                require(alert["trigger_source"] in ("model", "model+rule") and
                        item["decision_idx"] == item["model_switch_idx"], "Non-switch OEC alert")
            item["loss_weight"] = 2 if source == "oec" and alert and choice["mode"] == "ACT" else 1
            item["pair"] = pair
        self.pool.append(item)

    def render(self, candidate, controls, alert, feedback=None, prompt=None, *, source=None, score=1):
        counts = self.__dict__.setdefault("reason_evidence", Counter())
        candidate.description = short_reason(candidate.decision, controls, alert, counts)
        row = (self.renderer(candidate) if feedback is None else
               b.render_public(self.renderer, candidate, deepcopy(feedback), prompt))
        if row is None:
            dropped = dict(source="length", task_id=candidate.task["id"], event=candidate.event,
                           attempt_id=candidate.attempt, reason="over_8192")
            if self.v2:
                dropped.update(source=source, domain=candidate.task["domain"], native_score=score, alert=bool(alert))
            self.dropped.append(dropped)
            return None
        self.export.check_supervision(candidate, row)
        clean_wire(row, alert, self.traps)
        return row

    def native(self, folder, result, task, source):
        from scripts.stage7av2_action_audit import compile_step
        captures = b.unique(lines(folder / "bound_capture_rows.jsonl"), "event")
        last = max((e for e in captures if type(e) is int), default=0)
        base = self.renderer.base

        def accept(candidate):
            ev = candidate.event
            if source == "D0" and (task["id"], folder.name, ev) not in self.historical:
                return
            now = captures[ev]
            follow = captures.get(ev+1 if ev != last else "FINISH") if ev != "FINISH" else None
            unchanged = (follow is not None and now["control_rows"] == follow["control_rows"]
                         and now["snapshot"]["observation"]["controls"] ==
                         follow["snapshot"]["observation"]["controls"])
            row = self.render(candidate, now["control_rows"], None, source=source)
            if row is not None:
                self.add(row, candidate.decision, source, False, unchanged)

        return self.export.inspect_attempt(folder, result, task, 1, lambda *a: compile_step(base, *a),
                                           accept, base.visible_boxes)

    def episode(self, folder, task, score, source="oec"):
        from scripts.stage5c_v2_replay import frame_reader
        from stateguard.dagger.contracts import Snapshot, canonical, Progress, Scope
        from stateguard.dagger.public_progress import EpisodeProgress
        from stateguard.probes.stage7av4_feedback import EscalatingHistory

        oec = source == "oec"
        aid = folder.name
        ep = folder / ("rollout_" + aid) / "episode"
        load = lambda name, key="decision_id": b.unique(lines(ep / (name + ".jsonl")), key)
        journal = load("bound_capture_journal", "event")
        captures = load("bound_capture_rows", "event")
        dispatch = load("takeover_dispatches", "event")
        labels, started = load("labels"), load("decisions_started")
        decisions = lines(ep / "decisions.jsonl")
        control = b.unique(lines(folder / "oec.jsonl"), "decision_id")
        transitions = lines(ep / "transitions.jsonl")
        partial = interrupted_tail(decisions, started, labels, control, transitions, score) if oec and self.v2 else None
        if partial is not None:
            mask = self.switch_mask(decisions, dict(list(control.items())[:-1]))
            suffix = partial["oec_suffix"]
            if suffix and mask["model_switch_idx"] is None:
                mask["model_switch_idx"] = len(decisions)
            mask["suffix_decisions" if suffix else "masked_prefix_decisions"] += 1
            decisions.append(partial)
        else:
            mask = self.switch_mask(decisions, control) if oec else None
        prompts, policies, feedbacks = [b.unique(lines(folder / (p + ".jsonl")), "policy_call")
                                        for p in ("wire_public", "probe_policy", "stage7av3_feedback")]
        require(transitions == [t for r in decisions for t in r["execution"]]
                and (score is None or read(ep / "episode.json")["native_score"] == score), "Broken episode")
        read_frame = frame_reader(ep.parent / "desktop/observations")
        feedback, tracker = EscalatingHistory(), EpisodeProgress(v2=True)
        history, prior, covered = [], [], set()
        clock, handed = 0, False
        base = self.renderer.base
        out = Counter({k: 0 for k in (
            "landed", "bound", "compiled", "terminal", "templates", "proposed", "proposed_compiled",
            "raw_proposed", "raw_compiled", "teacher_burst_truncated_decisions", "missing_bound_capture",
            "teacher_execution_failures", "student_prefix", "alert_handoff", "alert_bound", "explore_handoff",
            "nonfull_excluded", "alert_leaks", "privilege_leaks", "retained")})
        fails = Counter()
        out["compile_failures"] = fails
        if oec:
            for key, count in mask.items():
                out[key] = count
            out.update(mask_checked_frames=0, student_prefix_labels=0, switch_frames=0)
            if self.v2:
                info = read(folder / "attempt.json")
                unavailable = info.get("native_status") == "at_spi_unavailable"
                exhausted = unavailable and (info.get("at_spi_failure") or {}).get("reason") == "http_500_exhausted"
                out.update(over_8192=0, alert_over_8192=0, alert_landed=0,
                           interrupted_decisions=int(partial is not None),
                           at_spi_unavailable=int(unavailable), at_spi_500_exhausted=int(exhausted))

        def capture(event, choice, index, after=None, transition=None):
            nonlocal clock
            terminal = event == "FINISH"
            out["terminal" if terminal else "landed"] += 1
            covered.add(event)
            if event not in captures or event not in journal:
                out["missing_bound_capture"] += 1
                return
            cap = captures[event]
            require(cap["operation_index"] == index, "Wrong burst position")
            provenance = None
            if oec:
                switch = mask["model_switch_idx"]
                provenance = self.label_mask(step, cap, actor, switch)
                out["mask_checked_frames"] += 1
                out["switch_frames"] += int(step == switch)
            snap = b.verify_capture(cap, journal[event], event, rec, choice, before, history,
                                    task, ep.parent.name, clock, base, self.export)
            clock = cap["returned_ns"]
            if not terminal:
                outcome = b.confirmed_outcome(base, choice["actions"][0]["op"], transition["receipt"])
                require(transition["progress_source"] == cap["progress_source"] and cap["outcome"] == outcome,
                        "Inconsistent execution outcome")
                out["bound"] += 1
            if not cap["compiled_decision"] or not b.valid_target(
                    base, self.renderer.protocol, task, choice, cap["captured_intent"]):
                return
            if not terminal:
                out["compiled"] += 1
            alert = snap.data()["progress_alert"]
            if oec:
                require(alert == (data["progress_alert"] if trigger == "modernbert" and index == 0 else None),
                        "Lost or stale recovery context")
                if self.v2:
                    out["alert_landed"] += int(bool(alert))
            same_frame = index == 0 and (not oec or trigger is not None)
            expected = prompts[call]["prompt_sha256"] if same_frame else None
            require(not same_frame or re.fullmatch(r"[0-9a-f]{64}", expected), "Missing student wire")
            if not oec and (task["id"], aid, event) not in self.historical:
                return
            candidate = self.export.Candidate(task, snap, choice, "", event, aid, cap["decision"])
            row = self.render(candidate, cap["control_rows"], alert, feedback, expected, source=source, score=score)
            if row is None:
                if self.v2 and oec:
                    out["over_8192"] += 1
                    out["alert_over_8192"] += int(bool(alert))
                return
            out["templates"] += 1
            out["alert_bound"] += int(bool(alert))
            if oec:
                out["student_prefix_labels"] += int(not rec["oec_suffix"] or cap["decision"] < switch)
            if score != 1:
                out["nonfull_excluded"] += 1
                return
            if self.gate:
                return
            pair = None
            if same_frame:
                pair = inventory(folder, row, rec, prior, self.renderer.templates.tok, self.pairs, source)
            unchanged = (after is not None and before.controls == after.controls and
                         cap["control_rows"] == base.visible_boxes(asdict(after))[2])
            self.add(row, choice, source, alert, unchanged, provenance, pair)
            out["retained"] += 1

        for step, rec in enumerate(decisions):
            call, did = step + 1, rec["decision_id"]
            data = rec["student_input"]
            snapshot = Snapshot(canonical(data))
            require(did == ep.parent.name + ":" + str(step)
                    and started[did]["snapshot_id"] == rec["snapshot_id"] == snapshot.id
                    and started[did]["student_input"] == data
                    and ((rec is partial and did not in labels and not rec["execution"])
                         or (labels[did]["teacher_target"] == rec["teacher_target"]
                             and labels[did]["teacher_query"] == rec["teacher_query"])), "Changed label")
            b.valid_history(data, task, ep.parent.name, history)
            trigger = None
            if oec:
                actor = control[did]
                require(actor["snapshot_id"] == snapshot.id, "OEC handoff snapshot")
                trigger = handoff(call, handed, data["progress_alert"], actor, v2=self.v2)
                if trigger:
                    handed = True
                    out["alert_handoff" if trigger == "modernbert" else "explore_handoff"] += 1
                if rec is not partial:
                    proposal = rec["student_proposal"]
                    require((not handed or (proposal.get("shadow_only") is True if trigger else
                             call not in prompts and proposal.get("shadow_skipped") is True)),
                            "Student resumed after handoff")
            obs = data["observation"]
            before = read_frame(obs["sequence"], obs["image_sha256"])
            require(asdict(before) == obs, "Foreign pre-action frame")
            label = rec["teacher_target"] or {}
            stats = label.get("query_cost", {}).get("action_compilation")
            if stats:
                b.count_proposal(out, stats)
            target = label.get("action") or {}
            if target:
                require((not oec or handed) and rec["teacher_query"]["queried"]
                        and label["snapshot_id"] == snapshot.id and not label["uses_additional_observation"]
                        and label["alignment"] == "supported_by_student_input" and label["status"] == "expert_labeled"
                        and obs["image_sha256"] in label["evidence_refs"]
                        and set(label["evidence_refs"]) <= snapshot.evidence_refs(), "Unbound target")
                if target["mode"] == "ACT":
                    require(stats and 0 < len(target["actions"]) == stats["compiled"] <= 5,
                            "Unverified teacher compilation")
            if rec.get("takeover_reason") == "teacher_done":
                require(step + 1 == len(decisions) and not rec["execution"] and target == b.FINISH
                        and rec["outcome_for_audit_only"].get("native_score") == score, "Invalid terminal")
                capture("FINISH", b.FINISH, 0)
            signals = {s["event"]: s for s in rec["post_action_signal"] if "event" in s}
            for index, tr in enumerate(rec["execution"]):
                event, action = tr["event"], tr["executed_action"]
                teacher = tr["executed_by"] == "teacher_takeover"
                require((not oec or teacher == handed) and event == len(history)+1
                        and tr["operation_index"] == index and tr["before_sequence"] == before.sequence
                        and tr["before_ref"] == before.image_sha256, "Broken action chain")
                if teacher:
                    d = dispatch[event]
                    require(d["decision_id"] == did and d["snapshot_id"] == snapshot.id
                            and d["before_ref"] == tr["before_ref"] and d["operation_index"] == index
                            and not label.get("recovery_wait")
                            and d["intended_action"] == action == dict(mode="ACT", actions=[target["actions"][index]]),
                            "Unverified dispatch")
                else:
                    out["student_prefix"] += 1
                after = read_frame(tr["observation_sequence"], tr["after_ref"])
                require(after is None or after.sequence > before.sequence, "Stale post-action frame")
                receipt = tr["receipt"]
                if rec is partial and receipt.get("executed") is True:
                    # No decision-level progress signal was committed. Audit the
                    # real capture, dispatch and receipt only. Score is missing.
                    if teacher:
                        capture(event, action, index, after, tr)
                elif receipt.get("executed") is True:
                    signal = signals.get(event)
                    require((signal and signal["scope"] == data["scope"]) or after is None or receipt.get("terminal"),
                            "Missing progress certificate")
                    progress = Progress(**signal["progress"]) if signal else Progress()
                    evidence = tracker.transition(action["actions"][0], before, after, progress,
                                                  Scope(**data["scope"]), teacher=teacher)
                    if teacher:
                        require(evidence == tr["progress_evidence"] and evidence["progress_source"] == tr["progress_source"]
                                and evidence["progress_observed"] == tr["progress_observed"], "Changed progress signal")
                        capture(event, action, index, after, tr)
                elif teacher:
                    out["teacher_execution_failures"] += 1
                    covered.add(event)
                if after:
                    history.append(dict(event=event, decision=action, executed_by=tr["executed_by"],
                                        status=receipt["status"], after_ref=tr["after_ref"],
                                        observation_sequence=after.sequence))
                status = signals.get(event, {}).get("progress", {})
                prior.append(dict(tr, no_effect=bool(status.get("evidence_refs"))
                                  and status.get("status") == "no_effect_supported"
                                  and not status.get("reasonable_wait") and not status.get("recovery_in_progress")))
                before = after
            if call in policies and not (oec and handed) and rec is not partial:
                p, proof = policies[call], feedbacks[call]
                require(p["snapshot_id"] == proof["snapshot_id"] == snapshot.id, "Unbound policy response")
                replay = feedback.record(call, snapshot, dict(p, action_sha256=proof["action_sha256"]))
                require(replay["rejected_streak"] == proof["rejected_streak"]
                        and replay["reason_code"] == proof["reason_code"], "Changed rejection history")
        require(set(captures) <= covered and set(journal) <= covered
                and set(dispatch) == covered - {"FINISH"}, "Unmatched teacher execution")
        if oec:
            require(out["student_prefix_labels"] == 0 and
                    out["mask_checked_frames"] + out["missing_bound_capture"] == out["landed"] + out["terminal"],
                    "Incomplete OEC prefix audit")
        return dict(out, native_score=score)

    def prior(self, frozen, v5, prior):
        path = prior / "dataset_dagger_s1_v2"
        files = [v5.ROOT / "dataset_sft_v2/train.jsonl", path / "train.jsonl", path / "accepted_index.jsonl"]
        require(list(map(b.sha, files)) == [b.ANCHORS, ab.DATA, ab.INDEX], "Historical data changed")
        d0, tier = ab.retain(*map(lines, files))
        require((len(d0), len(tier)) == (119, 49), "Unexpected historical Tier-1 counts")
        self.historical = {self.identity(x): x for x in d0 + [item for item, proof in tier]}
        for task, folder, result, score in self.export.attempts(v5.RUN, frozen, False):
            require(score == 1, "Non-full D0")
            self.native(folder, result, task, "D0")
        require(len(self.historical) == 49, "D0 replay incomplete")
        attempts = {row["attempt_id"] for row, proof in tier}
        for task, folder, info in b.registered_attempts(prior / "collection_54", frozen, False, ab.PREVIOUS):
            if folder.name in attempts:
                require(info["native_score"] == 1, "Non-full D1")
                self.episode(folder, task, 1, "D1")
        require(not self.historical and len(self.pool) == 168, "Historical replay incomplete")

    def finalize(self, report, domains):
        before = self.pool
        excluded = exclusions(before)
        filtered = [x for i, x in enumerate(before) if i not in excluded]
        selected = quota(filtered, v2=self.v2)
        for i, x in enumerate(filtered):
            if i not in selected:
                self.dropped.append(dict(index_row(x), reason="office_quota"))
        self.dropped.extend(dict(index_row(before[i]), reason=r) for i, r in excluded.items())
        chosen = [x for i, x in enumerate(filtered) if i in selected]
        new = [x for x in chosen if x["source"] in NEW]
        require(len({ab.identity(x["row"]) for x in chosen}) == len(chosen)
                and all(sum(x["row"]["domain"] == d for x in chosen) <= 30 for d in OFFICE)
                and quality(filtered)["non_office"] == quality(chosen)["non_office"],
                "Quota or deduplication mismatch")
        pairs = {k: self.pairs[k] for k in ("D1", "oec")}
        pairs.update(eligible=len(self.pairs["seen"]), files_written=0,
                     rule="Full-score ACT vs distinct real same-prompt ACT with student stall evidence, pre-quota")
        supervision = selected_mask(chosen)
        if self.v2:
            for stage, rows in (("filtered", filtered), ("combined", chosen)):
                pairs[stage + "_eligible"] = len({x["pair"] for x in rows if x["pair"]})
            report["loss_weights"] = dict(double=sum(x["loss_weight"] == 2 for x in chosen),
                                          total=sum(x["loss_weight"] for x in chosen))
        stop = quality(chosen, v2=self.v2)
        report.update(before=distribution(before, domains), filtered=distribution(filtered, domains),
                      combined=distribution(chosen, domains), before_quota_stop_loss=quality(filtered, v2=self.v2),
                      stop_loss=stop, passed=stop["passed"],
                      template_and_causal_audit_passed=True, validated_templates=len(chosen),
                      replayed_samples=len(chosen), image_tokens=2040, max_tokens=max(x["row"]["total_tokens"] for x in chosen),
                      supervision_audit=dict(heldout_tasks=0, gimp=0, privileged_leaks=0, mask_errors=0,
                                             **supervision, accepted_samples=len(chosen)),
                      dpo=pairs, new_by_source=Counter(x["source"] for x in new),
                      exclusions=Counter(x["reason"] for x in self.dropped),
                      oec_exclusions=Counter(x["reason"] for x in self.dropped if x["source"] == "oec"))
        return chosen


def selected_mask(items):
    suffix = [x for x in items if x["source"] == "oec"]
    bad = sum(x.get("controller") != "teacher" or type(x.get("decision_idx")) is not int
              or type(x.get("model_switch_idx")) is not int
              or not 0 <= x["model_switch_idx"] <= x["decision_idx"] for x in suffix)
    require(not bad, "Student prefix or missing OEC provenance in selection")
    return dict(student_prefix_labels=bad, oec_checked_labels=len(suffix),
                oec_switch_labels=sum(x["decision_idx"] == x["model_switch_idx"] for x in suffix))


def index_row(x):
    row = x["row"]
    return dict(source=x["source"], task_id=row["task_id"], domain=row["domain"], attempt_id=row["attempt_id"],
                event=row["event"], op=op_key(x), native_score=1, alert=x["alert"], tier=1,
                image_sha256=row["image_sha256"], labels_sha256=row["labels_sha256"],
                canonical_action_sha256=ab.identity(row)[2],
                **{k: x[k] for k in ("decision_idx", "model_switch_idx", "controller", "loss_weight") if k in x})


def save(destination, report, items, rejected):
    require(not destination.exists(), "Refusing to overwrite audit evidence")
    with tempfile.TemporaryDirectory(prefix=".export8b-", dir=destination.parent) as tmp:
        work = Path(tmp)
        report["training_samples_written"] = 0
        if not report["gate"]:
            for name, data in (("index", [index_row(x) for x in items]), ("exclusions", rejected)):
                path = work / (name + ".jsonl")
                path.write_bytes(ab.serialize(data))
                report[name + "_sha256"] = b.sha(path)
            if report["passed"]:
                rows = [x["row"] for x in items]
                path = work / "train.jsonl"
                path.write_bytes(ab.serialize(rows))
                require(lines(path) == rows, "Serialized dataset differs from audited samples")
                report.update(training_samples_written=len(rows), train_sha256=b.sha(path))
        (work / "audit.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
        os.rename(work, destination)


def summarize_oec(entries):
    totals, reasons = Counter(), Counter()
    for values in entries.values():
        for row in values:
            totals.update({k: v for k, v in row.items()
                           if k not in ("native_score", "compile_failures", "model_switch_idx")})
            reasons.update(row["compile_failures"])
    n, p = totals["landed"], totals["proposed"]
    return dict(totals=totals, per_task=entries, compile_failures=reasons,
                bound_rate=totals["bound"]/n if n else None, landed_compilation_rate=totals["compiled"]/n if n else None,
                action_compilation_rate=totals["proposed_compiled"]/p if p else None)


def domain_exclusions(dropped, domains):
    """Separate all gate/rollout length drops from potential Tier-1 losses."""
    out = {domain: Counter(over_8192=0, full_score_over_8192=0) for domain in domains}
    for row in dropped:
        entry = out[row["domain"]]
        entry[row["reason"]] += 1
        if row["reason"] == "over_8192" and row["native_score"] == 1:
            entry["full_score_over_8192"] += 1
    return out


def run(root, gate, head, v5, export, protocol, *, v2=False):
    from scripts.stage7av2_action_audit import load_base

    frozen, ext, oec, batches = task_plan(root, export, v2=v2)
    hints = read(root / "sgcd_v2.json")
    require(hints.keys() <= oec.keys() and all(len(v) <= 3 and isinstance(v, list) for v in hints.values()),
            "Unregistered privileged hints")
    if v2:
        require(hints.keys() == oec.keys() and {k for k, v in hints.items() if v} == oec.keys() & frozen.keys(),
                "Incorrect SGCD task membership")
    audit = Replay(export, export.Renderer(load_base(), protocol=protocol),
                   set(s for group in hints.values() for s in group), gate, v2=v2)
    report = dict(stage="8B-v2" if v2 else "8B", gate=gate, run_commit=head, pipeline_commit=head,
                  frozen_protocol_commit=b.RUNTIME, model_http_calls=0)
    collection = root / "collection_oec"
    entries = defaultdict(list)
    if not gate:
        first = read(root / "oec_gate/audit.json")
        require(first["passed"] and first["run_commit"] == head
                and first["checkpoint_sha256"] == b.sha(collection / "checkpoints/batch_00.json"),
                "Unverified OEC gate")
        audit.prior(frozen, v5, Path(os.environ["R7BV2_ROOT"]))
        print("Historical full-score replay verified", flush=True)
        native = root / ("native_mas_train_5" if v2 else "native_mas_train_35")
        outcomes = defaultdict(list)
        groups = read(root / ("manifests/native_5.json" if v2 else "manifests/train_ext_35.json"))["batches"]
        require(set(sum(groups, [])) == ext.keys() if v2 else sum(groups, []) == list(ext), "Native enrollment")
        for task, folder, result, score in attempts(native, ext, groups, head, native=True):
            item = audit.native(folder, result, task, "native") if score == 1 else dict(native_score=score)
            outcomes[task["id"]].append(item)
        report["native"] = dict(per_task=outcomes)
        print("Native replay verified", len(outcomes), flush=True)

    for task, folder, result, score in attempts(collection, oec, batches[:1] if gate else batches, head):
        entries[task["id"]].append(audit.episode(folder, task, score))
        print("OEC attempts checked", sum(len(v) for v in entries.values()), flush=True)
    oec_audit = report["oec"] = summarize_oec(entries)
    totals = oec_audit["totals"]
    if v2:
        oec_audit.update(length=length_summary(totals),
                         unscored_tasks=[tid for tid, rows in entries.items() if rows[-1]["native_score"] is None],
                         unscored_attempts=sum(row["native_score"] is None for rows in entries.values() for row in rows))
    report["checkpoint_sha256"] = b.sha(collection / "checkpoints/batch_00.json")
    if gate:
        usage = read(collection / "checkpoints/batch_00.json")["usage"]
        checks = v2_gate_check(totals, usage, entries) if v2 else gate_check(totals, usage)
        checks["prefix_mask"] = (totals["student_prefix_labels"] == 0 and
                                 totals["mask_checked_frames"] == totals["landed"] + totals["terminal"])
        report.update(usage=usage, checks=checks, passed=all(checks.values()),
                      template_and_causal_audit_passed=checks["causal"], validated_templates=totals["templates"])
        if v2:
            report.update(image_tokens=2040 if totals["templates"] else None,
                          supervision_audit=dict(privileged_leaks=0, student_prefix_labels=totals["student_prefix_labels"],
                                                 mask_errors=int(not checks["prefix_mask"])))
        items = []
    else:
        require(not totals["missing_bound_capture"] and totals["landed"] == totals["bound"], "OEC binding gap")
        items = audit.finalize(report, export.DOMAIN_SET)
    if v2:
        report["exclusions_by_domain"] = domain_exclusions(audit.dropped, export.DOMAIN_SET)
    report["pre_filter_reason_evidence"] = dict(getattr(audit, "reason_evidence", {}))
    save(root / ("oec_gate" if gate else "dataset_sft_oec"), report, items, audit.dropped)
    print(json.dumps({k: v for k, v in report.items() if k in ("passed", "checks", "stop_loss", "train_sha256")}))
    return 0 if report["passed"] else 2


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gate", action="store_true")
    args = parser.parse_args(argv)
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and sys.version_info[:3] == (3, 11, 15),
            "Use the pinned CPU exporter")
    sys.dont_write_bytecode = True
    sys.addaudithook(b.offline)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", GIT_OPTIONAL_LOCKS="0")
    v5 = local_script("stage7av5_export")
    v2 = bool(os.environ.get("R8BV2_ROOT"))
    root = Path(os.environ["R8BV2_ROOT" if v2 else "R8B_ROOT"])
    code = root / "code"
    stage = "stage8b_v2_stagnation_oec" if v2 else "stage8b_stagnation_oec"
    require(root.resolve() == root == v5.PAPER / stage
            and Path(os.environ["SG_CODE_ROOT"]) == code and
            b.sha(Path(__file__)) == b.sha(code / "scripts/stage8b_export.py"), "Unregistered writer")
    head = subprocess.check_output(["git", "-C", str(code), "rev-parse", "HEAD"], text=True).strip()
    require(not subprocess.check_output(["git", "-C", str(code), "status", "--porcelain"]), "Release drift")
    deps = v5.DEPS.parent / "export_deps_receipt.json"
    require(b.sha(deps) == b.DEPENDENCIES, "Dependency receipt changed")
    for name, entry in read(deps).items():
        folder = v5.DEPS / "backoff" if name == "backoff" else v5.DEPS
        require(all(b.sha(folder / path) == h for path, h in entry["sources"].items()), "Dependency drift")
    enroll = local_script("stage8b_enrollment")
    with v5.export_binding() as (export, protocol), enroll.training_tasks(root):
        return run(root, args.gate, head, v5, export, protocol, v2=v2)


if __name__ == "__main__":
    raise SystemExit(main())
