"""Audit canonical native MAS successes without inference; export only the new training split."""
from __future__ import annotations

import argparse
import ast
import base64
from collections import Counter, defaultdict, deque
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile
from types import SimpleNamespace

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from stateguard.dagger.contracts import Observation, Snapshot, canonical
from stateguard.dagger.geometry import boxes_path

PAPER = Path("/data/qin/projects/StructAgent-opd-pilot-20261125/paper_runs/osworld_v1")
STAGE = PAPER / "stage7a_protocol_v2_sft"
HISTORICAL = PAPER / "official_test/full_mas"
TRAIN_RUN = STAGE / "native_mas_train_54"
DEST = STAGE / "dataset_sft_v2"
DIGESTS = {"train": "13eb6f2d3167fce2fee2aef8ceaed0f7447288df041ed277c5acf41090b9f841",
           "test": "dc734dce1fadb5f8aefe90e73c04d7b3b7dfd3c0967da89e08784260a8a876bd"}
TOOLS = {"cli_run", "office_tool", "edit_json", "open_app"}
FINAL = "Target state is verified on screen/workspace; task complete."


class MissingEvidence(Exception):
    """A phase-specific input was not preserved; the corresponding sample cannot be certified."""


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(value):
    return hashlib.sha256(value).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def lines(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def contained(root, path):
    root, path = root.resolve(), Path(path)
    resolved = path.resolve(strict=True)
    require(resolved == path and resolved.is_relative_to(root), "File outside the original receipt directory")
    return resolved


def manifest(split):
    path = CODE / "manifests/osworld_v1" / (split + "_manifest.json")
    require(sha(path.read_bytes()) == DIGESTS[split], "Frozen split changed")
    doc = read(path)
    tasks = {r["id"]: r for r in doc["tasks"]}
    require(list(tasks) == doc["task_ids"] and len(tasks) == (54 if split == "train" else 80)
            and all(r["split"] == split for r in tasks.values()), "Invalid split or task registration")
    return tasks


def canonical_successes(root, registered, audit):
    report = read(contained(root, root / "report.json"))
    tasks = report["tasks"]
    require(set(tasks) == set(registered), "Collection or official report has incomplete or foreign tasks")
    if audit:
        require(len(tasks) == 80 and sum(t["native_score"] == 1 for t in tasks.values()) == 29
                and report["test_manifest_sha256"] == DIGESTS["test"], "Unexpected historical set")
    else:
        config = read(contained(root, root / "run_config.json"))
        require(config.get("train_manifest_sha256") == DIGESTS["train"] and config.get("gui_only") is False
                and config.get("stage") == "7A", "Not the registered native 7A training collection")
    for tid, result in tasks.items():
        task = registered[tid]
        require(result["domain"] == task["domain"], "Mismatched task domain")
        score = result["native_score"]
        require(score is None or type(score) in (int, float) and 0 <= score <= 1, "Invalid native score")
        if score != 1:
            continue
        history = result["history"]
        require(history and all(r["native_score"] is None for r in history[:-1])
                and history[-1]["native_score"] == 1, "Previously scored attempt or inconsistent history")
        matches = []
        for p in (root / "attempts" / tid).glob("*/attempt.json"):
            row = read(contained(root, p))
            require((row["task_id"], row["attempt_id"]) == (tid, p.parent.name), "Mismatched attempt identity")
            if row["attempt_number"] == history[-1]["number"]:
                matches.append((p.parent, row))
        require(len(matches) == 1, "Canonical attempt missing or duplicated")
        folder, attempt = matches[0]
        native = contained(folder, folder / attempt["native_result_dir"])
        require(attempt["status"] == "scored" and attempt["native_score"] == 1
                and float(contained(native, native / "result.txt").read_text().strip()) == 1.0,
                "Independent native score differs")
        yield task, folder, native


def returned_steps(folder):
    starts, complete, returned = {}, set(), []
    for r in lines(contained(folder, folder / "environment_actions.jsonl")):
        n = r["attempt"]
        require(type(n) is int and n > 0, "Invalid native environment attempt")
        if r["stage"] == "attempt":
            require(n not in starts, "Duplicated native dispatch")
            starts[n] = r
            continue
        require(n not in complete and n in starts and r["stage"] in ("returned", "error")
                and all(starts[n][k] == r[k] for k in ("action", "decision", "source")),
                "Native dispatch/return receipts disagree")
        complete.add(n)
        if r["stage"] == "returned":
            returned.append(r)
    require(complete == starts.keys(), "Missing physical return receipt")
    return sorted(returned, key=lambda r: r["attempt"])


def captures(folder):
    path = folder / "v2_public_steps.jsonl"
    if not path.exists():
        return {}
    result = {}
    for row in lines(contained(folder, path)):
        key = row["event"]
        require(key not in result and (key == "FINISH" or type(key) is int and key > 0),
                "Duplicate or invalid causal capture")
        result[key] = row
    return result


def public_snapshot(folder, task, capture, event, decision, code, previous=None):
    from PIL import Image

    require(capture["frame_phase"] == ("terminal" if event == "FINISH" else "pre_action")
            and capture["decision"] == decision and capture["native_action_sha256"] == sha(code.encode()),
            "Snapshot does not bind this native step")
    clocks = [capture[k] for k in ("observed_ns", "decision_dispatched_ns")]
    require(all(type(t) is int and t > 0 for t in clocks) and clocks[0] <= clocks[1],
            "Missing or reversed pre-action clock")
    data = capture["snapshot"]
    snapshot = Snapshot(canonical(data))
    require(snapshot.id == capture["snapshot_id"] and (data["task_id"], data["domain"], data["split"],
            data["instruction"]) == (task["id"], task["domain"], task["split"], task["instruction"]),
            "Snapshot identity or instruction differs")
    require(data["scope"]["episode_id"] == folder.name and data["progress_alert"] is None
            and set(data["student_memory"]) <= {"last_event", "last_execution_status"}, "Non-public student state")
    obs = Observation(**data["observation"])
    image = Path(obs.image)
    if not image.is_file():
        raise MissingEvidence("missing_raw_frame")
    image = contained(folder, image)
    obs.verify()
    with Image.open(image) as im:
        require((im.format, im.size) == ("PNG", (1920, 1080)), "Invalid raw desktop frame")
        im.verify()
    geometry = boxes_path(image)
    if not geometry.is_file():
        raise MissingEvidence("missing_frame_geometry")
    geo = read(contained(folder, geometry))
    if geo.get("status") == "unavailable":
        raise MissingEvidence("unavailable_frame_geometry")
    require((geo["status"], geo["image_sha256"], geo["sequence"], geo["width"], geo["height"]) ==
            ("observed", obs.image_sha256, obs.sequence, 1920, 1080), "Missing same-frame public geometry")
    events = data["actual_history"]
    require(len(events) <= 8 and all(type(r["event"]) is int and
            (event == "FINISH" or r["event"] < event) and r["observation_sequence"] <= obs.sequence
            for r in events) and [r["event"] for r in events] == sorted({r["event"] for r in events}),
            "Future, duplicated or unbounded action history")
    if previous is not None:
        expected = list(previous)[-8:]
        require([h["event"] for h in events] == expected, "History omits or adds returned native events")
        for h in events:
            earlier = previous[h["event"]]
            if earlier is None:
                raise MissingEvidence("uncertified_prior_execution")
            require(h.get("status") == "executed" and h.get("executed_by") in ("full_mas", "student")
                    and earlier is not None and h["decision"] == earlier, "History differs from prior execution")
    memory = data["student_memory"]
    require(not memory or bool(events) and memory == dict(last_event=events[-1]["event"],
            last_execution_status=events[-1]["status"]), "Unbound student memory")
    return snapshot


def recorded_tool(response):
    """Decode one literal native actor operation. Runtime equivalence is checked before export."""
    if not isinstance(response, str):
        return None
    section = re.split(r"(?:^|\n)Action:\s*", response, flags=re.I)
    if len(section) != 2:
        return None
    try:
        call = ast.parse(section[1].strip(), mode="eval").body
        if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name) or call.args:
            return None
        keys = [kw.arg for kw in call.keywords]
        if None in keys or len(keys) != len(set(keys)):
            return None
        params = {kw.arg: ast.literal_eval(kw.value) for kw in call.keywords}
        name = call.func.id
        if name in ("cli_run", "open_app", "edit_json"):
            if name == "edit_json" and "data" in params and not isinstance(params["data"], str):
                params["data"] = canonical(params["data"])
            return dict(op=name, **params)
        if re.fullmatch(r"(writer|impress|calc)_[a-z0-9_]+", name):
            return dict(op="office_tool", name=name, arguments=canonical(params))
    except (ValueError, SyntaxError, TypeError, OverflowError, RecursionError):
        return None
    return None


def native_decision(code, atom):
    if atom is not None:
        if atom.get("op") not in TOOLS:
            return None
        return {"mode": "ACT", "actions": [atom]}
    from jsonschema.exceptions import ValidationError
    from stateguard.dagger.actions import from_mas_actions
    try:
        decision = from_mas_actions([code])
    except (ValueError, TypeError, SyntaxError, ValidationError):
        return None
    return decision if decision["mode"] == "ACT" and 1 <= len(decision["actions"]) <= 5 else None


def public_intent(response, atoms, controls):
    """Project the native actor's decision onto public action concepts. Never copy free-form rationale."""
    if not isinstance(response, str):
        return None
    match = re.search(r"(?:^|\n)Action:\s*([A-Za-z_]\w*)", response, re.I)
    if not match:
        return None
    selected = match.group(1).lower()
    rationale = response[:match.start()].strip()
    if not re.search(r"(?:Thought|Observation|Plan):\s*\S", rationale, re.I):
        return None
    # Only reproduce concepts appearing in both the native pre-action rationale
    # and a visible control; no native reasoning text enters a training row.
    observed = ""
    for noun in ("dialog", "menu", "table", "document", "button", "window"):
        if all(re.search(r"\b"+noun+r"\b", source, re.I) for source in (rationale, controls)):
            observed = "The "+noun+" is visible. "
            break
    intents = {"click": "Select the visible control.", "left_double": "Open the visible target.",
               "right_single": "Open the target's context menu.", "type": "Enter the requested text.",
               "hotkey": "Apply the keyboard shortcut.", "press": "Press the selected key.",
               "scroll": "Scroll the current view.", "drag": "Drag the selected item.",
               "wait": "Allow the current interface to settle.", "move": "Move to the target.",
               "cli_run": "Perform the selected local file operation.", "open_app": "Open the selected application.",
               "edit_json": "Update the selected workspace setting."}
    if atoms[0]["op"] == "office_tool" and selected == atoms[0]["name"]:
        return observed + "Apply the selected edit to the open document."
    return observed + intents[selected] if selected in intents else None


class Templates:
    """Use the installed vLLM renderer and actual local vision processor entirely on CPU."""
    def __init__(self, paper):
        from transformers import AutoProcessor
        from vllm.renderers.hf import safe_apply_chat_template

        model = Path(read(paper / "stage5c_verified_dagger/checkpoint_s1_v3/adapter_manifest.json")["model_path"])
        proof = read(paper / "stage6c_v2_structured_cot/template_parity.json")
        from vllm.renderers import hf
        require(model.name == proof["model_revision"] and sha((model / "chat_template.jinja").read_bytes()) ==
                proof["template_sha256"] and sha(Path(hf.__file__).read_bytes()) == proof["renderer_sha256"],
                "Renderer or checkpoint differs from the resident model")
        self.processor = AutoProcessor.from_pretrained(str(model), local_files_only=True)
        self.tok = self.processor.tokenizer
        self.render = safe_apply_chat_template
        self.config = SimpleNamespace(trust_remote_code=False, hf_config=SimpleNamespace(model_type="qwen3_5"))

    def check(self, wire, target, frame):
        from PIL import Image

        system, user = wire
        first, text = user["content"]
        encoded = base64.b64decode(first["image_url"]["url"].removeprefix("data:image/png;base64,"), validate=True)
        require(first["type"] == "image_url" and encoded == frame.read_bytes() and text["type"] == "text",
                "Rendered input image differs from the observed frame")
        msg = [system, dict(role="user", content=[dict(type="image"), text])]
        kw = dict(add_generation_prompt=True, enable_thinking=False)
        prefix = self.tok.apply_chat_template(msg, tokenize=False, **kw)
        vp = self.render(self.config, self.tok, msg, tokenize=False, **kw)
        ids = self.tok.apply_chat_template(msg, tokenize=True, return_dict=False, **kw)
        require(prefix == vp and ids == self.render(self.config, self.tok, msg, tokenize=True, **kw),
                "HF/vLLM inference templates differ")
        train = self.tok.apply_chat_template([*msg, dict(role="assistant", content=target)], tokenize=False,
                                             add_generation_prompt=False, enable_thinking=False)
        require(train == prefix + target + "<|im_end|>\n", "Supervision suffix differs")
        with Image.open(frame) as im:
            image = im.convert("RGB")
            p = self.processor(text=[prefix], images=[image], return_tensors="pt", truncation=False)
            full = self.processor(text=[train], images=[image], return_tensors="pt", truncation=False)
        pids, tids = p["input_ids"][0].tolist(), full["input_ids"][0].tolist()
        grid = full["image_grid_thw"].tolist()
        image_id = self.tok.convert_tokens_to_ids("<|image_pad|>")
        merge = self.processor.image_processor.merge_size
        require(len(grid) == 1 and len(grid[0]) == 3 and "pixel_values" in full and
                pids.count(image_id) == tids.count(image_id) == grid[0][0]*grid[0][1]*grid[0][2]//merge**2 > 0,
                "Image features were dropped or truncated")
        require(tids[:len(pids)] == pids and self.tok.decode(tids[len(pids):], skip_special_tokens=False,
                clean_up_tokenization_spaces=False) == target+"<|im_end|>\n", "Input/target token boundary changed")
        if len(tids) > 8192:
            return None
        labels = [-100] * len(pids) + tids[len(pids):]
        return dict(messages=msg, prompt_tokens=len(pids), total_tokens=len(tids),
                    target_tokens=len(tids)-len(pids), labels_sha256=sha(canonical(labels).encode()),
                    template_prefix_sha256=sha(prefix.encode()), image_tokens=tids.count(image_id))


def protocol_sample(base, templates, task, snapshot, decision, thought, native_code):
    from stateguard.probes import stage7a_protocol as api
    from stateguard.probes import stage6b_adapter as paired

    dom, tid = task["domain"], task["id"]
    with api.binding(base, dom, tid) as (tools, offered):
        cfg = paired.schemas(base.schema, "B", dom, offered)
        def validate(action, normalized):
            return (*paired.classify(base, "B", action, cfg, dom, tid),
                    paired.proposed_tools({"proposed_tools": []}, normalized, cfg))
        target = api.canonical_target_bytes(thought, decision).decode()
        accepted, diag = api.classify_choice(dict(message={"content": target}, finish_reason="stop"), validate)
        if not diag["valid_schema"] or not accepted or json.loads(accepted) != json.loads(target):
            return None, "protocol_rejected"
        if decision["mode"] == "ACT" and not any(a["op"] in TOOLS for a in decision["actions"]):
            from stateguard.dagger.actions import action_code, from_mas_actions
            if from_mas_actions([action_code(decision)]) != decision:
                return None, "gui_compile_round_trip_differs"
        for atom in decision["actions"]:
            if atom["op"] in TOOLS:
                try:
                    compiled = tools.compile_tool(atom, dom, tid)
                    original = ast.parse(native_code).body
                    new = ast.parse(compiled).body
                except (SyntaxError, ValueError, TypeError, KeyError):
                    return None, "native_tool_not_compilable"
                # The student compiler may prepend workspace checks. The *entire*
                # actually executed guest program must still match its AST suffix.
                if not original or len(new) < len(original) or not all(ast.dump(a) == ast.dump(b)
                        for a,b in zip(original, new[-len(original):])):
                    return None, "native_tool_execution_differs"
        messages, evidence = api.messages(base, snapshot, dom, tid, offered, tools.domain_tool_prompt(dom))
        frame = Path(snapshot.data()["observation"]["image"])
        require(evidence["frame_sha256"] == sha(frame.read_bytes()), "Wire input identity differs")
        row = templates.check(messages, target, frame)
        if row is None:
            return None, "over_8192_tokens"
        return dict(**row, task_id=tid, domain=dom, snapshot_id=snapshot.id, image=str(frame),
                    image_sha256=evidence["frame_sha256"], target=target), None


def task_samples(folder, native, task, build, emit):
    dispatched = returned_steps(folder)
    sidecars = captures(folder)
    require(set(sidecars) <= {"FINISH", *(r["attempt"] for r in dispatched)}, "Capture without returned action")
    traj = defaultdict(deque)
    terminal = None
    for line in lines(contained(native, native / "traj.jsonl")):
        if "step_num" not in line or "action" not in line:
            continue
        if line.get("done") is True and line["action"] in ("DONE", "DONE (terminate)"):
            require(terminal is None, "Duplicate terminal decision")
            terminal = line
        traj[line["step_num"], line["action"]].append(line)
    rejected, kinds = Counter(), Counter()
    attempts, accepted, finishes = 0, 0, 0
    last_clock = 0
    prior = {}
    for step in dispatched:
        event, code, decision_number = step["attempt"], step["action"], step["decision"]
        attempts += 1
        previous = prior.copy()
        prior[event] = None
        original = None
        if step["source"] == "main_loop":
            matches = traj[decision_number, code]
            require(bool(matches), "Returned main-loop action lacks native trajectory match")
            original = matches.popleft()
        if code in ("WAIT", "DONE", "FAIL"):
            prior[event] = {"mode": {"WAIT":"PROBE", "DONE":"FINISH", "FAIL":"ABSTAIN"}[code], "actions":[]}
            rejected["native_" + code.lower()] += 1
            continue
        if event not in sidecars:
            rejected["missing_bound_pre_action_observation"] += 1
            continue
        c = sidecars[event]
        try:
            snapshot = public_snapshot(folder, task, c, event, decision_number, code, previous)
        except MissingEvidence as exc:
            rejected[str(exc)] += 1
            continue
        require(last_clock <= c["observed_ns"], "Non-monotonic action observations")
        last_clock = c["decision_dispatched_ns"]
        response = (original or {}).get("response")
        decoded = recorded_tool(response)
        captured = c.get("native_tool_atom")
        if captured is not None and decoded is not None and captured != decoded:
            rejected["native_tool_signature_ambiguous"] += 1
            continue
        decision = native_decision(code, decoded or captured)
        prior[event] = decision
        if decision is None:
            rejected["not_a_student_action"] += 1
            continue
        thought = public_intent(response, decision["actions"],
                                snapshot.data()["observation"]["controls"])
        if not thought:
            rejected["no_supported_native_intent"] += 1
            continue
        row, reason = build(task, snapshot, decision, thought, code)
        if reason:
            rejected[reason] += 1
            continue
        emit(dict(**row, event=event, native_decision=decision_number, attempt_id=folder.name))
        accepted += 1
        kinds.update(a["op"] if a["op"] in TOOLS else "gui" for a in decision["actions"])
    terminal_reason = None
    if terminal is None:
        terminal_reason = "no_final_native_done"
    elif "FINISH" not in sidecars:
        terminal_reason = "missing_bound_terminal_observation"
    else:
        c = sidecars["FINISH"]
        number, code = terminal["step_num"], terminal["action"]
        require(all(r["decision"] <= number for r in dispatched) and c["observed_ns"] >= last_clock,
                "Terminal observation precedes recorded action")
        try:
            snapshot = public_snapshot(folder, task, c, "FINISH", number, code, prior)
        except MissingEvidence as exc:
            terminal_reason = str(exc)
        else:
            row, terminal_reason = build(task, snapshot, {"mode": "FINISH", "actions": []}, FINAL, code)
            if not terminal_reason:
                emit(dict(**row, event="FINISH", native_decision=number, attempt_id=folder.name))
                finishes += 1
    require(sum(rejected.values()) + accepted == attempts, "Coverage denominator mismatch")
    return dict(returned_environment_steps=attempts, accepted_act=accepted, excluded=dict(rejected),
                accepted_finish=finishes, finish_exclusion=terminal_reason, atom_types=dict(kinds),
                bound_capture_rows=len(sidecars))


def summarize(details, historical):
    den = sum(r["returned_environment_steps"] for r in details.values())
    act = sum(r["accepted_act"] for r in details.values())
    fin = sum(r["accepted_finish"] for r in details.values())
    reasons, kinds, modes, domains = Counter(), Counter(), Counter(), Counter()
    for r in details.values():
        reasons.update(r["excluded"])
        kinds.update(r["atom_types"])
        domains[r["domain"]] += r["accepted_act"] + r["accepted_finish"]
    modes.update(ACT=act, FINISH=fin)
    return dict(source_split="test" if historical else "train", dry_run_audit_only=historical,
                native_full_tasks=len(details), returned_environment_steps=den, accepted_act=act,
                action_coverage=act / den if den else None, accepted_finish=fin,
                accepted_samples=act+fin, validated_templates=act+fin, atom_types=dict(kinds),
                modes=dict(modes), domains=dict(domains), excluded=dict(reasons), tasks=details,
                http_8110=0, http_8112=0, http_8114=0, training_samples_written=0,
                passed=(den > 0 and act*100 >= 80*den if historical else len(details) >= 8 and act+fin >= 50))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run-audit-only", action="store_true")
    parser.add_argument("--run", type=Path, help="Defaults to the exact historical or 7A collection directory")
    args = parser.parse_args(argv)
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "Export and audit require explicit CPU-only visibility")
    sys.dont_write_bytecode = True
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    # Library hooks may open UNIX sockets or read cached model files, but a network connection
    # is never needed for historical analysis, rendering, schema checks, or tool compilation.
    def offline(event, arguments):
        if event == "socket.getaddrinfo" or event in {"socket.connect", "socket.sendto"} and isinstance(arguments[1], tuple):
            raise RuntimeError("Network access forbidden during offline export")
    sys.addaudithook(offline)

    registered = {split: manifest(split) for split in ("train", "test")}
    require(not registered["train"].keys() & registered["test"].keys() and
            all(t["domain"] != "gimp" for t in registered["train"].values()), "Training split contamination")
    audit = args.dry_run_audit_only
    expected = HISTORICAL if audit else TRAIN_RUN
    root = args.run or expected
    require(root == expected and root.resolve() == expected, "Unregistered source path")
    split = "test" if audit else "train"
    if not audit:
        dirs = {d.name for d in (root / "attempts").iterdir() if d.is_dir()}
        require(dirs == set(registered["train"]), "Unexpected or missing training task directory")
    details = {}
    runtime = {}
    def build(*values):
        if not runtime:
            from stateguard.probes import stage6b_adapter as paired
            sys.path.insert(0, str(PAPER / "stage6a_pivot_probe/tools"))
            from importlib import import_module
            base = import_module("probe_policy")
            paired.tool_module(base)
            runtime.update(base=base, templates=Templates(PAPER))
        return protocol_sample(runtime["base"], runtime["templates"], *values)
    with ExitStack() as ctx:
        if not audit:
            require(DEST.resolve() == DEST and not DEST.exists(), "Use the fresh registered training output")
            staging = Path(ctx.enter_context(tempfile.TemporaryDirectory(prefix=".dataset_sft_v2-", dir=STAGE)))
            stream = ctx.enter_context((staging/"train.jsonl").open("x", encoding="utf-8"))
        def emit(row):
            if not audit:
                stream.write(json.dumps(row, ensure_ascii=True, allow_nan=False) + "\n")
        for task, folder, native in canonical_successes(root, registered[split], audit):
            details[task["id"]] = dict(domain=task["domain"], **task_samples(folder,native,task,build,emit))
        result = summarize(details, audit)
        if not audit and result["passed"]:
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            result["training_samples_written"] = result["accepted_samples"]
            summary = json.dumps(result, ensure_ascii=True, indent=2, allow_nan=False) + "\n"
            (staging/"export_audit.json").write_text(summary)
            os.rename(staging, DEST)
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0 if result["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
