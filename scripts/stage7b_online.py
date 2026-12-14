"""Training-only B-Struct-v2 DAgger extension to the frozen, metered desktop runner.

The coordinator installs the unmodified 7A-v4 student and desktop contexts. In
the episode process, wrap stage4_collect.episode with collection(base, gui).
Only the teacher worker uses teacher_worker(base). Neither context is installed
for evaluation. No model clients or desktop instances are created here.
"""
from __future__ import annotations

import ast
from contextlib import contextmanager
from hashlib import sha256
import inspect
import json
from pathlib import Path
import re
import textwrap
import time
from unittest.mock import patch


TEACHER = dict(gui_only=False, cache_ledger=True, perceiver_enabled=True)
LIMITS = dict(decisions=20, environment_attempts=25, teacher_queries=6, seconds=1200,
              reobservations=1, takeover_events=6, takeover_actions=0, max_actions_per_burst=5)
ACTIVE = "post-action-policy-v3-active"
CALIBRATION = "9b0288e7a37e768572835b4782ab98d2ae21482105380da7beda3262d419a4af"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def training_task(row):
    from scripts.stage7a_native_mas_to_v2_export import manifest
    registered = manifest("train").get(row.get("task_id") or row.get("id"))
    check(registered and all(registered[k] == row[k] for k in ("instruction", "domain", "split"))
          and row["split"] == "train", "Teacher access requires the frozen training split")


def runtime_config(gui, c):
    from stateguard.probes import stage7av4_protocol as api

    profile = dict(mode="collect", guided_collection=True, teacher_enabled=True,
                   teacher_takeover=True, teacher_config=TEACHER, verified_teacher_progress=True,
                   verified_progress_version=2, max_takeover_decisions_per_episode=6,
                   score_training_at_end=True, early_step_query_cap=3, limits=LIMITS,
                   student_port=8114, endpoint="http://127.0.0.1:8114/v1", model="stage4-student",
                   detector_mode="active", threshold=0.65, calibration_sha256=CALIBRATION,
                   teacher_http_per_task=55, teacher_http_total=2400, teacher_queries_total=324,
                   pilot_http_limit=220)
    check(not c.get("group") and all(c.get(k) == v for k, v in profile.items())
          and "max_takeover_actions_per_episode" not in c, "Unexpected online DAgger configuration")
    cfg = gui.native.group_config("config2")
    frozen = gui.MAN / "calibration_v3_official.json"
    check(gui.sha(frozen) == CALIBRATION and cfg["detector"]["version"] == ACTIVE
          and cfg["detector"]["mode"] == "active" and cfg["detector"]["threshold"] == .65
          and cfg["detector"]["threshold_provenance"] == gui.read(frozen)["threshold_provenance"],
          "Unbound active controller")
    cfg.update(episode_limits=c["limits"], teacher_takeover=True, teacher=c["teacher_config"],
               calibration_path=str(frozen), early_step_query_cap=3, score_training_at_end=True,
               max_takeover_decisions_per_episode=6, verified_progress_version=2,
               verified_teacher_progress=True, vllm_student=dict(base_url=c["endpoint"], base_model=c["model"]))
    cfg["training"].update(max_prompt_length=api.MAX_PROMPT_TOKENS, max_completion_length=api.MAX_COMPLETION_TOKENS)
    cfg["evaluation"]["teacher_enabled"] = False
    cfg["runtime"]["request_timeout_seconds"] = 600
    cfg["runtime"]["teacher_environment"] = dict(
        gui.read(gui.shadow.REFERENCE)["runtime"]["teacher_environment"],
        VLLM_QWEN35_VL_URL="http://127.0.0.1:8112/v1", VLLM_QWEN35_27B_URL="http://127.0.0.1:8112/v1",
        PERCEIVER_ENABLED="1", DOMAIN_CODING_GATE="1")
    return cfg


def specialize(fn, substitutions, **bindings):
    """Change named training-only sites, fail closed if the pinned source no longer matches."""
    source = textwrap.dedent(inspect.getsource(fn))
    for old, new in substitutions:
        check(source.count(old) == 1, "Expected one frozen " + fn.__qualname__ + " source anchor: " + old)
        source = source.replace(old, new)
    scope = dict(fn.__globals__, **bindings)
    exec(compile(source, fn.__code__.co_filename, "exec"), scope)
    return scope[fn.__name__]


def actor_guidance():
    """Keep the native actor's wire format. Bind the allowed names to the frozen policy."""
    from stateguard.probes.stage7a_protocol import _SIGNATURES
    from stateguard.probes.stage7av4_protocol import APPS

    return (
        "For this decision return at most 5 pure GUI atoms or exactly 1 non-GUI tool call. "
        "Never mix tools with GUI actions. Count every key, wait and pointer operation. "
        "Observe the next screen before continuing a longer sequence.\n"
        "B-Struct-v2 tool signatures (? optional): " + " | ".join(_SIGNATURES.values()) + "\n"
        "Use only tools enabled for this task. Keep the actor JSON format with named fields. "
        "For office_tool use the listed native calc_*, writer_* or impress_* action with flat fields. "
        "For open_app choose app from [" + ", ".join(APPS) + "] only. "
        "For a folder use files and optional file_path. Never use os or terminal as app IDs. "
        "Use visible GUI controls for system settings. Omit unused optional parameters."
    )


@contextmanager
def teacher_actor_prompt(actor):
    """Apply to the snapshot teacher's actor only, including its retry path."""
    original = actor._call_decomposer
    guidance = actor_guidance()

    def constrained(*args, **kwargs):
        prompt = kwargs.get("system_prompt")
        check(isinstance(prompt, str), "Expected named teacher actor system prompt")
        return original(*args, **dict(kwargs, system_prompt=prompt + "\n\n" + guidance))

    with patch.object(actor, "_call_decomposer", constrained):
        yield


def gui_batches(codes, receipt):
    """Validate every literal GUI statement, even beyond the native parser's per-list cap."""
    from stateguard.dagger.actions import from_mas_actions

    check(codes, "Missing native GUI action")
    nodes = [node for code in codes for node in ast.parse(code).body]
    n = sum(not isinstance(node, ast.Import) for node in nodes)
    check(n > 0, "No GUI operations")
    receipt.update(proposed=n, raw_proposed=n)
    if n <= LIMITS["max_actions_per_burst"]:
        return [from_mas_actions(codes)]
    # Split on literal statements, not code strings. One native command can
    # produce several GUI atoms. Nothing here executes a teacher program.
    batches, chunk, count = [], [], 0
    for node in nodes:
        if not isinstance(node, ast.Import):
            if count == LIMITS["max_actions_per_burst"]:
                batches.append(from_mas_actions(chunk))
                chunk, count = [], 0
            count += 1
        chunk.append(ast.unparse(node))
    batches.append(from_mas_actions(chunk))
    return batches


def compile_teacher(base, row, codes, response, done, receipt):
    """Read literal teacher actions. Only the frozen student executor compiles guest programs."""
    from scripts.stage7a_native_mas_to_v2_export import recorded_tool
    from stateguard.dagger.actions import from_mas_actions
    from stateguard.probes.stage6b_protocol import GUI
    from stateguard.probes import stage7av4_protocol as api
    from stateguard.probes import stage6b_adapter as paired

    training_task(row)
    receipt.update(proposed=0, compiled=0, raw_proposed=0, raw_compiled=0,
                   teacher_burst_truncated_decisions=0)
    if done or codes == ["DONE"]:
        receipt.update(reason="terminal")
        return dict(mode="FINISH", actions=[])
    if codes in (["WAIT"], ["FAIL"]):
        receipt.update(reason="native_control")
        return from_mas_actions(codes)
    receipt.update(proposed=len(codes or []), raw_proposed=len(codes or []), reason="unrepresentable_teacher_action")
    tool = recorded_tool(response)
    if tool is not None:
        check(len(codes) == 1 and codes[0] not in ("WAIT", "FAIL", "DONE", "IMPOSSIBLE"),
              "Mixed or missing native tool dispatch")
        batches = [dict(mode="ACT", actions=[tool])]
    else:
        batches = gui_batches(codes, receipt)
        check(all(b["mode"] == "ACT" and b["actions"] and all(a["op"] in GUI for a in b["actions"])
                  for b in batches), "Only pure GUI bursts may be shortened")
    tid, domain = row["task_id"], row["domain"]
    with api.binding(base, domain, tid) as (_, offered):
        schema = paired.schemas(base.schema, "B", domain, offered)

        def validate(value, text):
            return (*paired.classify(base, "B", value, schema, domain, tid),
                    paired.proposed_tools(dict(proposed_tools=[]), text, schema))

        checked = []
        for decision in batches:
            content = json.dumps(dict(thought="Perform the selected action.", **decision), allow_nan=False)
            accepted, diagnostic = api.classify_choice(dict(message=dict(content=content), finish_reason="stop"), validate)
            if not diagnostic["valid_schema"]:
                receipt["reason"] = diagnostic["reason"]
                raise ValueError("Rejected teacher action: " + diagnostic["reason"])
            target = json.loads(accepted)
            check(target["mode"] == "ACT" and 1 <= len(target["actions"]) == len(decision["actions"]) <= 5,
                  "Teacher action count changed during validation")
            checked.extend(target["actions"])
        check(len(checked) == receipt["raw_proposed"], "Lost native operations")
        limit = LIMITS["max_actions_per_burst"]
        truncated = len(checked) > limit
        if truncated:
            check(tool is None and all(a["op"] in GUI for a in checked), "Cannot truncate tool calls")
        # An overlong proposal would have failed the unmodified V2 validator
        # as a whole. Only the selected prefix becomes a takeover label.
        actions = checked[:limit]
        receipt.update(proposed=len(actions), compiled=len(actions), reason=None,
                       raw_compiled=0 if truncated else len(checked),
                       teacher_burst_truncated_decisions=int(truncated))
        return dict(mode="ACT", actions=actions)


def teacher_label(fn, base):
    # Reuse native snapshot-only predict, meter, ledger, actor-image checks,
    # task-level DONE handling and perceiver frame attestations.
    return specialize(fn, [
        ("row = snapshot.data()", "row = snapshot.data()\n    _check_teacher(self, row)"),
        ("track = self.perceiver_enabled and self.gui_only", "track = self.perceiver_enabled"),
        ("action = from_mas_actions(['DONE'] if done else codes)",
         "action = _compile(_base, row, codes, response, done, raw.setdefault('action_compilation', {}))"),
        ("raw['label'] = label.to_dict()",
         "label.query_cost['action_compilation'] = raw.get('action_compilation')\n    raw['label'] = label.to_dict()"),
    ], _check_teacher=check_teacher, _compile=compile_teacher, _base=base)


def check_teacher(backend, row):
    training_task(row)
    check(backend.config_summary == TEACHER, "Unregistered teacher settings")


@contextmanager
def mixed_policy(StructAgent, *, rejection_sink=None, keyboard_sink=None, source_sink=None, **kwargs):
    """Keep natural tool menus and GUI keyboard support. No live VM for the teacher."""
    from integrations.structagent.gui_keyboard import gui_keyboard_overlay, source_evidence
    from mm_agents.structagent.core.actor import decomposer_actor as actor
    from mm_agents.structagent.core.actor import action_compile as compiler
    from stage4_collect_guard import LAST_TEACHER_HTTP

    if source_sink:
        source_sink(dict(source_evidence(actor, compiler), gui_only=False, extract_info=False,
                         teacher_actor_guidance_sha256=sha256(actor_guidance().encode()).hexdigest()))
    allowed = actor._ALLOWED_ACTIONS - {"extract_info"}
    with (patch.object(StructAgent, "_activate_app_for_domain", lambda self, env, domain: None),
          patch.object(actor, "_ALLOWED_ACTIONS", allowed),
          teacher_actor_prompt(actor),
          gui_keyboard_overlay(actor, compiler, receipt_sink=keyboard_sink, get_call_id=LAST_TEACHER_HTTP.get)):
        original = StructAgent._pa_parse_actor_response

        def parse(agent, response, *args, **kw):
            section = response.rsplit("Action:", 1)[-1]
            if re.search(r"(?m)^\s*extract_info\s*\(", section):
                if rejection_sink:
                    rejection_sink(["extract_info"])
                raise ValueError("extract_info is unavailable to the snapshot teacher")
            return original(agent, response, *args, **kw)

        with patch.object(StructAgent, "_pa_parse_actor_response", parse):
            yield


@contextmanager
def teacher_worker(base):
    """The caller still encloses every native SDK request in the original transport meter."""
    import stage4_collect_guard as guard
    from integrations.structagent.dagger import FusionTeacherBackend

    with (patch.object(guard, "gui_policy", mixed_policy),
          patch.object(FusionTeacherBackend, "label", teacher_label(FusionTeacherBackend.label, base))):
        yield


def admissible(snapshot, label, remaining):
    """A DONE can terminate collection. It is never a successful target without a native full score."""
    from stateguard.dagger import collector
    from stateguard.dagger.contracts import canonical

    if label is None or label.status != "expert_labeled":
        return False, "no_usable_teacher_target"
    frame = snapshot.data()["observation"]["image_sha256"]
    if (label.snapshot_id != snapshot.id or label.uses_additional_observation
            or label.alignment != "supported_by_student_input" or frame not in label.evidence_refs
            or not set(label.evidence_refs) <= snapshot.evidence_refs()):
        return False, "unbound_teacher_evidence"
    if label.recovery_wait:
        return False, "recovery_wait_excluded"
    try:
        target = collector.parse_action(canonical(label.action))
    except Exception as exc:
        return False, "invalid_teacher_action:" + type(exc).__name__
    if target != label.action:
        return False, "teacher_action_changed"
    if target["mode"] == "FINISH":
        return True, None
    if target["mode"] != "ACT":
        return False, "non_action_teacher_control"
    if not 1 <= len(target["actions"]) <= min(5, remaining):
        return False, "insufficient_budget_for_entire_burst"
    return True, None


def prepare(base, journal, event, decision_id, snapshot, action, index, observation, history, memory, alert):
    from PIL import Image
    from scripts.stage7av2_bound_capture import FINAL, _append, public_description
    from stateguard.dagger.contracts import Snapshot, canonical
    from stateguard.dagger.geometry import boxes_path

    observed = time.monotonic_ns()
    observation.verify()
    data = snapshot.data()
    if index:
        data.update(observation=vars(observation), actual_history=history,
                    student_memory=memory, progress_alert=alert)
        snapshot = Snapshot(canonical(data))
        data = snapshot.data()
    check(data["split"] == "train" and data["observation"] == vars(observation)
          and data["actual_history"] == history and data["student_memory"] == memory,
          "Stale pre-action snapshot")
    with Image.open(observation.image) as image:
        check(image.format == "PNG" and image.size == (1920, 1080), "Not a raw native frame")
        image.verify()
    geometry = boxes_path(observation.image)
    status, _, rows = base.visible_boxes(data["observation"])
    check(status == "observed", "No same-frame AT-SPI geometry")
    terminal = event == "FINISH"
    description, source = ((FINAL, "terminal") if terminal else
                           public_description(None, action, observation.controls))
    row = dict(event=event, decision_id=decision_id, decision=int(decision_id.rsplit(":", 1)[1]),
               operation_index=index, snapshot_id=snapshot.id, snapshot=data,
               frame_phase="terminal" if terminal else "pre_action",
               geometry_sha256=sha256(geometry.read_bytes()).hexdigest(), control_rows=rows,
               observed_ns=observed, decision_dispatched_ns=time.monotonic_ns(),
               compiled_decision=action, captured_intent=description, intent_source=source)
    _append(journal.directory / "bound_capture_journal.jsonl", dict(stage="prepared", **row))
    return row


def commit(journal, row, execution=None):
    from scripts.stage7av2_bound_capture import _append

    execution = execution or {}
    outcome = (execution.get("receipt", {}).get("probe_tool") or {}).get("outcome")
    _append(journal.directory / "bound_capture_rows.jsonl",
            dict(row, returned_ns=time.monotonic_ns(), outcome=outcome,
                 progress_source=execution.get("progress_source", "none")))


def online_run(fn, base):
    # All original counters, native verdicts, deadlines, detector updates,
    # student-only burst guards and failure receipts remain in the frozen loop.
    return specialize(fn, [
        ("started = time.monotonic()", "_training_task(task)\n    started = time.monotonic()"),
        ("accepted, rejected = usable_label(snapshot, label)",
         "accepted, rejected = _admit(snapshot, label, self.limits.environment_attempts - event)"),
        ("record = dict(schema_version='dagger_v1'",
         "if accepted and label.action['mode'] == 'FINISH':\n"
         "                behavior, executed_by, takeover_reason = label.action, 'teacher_takeover', 'teacher_done'\n"
         "            record = dict(schema_version='dagger_v1'"),
        ("result = scored(self.env.finish())",
         "if takeover_reason == 'teacher_done':\n"
         "                            bound = _prepare(_base, self.journal, 'FINISH', decision_id, snapshot, behavior, 0, "
         "observation, history, memory, alert)\n"
         "                        result = scored(self.env.finish())\n"
         "                        if takeover_reason == 'teacher_done':\n"
         "                            _commit(self.journal, bound)"),
        ("self.journal.append('takeover_dispatches.jsonl', dispatch)",
         "bound = _prepare(_base, self.journal, event, decision_id, snapshot, one, operation_index, "
         "observation, history, memory, alert)\n"
         "                        self.journal.append('takeover_dispatches.jsonl', dispatch)"),
        ("execution = dict(event=event, operation_index=operation_index,",
         "execution = dict(event=event, before_sequence=observation.sequence, operation_index=operation_index,"),
        ("self.journal.append('transitions.jsonl', execution)",
         "self.journal.append('transitions.jsonl', execution)\n"
         "                        if executed_by == 'teacher_takeover':\n"
         "                            _commit(self.journal, bound, execution)"),
        ("if remaining and alert:", "if executed_by == 'student' and remaining and alert:"),
        ("if bounded_burst and remaining and consecutive_no_effect",
         "if executed_by == 'student' and bounded_burst and remaining and consecutive_no_effect"),
        ("parse_action(json.dumps(proposal['decision']))", "_collector.parse_action(json.dumps(proposal['decision']))"),
        ("window.append(event, action_code(one),", "window.append(event, _collector.action_code(one),"),
    ], _training_task=training_task, _admit=admissible, _prepare=prepare, _commit=commit, _base=base,
       _collector=inspect.getmodule(fn))


@contextmanager
def collection(base, gui):
    """Install only around one authorized training episode, outside gui.episode."""
    from stateguard.dagger import collector, live

    collect = specialize(live.LiveRuntime.collect, [
        ("dict(gui_only=True,cache_ledger=True,perceiver_enabled=True)",
         "dict(gui_only=False,cache_ledger=True,perceiver_enabled=True)"),
        ("online GUI-only training", "online mixed-tool training"),
    ])
    run = online_run(collector.Collector.run, base)
    with (patch.object(gui, "runtime_config", lambda c: runtime_config(gui, c)),
          patch.object(live.LiveRuntime, "collect", collect), patch.object(collector.Collector, "run", run)):
        yield
