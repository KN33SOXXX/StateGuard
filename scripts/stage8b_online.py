"""Training-only full-suffix OEC. No changes to the frozen B-Struct-v2 student.

One registered task per process. The 7B transport and collector remain the sole
owners of model dispatch, desktop actions, scoring, and causal frame capture.
"""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager, nullcontext
from functools import partial
from hashlib import sha256
import json
import re
from unittest.mock import patch

if __package__:
    from . import stage7b_online as prior
else:  # The desktop worker loads the vendored namespace before the repo.
    import stage7b_online as prior


check = prior.check
TEACHER, ACTIVE, CALIBRATION = prior.TEACHER, prior.ACTIVE, prior.CALIBRATION
PROTOCOL = "c4449436c9dc99a17110d72769f4215bef75bf59"
LIMITS = dict(prior.LIMITS, decisions=25, environment_attempts=30, teacher_queries=25, takeover_events=25)
PILOT = 220
TOTAL = 2600
TRACK_B = TOTAL
TASK_MAX = TOTAL
V2_TOTAL = 1800
V2_TASKS_SHA = "8ee0a95ee8f032b1f25c0ea7824de692b801babbe2fd8b54420097ed1b2a52d9"
NON_OFFICE = frozenset(("os", "chrome", "vs_code", "vlc", "multi_apps", "thunderbird"))
TRAP_TITLE = "Failure Traps"
CLI_RULE = (
    "[OEC_CLI_RULE] cli_run only if offered, with literal local task paths. Use pwd/cd/ls/find, "
    "mkdir/cp/mv, file/cat/wc/sort/uniq/head/tail, restricted grep/sed/awk, pdfinfo/pdftotext, "
    "code/vlc/gimp for a document, or fixed xargs -0 wc and Python line counts.\n"
    "[OEC_CLI_RULE] Chain only with | or &&. For anything else (arbitrary scripts, Office conversion, "
    "settings, network or redirection), use visible GUI atoms directly. Never type commands in a terminal."
)
CORRECTION = "That proposal was not executed. Do not repeat it. Choose a different valid action or use GUI atoms."
OPS = frozenset(("click", "doubleClick", "rightClick", "moveTo", "dragTo", "hotkey", "press",
                 "write", "scroll", "wait", "open_app", "cli_run", "edit_json", "office_tool"))


def keyed(task):
    return task.get("task_id") or task.get("id")


def check_task(task, registered):
    check(registered["split"] == "train" and registered["domain"] in NON_OFFICE
          and "gimp" not in registered.get("related_apps", []) and
          keyed(task) == keyed(registered) and all(task[k] == registered[k]
          for k in ("split", "instruction", "domain")), "Unregistered OEC task")


def enrollment(plan, universe, extension, heldout, *, v2=False):
    ids = plan["task_ids"]
    batches = plan["batches"]
    check(ids == sum(batches, []) and 4 <= len(ids) <= 25 and len(set(ids)) == len(ids)
          and len(batches[0]) == 4, "OEC pilot/batch membership")
    check(universe.keys() >= set(ids) and not set(universe).intersection(heldout)
          and [universe[t] for t in ids] == plan["tasks"], "Foreign or edited task")
    for t in ids:
        check_task(universe[t], universe[t])
    if v2:
        # Only the order changes. Bind the exact set from 8B's original oec_25.
        digest = sha256(("\n".join(sorted(ids)) + "\n").encode()).hexdigest()
        domains = [universe[t]["domain"] for t in ids]
        pilot = set(domains[:4])
        check(digest == V2_TASKS_SHA and list(map(len, batches)) == [4, 10, 11]
              and len(set(ids).intersection(extension)) == 4 and
              Counter(domains) == dict(multi_apps=17, os=4, vs_code=2, thunderbird=1, vlc=1)
              and {"multi_apps", "os", "vs_code"} <= pilot and pilot & {"thunderbird", "vlc"},
              "OEC v2 frozen cohort or pilot differs")
    else:
        check(set(batches[0]) <= set(extension) and all(1 <= len(x) <= 10 for x in batches[1:]),
              "OEC pilot/batch membership")
    return ids


def failure_traps(attempts):
    """Teacher-only SGCD failure hints (Fan et al., 2606.18890 §4, Appendix D).

    Require exact *within-attempt* repeats before aggregating by operation.
    Historical coordinates are stale after a new prefix. A final operation
    alone does not establish the reason that an earlier trajectory failed.
    """
    repeated, last, failed = Counter(), Counter(), False
    for score, actions in attempts:
        if type(score) not in (int, float) or score != 0:
            continue
        failed = True
        previous = tail = None
        for atom in actions:
            op = atom.get("op")
            if op not in OPS:
                previous = None
                continue
            if atom == previous:
                repeated[op] += 1
            previous, tail = atom, op
        if tail:
            last[tail] += 1
    hints = []
    for op, n in repeated.most_common(3):
        advice = ("Locate the target in the current view before retrying." if op in
                  {"click", "doubleClick", "rightClick", "moveTo", "dragTo"}
                  else "Check for a visible effect before repeating the operation.")
        hints.append(f"An earlier path repeated {op} ({n} extra). {advice}")
    tail = next((op for op, _ in last.most_common() if op not in repeated), None)
    if tail:
        hints.append(f"A prior attempt ended after {tail}. Verify the requested result before stopping.")
    if failed and not hints:
        hints.append("A prior attempt ended without a confirmed action. Verify visible changes before stopping.")
    return hints[:3]


def private_block(traps):
    check(len(traps) <= 3 and all(isinstance(t, str) and len(t.splitlines()) == 1 and 0 < len(t) <= 150
                                  for t in traps), "Invalid SGCD hints")
    return "\n\n" + TRAP_TITLE + " (private planning only)\n" + "\n".join(traps) if traps else ""


def no_leaks(data, traps):
    text = json.dumps(data, ensure_ascii=False, sort_keys=True).casefold()
    forbidden = (TRAP_TITLE, *traps, "OEC_CLI_RULE", "OEC_REJECTION", CORRECTION)
    check(all(k.casefold() not in text for k in forbidden), "Private teacher guidance in public input or target")


class TeacherFeedback:
    """One instance per teacher worker, outside the public snapshot and ledger.

    The native burst controller can skip planning. The next actor sees a rejection
    immediately. Retain its code for the first actual planner call too, replacing
    it if there is a more recent rejection. Retries in one frame see the same note.
    """
    def __init__(self, record):
        self.record = record
        self.pending = {"planner": None, "actor": None}
        self.seen = set()

    def prompt(self, role, snapshot_id):
        self.seen.add(role)
        note = CLI_RULE
        source, reason = self.pending[role] or (None, None)
        if reason:
            check(source != snapshot_id, "Reused rejected teacher snapshot")
            note += f"\n[OEC_REJECTION] {reason}. {CORRECTION}"
        self.record(dict(snapshot_id=snapshot_id, role=role, feedback_from=source, reason=reason,
                         guidance_sha256=sha256(note.encode()).hexdigest()))
        return note

    def finish(self, snapshot_id, receipt):
        for role in self.seen:
            self.pending[role] = None
        self.seen.clear()
        # Only feedback from the frozen compiler. Never copy native responses,
        # paths, commands, runtime errors or private exception descriptions.
        if not receipt or receipt.get("compiled") or receipt.get("reason") in (None, "native_control", "terminal"):
            return
        reason = receipt["reason"]
        if not isinstance(reason, str) or not re.fullmatch(r"[a-z][a-z0-9_]{1,63}", reason):
            reason = "invalid_teacher_proposal"
        self.pending = dict.fromkeys(self.pending, (snapshot_id, reason))


@contextmanager
def compiler_guidance(agent_type, actor, feedback, active):
    """Inject after native prompt assembly, bypassing the cached task instruction."""
    planner = agent_type._planner_call_retry_parse
    decompose = actor._call_decomposer

    def augment(role, system):
        snap = active()
        check(snap is not None and isinstance(system, str), "Unbound teacher prompt")
        return system + "\n\n" + feedback.prompt(role, snap.id)

    def plan(agent, messages, *args, **kwargs):
        check(messages and messages[0].get("role") == "system", "Unexpected planner envelope")
        first = dict(messages[0], content=augment("planner", messages[0]["content"]))
        return planner(agent, [first, *messages[1:]], *args, **kwargs)

    def act(*args, **kwargs):
        kwargs["system_prompt"] = augment("actor", kwargs.get("system_prompt"))
        return decompose(*args, **kwargs)

    with (patch.object(agent_type, "_planner_call_retry_parse", plan),
          patch.object(actor, "_call_decomposer", act)):
        yield


@contextmanager
def planner_only(agent_type, traps, receipt):
    """Keep privileged hints out of the actor, task, ledger and student inputs."""
    planner = agent_type._pa_call_planner
    block = private_block(traps)

    def invoke(agent, instruction, *args, **kwargs):
        if block:
            receipt()
        state = getattr(agent, "_oec_state", "")
        history = ("\nLatest confirmed actions, superseding any predictions: " + state if state else "")
        return planner(agent, instruction + history + block, *args, **kwargs)

    with patch.object(agent_type, "_pa_call_planner", invoke):
        yield


def specialize_after(builder, changes, **extra):
    """Append checked substitutions before compiling the pinned 7B specialization."""
    def adapt(fn, previous, **bindings):
        return prior.specialize(fn, [*previous, *changes], **dict(bindings, **extra))
    return prior.specialize(builder, [], specialize=adapt)


def persistent_teacher(fn, base, registered, traps):
    # A 7B label normally resets the MAS plan every call. Keep a single
    # task-scoped planner, verifier and ledger so step>0 and native DONE work.
    start = """LabelAgent = self._make_label_agent(StructAgent, hashes)
            agent = LabelAgent(model='vllm_qwen35-vl', verifier_model='vllm_qwen35-27b',
                max_tokens=1500, temperature=0, top_p=.9, enable_done_auditor=True,
                done_auditor_model='vllm_qwen35-27b', done_auditor_max_per_task=3,
                enable_stuck_diagnosis_injection=True)
            agent.reset(logging.getLogger('dagger_teacher'))"""
    # inspect.getsource is dedented by prior.specialize.
    start = start.replace("\n    ", "\n")
    init = "if not hasattr(self, '_oec_agent'):\n            " + start.replace("\n", "\n    ")
    init += """
            self._oec_agent = (cache_identity, agent, hashes)
        else:
            identity, agent, hashes = self._oec_agent
            _require(identity == cache_identity, 'Cross-episode teacher reuse')
            hashes.clear()
            agent._dagger_terminal_proposal = None"""
    changes = [
        ("hashes = []", "hashes = []\n    cache_identity = (row['task_id'], row['scope']['episode_id'])"),
        (start, init),
        ("_check_teacher(self, row)", "_check_teacher(self, row)\n    _clean(row, _traps)"),
        ("if self.gui_only:\n            instruction += GUI_ONLY_PLANNER_NOTICE",
         "if self.gui_only:\n            instruction += GUI_ONLY_PLANNER_NOTICE\n"
         "        agent._oec_state = canonical(row['actual_history'][-5:])"),
        ("raw['label'] = label.to_dict()", "raw['label'] = label.to_dict()\n    _clean(label.action, _traps)"),
    ]

    def verify(backend, row):
        check_task(row, registered)
        check(backend.config_summary == TEACHER, "Teacher mode changed")

    compile_mixed = prior.specialize(prior.compile_teacher, [], training_task=lambda row: check_task(row, registered))
    return specialize_after(prior.teacher_label, changes, _check_teacher=verify, _require=check,
                            _compile=compile_mixed, _clean=no_leaks, _traps=traps)(fn, base)


@contextmanager
def teacher_worker(base, task, traps, directory, *, v2=False):
    import stage4_collect_guard as guard
    from integrations.structagent.dagger import FusionTeacherBackend
    from scripts.stage7av2_bound_capture import _append
    feedback = TeacherFeedback(lambda row: _append(directory / "teacher_prompt_receipts.jsonl", row))

    def injected():
        active = guard.SNAPSHOT.get()
        check(active is not None, "Unexpected planner invocation")
        _append(directory / "sgcd_injections.jsonl", dict(snapshot_id=active.id, lines=len(traps),
                sha256=sha256(private_block(traps).encode()).hexdigest()))

    @contextmanager
    def mixed(agent_type, **kwargs):
        guidance = nullcontext()
        if v2:
            from mm_agents.structagent.core.actor import decomposer_actor as actor
            guidance = compiler_guidance(agent_type, actor, feedback, guard.SNAPSHOT.get)
        with prior.mixed_policy(agent_type, **kwargs), planner_only(agent_type, traps, injected), guidance:
            yield

    predict = persistent_teacher(FusionTeacherBackend.label, base, task, traps)

    def label(backend, snapshot):
        answer = predict(backend, snapshot)
        if v2:
            feedback.finish(snapshot.id, answer.query_cost.get("action_compilation"))
        return answer

    with patch.object(guard, "gui_policy", mixed), patch.object(FusionTeacherBackend, "label", label):
        yield


def route(index, suffix, alert, *, v2=False):
    """Use step 8 for v2 exploration, retaining the original 8B step 6 for replay."""
    if suffix:
        return True, None, None
    if alert and alert.get("trigger_source") in ("model", "model+rule"):
        return True, "modernbert", alert
    if index >= (7 if v2 else 5):
        return True, "explore", None
    return False, None, alert


def quota(cap, events, actions):
    return type(cap) is int and cap == events == LIMITS["decisions"] and actions == 0


def query_at(suffix, remaining, trigger):
    reason = "student_prefix" if not suffix else (trigger or "full_suffix") if remaining else "teacher_quota"
    return dict(queried=suffix and remaining > 0, probability=int(suffix and remaining > 0), reason=reason)


def online_run(fn, base, registered, traps, directory, *, v2=False):
    """Lock the controller before any shadow proposal. A rejected teacher
    proposal produces a fresh observation, never a fallback student action.
    """
    def record(did, snap, control, trigger):
        from scripts.stage7av2_bound_capture import _append
        data = snap.data()
        no_leaks(data, traps)
        _append(directory / "oec.jsonl", dict(decision_id=did, snapshot_id=snap.id,
                controller="teacher" if control else "student", trigger=trigger,
                alert=data["progress_alert"], shadow_only=bool(trigger),
                sgcd_sha256=sha256(private_block(traps).encode()).hexdigest() if traps else None))

    def prepare(base, journal, event, decision_id, snapshot, action, index, obs, history, memory, alert):
        no_leaks([snapshot.data(), vars(obs), action, history, memory], traps)
        # A model alert belongs to the first bound frame only, never to a
        # later atom in the same burst. Index zero uses the original snapshot.
        return prior.prepare(base, journal, event, decision_id, snapshot, action, index, obs, history, memory, None)

    student = """cost['student_calls'] += 1
            begin = time.monotonic()
            try:
                proposal = self.student.generate(snapshot)
                if proposal.get('valid_schema'):
                    proposal['decision'] = _collector.parse_action(json.dumps(proposal['decision']))
            except Exception as exc:
                proposal = dict(valid_schema=False, decision=None, schema_error=repr(exc))
            cost['student_seconds'] += time.monotonic() - begin
            usage = proposal.get('usage')
            if usage is None:
                cost['student_usage_unknown'] += 1
            else:
                cost['prompt_tokens_known'] += usage['prompt_tokens']
                cost['completion_tokens_known'] += usage['completion_tokens']
            self.journal.append('student_calls.jsonl', dict(decision_id=decision_id, response=proposal))"""
    guarded = ("if not suffix or trigger:\n                " + student.replace("\n", "\n    ") +
               "\n                if trigger: proposal['shadow_only'] = True"
               "\n            else:\n                proposal = dict(valid_schema=False, decision=None, shadow_skipped=True)")
    changes = [
        ("records = []", "records = []\n    suffix = False"),
        ("snapshot = Snapshot.build(", "suffix, trigger, alert = _route(decision_index, suffix, alert)\n"
         "            snapshot = Snapshot.build("),
        (student, "_record(decision_id, snapshot, suffix, trigger)\n            " + guarded),
        ("query = self.query.choose(snapshot, proposal, remaining, **depth)",
         "query = _query(suffix, remaining, trigger)"),
        ("behavior = proposal.get('decision') if proposal.get('valid_schema') else None",
         "behavior = proposal.get('decision') if not suffix and proposal.get('valid_schema') else None"),
        ("result['status'] = 'budget_stop'", """result['status'] = 'budget_stop'
                if suffix:
                    record.update(takeover_reason=None, stratum='teacher_after_deadline')
                    record['training'].update(accepted=False, rejection_reason='deadline')"""),
        ("elif behavior is None:", """elif suffix and behavior is None:
                record['stratum'] = 'teacher_no_dispatch'
                if not query['queried'] or query.get('error') or rejected == 'insufficient_budget_for_entire_burst':
                    terminal = True
                else:
                    next_obs = fresh_after({})
                    if next_obs is None:
                        result['status'], terminal = 'observation_failure', True
                    else:
                        observation = next_obs
                        record['public_probe_ref'] = observation.image_sha256
            elif behavior is None:"""),
        ("stratum='stagnation' if alert else ('normal' if proposal.get('valid_schema') else 'parse_error')",
         "stratum='stagnation' if alert else ('normal' if suffix or proposal.get('valid_schema') else 'parse_error'), "
         "oec_trigger=trigger, oec_suffix=suffix"),
    ]
    return specialize_after(prior.online_run, changes, _route=partial(route, v2=v2), _record=record, _query=query_at,
                            _prepare=prepare, _training_task=lambda t: check_task(t, registered))(fn, base)


def runtime_config(gui, c, *, v2=False):
    prefix = 7 if v2 else 5
    changes = [
        ("max_takeover_decisions_per_episode=6,\n                   score_training_at_end",
         "max_takeover_decisions_per_episode=25,\n                   score_training_at_end"),
        ("max_takeover_decisions_per_episode=6, verified_progress_version=2",
         "max_takeover_decisions_per_episode=25, verified_progress_version=2"),
        ("early_step_query_cap=3, limits=LIMITS", f"early_step_query_cap={prefix}, limits=LIMITS"),
        ("early_step_query_cap=3, score_training_at_end=True", f"early_step_query_cap={prefix}, score_training_at_end=True"),
        ("teacher_http_per_task=55, teacher_http_total=2400, teacher_queries_total=324",
         "teacher_http_per_task=_task_cap, teacher_http_total=_cap, teacher_queries_total=25*len(c['task_ids'])"),
    ]
    check(c["capture_bound_observations"] is True and c["frozen_protocol_commit"] == PROTOCOL, "Wrong OEC mode")
    return prior.specialize(prior.runtime_config, changes, LIMITS=LIMITS,
                            _task_cap=V2_TOTAL if v2 else TASK_MAX, _cap=V2_TOTAL if v2 else TRACK_B)(gui, c)


def budgets(batches, logical, physical, dispatched, *, v2=False):
    tasks = set(sum(batches, []))
    cap = V2_TOTAL if v2 else TRACK_B
    if v2:
        attempts = {t: set() for t in tasks}
        for row in (*logical, *physical):
            check(row["task_id"] in tasks and row["attempt_id"], "Unbound OEC attempt")
            attempts[row["task_id"]].add(row["attempt_id"])
        check(all(len(a) <= 2 for a in attempts.values()), "OEC retry limit exceeded")
    for rows, maximum, per_task in ((logical, len(tasks)*25, 25), (physical, cap, cap if v2 else TASK_MAX)):
        counts = Counter(x["task_id"] for x in rows)
        check(counts.keys() <= tasks and len(rows) <= maximum and max(counts.values(), default=0) <= per_task
              and len({x["call_id"] for x in rows}) == len(rows), "Teacher quota or duplicate reservation")
    def event(x):
        return x["call_id"], x["task_id"], x["attempt_id"], x["snapshot_id"]
    check(Counter(map(event, physical)) == Counter(map(event, dispatched)), "Unmatched teacher HTTP")
    pilot = sum(x["task_id"] in batches[0] for x in physical)
    check(pilot <= PILOT, "Pilot HTTP overrun")
    return dict(logical_queries=len(logical), teacher_http_reserved=len(physical),
                teacher_http_calls=len(dispatched), pilot_reserved=pilot)


@contextmanager
def collection(base, gui, registered, traps, directory, *, v2=False):
    from stateguard.dagger import collector, live

    collect = prior.specialize(live.LiveRuntime.collect, [
        ("dict(gui_only=True,cache_ledger=True,perceiver_enabled=True)",
         "dict(gui_only=False,cache_ledger=True,perceiver_enabled=True)"),
        ("online GUI-only training", "online mixed-tool OEC training"),
    ], decision_quota_matches=quota)
    run = online_run(collector.Collector.run, base, registered, traps, directory, v2=v2)
    with (patch.object(gui, "runtime_config", lambda c: runtime_config(gui, c, v2=v2)),
          patch.object(live.LiveRuntime, "collect", collect),
          patch.object(collector, "decision_quota_matches", quota),
          patch.object(collector.Collector, "run", run)):
        yield
