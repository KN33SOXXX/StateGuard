"""Training-only full-suffix OEC. No changes to the frozen B-Struct-v2 student.

One registered task per process. The 7B transport and collector remain the sole
owners of model dispatch, desktop actions, scoring, and causal frame capture.
"""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from hashlib import sha256
import json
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
NON_OFFICE = frozenset(("os", "chrome", "vs_code", "vlc", "multi_apps", "thunderbird"))
TRAP_TITLE = "Failure Traps"
OPS = frozenset(("click", "doubleClick", "rightClick", "moveTo", "dragTo", "hotkey", "press",
                 "write", "scroll", "wait", "open_app", "cli_run", "edit_json", "office_tool"))


def keyed(task):
    return task.get("task_id") or task.get("id")


def check_task(task, registered):
    check(registered["split"] == "train" and registered["domain"] in NON_OFFICE
          and "gimp" not in registered.get("related_apps", []) and
          keyed(task) == keyed(registered) and all(task[k] == registered[k]
          for k in ("split", "instruction", "domain")), "Unregistered OEC task")


def enrollment(plan, universe, extension, heldout):
    ids = plan["task_ids"]
    batches = plan["batches"]
    check(ids == sum(batches, []) and 4 <= len(ids) <= 25 and len(set(ids)) == len(ids)
          and len(batches[0]) == 4 and set(batches[0]) <= set(extension)
          and all(1 <= len(x) <= 10 for x in batches[1:]), "OEC pilot/batch membership")
    check(universe.keys() >= set(ids) and not set(universe).intersection(heldout)
          and [universe[t] for t in ids] == plan["tasks"], "Foreign or edited task")
    for t in ids:
        check_task(universe[t], universe[t])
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
    check(all(k.casefold() not in text for k in (TRAP_TITLE, *traps)), "SGCD in public input or target")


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
def teacher_worker(base, task, traps, directory):
    import stage4_collect_guard as guard
    from integrations.structagent.dagger import FusionTeacherBackend
    from scripts.stage7av2_bound_capture import _append

    def injected():
        active = guard.SNAPSHOT.get()
        check(active is not None, "Unexpected planner invocation")
        _append(directory / "sgcd_injections.jsonl", dict(snapshot_id=active.id, lines=len(traps),
                sha256=sha256(private_block(traps).encode()).hexdigest()))

    @contextmanager
    def mixed(agent_type, **kwargs):
        with prior.mixed_policy(agent_type, **kwargs), planner_only(agent_type, traps, injected):
            yield

    label = persistent_teacher(FusionTeacherBackend.label, base, task, traps)
    with patch.object(guard, "gui_policy", mixed), patch.object(FusionTeacherBackend, "label", label):
        yield


def route(index, suffix, alert):
    """One-based step six is the exploration handoff. Never invent model alerts."""
    if suffix:
        return True, None, None
    if alert and alert.get("trigger_source") in ("model", "model+rule"):
        return True, "modernbert", alert
    if index >= 5:
        return True, "explore", None
    return False, None, alert


def quota(cap, events, actions):
    return type(cap) is int and cap == events == LIMITS["decisions"] and actions == 0


def query_at(suffix, remaining, trigger):
    reason = "student_prefix" if not suffix else (trigger or "full_suffix") if remaining else "teacher_quota"
    return dict(queried=suffix and remaining > 0, probability=int(suffix and remaining > 0), reason=reason)


def online_run(fn, base, registered, traps, directory):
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
    return specialize_after(prior.online_run, changes, _route=route, _record=record, _query=query_at,
                            _prepare=prepare, _training_task=lambda t: check_task(t, registered))(fn, base)


def runtime_config(gui, c):
    changes = [
        ("max_takeover_decisions_per_episode=6,\n                   score_training_at_end",
         "max_takeover_decisions_per_episode=25,\n                   score_training_at_end"),
        ("max_takeover_decisions_per_episode=6, verified_progress_version=2",
         "max_takeover_decisions_per_episode=25, verified_progress_version=2"),
        ("early_step_query_cap=3, limits=LIMITS", "early_step_query_cap=5, limits=LIMITS"),
        ("early_step_query_cap=3, score_training_at_end=True", "early_step_query_cap=5, score_training_at_end=True"),
        ("teacher_http_per_task=55, teacher_http_total=2400, teacher_queries_total=324",
         "teacher_http_per_task=_task_cap, teacher_http_total=_cap, teacher_queries_total=25*len(c['task_ids'])"),
    ]
    check(c["capture_bound_observations"] is True and c["frozen_protocol_commit"] == PROTOCOL, "Wrong OEC mode")
    return prior.specialize(prior.runtime_config, changes, LIMITS=LIMITS, _task_cap=TASK_MAX, _cap=TRACK_B)(gui, c)


def budgets(batches, logical, physical, dispatched):
    tasks = set(sum(batches, []))
    for rows, maximum, per_task in ((logical, len(tasks)*25, 25), (physical, TRACK_B, TASK_MAX)):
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
def collection(base, gui, registered, traps, directory):
    from stateguard.dagger import collector, live

    collect = prior.specialize(live.LiveRuntime.collect, [
        ("dict(gui_only=True,cache_ledger=True,perceiver_enabled=True)",
         "dict(gui_only=False,cache_ledger=True,perceiver_enabled=True)"),
        ("online GUI-only training", "online mixed-tool OEC training"),
    ], decision_quota_matches=quota)
    run = online_run(collector.Collector.run, base, registered, traps, directory)
    with (patch.object(gui, "runtime_config", lambda c: runtime_config(gui, c)),
          patch.object(live.LiveRuntime, "collect", collect),
          patch.object(collector, "decision_quota_matches", quota),
          patch.object(collector.Collector, "run", run)):
        yield
