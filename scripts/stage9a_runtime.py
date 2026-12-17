"""Opt-in route policy for an isolated CPU episode. Never installed by baseline runners."""
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch
import inspect
import json
import sys
import time

from stage7b_online import specialize
from stage9a_controller import RouteController, ACTIVE, PERIODIC
from stage9a_meter import Meter


def check(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def resample_body(body, tuning):
    if not tuning:
        return body
    suffix, t, p, seed = tuning
    check((t, p) == (.4, .95) and type(seed) is int and seed > 0, "Invalid escape sampling")
    check(suffix.startswith("\n[ACTIVE_ESCAPE]") and body["messages"][-1]["role"] == "user",
          "No registered resampling instruction")
    content = body["messages"][-1]["content"]
    if isinstance(content, list):
        content.append({"type": "text", "text": suffix})
    else:
        body["messages"][-1]["content"] = content + suffix
    body.update(temperature=t, top_p=p, seed=seed)
    return body


class Session:
    def __init__(self, q, root, directory, config, meta):
        self.q, self.root, self.d = q, root, directory
        self.arm, self.cohort = config['arm'], config['cohort']
        self.task = meta['task_id']
        self.ctrl = RouteController(self.arm, self.task, spent_bursts=meta['spent_bursts'])
        self.retry = None
        self.draws = Counter()
        self.seen = set()
        self.audit = None

    def wire(self, req, decision):
        self.draws[decision] += 1
        n = self.draws[decision]
        check(n <= (3 if self.arm == ACTIVE else 1) and (n == 1) == (self.retry is None)
              and len(self.draws) <= 25, "Invalid draw count")
        data = resample_body(json.loads(req.data), self.retry)
        if self.retry:
            req.data = json.dumps(data).encode()
        return dict(enable_thinking=False, **{k:data[k] for k in ('temperature','top_p','seed','max_tokens')})

    def sample(self, student, snapshot):
        def draw(*tuning):
            self.retry = tuning or None
            try:
                return student.generate(snapshot)
            finally:
                self.retry = None
        proposal, self.audit = self.ctrl.select(draw(), draw)
        return proposal

    def student_end(self, step, row, alert, terminal, cost):
        check(self.audit is not None and step == self.ctrl.steps + 1, "Unmetered decision")
        acts = [x["executed_action"]["actions"][0] for x in row["execution"] if x["receipt"].get("executed")]
        stop = terminal or cost["environment_attempts"] >= 30
        triggered = self.ctrl.after_student(alert, acts, terminal=stop)
        self.q.append(self.d/"route.jsonl", dict(step=step, system=1, sampling=self.audit,
            valid=row["student_proposal"].get("valid_schema",False), actions=len(acts),
            alert=alert.get("trigger_source") if row["post_action_signal"] and alert else None,
            triggered=triggered, state=self.ctrl.state()))
        self.audit = None
        return stop

    def rescue(self, env, step, history, cost, deadline):
        left = 30 - cost["environment_attempts"]
        check(self.ctrl.teacher and self.arm != ACTIVE and step == self.ctrl.steps + 1 and left>0, "Invalid rescue")
        begin = time.monotonic()
        r = env.worker.request("route_native", history=history[-8:], decision_idx=step,
                               remaining_attempts=left, deadline=deadline)
        cost["teacher_seconds"] += time.monotonic() - begin
        check(type(r["attempts"]) == int and 0 <= r["attempts"] <= left, "Native attempts overflow")
        if r['attempts']:
            env.budget.consume("environment_attempts", r['attempts'])
        cost['environment_attempts'] += r['attempts']
        return r

    def teacher_end(self, step, r, before, after, terminal):
        from stateguard.dagger import public_progress as pp, frozen_detector as native
        from stateguard.dagger.contracts import Progress
        progress = visual = None
        if after is not None:
            a, b = asdict(before), asdict(after)
            self.seen.add(frozenset(pp.semantic_rows(a,native)))
            obs = dict(progress=asdict(Progress()), scope={"node_id":"task_root"})
            progress = bool(r['attempts']) and pp.state_evidence(
                {"op":"native"}, a,b,obs,native,self.seen)[0]
            self.seen.add(frozenset(pp.semantic_rows(b,native)))
            visual = bool(r["attempts"]) and pp.masked_visual_progress(before,after)["visual_progress"]
        handoff = self.ctrl.after_teacher(r['ops'], done=r['done'] and not r['failed'], terminal=terminal)
        self.q.append(self.d/"route.jsonl",dict(step=step, system=2, burst=self.ctrl.bursts,
                     result=r, progress=progress, visual=visual, handoff=handoff, state=self.ctrl.state()))
        return handoff


# Insert a distinct native decision before generating a student proposal. All
# student transitions, feedback, parser, tools and official scoring stay frozen.
NATIVE_BRANCH = """if session.ctrl.teacher:
                    step = decision_index + 1
                    r = session.rescue(self.env, step, history, cost, deadline)
                    stop = (r['done'] or r['exhausted'] or step >= self.limits.decisions or
                            cost['environment_attempts'] >= self.limits.environment_attempts or time.monotonic() >= deadline)
                    nxt = fresh_after({}) if not r['done'] and time.monotonic() < deadline else None
                    stop = stop or nxt is None
                    handoff = session.teacher_end(step, r, observation, nxt, stop)
                    if r['done']:
                        start_eval = time.monotonic()
                        result = scored(self.env.finish())
                        cost['native_evaluation_seconds'] += time.monotonic() - start_eval
                    if stop:
                        break
                    observation = nxt
                    if handoff:
                        event += 1
                        history.append(dict(event=event, decision=dict(mode='ACT', actions=[dict(op='native_summary')]),
                            executed_by='Full MAS', status=handoff, after_ref=observation.image_sha256,
                            observation_sequence=observation.sequence))
                        memory = dict(last_event=event)
                        self.controller.reset_counts()
                        window.reset(scope, observation)
                        alert = None
                    continue
                snapshot = Snapshot.build"""


def routed_run(fn, session):
    # The opt-in B-Struct adapter binds these symbols on context entry,
    # after our source anchors have been checked.
    from stateguard.dagger import collector as live
    # specialize dedents a method by 4 spaces.
    block = NATIVE_BRANCH.replace("\n    ","\n")
    return specialize(fn, [
        ("snapshot = Snapshot.build",block),
        ("proposal = self.student.generate(snapshot)", "proposal = session.sample(self.student, snapshot)"),
        ("if bounded_burst and remaining and consecutive_no_effect", "if session.arm != PERIODIC and bounded_burst and remaining and consecutive_no_effect"),
        ("records.append(record)", """terminal = session.student_end(decision_index+1, record, alert, terminal, cost)
            records.append(record)"""),
        ("self.journal.save('episode.json', result)", """result.update(route=session.ctrl.state(), native_route_enabled=session.arm != ACTIVE)
        self.journal.save('episode.json', result)""")
    ], session=session, PERIODIC=PERIODIC, ACTIVE=ACTIVE,
       parse_action=lambda raw:live.parse_action(raw), action_code=lambda act:live.action_code(act))


def routing_meter(q, session):
    # Keep the sealed archive, containment assertion and timeouts. The wire
    # variant is introduced only after validating the untouched base request.
    return specialize(inspect.unwrap(q.probe_meter), [
        ("decision[0] in sent or len(sent)>=25", "len(sent)>=75"),
        ("number=len(sent)+1", "sample=session.wire(req, decision)\n            number=len(sent)+1"),
        ("sent.add(decision[0])","sent.add((decision[0],number))"),
        ("sampling=protocol.sampling(mode)", "sampling=sample")
    ], session=session, check_wire=lambda body,mode:q.check_wire(body,mode))


def rescue_bridge(main, session, fw):
    import full_mas_sampling as sampling
    from stage9a_native import NativeRescue
    fallback = fw.require_destination
    native = None

    def destination(host, port):
        w = sampling.WIRE.get()
        if (session.arm != ACTIVE and w is not None and host=='127.0.0.1'
                and port in (8110,8112) and port==w.url.port and time.monotonic()<fw.deadline):
            return
        return fallback(host, port)

    def dispatch(desktop, config, kwargs):
        nonlocal native
        check(session.arm != ACTIVE and config.get('id')==session.task and
              kwargs['deadline'] <= fw.deadline + .2 and (session.d/'guest_containment.json').exists(),
              'Unbound live rescue')
        if native is None:
            from stage6b_queue import require_containment
            require_containment(session.q,session.d,session.q.HEAD,[time.time()])
            agent_task = {k:config[k] for k in ('id','instruction','related_apps') if k in config}
            meter=Meter(session.root,session.d,session.arm,session.cohort,session.task,deadline=fw.deadline)
            native=NativeRescue(desktop, agent_task, session.d, meter)
        return native.step(**kwargs)
    fw.require_destination=destination
    return specialize(main, [("elif method == 'observe':", """elif method == 'route_native':
                        value = route_dispatch(desktop, task_config, args)
                    elif method == 'observe':""")], route_dispatch=dispatch)


@contextmanager
def episode_binding(session, gui):
    from stateguard.dagger.collector import Collector
    original=gui.caps
    def caps(c):
        initial=original(c)
        if session.arm==ACTIVE:
            initial['student_calls']=75
        return initial
    with patch.object(session.q,'probe_meter',routing_meter(session.q, session)), patch.object(
            Collector,'run',routed_run(Collector.run,session)), patch.object(gui,'caps',caps):
        yield
