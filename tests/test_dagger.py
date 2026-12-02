from dataclasses import replace
import hashlib
import json

import pytest

from stateguard.dagger.actions import action_code
from stateguard.dagger.collector import Collector, Limits
from stateguard.dagger.contracts import Observation, Progress, Scope, Snapshot, canonical
from stateguard.dagger.data import Aggregate, export_record
from stateguard.dagger.policy import student_messages
from stateguard.dagger.stagnation import Controller, DetectorConfig, Window
from stateguard.dagger.teacher import QueryPolicy, TeacherLabel, TeacherOracle


CLICK = dict(op='click', x=10, y=20)
TASK = dict(id='train1', instruction='Open the target', domain='mock', split='train')


class Env:
    def __init__(self, path, *, lose_after=False, recover=True, terminal=False):
        self.path, self.seq, self.actions = path, 0, []
        self.lose_after, self.recover, self.terminal = lose_after, recover, terminal
        self.closed = False

    def observe(self):
        if self.actions and self.lose_after:
            if self.recover:
                self.lose_after = False
            raise RuntimeError('missing fresh screenshot')
        self.seq += 1
        path = self.path / f'{self.seq}.png'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'mock raw pixels')
        return Observation(self.seq, str(path), hashlib.sha256(path.read_bytes()).hexdigest(),
                           'push-button\tTarget\tenabled')

    def execute(self, action):
        self.actions.append(action.copy())
        return dict(status='returned', executed=True, terminal=self.terminal)

    def check_progress(self, action, before, after, receipt):
        return Progress('no_effect_supported', (after.image_sha256,), reasonable_wait=action['op'] == 'wait')

    def finish(self):
        return dict(status='finish_claim_unverified', task_success=None, native_score=None)

    def close(self):
        self.closed = True


class Student:
    def __init__(self, actions=None):
        self.inputs = []
        self.actions = actions or [CLICK]

    def generate(self, snapshot):
        self.inputs.append(snapshot.data())
        return dict(valid_schema=True, decision=dict(mode='ACT', actions=self.actions),
                    usage=dict(prompt_tokens=10, completion_tokens=5))


class Backend:
    def __init__(self):
        self.inputs = []

    def label(self, snapshot):
        self.inputs.append(snapshot.data())
        return TeacherLabel(snapshot.id, 'expert_labeled',
            dict(mode='ACT', actions=[dict(op='click', x=99, y=99)]),
            list(snapshot.evidence_refs()), alignment='supported_by_student_input')


class Scorer:
    version = 'fake-frozen'

    def __init__(self, scores=None):
        self.scores = iter(scores or [.99] * 50)
        self.calls = []

    def score(self, *args, proposal=None):
        assert proposal is None
        self.calls.append(args)
        value = next(self.scores)
        if isinstance(value, Exception):
            raise value
        return value


def active(scorer=None):
    return Controller(DetectorConfig('active', .9, 'mock-calibration-only'), scorer or Scorer())


def collect(tmp_path, *, student=None, env=None, teacher=True, decisions=3, controller=None):
    env = env or Env(tmp_path/'images')
    student = student or Student()
    backend = Backend()
    oracle = TeacherOracle(backend, mode='train') if teacher else None
    runner = Collector(student, env, controller or active(), Limits(decisions, 10, decisions if teacher else 0, 60),
        tmp_path/'run', mode='train' if teacher else 'eval', teacher=oracle)
    records, result = runner.run(TASK, episode_id='ep')
    return records, result, env, student, backend


def test_first_round_student_a_teacher_b_not_counterfactual(tmp_path):
    records, result, env, student, backend = collect(tmp_path)
    assert all(x == CLICK for x in env.actions)
    assert records[0]['teacher_target']['action']['actions'][0]['x'] == 99
    assert records[0]['execution'][0]['executed_action']['actions'][0]['x'] == 10
    assert records[0]['execution'][0]['after_ref'] == records[1]['student_input']['observation']['image_sha256']
    assert records[0]['student_input']['progress_alert'] is None
    assert records[1]['student_input']['progress_alert'] is None
    assert records[2]['student_input']['progress_alert']['level'] == 1
    assert len(student.inputs) == len(backend.inputs) == 3
    assert result['cost']['extra_generation_calls'] == 0
    assert result['task_success'] is None and env.closed
    example, reason = export_record(records[0])
    assert reason is None and example['target']['actions'][0]['x'] == 99
    assert 'post_action_signal' not in example['student_input']
    assert 'student_proposal' not in example


def test_eval_no_teacher_can_be_constructed(tmp_path):
    with pytest.raises(ValueError):
        TeacherOracle(Backend(), mode='eval')
    with pytest.raises(ValueError):
        Collector(Student(), Env(tmp_path), active(), Limits(1, 1, 1, 60), tmp_path/'bad', mode='eval')
    _, result, _, _, backend = collect(tmp_path, teacher=False)
    assert not backend.inputs and result['cost']['teacher_queries'] == 0


def test_after_failure_reobserve_only_never_replay(tmp_path):
    _, result, env, _, _ = collect(tmp_path, env=Env(tmp_path/'images', lose_after=True), decisions=2)
    assert len(env.actions) == 2
    assert result['cost']['reobservations'] == 1


def test_persistent_after_failure_stops_without_stale_action(tmp_path):
    rows, result, env, student, backend = collect(tmp_path,
        env=Env(tmp_path/'images', lose_after=True, recover=False))
    assert result['status'] == 'observation_failure'
    assert len(student.inputs) == len(env.actions) == len(backend.inputs) == 1
    assert rows[0]['execution'][0]['after_ref'] is None


def test_terminal_stops_before_more_queries_or_scoring(tmp_path):
    scorer = Scorer()
    _, result, env, student, backend = collect(tmp_path,
        env=Env(tmp_path/'images', terminal=True), controller=active(scorer))
    assert len(student.inputs) == len(backend.inputs) == len(env.actions) == 1
    assert not scorer.calls and result['status'] == 'environment_terminal'


def test_wait_all_operations_observed_and_no_forced_failure(tmp_path):
    rows, result, env, _, _ = collect(tmp_path, student=Student([dict(op='wait', seconds=0)]))
    assert len(env.actions) == 3
    assert all(r['post_action_signal'][0]['next_alert'] is None for r in rows)
    assert result['status'] == 'budget_stop' and result['task_success'] is None


def test_alert_interrupts_remaining_operations(tmp_path):
    _, _, env, _, _ = collect(tmp_path, decisions=1, student=Student([CLICK] * 4))
    assert len(env.actions) == 2


def test_window_identity_scope_and_duplicate_callbacks(tmp_path):
    env = Env(tmp_path)
    window = Window(Scope('ep'), env.observe())
    controller = active()
    ids = []
    for index in (1, 2):
        obs = env.observe()
        wid = window.append(index, 'same action', obs)
        ids.append(wid)
        controller.update(window_id=wid, window=window, instruction='task', event=index,
            action=CLICK, progress=Progress('no_effect_supported', (obs.image_sha256,)))
        assert window.append(index, 'same action', obs) is None
        assert controller.update(window_id=wid, window=window, instruction='task', event=index, action=CLICK) is None
    assert ids[0] != ids[1] and len(controller.records) == 2
    window.reset(Scope('ep', node_generation=1), env.observe())
    wid = window.append(3, 'same action', env.observe())
    row = controller.update(window_id=wid, window=window, instruction='task', event=3, action=CLICK)
    assert row['next_alert'] is None


@pytest.mark.parametrize('evidence', ['progress_observed', 'recovery', 'wait'])
def test_current_progress_wait_recovery_cancels_pending_alert(tmp_path, evidence):
    env = Env(tmp_path)
    window = Window(Scope('ep'), env.observe())
    controller = active()
    for index in (1, 2):
        after = env.observe()
        wid = window.append(index, 'same action', after)
        progress = Progress('no_effect_supported', (after.image_sha256,))
        if index == 2:
            progress = Progress('progress_observed' if evidence == 'progress_observed' else 'progress_unknown',
                (after.image_sha256,), reasonable_wait=evidence == 'wait', recovery_in_progress=evidence == 'recovery')
        row = controller.update(window_id=wid, window=window, instruction='task', event=index, action=CLICK, progress=progress)
    assert row['next_alert'] is None


def test_unavailable_breaks_high_score_streak(tmp_path):
    env = Env(tmp_path)
    window = Window(Scope('ep'), env.observe())
    scorer = Scorer([.99, RuntimeError('offline'), .99])
    controller = active(scorer)
    for index in (1, 2, 3):
        wid = window.append(index, 'same', env.observe())
        row = controller.update(window_id=wid, window=window, instruction='task', event=index, action=CLICK)
        assert row['next_alert'] is None


def test_missing_controls_does_not_call_encoder(tmp_path):
    env = Env(tmp_path)
    scorer = Scorer()
    window = Window(Scope('ep'), replace(env.observe(), controls=''))
    wid = window.append(1, 'click', replace(env.observe(), controls=''))
    row = active(scorer).update(window_id=wid, window=window, instruction='task', event=1, action=CLICK)
    assert row['status'] == 'insufficient_history' and not scorer.calls


@pytest.mark.parametrize('change', ['annotated', 'future', 'hidden', 'evidence', 'terminal'])
def test_export_rejects_leakage_and_unsupported_targets(tmp_path, change):
    rows, *_ = collect(tmp_path, decisions=1)
    row = rows[0]
    if change == 'annotated':
        row['student_input']['observation']['image_kind'] = 'action_annotated'
    elif change == 'future':
        row['student_input']['actual_history'] = [dict(event=2, decision={}, executed_by='student', status='returned',
            after_ref='future', observation_sequence=100)]
    elif change == 'hidden':
        row['student_input']['hidden_score'] = 1.0
    elif change == 'evidence':
        row['teacher_target']['uses_additional_observation'] = True
    else:
        row['teacher_target']['action'] = dict(mode='FINISH', actions=[])
    if change in {'evidence', 'terminal'}:
        assert export_record(row)[0] is None
    else:
        row['snapshot_id'] = Snapshot(canonical(row['student_input'])).id
        with pytest.raises(ValueError):
            export_record(row)


def test_empty_aggregate_and_persistent_dedup(tmp_path):
    aggregate = Aggregate(tmp_path/'data', dict(train=['train1'], test=['test1']), max_per_cluster=None)
    assert not aggregate.examples and not aggregate.replay(0, 10)
    rows, *_ = collect(tmp_path/'sample', decisions=3)
    for row in rows:
        assert aggregate.add(row)[0]
    assert not aggregate.add(rows[0])[0]
    reopened = Aggregate(tmp_path/'data', aggregate.splits)
    assert reopened.version == aggregate.version
    assert len(reopened.replay(0, 10, max_per_episode_stratum=1)) == 2
    with pytest.raises(ValueError):
        Aggregate(tmp_path/'overlap', dict(train=['same'], test=['same']))


def test_budget_exhausted_query_not_fabricated(tmp_path):
    p = QueryPolicy()
    assert p.choose(None, None, 0) == dict(queried=False, probability=0, reason='teacher_budget_exhausted')


def test_active_requires_calibration():
    with pytest.raises(ValueError):
        DetectorConfig('active')
    assert DetectorConfig('shadow').threshold is None
