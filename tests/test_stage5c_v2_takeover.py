"""Decision-scoped teacher takeover accounting, exercised through Collector.run."""
from collections import Counter
import hashlib
import json
from types import SimpleNamespace

from PIL import Image
import pytest

from stateguard.dagger import collector as collection, live
from stateguard.dagger.collector import Collector, Limits
from stateguard.dagger.contracts import Observation, Progress
from stateguard.dagger.teacher import QueryPolicy, TeacherOracle
from tests.test_dagger import CLICK, TASK, Env, Student
from tests.test_stage5b1_guided import Expert, passive


CLICK_FIELD = dict(op='click', x=40, y=20)
WRITE = dict(op='write', text='fixture')
ENTER = dict(op='press', key='enter')
BURST = [CLICK_FIELD, WRITE, ENTER]


class Screen(Env):
    """All observations are valid, static raw screens; the controller makes no model calls."""
    def __init__(self, folder):
        super().__init__(folder)
        self.frame = folder / 'screen.png'
        Image.new('RGB', (1920, 1080), 'white').save(self.frame)
        self.digest = hashlib.sha256(self.frame.read_bytes()).hexdigest()

    def observe(self):
        self.seq += 1
        return Observation(self.seq, str(self.frame), self.digest, 'push-button\tTarget\tenabled')

    def check_progress(self, action, before, after, receipt):
        return Progress()


def runner(path, env, actions, *, decisions=7, environment_limit=25, legacy=False):
    # Permit an additional logical label after the sixth takeover. This isolates
    # the decision cap from the separate logical-queries cap used in production.
    quota = ({'max_takeover_actions_per_episode': 6} if legacy
             else {'max_takeover_decisions_per_episode': 6})
    return Collector(Student(), env, passive(),
                     Limits(decisions, environment_limit, decisions, 60, takeover_events=6,
                            takeover_actions=6 if legacy else 0, max_actions_per_burst=5),
                     path, mode='train', teacher=TeacherOracle(Expert(dict(mode='ACT', actions=actions)), mode='train'),
                     query_policy=QueryPolicy(deduplicate_loops=False), verified_teacher_progress=True,
                     verified_progress_version=1 if legacy else 2, **quota)


def journal(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.is_file() else []


def assert_accounting(path, records, result, *, decisions, dispatched, landed, legacy=False):
    dispatches = journal(path/'takeover_dispatches.jsonl')
    transitions = journal(path/'transitions.jsonl')
    assert transitions == [tr for record in records for tr in record['execution']]
    teacher = [tr for tr in transitions if tr['executed_by'] == 'teacher_takeover']
    by_event = {d['event']: d for d in dispatches}
    assert len(by_event) == len(dispatches) == len(teacher) == dispatched
    assert len({d['decision_id'] for d in dispatches}) == decisions
    assert sum(tr['receipt']['executed'] is True for tr in teacher) == landed
    assert result['cost']['takeover_events'] == decisions
    assert result['cost']['takeover_actions'] == dispatched
    assert result['cost']['environment_attempts'] == len(transitions)
    assert result['cost'] == json.loads((path/'episode.json').read_text())['cost']
    if not legacy:
        assert result['cost']['takeover_decisions'] == decisions
        numbers = {did: i for i, did in enumerate(dict.fromkeys(d['decision_id'] for d in dispatches), 1)}
        assert [d['takeover_decision_number'] for d in dispatches] == [numbers[d['decision_id']] for d in dispatches]
    for record in records:
        for tr in record['execution']:
            if tr['executed_by'] == 'teacher_takeover':
                d = by_event[tr['event']]
                assert (d['decision_id'], d['snapshot_id'], d['operation_index'], d['intended_action'], d['before_ref']) == (
                    record['decision_id'], record['snapshot_id'], tr['operation_index'], tr['executed_action'], tr['before_ref'])


def test_six_decisions_can_dispatch_eighteen_primitives_then_student_resumes(tmp_path):
    ep, env = tmp_path/'episode', Screen(tmp_path)
    records, result = runner(ep, env, BURST).run(TASK, episode_id='bounded')
    assert env.actions == BURST * 6 + [CLICK]
    assert [r['takeover_reason'] is not None for r in records] == [True] * 6 + [False]
    assert records[-1]['teacher_target']['action']['actions'] == BURST
    assert records[-1]['execution'][0]['executed_by'] == 'student'
    assert all(r['verified_takeover']['landed_actions'] == len(BURST) for r in records[:6])
    assert_accounting(ep, records, result, decisions=6, dispatched=18, landed=18)


def test_six_primitive_proposal_keeps_fifth_enter_in_each_teacher_burst(tmp_path):
    ep, env = tmp_path/'episode', Screen(tmp_path)
    proposed = [CLICK_FIELD, dict(op='moveTo', x=50, y=30), CLICK_FIELD, WRITE, ENTER, CLICK]
    records, result = runner(ep, env, proposed, decisions=2).run(TASK, episode_id='five')
    assert env.actions == proposed[:5] * 2
    for row in records:
        assert row['teacher_target']['action']['actions'] == proposed
        assert row['burst_truncated_count'] == 1 and row.get('takeover_budget_truncated_count', 0) == 0
        assert [tr['operation_index'] for tr in row['execution']] == list(range(5))
        assert row['execution'][-1]['executed_action']['actions'] == [ENTER]
    assert_accounting(ep, records, result, decisions=2, dispatched=10, landed=10)


def test_no_effect_early_stop_still_cancels_teacher_burst_tail(tmp_path):
    class NoEffect(Screen):
        def check_progress(self, action, before, after, receipt):
            return Progress('no_effect_supported', (after.image_sha256,))

    ep, env = tmp_path/'episode', NoEffect(tmp_path)
    (row,), result = runner(ep, env, BURST, decisions=1).run(TASK, episode_id='quiet')
    assert env.actions == BURST[:2]
    assert row['burst_interrupted_reason'] == 'consecutive_no_effect'
    assert row['cancelled_remaining_operations'] == 1
    assert_accounting(ep, [row], result, decisions=1, dispatched=2, landed=2)


@pytest.mark.parametrize(('limit', 'taken'), [(0, 0), (2, 1), (4, 2)])
def test_environment_limit_charges_only_dispatched_teacher_decisions(tmp_path, limit, taken):
    ep, env = tmp_path/'episode', Screen(tmp_path)
    records, result = runner(ep, env, BURST, environment_limit=limit).run(TASK, episode_id='env-cap')
    assert env.actions == (BURST * 2)[:limit]
    assert records[-1]['burst_interrupted_reason'] == 'environment_attempt_limit'
    assert records[-1]['cancelled_remaining_operations'] == len(BURST) - limit % len(BURST)
    assert_accounting(ep, records, result, decisions=taken, dispatched=limit, landed=limit)


def test_deadline_crossed_during_first_operation_prevents_second_dispatch(tmp_path, monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(collection, 'time', SimpleNamespace(monotonic=lambda: now[0]))

    class TimeLimit(Screen):
        def execute(self, action):
            now[0] += 61
            return super().execute(action)

    ep, env = tmp_path/'episode', TimeLimit(tmp_path)
    records, result = runner(ep, env, BURST).run(TASK, episode_id='time-cap')
    assert env.actions == BURST[:1]
    assert records[0]['burst_interrupted_reason'] == 'deadline'
    assert records[0]['cancelled_remaining_operations'] == 2
    assert_accounting(ep, records, result, decisions=1, dispatched=1, landed=1)


def test_first_dispatch_failure_consumes_one_decision_without_claiming_a_landed_action(tmp_path):
    ep = tmp_path/'episode'

    class FailFirst(Screen):
        def execute(self, action):
            if not self.actions:
                persisted = journal(ep/'takeover_dispatches.jsonl')
                assert [(r['event'], r['operation_index']) for r in persisted] == [(1, 0)]
                self.actions.append(action)
                raise RuntimeError('fixture environment failure after dispatch')
            return super().execute(action)

    env = FailFirst(tmp_path)
    records, result = runner(ep, env, [ENTER]).run(TASK, episode_id='fail')
    assert env.actions == [ENTER] * 6 + [CLICK]
    assert records[0]['execution'][0]['receipt']['executed'] is False
    assert not records[0].get('verified_takeover', {}).get('landed_actions')
    assert Counter(r['execution'][0]['executed_by'] for r in records) == {'teacher_takeover': 6, 'student': 1}
    assert_accounting(ep, records, result, decisions=6, dispatched=6, landed=5)


def test_legacy_episode_cap_still_clips_by_primitive(tmp_path):
    ep, env = tmp_path/'episode', Screen(tmp_path)
    proposed = [CLICK_FIELD, WRITE, CLICK_FIELD, ENTER]
    records, result = runner(ep, env, proposed, decisions=3, legacy=True).run(TASK, episode_id='legacy')
    assert env.actions == proposed + proposed[:2] + [CLICK]
    assert records[1]['takeover_budget_truncated_count'] == 2
    assert records[2]['execution'][0]['executed_by'] == 'student'
    assert_accounting(ep, records, result, decisions=2, dispatched=6, landed=6, legacy=True)


def test_live_configuration_preserves_student_version_in_pre_action_snapshot(tmp_path, monkeypatch):
    rt = object.__new__(live.LiveRuntime)
    rt.config = dict(teacher_takeover=True, verified_progress_version=2, verified_teacher_progress=True,
                     max_takeover_decisions_per_episode=6, teacher=dict(gui_only=True, cache_ledger=True, perceiver_enabled=True),
                     episode_limits=dict(decisions=1, environment_attempts=3, seconds=60, teacher_queries=1,
                                         takeover_events=6, takeover_actions=0, max_actions_per_burst=5),
                     evaluation={'recovery_horizon': 3}, normal_query_probability=1, seed=0, runtime={})
    rt.budget = SimpleNamespace(check_time=lambda: None, allowance={'deadline_unix': live.time.time() + 60})
    rt.detector = lambda mode: passive()
    student = Student()
    rt.load_student = lambda adapter: student
    expert = Expert(dict(mode='ACT', actions=BURST))
    expert.close = lambda: None
    monkeypatch.setattr(live, 'assert_host_resources', lambda: None)
    monkeypatch.setattr(live, 'RemoteDesktop', lambda *args, **kwargs: Screen(tmp_path))
    monkeypatch.setattr(live, 'RemoteTeacher', lambda *args, **kwargs: expert)
    records, outcome = rt.collect(TASK, None, 'S0-frozen', 0, tmp_path/'live', mode='train', detector_mode='off')
    assert records[0]['student_input']['student_version'] == student.inputs[0]['student_version'] == 'S0-frozen'
    assert outcome['cost']['takeover_decisions'] == 1 and outcome['cost']['takeover_actions'] == len(BURST)
