import json

import pytest

from stateguard.dagger.collector import Collector, Limits
from stateguard.dagger.contracts import Progress
from stateguard.dagger.stagnation import Controller, DetectorConfig
from tests.test_dagger import CLICK, TASK, Env, Scorer, Student


class ReplayEnv(Env):
    def __init__(self, path, outcomes):
        super().__init__(path)
        self.outcomes = iter(outcomes)

    def check_progress(self, action, before, after, receipt):
        result = next(self.outcomes, 'progress_unknown')
        return Progress(result, (before.image_sha256, after.image_sha256))


def run(tmp_path, actions, outcomes=(), mode='off', decisions=1, **limits):
    env = ReplayEnv(tmp_path/'frames', outcomes)
    student = Student(actions)
    controller = Controller(DetectorConfig(mode, .9, 'unit-test'), Scorer())
    collector = Collector(student, env, controller, Limits(decisions, 30, 0, 60, **limits),
                          tmp_path/'episode', mode='eval')
    records, result = collector.run(TASK, episode_id='test')
    persisted = [json.loads(line) for line in (tmp_path/'episode/decisions.jsonl').read_text().splitlines()]
    assert json.loads(json.dumps(records)) == persisted
    return env.actions, records, result, student.inputs


@pytest.mark.parametrize('cap,expected', [({}, 5), ({'max_actions_per_burst': 3}, 3)])
def test_cap_preserves_the_full_proposal_and_counts_only_executions(tmp_path, cap, expected):
    proposals = [dict(CLICK, x=10 + i) for i in range(15)]
    actions, (row,), result, _ = run(tmp_path, proposals, **cap)
    assert actions == proposals[:expected]
    assert row['student_proposal']['decision']['actions'] == proposals
    assert row['burst_truncated'] and row['burst_truncated_count'] == 15 - expected
    assert row['burst_interrupted_reason'] is None
    assert row['cancelled_remaining_operations'] == 0
    assert result['cost']['environment_attempts'] == expected


@pytest.mark.parametrize('mode', ['off', 'shadow', 'active', 'rules'])
def test_evidenced_no_effect_interrupts_before_next_normal_call(tmp_path, mode):
    proposals = [dict(CLICK, x=i * 20) for i in range(8)]
    actions, records, result, inputs = run(tmp_path, proposals, ['no_effect_supported'] * 2,
                                           mode, decisions=2)
    first = records[0]
    reason = first['burst_interrupted_reason']
    assert reason == ('stagnation_alert' if mode == 'active' else 'consecutive_no_effect')
    assert first['burst_truncated_count'] == 3 and first['cancelled_remaining_operations'] == 3
    assert actions[:3] == proposals[:2] + proposals[:1]
    assert len(first['execution']) == 2
    assert inputs[1]['observation']['sequence'] == first['execution'][-1]['observation_sequence']
    assert inputs[0]['progress_alert'] is None
    assert inputs[1]['progress_alert']['observed_effect'] == 'no_effect_supported'
    assert result['cost']['extra_generation_calls'] == 0 and result['cost']['student_calls'] == 2


def test_model_alert_alone_interrupts_and_delivers_original_alert(tmp_path):
    _, rows, _, inputs = run(tmp_path, [CLICK] * 5, mode='active', decisions=2)
    assert rows[0]['burst_interrupted_reason'] == 'stagnation_alert'
    assert rows[0]['cancelled_remaining_operations'] == 3
    assert inputs[1]['progress_alert'] == rows[0]['post_action_signal'][-1]['next_alert']


def test_unknown_observation_breaks_no_effect_streak(tmp_path):
    actions, (row,), _, _ = run(tmp_path, [CLICK] * 4,
        ['no_effect_supported', 'progress_unknown', 'no_effect_supported', 'progress_unknown'])
    assert actions == [CLICK] * 4 and row['burst_interrupted_reason'] is None


@pytest.mark.parametrize('invalid', [0, -1, 2.5, True])
def test_invalid_cap(invalid):
    with pytest.raises(ValueError, match='max_actions_per_burst'):
        Limits(1, 30, 0, 60, max_actions_per_burst=invalid)
