from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image
import pytest

from integrations.structagent.dagger import DesktopAdapter
from stateguard.dagger.collector import Collector, Limits
from stateguard.dagger.stagnation import Controller, DetectorConfig


def png(size):
    output = BytesIO()
    Image.new('RGB', size).save(output, format='PNG')
    return output.getvalue()


def session(directory, images, task='task-one', attempt='attempt-one'):
    controller = Mock()
    controller.get_screenshot.side_effect = images
    controller.get_accessibility_tree.return_value = 'push-button\tTarget\tenabled'
    env = SimpleNamespace(controller=controller, close=Mock())
    return DesktopAdapter(env, directory, task_id=task, attempt=attempt), controller


def logged(directory):
    return [json.loads(line) for line in (directory/'frame_contract.jsonl').read_text().splitlines()]


def play(adapter, student, episode):
    return Collector(student, adapter, Controller(DetectorConfig(mode='off')), Limits(1, 1, 0, 60),
                     episode, mode='eval').run(
                         dict(id='task-one', domain='chrome', instruction='Observe', split='test'),
                         episode_id='frame-contract')


def test_first_native_frame_requires_no_wait_or_extra_capture(tmp_path):
    raw = png((1920, 1080))
    adapter, controller = session(tmp_path/'observations', [raw])
    with patch('integrations.structagent.dagger.time.sleep') as sleep:
        observation = adapter.observe()
    assert Path(observation.image).read_bytes() == raw
    observation.verify()
    assert [r['retry_index'] for r in logged(adapter.directory)] == [0]
    controller.get_screenshot.assert_called_once_with()
    sleep.assert_not_called()


def test_transient_initial_frame_logs_dimensions_and_never_enters_student_input(tmp_path):
    bad, good = png((1024, 768)), png((1920, 1080))
    adapter, controller = session(tmp_path/'observations', [bad, good])
    student = Mock()
    student.generate.return_value = {'valid_schema': False, 'schema_error': 'fixture'}
    with patch('integrations.structagent.dagger.time.sleep') as sleep:
        play(adapter, student, tmp_path/'episode')
    rows = logged(adapter.directory)
    assert [(r['valid'], r['width'], r['height'], r['retry_index']) for r in rows] == [
        (False, 1024, 768, 0), (True, 1920, 1080, 1)]
    assert rows[0]['task_id'] == 'task-one' and rows[0]['attempt'] == 'attempt-one'
    assert rows[0]['mode'] == 'RGB' and rows[0]['bytes_len'] == len(bad)
    assert (rows[0]['expected_width'], rows[0]['expected_height']) == (1920, 1080)
    assert rows[0]['reason'] == 'wrong_dimensions' and not rows[0]['terminal_failure']
    assert all(r['phase'] == 'initial_reset' and r['sequence'] == 1 for r in rows)
    assert 0 <= rows[0]['elapsed_seconds'] <= rows[1]['elapsed_seconds']
    sleep.assert_called_once_with(3.0)
    controller.get_accessibility_tree.assert_called_once_with()
    controller.execute_python_command.assert_not_called()
    student.generate.assert_called_once()
    student_image = student.generate.call_args.args[0].data()['observation']['image']
    assert Path(student_image).read_bytes() == good
    assert list(adapter.directory.glob('*.png')) == [Path(student_image)]


def test_persistent_wrong_dimensions_exit_before_student_and_record_all_attempts(tmp_path):
    bad = png((1280, 720))
    adapter, controller = session(tmp_path/'observations', [bad]*6)
    student = Mock()
    with patch('integrations.structagent.dagger.time.sleep') as sleep:
        with pytest.raises(ValueError, match=r'Native image contract changed: initial_reset.*1280, 720'):
            play(adapter, student, tmp_path/'episode')
    rows = logged(adapter.directory)
    assert [r['retry_index'] for r in rows] == list(range(6))
    assert [r['terminal_failure'] for r in rows] == [False]*5 + [True]
    assert all(not r['valid'] and (r['width'], r['height']) == (1280,720) for r in rows)
    assert controller.get_screenshot.call_count == 6 and sleep.call_count == 5
    student.generate.assert_not_called()
    controller.get_accessibility_tree.assert_not_called()
    controller.execute_python_command.assert_not_called()
    assert not list(adapter.directory.glob('observation_*'))


def test_non_initial_rejection_is_immediate_and_new_session_gets_its_own_initial_budget(tmp_path):
    good, bad = png((1920, 1080)), png((800,600))
    first, controller = session(tmp_path/'one', [good, bad])
    with patch('integrations.structagent.dagger.time.sleep') as sleep:
        first.observe()
        with pytest.raises(ValueError, match='Native image contract changed: post_action'):
            first.observe()
        sleep.assert_not_called()
        second, _ = session(tmp_path/'two', [b'', b'not an image', good], task='task-two', attempt='attempt-two')
        assert second.observe().sequence == 1
    a, b = logged(first.directory), logged(second.directory)
    assert a[-1]['phase'] == 'post_action' and a[-1]['retry_index'] == 0 and a[-1]['terminal_failure']
    assert controller.get_screenshot.call_count == 2 and controller.get_accessibility_tree.call_count == 1
    assert [r['retry_index'] for r in b] == [0, 1, 2]
    assert all(r['phase'] == 'initial_reset' and r['task_id'] == 'task-two' and r['attempt'] == 'attempt-two' for r in b)
    assert b[0]['width'] is None and b[0]['height'] is None and b[0]['bytes_len'] == 0
    assert b[1]['reason'].startswith('decode_error:') and b[2]['valid']
