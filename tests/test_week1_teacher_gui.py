import json
import sys
from contextlib import nullcontext
from types import ModuleType

import pytest

from integrations.structagent.dagger import FusionTeacherBackend
from stateguard.dagger.runtime import worker_launch
from tests.test_dagger_pipeline import snapshot


@pytest.mark.parametrize(
    'settings, wire, compiled, status',
    [
        ({}, "open_app(app='vs_code')", False, 'abstain'),
        ({}, "click(start_box='(20,30)')\n\nopen_app(app='vs_code')", False, 'abstain'),
        ({}, "cli_run(command='pwd')", False, 'abstain'),
        ({}, "edit_json(path='example.json')", False, 'abstain'),
        ({}, "writer_insert_paragraph(text='example')", False, 'abstain'),
        ({}, "click(start_box='(20,30)')", True, 'expert_labeled'),
        ({}, "type(content='open_app')", True, 'expert_labeled'),
        ({'gui_only': False, 'cache_ledger': False, 'perceiver_enabled': True},
         "open_app(app='vs_code')", True, 'abstain'),
    ],
)
def test_teacher_label_gui_compilation_and_receipt(monkeypatch, tmp_path, settings, wire, compiled, status):
    monkeypatch.setenv('PERCEIVER_ENABLED', '1')
    backend = FusionTeacherBackend(tmp_path/'teacher', max_http_calls=1, deadline=0, **settings)
    monkeypatch.setattr(backend.meter, 'installed', nullcontext)
    compiler_calls = []

    class NativeMAS:
        def __init__(self, **kwargs):
            pass

        def reset(self, logger):
            pass

        def _load_decomposer_system_template(self):
            return 'native open_app catalogue'

        def _pa_call_actor(self, instruction, subgoal, image, size):
            return 'Thought: open_app considered\nAction: ' + wire

        def _pa_parse_actor_response(self, response, *args, **kwargs):
            compiler_calls.append(response)
            if wire.startswith('open_app'):
                return ['import subprocess']  # output of the native route, no execution
            if wire.startswith('type('):
                return ["import pyautogui\npyautogui.write('open_app')"]
            return ['import pyautogui\npyautogui.click(20, 30)']

        def predict(self, instruction, obs, env, wall_step_idx):
            template = self._load_decomposer_system_template()
            if settings.get('gui_only', True):
                assert 'open_app' not in template and 'dock' in template
                assert 'NEVER plan or emit open_app' in instruction
            else:
                assert template == 'native open_app catalogue'
            response = self._pa_call_actor(instruction, '', obs['screenshot'], (1920, 1080))
            return response, self._pa_parse_actor_response(response, 1920, 1080, 1920, 1080, env=env)

    module = ModuleType('mm_agents.structagent.loop')
    module.StructAgent = NativeMAS
    monkeypatch.setitem(sys.modules, module.__name__, module)

    snap = snapshot(tmp_path)
    label = backend.label(snap)
    assert bool(compiler_calls) == compiled
    assert label.status == status
    expected = dict(gui_only=True, cache_ledger=True, perceiver_enabled=False)
    expected.update(settings)
    assert json.loads((backend.directory/'teacher_config.json').read_text()) == expected
    receipt = json.loads((backend.directory/snap.id/'label.json').read_text())
    assert receipt['teacher_config'] == expected
    if not compiled:
        assert 'Unsupported GUI label operation:' in receipt['error']
        assert label.action is None
    elif status == 'expert_labeled':
        assert label.action['actions'][0]['op'] == ('write' if wire.startswith('type(') else 'click')
    assert NativeMAS()._load_decomposer_system_template() == 'native open_app catalogue'


def test_labeler_perceiver_launch_default_and_override(tmp_path):
    config = dict(gui_python='python', agent_path='/agent', harness_path='/harness',
                  teacher_environment={'PERCEIVER_ENABLED': '1'})
    assert worker_launch(config, tmp_path, teacher=True)['env']['PERCEIVER_ENABLED'] == '0'
    launch = worker_launch(config, tmp_path, teacher=True, teacher_config={'perceiver_enabled': True})
    assert launch['env']['PERCEIVER_ENABLED'] == '1'
