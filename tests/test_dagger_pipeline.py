from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import time
from types import ModuleType, SimpleNamespace

import pytest

from integrations.structagent.dagger import DesktopAdapter, FusionTeacherBackend, SnapshotEnvironment, TeacherAccessError, TeacherMeter
from stateguard.dagger.__main__ import validate_config
from stateguard.dagger.budget import Budget, ResourceLimit
from stateguard.dagger.contracts import Scope, Snapshot, canonical
from stateguard.dagger.evaluation import calibrate, select_checkpoint, summarize
from stateguard.dagger.frozen_detector import encode_window
from stateguard.dagger.rounds import evaluate_groups, run_rounds
from stateguard.dagger.stagnation import scoring_runtime_versions
from stateguard.dagger.training import encode_supervision, target_labels
from tests.test_dagger import Env, TASK, collect


def snapshot(tmp_path):
    env = Env(tmp_path/'raw')
    return Snapshot.build(task_id='train1', instruction='Open target', domain='mock',
        scope=Scope('ep'), observation=env.observe(), history=[], memory={},
        progress_alert=None, round_id=0, student_version='S0', split='train')


def test_teacher_snapshot_has_no_live_tools(tmp_path):
    snap = snapshot(tmp_path)
    view = SnapshotEnvironment(snap.data()['observation'])
    assert view.get_screenshot() == b'mock raw pixels'
    assert not hasattr(view, 'run_python_script')
    with pytest.raises(TeacherAccessError):
        view.step('WAIT')
    with pytest.raises(TeacherAccessError):
        view.execute_python_command('malicious action')
    assert snapshot(tmp_path).data()['student_memory'] == {}


@pytest.mark.parametrize('behavior', ['action', 'wait', 'wrong_image', 'recovery_wait', 'planner_finish'])
def test_concrete_mas_label_boundary(monkeypatch, tmp_path, behavior):
    module = ModuleType('mm_agents.structagent.loop')

    class MAS:
        def __init__(self, **kwargs):
            pass

        def reset(self, logger):
            pass

        def _pa_call_actor(self, instruction, subgoal, screenshot_bytes, image_size):
            return 'actor'

        def predict(self, instruction, obs, env, wall_step_idx):
            assert 'student candidate' not in instruction
            backend.meter.receipts.extend([
                dict(usage={}, status='returned', elapsed_seconds=.1),
                dict(usage={'total_tokens':None}, status='http_error', elapsed_seconds=.1)])
            if behavior == 'planner_finish':
                self.all_done_after_step = True
                return 'Planner decided DONE — task is complete.', ["pyautogui.hotkey('Escape')"]
            self._pa_call_actor(instruction, '', obs['screenshot'] if behavior != 'wrong_image' else b'annotated', (1920, 1080))
            if behavior == 'wait':
                env.step('WAIT')
            if behavior == 'recovery_wait':
                return '<Impossible>', ['WAIT']
            return 'response', ['import pyautogui\npyautogui.click(30, 40)']

    module.StructAgent = MAS
    monkeypatch.setitem(sys.modules, 'mm_agents.structagent.loop', module)
    from contextlib import nullcontext
    monkeypatch.setattr(TeacherMeter, 'installed', lambda self:nullcontext())
    snap = snapshot(tmp_path)
    backend = FusionTeacherBackend(tmp_path/'teacher', max_http_calls=2, deadline=time.time()+30)
    label = backend.label(snap)
    if behavior == 'wrong_image':
        assert label.status == 'abstain'
    else:
        assert label.status == 'expert_labeled'
        expected = {'wait':'PROBE', 'recovery_wait':'PROBE', 'planner_finish':'FINISH'}
        assert label.action['mode'] == expected.get(behavior, 'ACT')
        assert label.recovery_wait is {'wait':False, 'recovery_wait':True}.get(behavior)
    assert label.snapshot_id == snap.id and label.query_cost['maintenance_included']
    assert label.query_cost['usage_unknown'] == 2 and label.query_cost['tokens_known'] == 0


def test_all_teacher_http_attempts_metered_and_restored(monkeypatch, tmp_path):
    module = ModuleType('openai._base_client')

    class Client:
        def _send_request(self, request, *, stream):
            if request.content == b'fail':
                raise RuntimeError('transport failure')
            return SimpleNamespace(read=lambda:None, json=lambda:dict(usage={'total_tokens':7}),
                                   is_success=True, status_code=200)

    original = Client._send_request
    module.SyncAPIClient = Client
    monkeypatch.setitem(sys.modules, 'openai._base_client', module)
    meter = TeacherMeter(tmp_path/'meter', 2, time.time()+30)
    request = SimpleNamespace(url='http://127.0.0.1:8112/v1/chat/completions', content=b'{}')
    with meter.installed():
        Client()._send_request(request, stream=False)
        request.content = b'fail'
        with pytest.raises(RuntimeError):
            Client()._send_request(request, stream=False)
        with pytest.raises(TeacherAccessError):
            Client()._send_request(request, stream=False)
    assert Client._send_request is original
    assert len(meter.receipts) == 2 and meter.receipts[1]['usage'] is None
    assert meter.receipts[1]['status'] == 'failed'


def test_concrete_public_checks_allow_scroll_and_loading(tmp_path):
    from dataclasses import replace
    before = Env(tmp_path).observe()
    owner = SimpleNamespace(public_checkpoint=None)
    after = replace(before, sequence=2, controls='document-text\tNext section\tvisible', image_sha256='new')
    progress = DesktopAdapter.check_progress(owner, {'op':'scroll'}, before, after, {'executed':True})
    assert progress.status == 'progress_unknown' and progress.recovery_in_progress
    waiting = replace(after, controls='progressbar\tLoading\tvisible')
    assert DesktopAdapter.check_progress(owner, {'op':'wait'}, before, waiting, {'executed':True}).reasonable_wait
    assert DesktopAdapter.check_progress(owner, {'op':'click'}, before, before, {'executed':True}).status == 'no_effect_supported'


def grant(tmp_path, **limits):
    path = tmp_path/'allowance.json'
    path.write_text(canonical(dict(authorization_ref='test-only-no-live-authorization',
        deadline_unix=time.time()+30, gpu_ids=[3], limits=limits)))
    return path


def test_budget_persists_across_reloads_no_reset_or_refund(tmp_path):
    path = grant(tmp_path, student_calls=2)
    Budget(path).consume('student_calls')
    Budget(path).consume('student_calls')
    with pytest.raises(ResourceLimit):
        Budget(path).consume('student_calls')
    assert Budget(path).remaining('student_calls') == 0
    raw = json.loads(path.read_text())
    raw['limits']['student_calls'] = 200
    path.write_text(canonical(raw))
    with pytest.raises(ValueError):
        Budget(path).consume('student_calls')
    with pytest.raises(ValueError):
        Budget(None)


def test_expired_budget_rejected_before_runtime(tmp_path):
    path = grant(tmp_path)
    row = json.loads(path.read_text())
    row['deadline_unix'] = 0
    path.write_text(canonical(row))
    with pytest.raises(ResourceLimit):
        Budget(path)


def test_resource_stop_is_not_an_invalid_action_or_failed_task(tmp_path):
    from tests.test_dagger import Student
    class Exhausted(Student):
        def generate(self, snapshot):
            raise ResourceLimit('student_calls exhausted')
    env = Env(tmp_path/'images')
    with pytest.raises(ResourceLimit):
        collect(tmp_path, student=Exhausted(), env=env, teacher=False)
    saved = json.loads((tmp_path/'run/episode.json').read_text())
    assert saved['status'] == 'resource_budget_stop' and saved['native_score'] is None
    assert not env.actions and env.closed


def test_active_uses_heldout_calibration_artifact(tmp_path):
    config = json.loads(Path('configs/dagger/direct.json').read_text())
    from stateguard.dagger.stagnation import PREPROCESS_VERSION
    rows = [dict(split='calibration', task_id=config['splits']['calibration'][0],
        label_source='human_public_evidence', evidence_refs=['original_image'],
        detector_version=config['detector_assets']['version'], preprocessing=PREPROCESS_VERSION,
        detector_runtime=scoring_runtime_versions(),
        stagnant=label, p_stagnant=p) for label,p in [(False,.2), (True,.8)]]
    artifact = calibrate(rows, config['splits']['calibration'])
    path = tmp_path/'calibration.json'
    path.write_text(canonical(artifact))
    config['calibration_path'], config['detector']['mode'] = str(path), 'active'
    assert validate_config(config)['status'] == 'configuration_valid'
    artifact['task_ids'] = config['splits']['test']
    path.write_text(canonical(artifact))
    with pytest.raises(ValueError):
        validate_config(config)


def test_frozen_encoding_segments_are_unchanged():
    tokenizer = SimpleNamespace(encode=lambda s, **k:list(s.encode()), build_inputs_with_special_tokens=lambda ids:[101]+ids+[102])
    actions = [dict(step=2, text='x'*1000)]
    observations = [dict(step=2, text='y'*500), dict(step=3, text='z'*400)]
    expected = list(('TASK: '+'t'*500).encode())[:256]
    expected += list(('\nEXECUTED ACTIONS BEFORE CURRENT: '+json.dumps(actions, ensure_ascii=False)).encode())[-640:]
    expected += list('\nPROPOSED, NOT EXECUTED: null'.encode())[:192]
    for row in observations:
        expected += list(f"\nOBSERVATION BEFORE ACTION {row['step']}:\n{row['text']}".encode())[:300]
    assert encode_window(tokenizer, 't'*500, actions, observations, None) == [101]+expected+[102]


def test_pinned_modernbert_tokenizer_v4_v5_identity_parity():
    class TokenizersBackend:
        def encode(self, text, **kwargs):
            return list(text.encode())
    modern = TokenizersBackend()
    legacy = SimpleNamespace(encode=modern.encode, build_inputs_with_special_tokens=lambda ids:ids)
    args = ('visible task', [{'step':1, 'text':'click'}], [{'step':2, 'text':'visible control'}])
    assert encode_window(modern, *args) == encode_window(legacy, *args)


def test_mask_never_supervises_prompt_or_error_candidate():
    assert target_labels([3, 4, 5], [8, 9]) == [-100, -100, -100, 8, 9]
    with pytest.raises(ValueError):
        target_labels([1], [])


def test_actual_encoding_target_mask_cpu(monkeypatch, tmp_path):
    torch = pytest.importorskip('torch')
    rows, *_ = collect(tmp_path/'source', decisions=1)
    from stateguard.dagger.data import export_record
    example, _ = export_record(rows[0])
    processor = SimpleNamespace(tokenizer=SimpleNamespace(encode=lambda s, **k:[8, 9], eos_token_id=10))
    monkeypatch.setattr('stateguard.dagger.training.encode_snapshot', lambda *a:dict(
        input_ids=torch.tensor([[1, 2, 3]]), attention_mask=torch.ones(1, 3), pixel_values=torch.ones(1, 3),
        mm_token_type_ids=torch.tensor([[0, 1, 0]])))
    encoded = encode_supervision(processor, example, 4096, 512)
    assert encoded['labels'].tolist() == [[-100, -100, -100, 8, 9, 10]]
    assert encoded['mm_token_type_ids'].tolist() == [[0, 1, 0, 0, 0, 0]]
    assert encoded['pixel_values'].shape == (1, 3)


def eval_result(score=None):
    return dict(mode='eval', teacher_enabled=False, status='budget_stop', native_score=score,
        task_success=score == 1 if score is not None else None, elapsed_seconds=2,
        cost=dict(student_calls=3, teacher_queries=0, takeover_actions=0))


def test_evaluation_preserves_unknown_costs_and_all_attempts():
    summary = summarize([eval_result(1), eval_result(0), eval_result(None), eval_result(.5)])
    assert summary['full_success'] == summary['actual_zero'] == summary['unscored'] == summary['partial'] == 1
    assert summary['seconds_per_verified_success'] == 8
    assert summarize([eval_result(0)])['seconds_per_verified_success'] is None
    with pytest.raises(ValueError):
        summarize([dict(eval_result(1), teacher_enabled=True)])


def test_calibration_and_selection_reject_test_leakage():
    rows = [dict(split='calibration', task_id='cal', label_source='human_public_evidence',
        evidence_refs=['raw'], detector_version='v1', preprocessing='v1', stagnant=label, p_stagnant=p)
        for label, p in [(False,.2), (True,.8), (True,.9)]]
    for row in rows:
        row['detector_runtime'] = scoring_runtime_versions()
    artifact = calibrate(rows, ['cal'])
    assert artifact['threshold'] == .8 and artifact['false_positive_rate'] == 0
    rows[0]['split'] = 'test'
    with pytest.raises(ValueError):
        calibrate(rows, ['cal'])
    with pytest.raises(ValueError):
        select_checkpoint([dict(split='test', summary={})], minimum_success_rate=1)
    assert select_checkpoint([dict(split='validation', student_version='S1', summary=summarize([eval_result(0)]))],
        minimum_success_rate=1)['selected'] is None


class FakeRuntime:
    def __init__(self, source, labels=True):
        self.source, self.labels = source, labels
        self.calls, self.updates, self.reloads = [], [], []
        self.closed = False

    def collect(self, task, adapter, version, round_id, directory, *, mode, detector_mode):
        self.calls.append(dict(mode=mode, adapter=adapter, detector=detector_mode, split=task['split']))
        if mode != 'train':
            return [], eval_result(1)
        row = deepcopy(self.source)
        row['decision_id'] = f'{round_id}:sample'
        row['round_id'] = round_id
        if not self.labels:
            row['teacher_target'] = None
        return [row], dict(eval_result(None), mode='train', teacher_enabled=True)

    def update(self, examples, adapter, directory):
        self.updates.append((examples, adapter))
        return dict(status='exported', adapter='mock_adapter_'+str(len(self.updates)))

    def verify_reload(self, adapter, example, directory):
        self.reloads.append(adapter)
        return dict(valid_schema=True, terminated=True, mock=True)

    def close(self):
        self.closed = True


@pytest.mark.parametrize('labels', [True, False])
def test_two_round_empty_start_and_no_new_target_skip(tmp_path, labels):
    rows, *_ = collect(tmp_path/'source', decisions=1)
    runtime = FakeRuntime(rows[0], labels)
    config = dict(rounds=2, replay_examples=8, seed=0, source={}, detector={'mode':'shadow'},
                  evaluation={'minimum_success_rate':1})
    tasks = [TASK, dict(TASK, id='validation1', split='validation')]
    result = run_rounds(config, tasks, runtime, tmp_path/'rounds')
    assert runtime.calls[1]['adapter'] is None
    assert len(runtime.updates) == len(runtime.reloads) == (2 if labels else 0)
    if labels:
        assert len(runtime.updates[1][0]) == 2
        assert runtime.updates[1][1] == 'mock_adapter_1'
    assert runtime.closed and result['independent_improvement_proven'] is False
    assert not result['test_evaluated']


def test_all_five_groups_independent_and_identical_task_set(tmp_path):
    runtime = FakeRuntime(None)
    evaluate_groups({}, [dict(TASK, split='test')], runtime, tmp_path/'evaluation', 'mock_SK')
    assert [c['adapter'] for c in runtime.calls] == [None, None, 'mock_SK', 'mock_SK', 'mock_SK']
    assert [c['detector'] for c in runtime.calls] == ['off', 'active', 'off', 'active', 'rules']
    assert all(c['mode'] == 'eval' for c in runtime.calls)


def test_failed_evaluation_attempt_is_retained_not_zero_or_dropped(tmp_path):
    class Broken(FakeRuntime):
        def collect(self, *args, **kwargs):
            raise RuntimeError('setup failure')
    runtime = Broken(None)
    with pytest.raises(RuntimeError):
        evaluate_groups({}, [dict(TASK, split='test')], runtime, tmp_path/'evaluation', None, groups=('A',))
    saved = json.loads((tmp_path/'evaluation/partial_results.json').read_text())['A']
    assert saved['attempted'] == saved['unscored'] == saved['incompletely_metered_attempts'] == 1
    assert saved['actual_zero'] == 0 and saved['seconds_per_verified_success'] is None
    assert runtime.closed


def test_shipped_config_has_no_live_grant_and_excludes_main60():
    cfg = json.loads(Path('configs/dagger/direct.json').read_text())
    assert validate_config(cfg)['live_authorized'] is False
    cfg['splits']['test'].append(cfg['splits']['train'][0])
    with pytest.raises(ValueError):
        validate_config(cfg)


def test_real_process_bridge_without_vm_or_model(tmp_path):
    from stateguard.dagger.runtime import Worker
    config = dict(gui_python=sys.executable, agent_path=str(tmp_path/'absent_agent'),
                  harness_path=str(tmp_path/'absent_harness'))
    worker = Worker(config, tmp_path/'worker', Budget(grant(tmp_path)))
    try:
        with pytest.raises(RuntimeError, match='Unsupported bridge operation'):
            worker.request('invalid_no_side_effect')
    finally:
        worker.close()
    assert worker.process.poll() == 0
    assert not (tmp_path/'worker/owned_container.json').exists()


def test_optional_frozen_mas_instantiation_without_model_calls(monkeypatch):
    import os
    import inspect
    agent_path = os.environ.get('STATEGUARD_FROZEN_AGENT')
    if not agent_path:
        pytest.skip('Existing frozen GUI/MAS environment only; no model or VM calls')
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    monkeypatch.syspath_prepend(agent_path)
    monkeypatch.syspath_prepend(agent_path+'/vendor')
    monkeypatch.setenv('FUSION_LOCAL_ONLY', '1')
    from openai._base_client import SyncAPIClient
    def no_http(*args, **kwargs):
        raise AssertionError('CPU interface inspection must not query a model')
    monkeypatch.setattr(SyncAPIClient, '_send_request', no_http)
    from mm_agents.structagent.loop import StructAgent
    assert 'env' in inspect.signature(StructAgent.predict).parameters
    assert 'wall_step_idx' in inspect.signature(StructAgent.predict).parameters
    agent = StructAgent(model='vllm_qwen35-vl', verifier_model='vllm_qwen35-27b', max_tokens=1500,
        temperature=0, top_p=.9, enable_done_auditor=True, done_auditor_model='vllm_qwen35-27b',
        done_auditor_max_per_task=3, enable_stuck_diagnosis_injection=True)
    import logging
    agent.reset(logging.getLogger('cpu_dagger_interface_check'))
    assert 'screenshot_bytes' in inspect.signature(agent._pa_call_actor).parameters
