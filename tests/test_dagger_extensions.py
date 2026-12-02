from pathlib import Path
from types import SimpleNamespace
import json
import pytest

from stateguard.dagger.contracts import Observation, Scope, Snapshot, canonical
from stateguard.dagger.data import Aggregate
from stateguard.dagger.policy import ExceedsMaxSeqLenError, TeacherEndpointForbiddenError, VLLMStudent, encode_snapshot
from stateguard.dagger.teacher import QueryPolicy, TeacherFirewallError, TeacherLabel, TeacherOracle


def _make_snapshot(tmp_path, history=None, alert=None):
    from PIL import Image
    import hashlib
    img = tmp_path / 'raw.png'
    Image.new('RGB', (1920, 1080), (10, 20, 30)).save(img)
    sha = hashlib.sha256(img.read_bytes()).hexdigest()
    obs = Observation(sequence=10, image=str(img), image_sha256=sha, controls='push-button\tOK\tenabled')
    return Snapshot.build(
        task_id='t1', instruction='Click OK', domain='os',
        scope=Scope('ep1'), observation=obs, history=history or [],
        memory={}, progress_alert=alert, round_id=1, student_version='S0', split='train',
    )


def test_teacher_firewall_raises_runtime_error():
    with pytest.raises(RuntimeError):
        TeacherOracle(object(), mode='eval')
    with pytest.raises(RuntimeError):
        TeacherOracle(object(), mode='train', teacher_enabled=False)
    with pytest.raises(TeacherFirewallError):
        TeacherOracle(object(), mode='train', teacher_enabled=False)


def test_vllm_student_forbids_8112():
    with pytest.raises(RuntimeError):
        VLLMStudent('http://127.0.0.1:8112/v1', 'Qwen/Qwen3.5-27B')
    with pytest.raises(TeacherEndpointForbiddenError):
        VLLMStudent('http://localhost:8112/v1', 'Qwen/Qwen3.5-27B')
    client = VLLMStudent('http://127.0.0.1:8110/v1', 'Qwen/Qwen3.5-9B')
    assert client.max_prompt_length == 8192


def test_encode_snapshot_trims_history_only_and_raises_exceeds_max_seq_len(tmp_path):
    torch = pytest.importorskip('torch')
    hist = [dict(event=i, decision=dict(mode='ACT', actions=[dict(op='click', x=10, y=10)]),
                 executed_by='student', status='returned', after_ref='a'*64, observation_sequence=i)
            for i in range(1, 9)]
    snap = _make_snapshot(tmp_path, history=hist)

    class FakeProc:
        def apply_chat_template(self, messages, **kwargs):
            text = messages[-1]['content'][1]['text']
            length = 3000 + len(text)
            return dict(input_ids=torch.ones((1, length), dtype=torch.long), pixel_values=torch.ones(1, 3))

    proc = FakeProc()
    # Fits once older history is trimmed without touching pixel_values
    out = encode_snapshot(proc, snap, max_prompt_length=3500)
    assert 'pixel_values' in out and out['input_ids'].shape[-1] <= 3500
    # Still exceeds even with history_limit=0 -> explicit ExceedsMaxSeqLenError
    with pytest.raises(ExceedsMaxSeqLenError, match='exceeds_max_seq_len'):
        encode_snapshot(proc, snap, max_prompt_length=2000)


def test_query_policy_deduplicates_dead_loop(tmp_path):
    hist = [dict(event=1, decision=dict(mode='ACT', actions=[dict(op='click', x=5, y=5)]),
                 executed_by='student', status='returned', after_ref='b'*64, observation_sequence=1)]
    alert = dict(status='suspected_no_progress', level=1)
    snap = _make_snapshot(tmp_path, history=hist, alert=alert)
    qp = QueryPolicy(normal_probability=0.2, seed=0, first_round_probability=0.2, deduplicate_loops=True)
    q1 = qp.choose(snap, dict(valid_schema=True, decision=dict(mode='ACT', actions=[dict(op='click', x=5, y=5)])), 5)
    q2 = qp.choose(snap, dict(valid_schema=True, decision=dict(mode='ACT', actions=[dict(op='click', x=5, y=5)])), 4)
    assert q1['queried'] is True and q1['reason'] == 'event_priority'
    assert q2['queried'] is False and q2['reason'] == 'duplicate_dead_loop_state'


def test_aggregate_preserves_correction_pairs_sidecar(tmp_path):
    snap = _make_snapshot(tmp_path)
    sha = snap.data()['observation']['image_sha256']
    record = dict(
        decision_id='ep1:0', round_id=0, snapshot_id=snap.id, student_input=snap.data(),
        student_proposal=dict(valid_schema=True, decision=dict(mode='ACT', actions=[dict(op='click', x=1, y=2)])),
        teacher_query=dict(queried=True, probability=1.0, reason='event_priority'),
        teacher_target=TeacherLabel(snap.id, 'expert_labeled', dict(mode='ACT', actions=[dict(op='click', x=9, y=9)]),
                                    [sha], alignment='supported_by_student_input').to_dict(),
        stratum='stagnation',
    )
    agg = Aggregate(tmp_path / 'agg', dict(train=['t1'], calibration=[], validation=[], test=[]))
    ok, reason = agg.add(record)
    assert ok and reason is None
    assert 'student_proposal' not in agg.examples['ep1:0']
    pairs = [json.loads(l) for l in (tmp_path / 'agg/correction_pairs_audit.jsonl').read_text().splitlines()]
    assert len(pairs) == 1
    assert pairs[0]['student_proposal']['decision']['actions'][0]['x'] == 1
    assert pairs[0]['teacher_target']['actions'][0]['x'] == 9


# ---------------------------------------------------------------------------
# Step A.5: Targeted unit tests for A.1 - A.4
# ---------------------------------------------------------------------------

def _make_snapshot_with_controls(tmp_path, name, controls, *, history=None, alert=None, color=(10, 20, 30),
                                 task_id='t1', episode_id='ep1', seq=10, round_id=1):
    from PIL import Image
    import hashlib
    img = tmp_path / f'{name}.png'
    Image.new('RGB', (1920, 1080), color).save(img)
    sha = hashlib.sha256(img.read_bytes()).hexdigest()
    obs = Observation(sequence=seq, image=str(img), image_sha256=sha, controls=controls)
    return Snapshot.build(
        task_id=task_id, instruction='Click OK', domain='os',
        scope=Scope(episode_id), observation=obs, history=history or [],
        memory={}, progress_alert=alert, round_id=round_id, student_version='S0', split='train',
    )


def test_a1_active_mode_fires_rule_trigger_when_scored_below_threshold(tmp_path):
    """A.1.1: ModernBERT returning scored < threshold must NOT suppress repeated no_effect rule_trigger."""
    from stateguard.dagger.contracts import Progress
    from stateguard.dagger.stagnation import Controller, DetectorConfig, Window

    class LowScorer:
        version = 'frozen-low'
        runtime_versions = {}
        def score(self, *args, proposal=None):
            return 0.12  # well below threshold=0.6435

    snap0 = _make_snapshot_with_controls(tmp_path, 's0', 'push-button\tOK\tenabled', seq=1)
    snap1 = _make_snapshot_with_controls(tmp_path, 's1', 'push-button\tOK\tenabled', seq=2)
    snap2 = _make_snapshot_with_controls(tmp_path, 's2', 'push-button\tOK\tenabled', seq=3)
    obs0 = Observation(**snap0.data()['observation'])
    obs1 = Observation(**snap1.data()['observation'])
    obs2 = Observation(**snap2.data()['observation'])

    window = Window(Scope('ep_rule'), obs0)
    ctrl = Controller(DetectorConfig('active', 0.6435, 'cal-v1', patience=2, cooldown=2), LowScorer())
    click = dict(op='click', x=100, y=200)

    wid1 = window.append(1, 'pyautogui.click(100, 200)', obs1)
    r1 = ctrl.update(window_id=wid1, window=window, instruction='Click OK', event=1, action=click,
                     progress=Progress('no_effect_supported', (obs0.image_sha256, obs1.image_sha256)))
    assert r1['status'] == 'scored' and r1['p_stagnant'] == 0.12 and r1['next_alert'] is None

    wid2 = window.append(2, 'pyautogui.click(100, 200)', obs2)
    r2 = ctrl.update(window_id=wid2, window=window, instruction='Click OK', event=2, action=click,
                     progress=Progress('no_effect_supported', (obs1.image_sha256, obs2.image_sha256)))
    assert r2['status'] == 'scored' and r2['p_stagnant'] == 0.12
    assert r2['rule_trigger'] is True and r2['model_trigger'] is False
    assert r2['trigger_source'] == 'rule'
    assert r2['next_alert'] is not None
    assert r2['next_alert']['status'] == 'suspected_no_progress'
    assert r2['next_alert']['detector_unavailable'] is False


def test_a1_probe_preserves_window_and_triggers_on_consecutive_probes(tmp_path):
    """A.1.2: PROBE must not reset StagnationWindow/counts; >=2 consecutive PROBEs trigger stagnation alert."""
    from stateguard.dagger.collector import Collector, Limits
    from stateguard.dagger.contracts import Progress
    from stateguard.dagger.stagnation import Controller, DetectorConfig
    from PIL import Image
    import hashlib

    class ProbeEnv:
        def __init__(self, root):
            self.root = root
            self.seq = 0
            self.closed = False
        def observe(self):
            self.seq += 1
            p = self.root / f'p_{self.seq}.png'
            p.parent.mkdir(parents=True, exist_ok=True)
            Image.new('RGB', (1920, 1080), (self.seq, 0, 0)).save(p)
            sha = hashlib.sha256(p.read_bytes()).hexdigest()
            # Top-bar clock ticks every obs, actual UI controls unchanged
            controls = f'label\tDec 2 16:{self.seq:02d}\tenabled\npush-button\tSave\tenabled'
            return Observation(self.seq, str(p), sha, controls)
        def execute(self, op):
            return dict(status='returned', executed=True, terminal=False)
        def check_progress(self, op, before, after, receipt):
            return Progress('no_effect_supported', (before.image_sha256, after.image_sha256))
        def finish(self):
            return dict(status='finish_claim_unverified', task_success=None, native_score=None)
        def close(self):
            self.closed = True

    class ScriptedStudent:
        def __init__(self, decisions):
            self.decisions = list(decisions)
            self.seen_alerts = []
        def generate(self, snapshot):
            self.seen_alerts.append(snapshot.data()['progress_alert'])
            dec = self.decisions.pop(0)
            return dict(valid_schema=True, decision=dec, usage=dict(prompt_tokens=10, completion_tokens=5))

    class LowScorer:
        version = 'frozen-low'
        runtime_versions = {}
        def score(self, *args, proposal=None):
            return 0.10

    # Sequence: ACT(no_effect) -> PROBE -> PROBE (triggers alert!) -> ACT(no_effect, same click -> preserves ineffective=1 -> triggers!)
    click = dict(op='click', x=50, y=50)
    student = ScriptedStudent([
        dict(mode='ACT', actions=[click]),
        dict(mode='PROBE', actions=[]),
        dict(mode='PROBE', actions=[]),
        dict(mode='ACT', actions=[click]),
    ])
    ctrl = Controller(DetectorConfig('active', 0.6435, 'cal-v1', patience=2, cooldown=2), LowScorer())
    env = ProbeEnv(tmp_path / 'imgs')
    col = Collector(student, env, ctrl, Limits(4, 10, 0, 60), tmp_path / 'run', mode='eval')
    records, _ = col.run(dict(id='t_probe', instruction='Save file', domain='os', split='test'), episode_id='ep_p')

    # After decision 0 (ACT): ineffective=1, no alert
    assert records[0]['post_action_signal'][0]['next_alert'] is None
    # After decision 1 (1st PROBE): window NOT cleared, consecutive_probes=1, no alert yet
    assert records[1]['post_action_signal'][0]['consecutive_probes'] == 1
    assert records[1]['post_action_signal'][0]['next_alert'] is None
    # After decision 2 (2nd PROBE): triggers consecutive_probe stagnation alert!
    assert records[2]['post_action_signal'][0]['consecutive_probes'] == 2
    assert records[2]['post_action_signal'][0]['next_alert'] is not None
    assert records[2]['post_action_signal'][0]['next_alert']['trigger_source'] == 'consecutive_probe'
    # Decision 3 receives the PROBE stagnation alert in its prompt!
    assert student.seen_alerts[3] is not None
    assert student.seen_alerts[3]['observed_effect'] == 'consecutive_probe_no_progress'
    # Decision 3 executes ACT -> resets consecutive_probes to 0 and preserved last_action/ineffective!
    assert ctrl.consecutive_probes == 0
    assert records[3]['post_action_signal'][0]['rule_trigger'] is True


def test_a1_zero_alert_student_prompt_identical_across_modes(tmp_path):
    """A.1.3: When progress_alert is None, off/shadow/active/rules produce byte-identical student prompts."""
    from stateguard.dagger.collector import Collector, Limits
    from stateguard.dagger.contracts import Progress
    from stateguard.dagger.policy import student_messages
    from stateguard.dagger.stagnation import Controller, DetectorConfig
    from PIL import Image
    import hashlib

    img = tmp_path / 'fixed.png'
    Image.new('RGB', (1920, 1080), (1, 2, 3)).save(img)
    sha = hashlib.sha256(img.read_bytes()).hexdigest()

    class FixedEnv:
        def __init__(self):
            self.seq = 0
        def observe(self):
            self.seq += 1
            return Observation(self.seq, str(img), sha, 'push-button\tOK\tenabled')
        def execute(self, op):
            return dict(status='returned', executed=True, terminal=False)
        def check_progress(self, op, before, after, receipt):
            return Progress()
        def finish(self):
            return dict(status='finish_claim_unverified', task_success=None, native_score=None)
        def close(self):
            pass

    class CapturingStudent:
        def __init__(self):
            self.serialized_prompts = []
        def generate(self, snapshot):
            self.serialized_prompts.append(canonical(student_messages(snapshot)))
            return dict(valid_schema=True, decision=dict(mode='ACT', actions=[dict(op='click', x=10, y=10)]),
                        usage=dict(prompt_tokens=10, completion_tokens=5))

    class LowScorer:
        version = 'frozen-low'
        runtime_versions = {}
        def score(self, *args, proposal=None):
            return 0.05

    prompts_by_mode = {}
    for mode in ('off', 'shadow', 'active', 'rules'):
        cfg = (DetectorConfig('active', 0.6435, 'cal-v1') if mode == 'active' else DetectorConfig(mode))
        ctrl = Controller(cfg, LowScorer())
        student = CapturingStudent()
        col = Collector(student, FixedEnv(), ctrl, Limits(2, 5, 0, 60), tmp_path / f'mode_{mode}', mode='eval')
        col.run(dict(id='t_same', instruction='Do task', domain='os', split='test'), episode_id='ep_same')
        prompts_by_mode[mode] = student.serialized_prompts

    ref = prompts_by_mode['off']
    for mode in ('shadow', 'active', 'rules'):
        assert prompts_by_mode[mode] == ref, f'Prompt diverged for mode={mode}'


def test_a2_query_policy_clock_drift_dedup_and_new_screen_allowed(tmp_path):
    """A.2: Different image_sha256 (clock tick) with same clock-stripped controls hits dedup; new UI does not."""
    hist = [dict(event=1, decision=dict(mode='ACT', actions=[dict(op='click', x=5, y=5)]),
                 executed_by='student', status='returned', after_ref='b'*64, observation_sequence=1)]
    alert = dict(status='suspected_no_progress', level=1)
    s1 = _make_snapshot_with_controls(
        tmp_path, 'clk1', 'label\tDec 2 16:01\tenabled\npush-button\tApply\tenabled',
        history=hist, alert=alert, color=(10, 20, 30), seq=10,
    )
    # Different raw image pixels + minute changed in top bar, same underlying controls!
    s2 = _make_snapshot_with_controls(
        tmp_path, 'clk2', 'label\tDec 2 16:02\tenabled\npush-button\tApply\tenabled',
        history=hist, alert=alert, color=(11, 20, 30), seq=11,
    )
    assert s1.data()['observation']['image_sha256'] != s2.data()['observation']['image_sha256']
    # Genuine new UI screen (different controls)
    s3 = _make_snapshot_with_controls(
        tmp_path, 'newui', 'label\tDec 2 16:03\tenabled\npush-button\tConfirmDialog\tenabled',
        history=hist, alert=alert, color=(12, 20, 30), seq=12,
    )
    prop = dict(valid_schema=True, decision=dict(mode='ACT', actions=[dict(op='click', x=5, y=5)]))
    qp = QueryPolicy(normal_probability=0.2, seed=0, first_round_probability=0.2, deduplicate_loops=True)
    q1 = qp.choose(s1, prop, 5)
    q2 = qp.choose(s2, prop, 4)
    q3 = qp.choose(s3, prop, 4)
    assert q1['queried'] is True and q1['reason'] == 'event_priority'
    assert q2['queried'] is False and q2['reason'] == 'duplicate_dead_loop_state'
    assert q3['queried'] is True and q3['reason'] == 'event_priority'


def test_a4_aggregate_cluster_cap_and_action_distribution(tmp_path):
    """A.4.2: Cluster cap prunes >max_per_cluster identical (task, controls, target) even with clock drift."""
    agg = Aggregate(tmp_path / 'agg_cap', dict(train=['t1'], calibration=[], validation=[], test=[]), max_per_cluster=2)
    target_click = dict(mode='ACT', actions=[dict(op='click', x=100, y=200)])
    target_write = dict(mode='ACT', actions=[dict(op='write', text='hello')])

    def make_rec(idx, controls, target, color):
        snap = _make_snapshot_with_controls(tmp_path, f'c_{idx}', controls, color=color, seq=idx + 1)
        sha = snap.data()['observation']['image_sha256']
        return dict(
            decision_id=f'ep1:{idx}', round_id=0, snapshot_id=snap.id, student_input=snap.data(),
            student_proposal=dict(valid_schema=True, decision=dict(mode='ACT', actions=[dict(op='click', x=1, y=1)])),
            teacher_query=dict(queried=True, probability=1.0, reason='first_round_coverage'),
            teacher_target=TeacherLabel(snap.id, 'expert_labeled', target, [sha],
                                        alignment='supported_by_student_input').to_dict(),
            stratum='normal',
        )

    assert agg.add(make_rec(0, 'label\tDec 2 16:00\tenabled\npush-button\tOK\tenabled', target_click, (1, 0, 0))) == (True, None)
    assert agg.add(make_rec(1, 'label\tDec 2 16:01\tenabled\npush-button\tOK\tenabled', target_click, (2, 0, 0))) == (True, None)
    # 3rd sample in same cluster (only clock & pixels changed) must be pruned!
    assert agg.add(make_rec(2, 'label\tDec 2 16:02\tenabled\npush-button\tOK\tenabled', target_click, (3, 0, 0))) == (False, 'cluster_cap_exceeded')
    # Different target action in same state is a different cluster -> accepted!
    assert agg.add(make_rec(3, 'label\tDec 2 16:03\tenabled\npush-button\tOK\tenabled', target_write, (4, 0, 0))) == (True, None)

    summary = agg.write_export_summary(print_summary=False)
    assert summary['total_examples'] == 3
    assert summary['pruned_count'] == 1
    assert summary['pruned_reasons'] == {'cluster_cap_exceeded': 1}
    assert summary['ops'] == {'click': 2, 'write': 1}
    assert (tmp_path / 'agg_cap/pruned_clusters.jsonl').exists()
    assert (tmp_path / 'agg_cap/export_summary.json').exists()


def test_a4_training_fresh_lora_default_and_epoch_step_budget():
    """A.4.1: Default Fresh LoRA from S0 and 1.0-1.5 epoch step budget computation."""
    from stateguard.dagger.training import compute_training_steps, should_resume_adapter

    assert should_resume_adapter('/some/prev/adapter', {}) is False
    assert should_resume_adapter('/some/prev/adapter', {'resume_from_previous_adapter': False}) is False
    assert should_resume_adapter('/some/prev/adapter', {'resume_from_previous_adapter': True}) is True
    assert should_resume_adapter(None, {'resume_from_previous_adapter': True}) is False

    # Default epoch mode (target_epochs=1.25)
    assert compute_training_steps(22, {'gradient_accumulation_steps': 4}) == 7   # ceil(27.5/4) = 7 (~1.27 ep)
    assert compute_training_steps(80, {'gradient_accumulation_steps': 4}) == 25  # ceil(100/4) = 25 (1.25 ep)
    assert compute_training_steps(20, {'gradient_accumulation_steps': 4, 'target_epochs': 1.5}) == 8
    # Explicit fixed mode still honored
    assert compute_training_steps(22, {'step_budget_mode': 'fixed', 'updates_per_round': 3}) == 3


def test_a3_teacher_config_and_gui_only_override(tmp_path):
    """A.3: FusionTeacherBackend persists gui_only/cache_ledger/perceiver_enabled and strips CODING_ROUTE."""
    import re
    from integrations.structagent.dagger import FusionTeacherBackend
    from stateguard.dagger.runtime import worker_launch

    launch = worker_launch(
        dict(gui_python='python', agent_path='/a', harness_path='/h',
             teacher_environment={'PERCEIVER_ENABLED': '1'}),
        tmp_path,
        teacher=True,
        teacher_config=dict(gui_only=True, perceiver_enabled=False),
    )
    assert launch['env']['PERCEIVER_ENABLED'] == '0'
    assert launch['env']['DOMAIN_CODING_GATE'] == '1'

    backend = FusionTeacherBackend(tmp_path / 'teacher_out', max_http_calls=5, deadline=9999999999,
                                   gui_only=True, cache_ledger=True, perceiver_enabled=False)
    assert backend.config_summary == dict(gui_only=True, cache_ledger=True, perceiver_enabled=False)
    assert json.loads((tmp_path / 'teacher_out/teacher_config.json').read_text()) == backend.config_summary

    class FakeStructAgent:
        _CODING_ROUTE_BLOCK_RE = re.compile(r'\{\{#\s*CODING_ROUTE\s*#\}\}.*?\{\{#\s*END\s+CODING_ROUTE\s*#\}\}\n?', re.DOTALL)
        def _load_decomposer_system_template(self):
            return 'HEADER\n{{# CODING_ROUTE #}}\ncli_run allowed\n{{# END CODING_ROUTE #}}\nFOOTER'
        def _init_plan_rule_3c(self):
            return 'structured calc_* ops'
        def _init_plan_domain_block(self):
            return 'domain cli_run block'
        def _pa_call_actor_points(self, instruction, subgoal, screenshot_bytes, screen_size):
            return getattr(self, '_current_domain', None)

    LabelAgent = backend._make_label_agent(FakeStructAgent, [])
    ag = LabelAgent()
    ag._current_domain = 'libreoffice_writer'
    tpl = ag._load_decomposer_system_template()
    assert 'cli_run allowed' not in tpl and 'GUI-ONLY' in tpl
    assert ag._init_plan_rule_3c() == ''
    assert 'GUI-ONLY' in ag._init_plan_domain_block()
    # Inside actor points, domain is masked to gimp, then restored
    assert ag._pa_call_actor_points('inst', 'sub', b'img', (1920, 1080)) == 'gimp'
    assert ag._current_domain == 'libreoffice_writer'
