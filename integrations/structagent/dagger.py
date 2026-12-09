"""Concrete bridges to the installed frozen StructAgent/DesktopEnv stack.

Only the training oracle imports MAS. The independent student runtime does not
construct its planner, verifier, task graph, repair engine or model clients.
"""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
import copy
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import time
import uuid

from stateguard.dagger.actions import action_code, from_mas_actions
from stateguard.dagger.contracts import Observation, Progress, canonical
from stateguard.dagger.export_filter import recovery_wait_response
from stateguard.dagger.teacher import TeacherLabel


class DesktopAdapter:
    native_size = (1920, 1080)
    initial_frame_retries = 5
    initial_frame_interval = 3.0

    def __init__(self, env, directory, *, public_checkpoint=None, native_acceptance=False,
                 task_id=None, attempt=None, capture_control_boxes=False):
        self.env, self.directory = env, Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        self.sequence = 0
        self.public_checkpoint = public_checkpoint
        self.native_acceptance = native_acceptance
        self.capture_control_boxes = capture_control_boxes
        self.task_id = task_id
        self.attempt = attempt or uuid.uuid4().hex
        self.initial_frame_pending = True

    def _capture_native_frame(self, initial):
        from io import BytesIO
        from PIL import Image

        phase = 'initial_reset' if initial else 'post_action'
        retries = self.initial_frame_retries if initial else 0
        started = time.monotonic()
        for retry_index in range(retries + 1):
            image = self.env.controller.get_screenshot()
            width = height = mode = None
            size = len(image) if isinstance(image, (bytes, bytearray, memoryview)) else 0
            reason = 'empty_or_missing_frame'
            if size:
                try:
                    with Image.open(BytesIO(image)) as decoded:
                        width, height = decoded.size
                        mode = decoded.mode
                        if decoded.size == self.native_size:
                            decoded.verify()
                            reason = 'accepted'
                        else:
                            reason = 'wrong_dimensions'
                except (OSError, SyntaxError, ValueError) as exc:
                    reason = f'decode_error: {type(exc).__name__}: {exc}'
            valid = reason == 'accepted'
            terminal = not valid and retry_index == retries
            row = dict(task_id=self.task_id, attempt=self.attempt, phase=phase, sequence=self.sequence,
                       retry_index=retry_index, width=width, height=height, mode=mode, bytes_len=size,
                       expected_width=self.native_size[0], expected_height=self.native_size[1],
                       elapsed_seconds=time.monotonic()-started, valid=valid, terminal_failure=terminal,
                       reason=reason)
            with (self.directory/'frame_contract.jsonl').open('a', encoding='utf-8') as handle:
                handle.write(canonical(row)+'\n')
            if valid:
                return image
            if terminal:
                raise ValueError(f'Native image contract changed: {phase}, task={self.task_id}, '
                                 f'attempt={self.attempt}, frame={retry_index+1}, actual=({width}, {height}), '
                                 f'expected={self.native_size}, reason={reason}')
            time.sleep(self.initial_frame_interval)

    def observe(self):
        self.sequence += 1
        initial = self.initial_frame_pending
        self.initial_frame_pending = False
        image = self._capture_native_frame(initial)
        path = self.directory / f'observation_{self.sequence:05d}.png'
        path.write_bytes(image)
        raw_controls = None
        try:
            controls = self.env.controller.get_accessibility_tree()
            if isinstance(controls, dict):
                controls = controls.get('AT_SPI', controls.get('accessibility_tree', ''))
            if not isinstance(controls, str):
                controls = ''
            raw_controls = controls
            # The frozen head expects linearized public control rows, not XML.
            if controls.lstrip().startswith('<'):
                from mm_agents.structagent.utils.a11y_tree.accessibility_tree_handle import linearize_accessibility_tree
                controls = linearize_accessibility_tree(controls, platform='Ubuntu')
        except Exception as exc:
            controls = ''
            with (self.directory/'observation_errors.jsonl').open('a') as handle:
                handle.write(canonical(dict(sequence=self.sequence, a11y_error=repr(exc)))+'\n')
        observation = Observation(self.sequence, str(path), hashlib.sha256(image).hexdigest(), controls)
        if self.capture_control_boxes:
            from stateguard.dagger.geometry import boxes_path, frame_boxes
            sidecar = boxes_path(path)
            sidecar.parent.mkdir(exist_ok=True)
            sidecar.write_text(canonical(frame_boxes(raw_controls, observation.image_sha256,
                                                     observation.sequence, self.native_size)))
        path.with_suffix('.json').write_text(canonical(asdict(observation)))
        return observation

    def execute(self, operation):
        # One primitive per environment transition, including wait. There is no
        # hidden MAS internal WAIT or unobserved remainder of a generated batch.
        self.initial_frame_pending = False
        code = action_code(dict(mode='ACT', actions=[operation]))
        result = self.env.controller.execute_python_command(code)
        ok = bool(result and result.get('status') == 'success' and result.get('returncode', 0) == 0)
        return dict(status='returned' if ok else 'execution_unknown', executed=ok,
                    code=code, tool_receipt=result, terminal=False)

    def check_progress(self, operation, before, after, receipt):
        if self.public_checkpoint:
            return self.public_checkpoint(operation, before, after, receipt)
        if not receipt.get('executed'):
            return Progress()
        evidence = (before.image_sha256, after.image_sha256)
        # Public checks are deliberately weaker than an acceptance verdict.
        # Scrolling to new controls is navigation, not proof of task completion.
        if operation['op'] == 'scroll' and before.controls and after.controls != before.controls:
            return Progress(evidence_refs=evidence, recovery_in_progress=True)
        if operation['op'] == 'wait' and any(word in after.controls.lower()
                for word in ('loading', 'progress bar', 'progressbar', 'please wait')):
            return Progress(evidence_refs=evidence, reasonable_wait=True)
        if (operation['op'] in {'click', 'doubleClick', 'rightClick', 'press', 'hotkey'}
                and before.controls and before.controls == after.controls
                and before.image_sha256 == after.image_sha256):
            return Progress('no_effect_supported', evidence)
        return Progress()

    def finish(self):
        if not self.native_acceptance:
            return dict(status='finish_claim_unverified', task_success=None, native_score=None)
        score = self.env.evaluate()
        return dict(status='native_scored', native_score=score, task_success=score == 1.0)

    def final_audit(self):
        if self.native_acceptance:
            return self.finish()
        return None

    def close(self):
        self.env.close()


class TeacherAccessError(RuntimeError):
    pass


class NeedsObservation(TeacherAccessError):
    pass


class SnapshotEnvironment:
    """No live VM, filesystem commands, network or side-effecting tool access."""
    def __init__(self, observation):
        self._observation = observation
        self.controller = self

    def get_screenshot(self):
        observation = Observation(**self._observation)
        observation.verify()
        return Path(observation.image).read_bytes()

    def get_accessibility_tree(self):
        return self._observation['controls']

    def _get_obs(self):
        return dict(screenshot=self.get_screenshot(), accessibility_tree=self.get_accessibility_tree(), terminal=None)

    def step(self, *args, **kwargs):
        raise NeedsObservation('Teacher requested a future transition; emit a public probe instead')

    def execute_python_command(self, *args, **kwargs):
        raise TeacherAccessError('Teacher labels cannot execute commands')

    def __getattr__(self, name):
        # Optional capability checks in the frozen MAS must see absent methods.
        raise AttributeError('Snapshot environment has no live capability: ' + name)


class TeacherMeter:
    def __init__(self, directory, max_http_calls, deadline, budget=None):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        self.max_calls, self.deadline, self.calls = max_http_calls, deadline, 0
        self.receipts = []
        self.budget = budget

    @contextmanager
    def installed(self):
        from openai._base_client import SyncAPIClient
        original = SyncAPIClient._send_request
        owner = self

        def measured(client, request, *, stream, **kwargs):
            from urllib.parse import urlparse
            address = urlparse(str(request.url))
            if address.hostname not in {'127.0.0.1', 'localhost'} or address.port not in {8110, 8112}:
                raise TeacherAccessError('Only the existing local MAS endpoints are allowed')
            if stream or owner.calls >= owner.max_calls or time.time() >= owner.deadline:
                raise TeacherAccessError('Teacher HTTP budget exhausted or unsupported streaming')
            if owner.budget:
                if owner.budget.remaining('teacher_http_calls') <= 0:
                    raise TeacherAccessError('Teacher HTTP allowance exhausted; no additional query')
                owner.budget.consume('teacher_http_calls')
            owner.calls += 1
            call_id = uuid.uuid4().hex
            started = time.monotonic()
            receipt = dict(call_id=call_id, status='failed', usage=None, elapsed_seconds=None)
            # Save raw prompt content, never credentials/authorization headers.
            (owner.directory/f'{call_id}.request.json').write_bytes(request.content)
            try:
                response = original(client, request, stream=False, **kwargs)
                response.read()
                raw = response.json()
                receipt.update(status='returned' if response.is_success else 'http_error',
                               http_status=response.status_code, raw=raw, usage=raw.get('usage'))
                return response
            except Exception as exc:
                receipt['error'] = repr(exc)
                raise
            finally:
                receipt['elapsed_seconds'] = time.monotonic()-started
                owner.receipts.append(receipt)
                (owner.directory/f'{call_id}.response.json').write_text(canonical(receipt))
        SyncAPIClient._send_request = measured
        try:
            yield
        finally:
            SyncAPIClient._send_request = original


GUI_ONLY_PLANNER_NOTICE = (
    '\n[GUI-ONLY STUDENT PROTOCOL] The student executes ONLY single-step GUI primitives '
    '(click, doubleClick, rightClick, moveTo, dragTo, write, press, hotkey, scroll, wait). '
    'NEVER plan or emit open_app, cli_run, edit_json, bash commands, python scripts (_cmd=..., import ...), '
    'or LibreOffice calc_*/writer_*/impress_* structured actions. '
    'Switch apps using a visible dock icon, the Applications menu, or a keyboard shortcut.\n'
)

# The native decomposer uses different operation names from the student. Its caller
# appends model-specific coordinate instructions after rendering this template.
GUI_LABEL_ACTOR_TEMPLATE = """[GUI-ONLY] Emit exactly one JSON object per action in a single array for the current screenshot.
Subgoal: {subgoal}
Completed subgoals: {completed_subgoals}
Remaining subgoals: {remaining_subgoals}
Choose these screenshot-grounded actions:
- click, left_double, right_click (also right_single): target (a visible element) and point
- drag: start_target, end_target, start_point, end_point
- type: text to insert in the focused field
- press: key for a single key, such as enter, tab, escape or backspace
- hotkey: keys such as ["ctrl","s"], or key such as "ctrl+s"
- scroll: direction, anchor_target, anchor_point
- wait if the current UI is still loading
- impossible with a reason if no step can be grounded
When typed text needs submission in an address bar, terminal or dialog, follow type in the
same array with {"action":"press","key":"enter"} (press("enter")). Submit once. For a
multiline editing task or a field that only needs filling, leave submission to the task.
To switch or launch apps, use a visible dock icon, an Applications menu or a keyboard shortcut.
"""

# Names in the native actor's Thought/Action wire format, before script generation.
GUI_LABEL_OPERATIONS = frozenset({
    'click', 'left_single', 'left_double', 'right_single', 'hover', 'drag',
    'type', 'press', 'hotkey', 'scroll', 'wait', 'finished', 'impossible',
})


@contextmanager
def measured_native_perceiver(loop, module, row, meter, calls):
    # One snapshot-only worker owns the native module for the lifetime of this call.
    # Its input already contains the trimmed public AT-SPI format. The native XML
    # linearizer would otherwise parse these public rows as XML and discard them.
    original_rows, original_perceive = loop._linearize_obs_a11y, module.perceive
    frame = row['observation']

    def public_rows(obs, max_items=300):
        controls = (obs or {}).get('accessibility_tree')
        if controls and controls == frame['controls'] and controls.startswith('tag\ttext\tstate'):
            lines = controls.splitlines()
            return '\n'.join(lines[:max_items]+(['...'] if len(lines)>max_items else []))
        return original_rows(obs, max_items=max_items)

    def measured(**kwargs):
        actual = hashlib.sha256(kwargs['screenshot_bytes']).hexdigest()
        if actual != frame['image_sha256']:
            raise TeacherAccessError('Native perceiver received a different frame')
        start = len(meter.receipts)
        event = dict(image_sha256=actual, sequence=frame['sequence'], returned_snapshot=False)
        calls.append(event)
        try:
            result = original_perceive(**kwargs)
            event['returned_snapshot'] = result is not None
            return result
        finally:
            event['http_calls'] = len(meter.receipts)-start

    loop._linearize_obs_a11y, module.perceive = public_rows, measured
    try:
        yield
    finally:
        loop._linearize_obs_a11y, module.perceive = original_rows, original_perceive


class FusionTeacherBackend:
    """Rebuild a training-private MAS state from actual student history each query."""
    def __init__(self, directory, *, max_http_calls, deadline, budget=None,
                 gui_only=True, cache_ledger=True, perceiver_enabled=False):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        self.meter = TeacherMeter(self.directory/'transport_meter', max_http_calls, deadline, budget)
        self.gui_only = bool(gui_only)
        self.cache_ledger = bool(cache_ledger)
        self.perceiver_enabled = bool(perceiver_enabled)
        self._ledger_cache = {}
        self.config_summary = dict(
            gui_only=self.gui_only,
            cache_ledger=self.cache_ledger,
            perceiver_enabled=self.perceiver_enabled,
        )
        (self.directory/'teacher_config.json').write_text(canonical(self.config_summary))

    def _make_label_agent(self, StructAgent, hashes):
        gui_only = self.gui_only

        class LabelAgent(StructAgent):
            def _pa_advance_or_finish(self, ctx, plan, planner_decision, last_subgoal_done):
                bound = getattr(self, '_dagger_terminal_frame', None)
                if bound is None or ctx.step_idx <= 0 or planner_decision != 'DONE':
                    return super()._pa_advance_or_finish(ctx, plan, planner_decision, last_subgoal_done)
                actual = hashlib.sha256(ctx.obs['screenshot']).hexdigest()
                if actual != bound['image_sha256']:
                    raise TeacherAccessError('Task-level DONE cites a different frame')
                proof = dict(bound, source='native_task_planner', mode='DONE', disposition='interrupted')
                self._dagger_terminal_proposal = proof
                result = super()._pa_advance_or_finish(ctx, plan, planner_decision, last_subgoal_done)
                if self.all_done_after_step is True:
                    proof['disposition'] = 'accepted'
                elif result == ('DONE rejected by ledger; deferring to next turn for replan.', ['WAIT']):
                    proof['disposition'] = 'ledger_deferred_wait'
                else:
                    proof['disposition'] = 'replanned'
                return result

            def _load_decomposer_system_template(self):
                if gui_only:
                    return GUI_LABEL_ACTOR_TEMPLATE
                return super()._load_decomposer_system_template()

            def _pa_parse_actor_response(self, response, *args, **kwargs):
                # Match the native compiler's Action: delimiter and blank-line batch framing.
                # Reject an entire mixed batch before any wrapper is compiled.
                if gui_only and 'Action:' in response and '<impossible>' not in response.lower():
                    for step in response.rsplit('Action:', 1)[1].strip().split('\n\n'):
                        operation = step.partition('(')[0].strip()
                        if operation not in GUI_LABEL_OPERATIONS:
                            raise TeacherAccessError(f'Unsupported GUI label operation: {operation}')
                return super()._pa_parse_actor_response(response, *args, **kwargs)

            def _init_plan_rule_3c(self):
                if gui_only:
                    return ''
                return super()._init_plan_rule_3c()

            def _init_plan_domain_block(self):
                if gui_only:
                    return GUI_ONLY_PLANNER_NOTICE
                return super()._init_plan_domain_block()

            def _pa_call_actor_points(self, instruction, subgoal, screenshot_bytes, screen_size):
                if not gui_only:
                    return super()._pa_call_actor_points(instruction, subgoal, screenshot_bytes, screen_size)
                # Mask domain to a GUI-only non-LibreOffice domain during actor prompting/parsing so
                # CODING_ROUTE, cli_run/edit_json, and calc_*/writer_*/impress_* script ops are disabled.
                prev_domain = getattr(self, '_current_domain', None)
                prev_gate = os.environ.get('DOMAIN_CODING_GATE')
                os.environ['DOMAIN_CODING_GATE'] = '1'
                self._current_domain = 'gimp'
                try:
                    return super()._pa_call_actor_points(instruction, subgoal, screenshot_bytes, screen_size)
                finally:
                    self._current_domain = prev_domain
                    if prev_gate is None:
                        os.environ.pop('DOMAIN_CODING_GATE', None)
                    else:
                        os.environ['DOMAIN_CODING_GATE'] = prev_gate

            def _pa_call_actor(self, instruction, subgoal, screenshot_bytes, image_size):
                hashes.append(hashlib.sha256(screenshot_bytes).hexdigest())
                return super()._pa_call_actor(instruction, subgoal, screenshot_bytes, image_size)

        return LabelAgent

    def label(self, snapshot):
        # Import lazily: independent evaluation never loads this class's MAS.
        import logging
        from mm_agents.structagent.loop import StructAgent
        row = snapshot.data()
        start = len(self.meter.receipts)
        hashes = []

        prev_perceiver = os.environ.get('PERCEIVER_ENABLED')
        prev_gate = os.environ.get('DOMAIN_CODING_GATE')
        os.environ['PERCEIVER_ENABLED'] = '1' if self.perceiver_enabled else '0'
        if self.gui_only:
            os.environ['DOMAIN_CODING_GATE'] = '1'
        try:
            LabelAgent = self._make_label_agent(StructAgent, hashes)
            agent = LabelAgent(model='vllm_qwen35-vl', verifier_model='vllm_qwen35-27b',
                max_tokens=1500, temperature=0, top_p=.9, enable_done_auditor=True,
                done_auditor_model='vllm_qwen35-27b', done_auditor_max_per_task=3,
                enable_stuck_diagnosis_injection=True)
            agent.reset(logging.getLogger('dagger_teacher'))
            agent.use_perceiver = self.perceiver_enabled
            agent._related_apps = [row['domain']]
            agent._current_domain = row['domain']
            agent._vm_ip = None
            label_dir = self.directory/snapshot.id
            label_dir.mkdir(exist_ok=False)
            agent._results_dir = str(label_dir)
            agent._task_id = row['task_id']

            cache_key = (row['task_id'], (row.get('scope') or {}).get('episode_id'))
            ledger_cache_hit = False
            if self.cache_ledger and cache_key in self._ledger_cache:
                agent.ledger = copy.deepcopy(self._ledger_cache[cache_key])
                ledger_cache_hit = True

            public_env = SnapshotEnvironment(row['observation'])
            instruction = (row['instruction'] + '\nTRAINING LABEL REQUEST: rebuild your private plan for the '
                'CURRENT observation. Previous actual execution history (not teacher suggestions):\n' +
                canonical(row['actual_history']) + '\nStudent public memory:\n' + canonical(row['student_memory']) +
                '\nExisting progress feedback:\n' + canonical(row['progress_alert']))
            if self.gui_only:
                instruction += GUI_ONLY_PLANNER_NOTICE
            label = TeacherLabel(snapshot.id)
            raw = dict(snapshot_id=snapshot.id,
                teacher_state='cached_ledger_synced_from_actual_history' if ledger_cache_hit else 'rebuilt_from_actual_history',
                ledger_cache_hit=ledger_cache_hit,
                teacher_config=self.config_summary,
                environment_access='snapshot_only', student_candidate_supplied=False)
            try:
                track = self.perceiver_enabled and self.gui_only
                perceiver_calls = []
                context = nullcontext()
                if track:
                    from mm_agents.structagent import loop
                    from mm_agents.structagent.perception import perceiver
                    agent._dagger_terminal_frame = dict(snapshot_id=snapshot.id,
                        image_sha256=row['observation']['image_sha256'], sequence=row['observation']['sequence'])
                    context = measured_native_perceiver(loop, perceiver, row, self.meter, perceiver_calls)
                with self.meter.installed(), context:
                    response, codes = agent.predict(instruction, public_env._get_obs(), env=public_env,
                        wall_step_idx=len(row['actual_history']))
                if self.cache_ledger and getattr(agent, 'ledger', None) is not None:
                    self._ledger_cache[cache_key] = copy.deepcopy(agent.ledger)
                # The native runner exits before executing the placeholder returned
                # alongside all_done_after_step. Preserve the actual terminal claim.
                done = getattr(agent, 'all_done_after_step', False) is True
                raw.update(response=response, codes=codes, actor_image_hashes=hashes, all_done_after_step=done)
                action = from_mas_actions(['DONE'] if done else codes)
                if (not hashes and not done) or any(h != row['observation']['image_sha256'] for h in hashes):
                    raise TeacherAccessError('Actor used a different/annotated observation or no actor state')
                label = TeacherLabel(snapshot.id, 'expert_labeled', action,
                    [row['observation']['image_sha256']], alignment='supported_by_student_input')
                if action['mode'] == 'PROBE':
                    label.recovery_wait = recovery_wait_response(response)
            except NeedsObservation as exc:
                if self.cache_ledger and getattr(agent, 'ledger', None) is not None:
                    self._ledger_cache[cache_key] = copy.deepcopy(agent.ledger)
                raw['observation_request'] = str(exc)
                label = TeacherLabel(snapshot.id, 'expert_labeled', dict(mode='PROBE', actions=[]),
                    [row['observation']['image_sha256']], alignment='supported_by_student_input', reason=str(exc),
                    recovery_wait=False)
            except Exception as exc:
                if self.cache_ledger and getattr(agent, 'ledger', None) is not None:
                    self._ledger_cache[cache_key] = copy.deepcopy(agent.ledger)
                raw['error'] = repr(exc)
                label.reason = repr(exc)
        finally:
            if prev_perceiver is None:
                os.environ.pop('PERCEIVER_ENABLED', None)
            else:
                os.environ['PERCEIVER_ENABLED'] = prev_perceiver
            if prev_gate is None:
                os.environ.pop('DOMAIN_CODING_GATE', None)
            else:
                os.environ['DOMAIN_CODING_GATE'] = prev_gate
        receipts = self.meter.receipts[start:]
        totals = [(r['usage'] or {}).get('total_tokens') for r in receipts]
        label.query_cost = dict(http_calls=len(receipts),
            failed_calls=sum(r['status'] != 'returned' for r in receipts),
            tokens_known=sum(value for value in totals if type(value) is int),
            usage_unknown=sum(type(value) is not int for value in totals),
            seconds=sum(r['elapsed_seconds'] for r in receipts), maintenance_included=True,
            ledger_cache_hit=ledger_cache_hit,
            perceiver_enabled=self.perceiver_enabled,
            gui_only=self.gui_only)
        if track:
            raw['perceiver_calls'] = perceiver_calls
            label.query_cost.update(perceiver_invocations=len(perceiver_calls),
                perceiver_http_calls=sum(e['http_calls'] for e in perceiver_calls),
                perceiver_returned_snapshots=sum(e['returned_snapshot'] for e in perceiver_calls))
            proof = getattr(agent, '_dagger_terminal_proposal', None)
            if proof is not None:
                raw['terminal_proposal'] = proof
                label.query_cost['terminal_proposal'] = proof
        raw['label'] = label.to_dict()
        (label_dir/'label.json').write_text(canonical(raw))
        return label
