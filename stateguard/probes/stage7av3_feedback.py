"""Rejections belong to the student's prompt, never to executed transitions or detector features."""
from collections import deque
from contextlib import contextmanager
from functools import partial
import json
from unittest.mock import patch

from stateguard.dagger import policy
from .stage6b_adapter import InputContextError


_SHAPE = 'Use the documented JSON keys and action signature, or choose a visible GUI action.'
_OFFICE = 'Choose an exact office function listed for this application and supply its required arguments.'
_HINT = {
    'path_outside_workspace': 'Use the task document in an allowed guest folder, or use the visible file chooser.',
    'expected_one_local_path': 'Supply a single local task path, or select the file in the GUI.',
    'unsupported_find_expression': 'Use a documented local file-search form, or search in the visible file manager.',
    'unsupported_shell_syntax': 'Use a documented local file operation, or use the visible file manager.',
    'native_office_policy': 'Choose an offered local office operation with its listed arguments, or use the GUI.',
    'native_office_arguments': _OFFICE,
    'local_file_command': 'Choose a listed local file operation or use the visible file manager.',
    'invalid_tool_signature': 'Use one listed tool with its documented parameter names and types, or use the GUI.',
    'v2_action_count_or_mixed_tool': 'Use either one offered tool or one to five GUI actions.',
    'mode_actions_mismatch': 'Use ACT with actions, or use an empty actions array for a non-ACT mode.',
    'incomplete_generation': 'Return one short complete JSON decision and a brief public description.',
    'gui_action_policy': 'Use a documented GUI action with its required keys or native pixel coordinates.',
    'thought_first_contract': 'Place thought first, then mode and actions, in one JSON object.',
    'invalid_thought': 'Put one short public description of the visible screen in the thought field.',
    'private_channel_marker': 'Return one JSON object beginning with a brief public description of the screen.',
    **dict.fromkeys(('action_schema', 'conflicting_fields', 'expected_object', 'invalid_json',
                     'invalid_json_fence', 'invalid_json_value', 'invalid_parameter_wrapper',
                     'missing_or_unknown_operation', 'nonfinite_number', 'unknown_field', 'unknown_mode',
                     'wrong_decision_shape', 'schema_invalid'), _SHAPE),
}


def rejection(diagnostic):
    reason = diagnostic['reason']
    if reason not in _HINT:
        reason = 'schema_invalid'
    hint = _HINT[reason]
    kinds = {op['kind'] for op in diagnostic.get('semantic_rejected_ops', ())}
    if 'office_tool' in kinds and reason in ('native_office_policy', 'invalid_tool_signature'):
        hint = _OFFICE
    return reason, f'REJECTED ({reason}): {hint}'


class RejectionHistory:
    """One instance per registered attempt. Real events and rejections share an eight-item window."""
    def __init__(self):
        self.rejections = deque(maxlen=8)
        self.presented = ()
        self.history_marker = None

    @contextmanager
    def for_prompt(self, base, snapshot):
        if not self.rejections:
            yield
            return
        actual = snapshot.data()['actual_history']
        # A rejection observed after N public events sorts after event N, before event N+1.
        items = [(i+1, 0, actual[i]) for i in range(max(0, len(actual)-8), len(actual))]
        recent = sorted(items + list(self.rejections), key=lambda x: x[:2])[-8:]
        self.presented = tuple(call for _, call, _ in recent if call)
        self.history_marker = None
        if not self.presented:
            yield
            return
        executed = [entry for _, call, entry in recent if not call]
        display = [entry for _, _, entry in recent]
        self.history_marker = '\nActual history:\n'+json.dumps(display)+'\nOwn memory:\n'
        feedback = base.tool_feedback

        def tool_results(data):
            return feedback(dict(data, actual_history=executed))

        # The frozen worker imports student_messages at render time. Only this
        # synchronous render uses the augmented view; the snapshot stays immutable.
        render = partial(policy.student_messages, display_history=display)
        with patch.object(policy, 'student_messages', render), patch.object(base, 'tool_feedback', tool_results):
            yield

    def confirm_prompt(self, messages):
        if self.history_marker is not None:
            content = messages[-1]['content']
            if not any(p.get('type')=='text' and self.history_marker in p['text'] for p in content):
                raise InputContextError('rejection_history_missing_from_request')

    prepare_prompt = confirm_prompt

    def describe_rejection(self, diagnostic, snapshot):
        return rejection(diagnostic)

    def record(self, call, snapshot, diagnostic):
        valid = diagnostic['valid_schema']
        reason = None
        if not valid:
            reason, hint = self.describe_rejection(diagnostic, snapshot)
            after = len(snapshot.data()['actual_history'])
            self.rejections.append((after, call, {'policy_call': call, 'feedback': hint}))
        return dict(policy_call=call, snapshot_id=snapshot.id, valid_schema=valid, reason_code=reason,
                    action_sha256=diagnostic['action_sha256'], presented_rejection_calls=list(self.presented),
                    feedback_for_policy_call=call-1 if call-1 in self.presented else None)
