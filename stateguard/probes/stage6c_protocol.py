"""Public Protocol V2 for a visible screen description, intended action and desktop response."""
from contextlib import contextmanager
from contextvars import ContextVar
import json
import re

from . import stage6b_protocol as paired


SERVED_CONTEXT_TOKENS = paired.SERVED_CONTEXT_TOKENS
MAX_COMPLETION_TOKENS = 640
MAX_PROMPT_TOKENS = SERVED_CONTEXT_TOKENS - MAX_COMPLETION_TOKENS
MODES = ('json_object', 'prompt_only')
_VALIDATOR = ContextVar('stage6c_bound_validator', default=None)
_KEYWORDS = {
    'Expecting property name enclosed in double quotes': 'unquoted_key',
    "Expecting ',' delimiter": 'expected_comma', "Expecting ':' delimiter": 'expected_colon',
    'Expecting value': 'expected_value', 'Extra data': 'extra_data',
    'Invalid control character at': 'invalid_control_character', 'Invalid \\escape': 'invalid_escape',
    'Unterminated string starting at': 'unterminated_string', 'Invalid \\uXXXX escape': 'invalid_unicode_escape',
}


def sampling(mode):
    if mode not in MODES:
        raise ValueError('Unknown measured response format')
    return dict(enable_thinking=False, temperature=0., top_p=1., seed=0, max_tokens=MAX_COMPLETION_TOKENS)


def response_format(mode):
    sampling(mode)
    return {'type': 'json_object'} if mode == 'json_object' else None


def short_thought(value):
    if not isinstance(value, str) or not value.strip() or any(ord(c) < 32 for c in value):
        raise paired.InvalidFinal('invalid_thought')
    # The prompt requests ordinary English. Count contiguous word forms and
    # count East Asian characters separately when a response omits spaces.
    text = value.strip()
    segmented = re.sub(r'([\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af])', r' \1 ', text)
    words = re.findall(r"[^\W_]+(?:['’\-][^\W_]+)*", segmented, re.UNICODE)
    pieces = re.split(r'(?<!\d)\.(?:\.+)?|\.(?!\d)|[!?。！？]+', text)
    if not words or len(words) > 40 or sum(bool(s.strip()) for s in pieces) > 2:
        raise paired.InvalidFinal('thought_size_limit')
    return text


def canonical_target(thought, decision):
    """Canonical UTF-8 training target for a validated V2 decision; no EOS or newline."""
    if set(decision) != {'mode', 'actions'}:
        raise paired.InvalidFinal('wrong_decision_shape')
    ops = []
    for atom in decision['actions']:
        name = atom['op']
        fields = paired.FIELDS[name]
        if set(atom) - {'op', *fields}:
            raise paired.InvalidFinal('unknown_field')
        ops.append({'op': name, **{k: atom[k] for k in fields if k in atom}})
    return paired.compact({'thought': short_thought(thought), 'mode': decision['mode'], 'actions': ops})


def canonical_target_bytes(thought, decision):
    return canonical_target(thought, decision).encode('utf-8')


def shape(text):
    """Mask every scalar and token, retaining only JSON punctuation and its offsets."""
    masked = []
    quoted = escaped = False
    for ch in text:
        if quoted:
            if escaped:
                escaped = False
            elif ch == '\\':
                escaped = True
            elif ch == '"':
                quoted = False
                masked.append('"')
                continue
            masked.append('*')
        else:
            if ch == '"':
                quoted = True
            masked.append(ch if ch in '{}[],:"' else (' ' if ch.isspace() else '*'))
    return ''.join(masked)


def failure(raw, reason, *, error=None, pos=None, private=False):
    masked = '*' * len(raw) if private else shape(raw)
    return dict(reason=reason, json_error_msg=error or reason, json_error_pos=pos, raw_len=len(raw),
                raw_head_120=masked[:120], raw_tail_120=masked[-120:])


@contextmanager
def validation_scope(validator):
    token = _VALIDATOR.set(validator)
    try:
        yield
    finally:
        _VALIDATOR.reset(token)


def decode(raw):
    start = len(raw) - len(raw.lstrip())
    text = raw.strip()
    if text.startswith('```'):
        match = re.fullmatch(r'```(?:json)?\s*(.*?)\s*```', text, re.I | re.S)
        if not match:
            raise paired.InvalidFinal('invalid_json_fence')
        start += match.start(1)
        text = match[1]
    try:
        obj = json.loads(text, object_pairs_hook=paired.unique, parse_constant=paired.bad_number)
    except json.JSONDecodeError as exc:
        # JSONDecodeError messages are mapped to constants; the document,
        # exception repr and faulty scalar are never written to disk.
        raise json.JSONDecodeError(exc.msg, raw, start + exc.pos) from None
    return obj


def classify_choice(ch, validator):
    message = ch.get('message')
    raw = message.get('content') if isinstance(message, dict) else None
    raw = raw if isinstance(raw, str) else ''
    diag = dict(valid_schema=False, envelope_valid=False, proposed_tools=[], tool_semantic_rejected=False)
    finish = ch.get('finish_reason')
    inline_private = bool(re.search(r'</?think\s*>', raw, re.I))
    try:
        if finish != 'stop':
            raise paired.InvalidFinal('incomplete_generation')
        if inline_private:
            raise paired.InvalidFinal('private_channel_marker')
        obj = decode(raw)
        if not isinstance(obj, dict):
            raise paired.InvalidFinal('wrong_decision_shape')
        raw_actions = obj.get('actions')
        if isinstance(raw_actions, list):
            diag['proposed_tools'] = [{'kind': op, 'name': op} for atom in raw_actions
                                      if (op := paired.op_name(atom)) in paired.TOOLS]
        if next(iter(obj), None) != 'thought' or set(obj) != {'thought', 'mode', 'actions'}:
            raise paired.InvalidFinal('thought_first_contract')
        thought = short_thought(obj['thought'])
        if not isinstance(obj['mode'], str) or not isinstance(raw_actions, list):
            raise paired.InvalidFinal('wrong_decision_shape')
        mode = obj['mode'].upper()
        if mode not in ('ACT', 'PROBE', 'FINISH', 'ABSTAIN'):
            raise paired.InvalidFinal('unknown_mode')
        atoms = []
        for atom in raw_actions:
            try:
                atoms.append(paired.action_op(atom))
            except paired.InvalidFinal:
                diag['tool_semantic_rejected'] = paired.op_name(atom) in paired.TOOLS
                raise
        if len(atoms) > 5 or (diag['proposed_tools'] and len(atoms) != 1):
            raise paired.InvalidFinal('v2_action_count_or_mixed_tool')
        action = {'mode': mode, 'actions': atoms}
        # JSON normalization may encounter a non-finite numeric literal (1e999).
        normalized = paired.compact(action)
        decision, envelope, semantic, reason, proposals = validator(action, normalized)
        diag.update(envelope_valid=envelope, tool_semantic_rejected=semantic, proposed_tools=proposals)
        if decision is None:
            raise paired.InvalidFinal(reason)
        diag.update(valid_schema=True, reason=None)
        return canonical_target(thought, decision), diag
    except json.JSONDecodeError as exc:
        err = _KEYWORDS.get(exc.msg, 'json_syntax_error')
        diag.update(failure(raw, 'invalid_json', error=err, pos=exc.pos))
    except paired.InvalidFinal as exc:
        diag.update(failure(raw, str(exc), private=inline_private))
    except (OverflowError, RecursionError, ValueError):
        diag.update(failure(raw, 'invalid_json_value', private=inline_private))
    return '', diag


def public_response(raw):
    """Used by the meter *before* its archival copy. Only a validated final retains text."""
    source = json.loads(raw)
    validator = _VALIDATOR.get()
    if validator is None:
        raise RuntimeError('No registered Protocol V2 validation scope')
    choices = source.get('choices')
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        raise ValueError('Expected one backend choice')
    ch = choices[0]
    text, diagnostic = classify_choice(ch, validator)
    finish = ch.get('finish_reason')
    choice = dict(index=0, finish_reason=finish if finish in ('stop', 'length') else 'other',
                  message=dict(role='assistant', content=text), stage6c=diagnostic)
    usage = source.get('usage') or {}
    counts = {k: usage[k] for k in ('prompt_tokens', 'completion_tokens', 'total_tokens')
              if type(usage.get(k)) is int and usage[k] >= 0}
    return paired.compact(dict(choices=[choice], usage=counts)).encode()


def install_student(base_policy, group, receipt_dir, *, reasoning_mode, domain, task_id):
    from .stage6c_adapter import student_context
    return student_context(base_policy, group, receipt_dir, reasoning_mode, domain, task_id)


def install_desktop(base_policy, group, *, domain, task_id, check_containment=None):
    from .stage6b_adapter import desktop_context
    return desktop_context(base_policy, group, domain, task_id, check_containment)
