"""Public Protocol V2 for a visible screen description, intended action and desktop response."""
from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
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


def thought_metrics(value):
    if not isinstance(value, str):
        return dict(thought_word_count=None, thought_char_count=None, thought_sentence_count=None,
                    thought_soft_budget_exceeded=None)
    # Apply the exact historical word and sentence segmentation only as a
    # measurement in 6C-v2. Character count includes all original whitespace.
    segmented = re.sub(r'([\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af])', r' \1 ', value.strip())
    words = len(re.findall(r"[^\W_]+(?:['’\-][^\W_]+)*", segmented, re.UNICODE))
    pieces = re.split(r'(?<!\d)\.(?:\.+)?|\.(?!\d)|[!?。！？]+', value.strip())
    sentences = sum(bool(s.strip()) for s in pieces)
    return dict(thought_word_count=words, thought_char_count=len(value), thought_sentence_count=sentences,
                thought_soft_budget_exceeded=words > 40 or sentences > 2)


def short_thought(value, *, soft=False):
    if not isinstance(value, str):
        raise paired.InvalidFinal('invalid_thought')
    if soft:
        return value
    if not value.strip() or any(ord(c) < 32 for c in value):
        raise paired.InvalidFinal('invalid_thought')
    metric = thought_metrics(value)
    if not metric['thought_word_count'] or metric['thought_soft_budget_exceeded']:
        raise paired.InvalidFinal('thought_size_limit')
    return value.strip()


def canonical_target(thought, decision, *, soft=False):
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
    target = paired.compact({'thought': short_thought(thought, soft=soft), 'mode': decision['mode'], 'actions': ops})
    # JSON can carry UTF-16 surrogate escapes even when the original Unicode
    # scalar cannot be printed directly as UTF-8. Preserve its exact value.
    return target.encode('utf-8', 'backslashreplace').decode('utf-8') if soft else target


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


def op_evidence(atom, index):
    op = paired.op_name(atom)
    return {'index': index, 'op': op, 'kind': op if op in paired.TOOLS else 'gui'} if op else None


def classify_choice(ch, validator, *, soft=False, normalize=None, fingerprint_actions=False):
    message = ch.get('message')
    raw = message.get('content') if isinstance(message, dict) else None
    raw = raw if isinstance(raw, str) else ''
    diag = dict(valid_schema=False, envelope_valid=False, proposed_tools=[], tool_semantic_rejected=False)
    if fingerprint_actions:
        diag['action_sha256'] = None
    if soft:
        diag.update(thought_metrics(None), thought_validation='string_only', proposed_ops=[],
                    semantic_rejected_ops=[], proposal_evidence='unavailable')
    finish = ch.get('finish_reason')
    inline_private = bool(re.search(r'</?think\s*>', raw, re.I))
    try:
        if finish != 'stop':
            raise paired.InvalidFinal('incomplete_generation')
        if inline_private and not soft:
            raise paired.InvalidFinal('private_channel_marker')
        try:
            obj = decode(raw)
        except (ValueError, RecursionError):
            # A fully parsed JSON document may quote the literal "<think>".
            # Standalone private blocks and mixed/ambiguous output can never
            # supply an action, even when they contain a valid-looking object.
            if inline_private:
                raise paired.InvalidFinal('private_channel_marker') from None
            raise
        if not isinstance(obj, dict):
            raise paired.InvalidFinal('wrong_decision_shape')
        if fingerprint_actions and isinstance(obj.get('mode'), str) and isinstance(obj.get('actions'), list):
            proposal = {'mode': obj['mode'], 'actions': obj['actions']}
            digest_input = json.dumps(proposal, sort_keys=True, separators=(',', ':'), allow_nan=False)
            diag['action_sha256'] = hashlib.sha256(digest_input.encode('ascii')).hexdigest()
        if normalize is not None:
            original = obj.get('actions')
            diag['input_action_count'] = len(original) if isinstance(original, list) else None
            obj, adjustments = normalize(obj)
            diag['normalizations'] = adjustments
        raw_actions = obj.get('actions')
        if soft:
            diag.update(thought_metrics(obj.get('thought')))
            if isinstance(raw_actions, list):
                recognized = [r for i, atom in enumerate(raw_actions) if (r := op_evidence(atom, i))]
                diag.update(proposed_ops=recognized,
                            proposal_evidence='complete' if len(recognized) == len(raw_actions) else 'partial')
                if normalize is not None and 'defer_gui_after_tool' in adjustments:
                    # Deferred GUI atoms were proposed but are never dispatched.
                    diag['proposed_ops'].extend(op_evidence(a, i) for i, a in enumerate(original[1:], 1))
        if isinstance(raw_actions, list):
            diag['proposed_tools'] = [{'kind': op, 'name': op} for atom in raw_actions
                                      if (op := paired.op_name(atom)) in paired.TOOLS]
        if next(iter(obj), None) != 'thought' or set(obj) != {'thought', 'mode', 'actions'}:
            raise paired.InvalidFinal('thought_first_contract')
        thought = short_thought(obj['thought'], soft=soft)
        if not isinstance(obj['mode'], str) or not isinstance(raw_actions, list):
            raise paired.InvalidFinal('wrong_decision_shape')
        mode = obj['mode'].upper()
        if mode not in ('ACT', 'PROBE', 'FINISH', 'ABSTAIN'):
            raise paired.InvalidFinal('unknown_mode')
        atoms = []
        for index, atom in enumerate(raw_actions):
            try:
                atoms.append(paired.action_op(atom))
            except paired.InvalidFinal:
                diag['tool_semantic_rejected'] = paired.op_name(atom) in paired.TOOLS
                if soft and (identified := op_evidence(atom, index)):
                    diag['semantic_rejected_ops'].append(identified)
                raise
        if len(atoms) > 5 or (diag['proposed_tools'] and len(atoms) != 1):
            raise paired.InvalidFinal('v2_action_count_or_mixed_tool')
        action = {'mode': mode, 'actions': atoms}
        # JSON normalization may encounter a non-finite numeric literal (1e999).
        normalized = paired.compact(action)
        decision, envelope, semantic, reason, proposals = validator(action, normalized)
        if soft:
            if not proposals:
                proposals = diag['proposed_tools']
            if semantic and len(atoms) == 1:
                diag['semantic_rejected_ops'] = [r for r in diag['proposed_ops'] if r['index'] == 0]
            elif decision is None and reason in ('gui_action_policy', 'action_schema'):
                # A failing multi-atom GUI decision does not implicate peers.
                # Recheck each GUI signature offline, never dispatching an action.
                for i, atom in enumerate(atoms):
                    if atom['op'] in paired.GUI:
                        one = dict(mode='ACT', actions=[atom])
                        if validator(one, paired.compact(one))[0] is None:
                            diag['semantic_rejected_ops'].append(op_evidence(atom, i))
        diag.update(envelope_valid=envelope, tool_semantic_rejected=semantic, proposed_tools=proposals)
        if decision is None:
            raise paired.InvalidFinal(reason)
        diag.update(valid_schema=True, reason=None)
        return canonical_target(thought, decision, soft=soft), diag
    except json.JSONDecodeError as exc:
        err = _KEYWORDS.get(exc.msg, 'json_syntax_error')
        diag.update(failure(raw, 'invalid_json', error=err, pos=exc.pos))
    except paired.InvalidFinal as exc:
        diag.update(failure(raw, str(exc), private=inline_private))
    except (OverflowError, RecursionError, ValueError):
        diag.update(failure(raw, 'invalid_json_value', private=inline_private))
    return '', diag


def public_response(raw, *, soft=False, normalize=None, fingerprint_actions=False):
    """Used by the meter *before* its archival copy. Only a validated final retains text."""
    source = json.loads(raw)
    validator = _VALIDATOR.get()
    if validator is None:
        raise RuntimeError('No registered Protocol V2 validation scope')
    choices = source.get('choices')
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        raise ValueError('Expected one backend choice')
    ch = choices[0]
    text, diagnostic = classify_choice(ch, validator, soft=soft, normalize=normalize, fingerprint_actions=fingerprint_actions)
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
