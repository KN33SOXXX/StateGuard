"""Public, deterministic response contract for the paired GUI/office experiment."""
import json
import re


SERVED_CONTEXT_TOKENS = 32768
MAX_COMPLETION_TOKENS = 2048
MAX_PROMPT_TOKENS = SERVED_CONTEXT_TOKENS - MAX_COMPLETION_TOKENS

TOOLS = ('cli_run', 'open_app', 'office_tool', 'edit_json')
GUI = ('click', 'doubleClick', 'rightClick', 'moveTo', 'dragTo', 'hotkey', 'press', 'write', 'scroll', 'wait')
APP_NAMES = ('libreoffice_writer', 'libreoffice_calc', 'libreoffice_impress', 'vs_code', 'chrome', 'os',
             'writer', 'calc', 'impress', 'vscode', 'code', 'google_chrome', 'chromium', 'terminal')
FIELDS = {
    'click': ('x', 'y', 'duration', 'button'), 'doubleClick': ('x', 'y', 'duration', 'button'),
    'rightClick': ('x', 'y'), 'moveTo': ('x', 'y', 'duration'), 'dragTo': ('x', 'y', 'duration', 'button'),
    'hotkey': ('keys',), 'press': ('key',), 'write': ('text', 'interval'),
    'scroll': ('clicks', 'x', 'y'), 'wait': ('seconds',),
    'cli_run': ('command', 'background', 'wait_seconds'), 'open_app': ('app', 'file_path'),
    'office_tool': ('name', 'arguments'), 'edit_json': ('path', 'operation', 'data'),
}
ALIASES = {
    'cli_run': {'cmd': 'command'}, 'open_app': {'application': 'app', 'appname': 'app', 'path': 'file_path'},
    'office_tool': {'toolname': 'name', 'args': 'arguments', 'parameters': 'arguments'},
    'edit_json': {'filepath': 'path'}, 'write': {'message': 'text'},
}
OPS = {item.replace('_', '').lower(): item for item in (*GUI, *TOOLS)}
EXAMPLES = {
    'click': {'x': 210, 'y': 180}, 'doubleClick': {'x': 210, 'y': 180},
    'rightClick': {'x': 210, 'y': 180}, 'moveTo': {'x': 210, 'y': 180},
    'dragTo': {'x': 210, 'y': 180, 'duration': 0.4}, 'hotkey': {'keys': ['ctrl', 's']},
    'press': {'key': 'enter'}, 'write': {'text': 'Report'}, 'scroll': {'clicks': -2}, 'wait': {'seconds': 1},
    'cli_run': {'command': 'ls .'}, 'open_app': {'app': 'libreoffice_writer', 'file_path': 'draft.odt'},
    'office_tool': {'name': 'calc_new_sheet', 'arguments': '{"name":"Scratch","position":"end"}'},
    'edit_json': {'path': '~/.config/Code/User/keybindings.json', 'operation': 'remove_entry_by_key',
                  'data': '{"key":"ctrl+alt+7"}'},
}


def compact(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def sampling(mode='native'):
    if mode != 'native':
        raise ValueError('Stage 6B requires native thinking')
    return dict(enable_thinking=True, temperature=0., top_p=1., max_tokens=MAX_COMPLETION_TOKENS, seed=0)


class InvalidFinal(ValueError):
    """The message is a fixed public diagnostic code."""


def unique(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise InvalidFinal('conflicting_fields')
        obj[key] = value
    return obj


def bad_number(_):
    raise InvalidFinal('nonfinite_number')


def key_id(key):
    return re.sub(r'[_ -]', '', key).lower()


def named(obj, names, aliases=None):
    if not isinstance(obj, dict):
        raise InvalidFinal('expected_object')
    lookup = {key_id(name): name for name in names}
    lookup.update(aliases or {})
    pairs = []
    for key, value in obj.items():
        if key_id(key) not in lookup:
            raise InvalidFinal('unknown_field')
        pairs.append((lookup[key_id(key)], value))
    return unique(pairs)


def balanced_objects(text):
    """Find outermost objects, respecting JSON quoted strings and escapes."""
    depth = 0
    start = None
    quoted = escaped = False
    found = []
    for index, char in enumerate(text):
        if depth and quoted:
            if escaped:
                escaped = False
            elif char == '\\':
                escaped = True
            elif char == '"':
                quoted = False
        elif char == '{':
            if not depth:
                start = index
            depth += 1
        elif char == '"' and depth:
            quoted = True
        elif char == '}':
            depth -= 1
            if depth < 0:
                raise InvalidFinal('unbalanced_json')
            if not depth:
                found.append((start, index + 1))
    if depth:
        raise InvalidFinal('unbalanced_json')
    return found


def extract(text):
    if not isinstance(text, str) or not text.strip():
        raise InvalidFinal('empty_public_final')
    tags = list(re.finditer(r'</?think\s*>', text, re.I))
    if tags:
        kinds = [m[0].lower().startswith('</') for m in tags]
        # The chat template may supply the first opening tag. An open,
        # nested, or out-of-order private segment is never an action source.
        if kinds not in ([True], [False, True]):
            raise InvalidFinal('unclosed_or_ambiguous_thinking')
        text = text[tags[-1].end():]
    text = text.strip()
    if not text:
        raise InvalidFinal('empty_public_final')
    if '```' in text:
        match = re.fullmatch(r'([^`]*?)```(?:json)?\s*([\s\S]*?)\s*```([^`]*?)', text, re.I)
        if not match or any(c in match[1] + match[3] for c in '{}'):
            raise InvalidFinal('ambiguous_fence')
        body, method = match[2], 'markdown_fence'
    else:
        spans = balanced_objects(text)
        if len(spans) != 1 or spans[0][1] != len(text):
            raise InvalidFinal('missing_or_ambiguous_final_object')
        start, end = spans[0]
        if any(c in text[:start] for c in '[]'):
            raise InvalidFinal('expected_object')
        body, method = text[start:end], 'json' if start == 0 else 'trailing_object'
    try:
        obj = json.loads(body, object_pairs_hook=unique, parse_constant=bad_number)
    except json.JSONDecodeError:
        raise InvalidFinal('invalid_json') from None
    if not isinstance(obj, dict):
        raise InvalidFinal('expected_object')
    return obj, method


def op_name(raw):
    if not isinstance(raw, dict):
        return None
    tags = [v for k, v in raw.items() if key_id(k) in ('op', 'action', 'type')]
    return OPS.get(key_id(tags[0])) if len(tags) == 1 and isinstance(tags[0], str) else None


def action_op(raw):
    op = op_name(raw)
    if op is None:
        raise InvalidFinal('missing_or_unknown_operation')
    rest = [(k, v) for k, v in raw.items() if key_id(k) not in ('op', 'action', 'type')]
    # The native office_tool.arguments is its actual payload. GUI and other
    # tools accept an explicit named-argument wrapper. Collisions always fail.
    pairs = []
    for k, value in rest:
        if op != 'office_tool' and key_id(k) in ('args', 'arguments', 'parameters'):
            if not isinstance(value, dict):
                raise InvalidFinal('invalid_parameter_wrapper')
            pairs.extend(value.items())
        else:
            pairs.append((k, value))
    fields = named(unique(pairs), FIELDS[op], ALIASES.get(op))
    if op == 'open_app' and isinstance(fields.get('app'), str):
        app = re.sub(r'[ -]', '_', fields['app'].strip().lower())
        if app in APP_NAMES:
            fields['app'] = app
    encoded = {'office_tool': 'arguments', 'edit_json': 'data'}.get(op)
    if encoded and isinstance(fields.get(encoded), (list, dict)):
        fields[encoded] = compact(fields[encoded])
    return {'op': op, **fields}


def clean_choice(choice):
    finish = choice.get('finish_reason')
    info = {'status': 'incomplete_generation', 'extraction': None, 'proposed_tools': [], 'tool_semantic_rejected': False}
    msg = choice.get('message') or {}
    visible = msg.get('content')
    info['separate_reasoning_nonempty'] = any(isinstance(msg.get(k), str) and bool(msg[k].strip())
                                             for k in ('reasoning', 'reasoning_content'))
    info['public_content_nonempty'] = isinstance(visible, str) and bool(visible.strip())
    info['inline_think_tag'] = isinstance(visible, str) and bool(re.search(r'</?think\s*>', visible, re.I))
    if finish != 'stop':
        return '', info
    try:
        obj, info['extraction'] = extract((choice.get('message') or {}).get('content'))
        # Inspect only explicit operation tags in the public final, even when
        # another atom or an unrelated envelope field makes the decision invalid.
        lists = [v for k, v in obj.items() if key_id(k) == 'actions' and isinstance(v, list)]
        if len(lists) == 1:
            info['proposed_tools'] = [{'kind': name, 'name': name} for a in lists[0]
                                      if (name := op_name(a)) in TOOLS]
        obj = named(obj, ('mode', 'actions'))
        if not isinstance(obj.get('mode'), str) or not isinstance(obj.get('actions'), list):
            raise InvalidFinal('wrong_decision_shape')
        if obj['mode'].upper() not in ('ACT', 'PROBE', 'FINISH', 'ABSTAIN'):
            raise InvalidFinal('unknown_mode')
        atoms = []
        for atom in obj['actions']:
            try:
                atoms.append(action_op(atom))
            except InvalidFinal:
                info['tool_semantic_rejected'] |= op_name(atom) in TOOLS
                raise
        info['status'] = 'parsed'
        return compact(dict(mode=obj['mode'].upper(), actions=atoms)), info
    except InvalidFinal as exc:
        info['status'] = str(exc)
        return '', info
    except (ValueError, OverflowError, RecursionError):
        info['status'] = 'invalid_json_value'
        return '', info


def public_response(raw):
    """Keep public actions and scalar diagnostics. Never read a private reasoning field."""
    source = json.loads(raw)
    choices = []
    for ch in source['choices']:
        content, diagnostic = clean_choice(ch)
        finish = ch.get('finish_reason')
        choices.append(dict(index=ch.get('index', 0), finish_reason=finish if finish in ('stop', 'length') else 'other',
                            message=dict(role='assistant', content=content), stage6b=diagnostic))
    usage = source.get('usage') or {}
    counts = {k: usage[k] for k in ('prompt_tokens', 'completion_tokens', 'total_tokens')
              if type(usage.get(k)) is int and usage[k] >= 0}
    return compact(dict(choices=choices, usage=counts)).encode()


def install_student(base_policy, group, receipt_dir, *, reasoning_mode, domain, task_id):
    from .stage6b_adapter import student_context
    return student_context(base_policy, group, receipt_dir, reasoning_mode, domain, task_id)


def install_desktop(base_policy, group, *, domain, task_id, check_containment=None):
    from .stage6b_adapter import desktop_context
    return desktop_context(base_policy, group, domain, task_id, check_containment)
