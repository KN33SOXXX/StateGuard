"""Process-local GUI teacher overlay for the external StructAgent decomposer and compiler."""
import ast
from collections import Counter, deque
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import re
from unittest.mock import patch


KEY_OPS = frozenset(('hotkey', 'press'))
ALIASES = {
    'return': 'enter', 'esc': 'escape', 'control': 'ctrl', 'option': 'alt',
    'arrowleft': 'left', 'arrowright': 'right', 'arrowup': 'up', 'arrowdown': 'down',
    'del': 'delete', 'pgup': 'pageup', 'pgdn': 'pagedown', 'spacebar': 'space',
    'super': 'win', 'command': 'win', 'cmd': 'win',
}
# Named guest keyboard keys, validated without importing a display-bound PyAutoGUI.
NAMED_KEYS = frozenset("""
alt altleft altright apps backspace browserback browserfavorites browserforward
browserhome browserrefresh browsersearch browserstop capslock clear convert ctrl
ctrlleft ctrlright decimal delete divide down end enter escape execute final
fn hanguel hangul hanja help home insert junja kana kanji launchapp1 launchapp2
launchmail launchmediaselect left modechange multiply nexttrack nonconvert numlock
pagedown pageup pause playpause prevtrack print printscreen prntscrn prtsc prtscr
right scrolllock select separator shift shiftleft shiftright sleep space stop
subtract tab up volumedown volumemute volumeup win winleft winright yen accept
add num0 num1 num2 num3 num4 num5 num6 num7 num8 num9
""".split()) | {f'f{i}' for i in range(1, 25)}


def normalize_keyboard_action(step):
    """Return a student operation and one to four validated, canonical guest keys."""
    op = step.get('action')
    fields = [name for name in ('key', 'keys', 'args') if name in step]
    if op not in KEY_OPS or len(fields) != 1:
        raise ValueError('missing_or_conflicting_key_arguments')
    value = step[fields[0]]
    if fields[0] == 'args' and isinstance(value, (list, tuple)) and len(value) == 1:
        value = value[0]
    if isinstance(value, str):
        if value in ('+', ' '):
            value = [value]
        else:
            value = value.strip()
            # Ctrl++ denotes a chord ending in the literal plus key.
            if value.endswith('++'):
                value = re.split(r'\s*\+\s*|\s+', value[:-2]) + ['+']
            else:
                value = re.split(r'\s*\+\s*|\s+', value)
    if not isinstance(value, (list, tuple)) or not 1 <= len(value) <= 4:
        raise ValueError('invalid_key_count')
    keys = []
    for item in value:
        if not isinstance(item, str):
            raise ValueError('invalid_key_name')
        key = 'space' if item == ' ' else item.strip().lower()
        key = ALIASES.get(key, key)
        if key not in NAMED_KEYS and not (len(key) == 1 and 33 <= ord(key) <= 126):
            raise ValueError('invalid_key_name')
        keys.append(key)
    if op == 'press' and len(keys) != 1:
        raise ValueError('press_requires_one_key')
    return ('press' if len(keys) == 1 else 'hotkey'), tuple(keys)


def _actor_json(content):
    if not isinstance(content, str):
        return None
    text = content.rsplit('</think>', 1)[-1].strip()
    # Parse a full object before searching for arrays: a lone {..,"keys":[..]}
    # otherwise looks like a top-level array of strings to the upstream parser.
    start = re.search(r'[\[{]', text)
    if start:
        try:
            body = text[start.start():]
            value, end = json.JSONDecoder().raw_decode(body)
        except ValueError:
            return None
        if body[end:].strip() not in ('', '```'):
            return None
        if isinstance(value, dict):
            return [value]
        if isinstance(value, list):
            return value
    return None


def actor_response_evidence(content):
    """Enumerate physical actor intents independently of parser acceptance and retry."""
    if isinstance(content, list):
        content = '\n'.join(block['text'] for block in content if isinstance(block, dict)
                            and isinstance(block.get('text'), str))
    steps = _actor_json(content)
    status = 'parsed'
    if steps is None:
        text = content.rsplit('</think>', 1)[-1] if isinstance(content, str) else ''
        # A missing final array bracket can leave every inner object intact.
        # Count those physical intents, while still rejecting the reply in parse().
        stripped = text.strip()
        if stripped.startswith('[') and stripped.endswith('}'):
            try:
                steps = json.loads(stripped + ']')
            except ValueError:
                pass
        if steps is None:
            marker = re.search(r'"action"\s*:\s*"(?:press|hotkey)"', text)
            return dict(parse_status='unparsed', raw_intents=[], unparsed_keyboard_marker=bool(marker))
        status = 'truncated_array'
    return dict(parse_status=status, raw_intents=[
        dict(index=i, op=s['action']) for i, s in enumerate(steps)
        if isinstance(s, dict) and s.get('action') in ('hotkey', 'press')
    ], unparsed_keyboard_marker=False)


def _wire_action(line):
    try:
        call = ast.parse(line, mode='eval').body
        if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name):
            raise ValueError
        step = {'action': call.func.id}
        if call.args:
            step['args'] = [ast.literal_eval(arg) for arg in call.args]
        for kw in call.keywords:
            if kw.arg not in ('key', 'keys', 'args') or kw.arg in step:
                raise ValueError
            step[kw.arg] = ast.literal_eval(kw.value)
        return normalize_keyboard_action(step)
    except (SyntaxError, ValueError, TypeError) as exc:
        raise ValueError('invalid_keyboard_wire') from exc


def source_evidence(actor, compiler):
    return {name: sha256(Path(path).read_bytes()).hexdigest() for name, path in (
        ('overlay_sha256', __file__), ('decomposer_sha256', actor.__file__),
        ('action_compile_sha256', compiler.__file__))}


@contextmanager
def gui_keyboard_overlay(actor, compiler, *, receipt_sink=None, get_call_id=lambda: None):
    """Patch the actual module globals looked up by the native worker; restore on exit."""
    native_parse = actor._parse_decomposer_response_with_diagnostics
    native_compose = actor._compose_action_line
    native_ast = compiler._parse_action_ast
    native_compile = compiler._to_pyautogui
    native_batch = compiler.ActionCompile._pa_parse_actor_response
    pending = deque()
    produced = []
    step_origins = {}

    def record(**row):
        if receipt_sink is not None:
            receipt_sink(row)

    def parse(text, **kwargs):
        pending.clear()
        step_origins.clear()
        source = _actor_json(text)
        if source is None:
            evidence = actor_response_evidence(text)
            if evidence['raw_intents'] or evidence['unparsed_keyboard_marker']:
                for raw in evidence['raw_intents']:
                    record(event='rejected', call_id=get_call_id(), index=raw['index'],
                           raw_op=raw['op'], reason='unparsed_keyboard_reply')
                return [], ['unparsed_keyboard_reply']
            steps, rejected = native_parse(text, **kwargs)
            if any(step.get('action') in KEY_OPS for step in steps):
                return [], [*rejected, 'unparsed_keyboard_reply']
            return steps, rejected
        indices = [i for i, step in enumerate(source) if isinstance(step, dict)
                   and step.get('action') in ('press', 'hotkey')]
        if any(isinstance(step, dict) and 'action' in step and not isinstance(step['action'], str)
               for step in source):
            return [], ['invalid_action_name']
        steps, rejected = native_parse(json.dumps(source), **kwargs)
        keys = [step for step in steps if step.get('action') in KEY_OPS]
        if len(keys) != len(indices):
            if indices and not rejected:
                raise ValueError('native_keyboard_allowlist_mismatch')
        invalid = []
        call_id = get_call_id()
        for index, step in zip(indices, keys):
            origin = dict(call_id=call_id, index=index, raw_op=step['action'])
            try:
                normalized = normalize_keyboard_action(step)
            except ValueError as exc:
                invalid.append(step['action'])
                record(event='rejected', **origin, reason=str(exc))
            else:
                step_origins[id(step)] = (origin, normalized)
        if rejected or invalid:
            return [], [*rejected, *invalid]  # Native actor retries the entire response once.
        for i, step in enumerate(steps):
            if step.get('action') == 'right_click':
                step['action'] = 'right_single'
            # A trailing newline/submit on type plus an explicit Enter is one submit.
            if step.get('action') == 'type' and i + 1 < len(steps):
                following = step_origins.get(id(steps[i + 1]))
                if following and following[1] == ('press', ('enter',)):
                    step.pop('submit', None)
                    value = step.get('text')
                    if isinstance(value, str):
                        step['text'] = re.sub(r'(?:\n|\\n)+$', '', value)
        return steps, []

    def compose(step, **kwargs):
        if step.get('action') == 'right_click':
            return native_compose(dict(step, action='right_single'), **kwargs)
        if step.get('action') not in KEY_OPS:
            return native_compose(step, **kwargs)
        op, keys = normalize_keyboard_action(step)
        origin = step_origins.get(id(step))
        if origin:
            pending.append(origin)
        return f'press(key={keys[0]!r})' if op == 'press' else f'hotkey(keys={list(keys)!r})'

    def parse_ast(line):
        if re.match(r'^\s*(?:press|hotkey)\s*\(', line):
            op, keys = _wire_action(line.strip())
            params = {'key': keys[0]} if op == 'press' else {'keys': list(keys)}
            return {'function': op, 'args': params}
        return native_ast(line)

    def compile_one(action_type, inputs, *args, **kwargs):
        if action_type not in KEY_OPS:
            return native_compile(action_type, inputs, *args, **kwargs)
        op, keys = normalize_keyboard_action(dict(inputs, action=action_type))
        code = 'import pyautogui\npyautogui.' + op + '(' + ', '.join(map(repr, keys)) + ')'
        if pending and pending[0][1] == (op, keys):
            origin, _ = pending.popleft()
            produced.append((code, dict(**origin, compiled_op=op)))
        return code

    def compile_batch(instance, *args, **kwargs):
        produced.clear()
        codes = native_batch(instance, *args, **kwargs)
        returned = Counter(codes)
        for code, origin in produced:
            if returned[code] > 0:
                record(event='compiled', **origin)
                returned[code] -= 1
        return codes

    cls = compiler.ActionCompile
    with (patch.object(actor, '_ALLOWED_ACTIONS', actor._ALLOWED_ACTIONS | {'press', 'right_click'}),
          patch.object(actor, '_parse_decomposer_response_with_diagnostics', parse),
          patch.object(actor, '_compose_action_line', compose),
          patch.object(compiler, '_parse_action_ast', parse_ast),
          patch.object(compiler, '_to_pyautogui', compile_one),
          patch.object(cls, '_pa_parse_action_ast', staticmethod(parse_ast)),
          patch.object(cls, '_pa_to_pyautogui', staticmethod(compile_one)),
          patch.object(cls, '_pa_parse_actor_response', compile_batch)):
        yield
