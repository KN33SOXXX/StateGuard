# Ported from the working 2026-11-30 imitation action contract; native pixels.
"""Lossless GUI action targets, in native desktop pixels, not teacher reasoning."""
import ast
import json
import math


def action_schema():
    number = {'type': 'number'}
    variants = []

    def variant(op, fields, required):
        variants.append(dict(type='object', properties={'op': {'const': op}, **fields},
                             required=['op', *required], additionalProperties=False))

    point = {'x': dict(type='number', minimum=0, maximum=1919),
             'y': dict(type='number', minimum=0, maximum=1079)}
    for op in ('click', 'doubleClick', 'rightClick', 'moveTo', 'dragTo'):
        fields = dict(point)
        if op != 'rightClick':
            fields['duration'] = dict(type='number', minimum=0, maximum=5)
        if op in ('click', 'doubleClick', 'dragTo'):
            fields['button'] = dict(type='string', enum=['left', 'right', 'middle'])
        variant(op, fields, ['x', 'y'])
    variant('hotkey', {'keys': dict(type='array', items={'type': 'string', 'minLength': 1},
                                   minItems=1, maxItems=4)}, ['keys'])
    variant('press', {'key': dict(type='string', minLength=1)}, ['key'])
    variant('write', {'text': dict(type='string', minLength=1, maxLength=500),
                      'interval': dict(type='number', minimum=0, maximum=1)}, ['text'])
    variant('scroll', {'clicks': dict(type='integer', minimum=-10, maximum=10), **point}, ['clicks'])
    variant('wait', {'seconds': dict(type='number', minimum=0, maximum=5)}, ['seconds'])
    return dict(type='object', properties={
        'mode': dict(type='string', enum=['ACT', 'PROBE', 'FINISH', 'ABSTAIN']),
        'actions': dict(type='array', items={'anyOf': variants}, maxItems=16)},
        required=['mode', 'actions'], additionalProperties=False)


def parse_action(text):
    import jsonschema
    value = json.loads(text)
    jsonschema.validate(value, action_schema())
    if bool(value['actions']) != (value['mode'] == 'ACT'):
        raise ValueError('Only ACT has nonempty actions')
    for action in value['actions']:
        for v in action.values():
            if isinstance(v, float) and not math.isfinite(v):
                raise ValueError('Nonfinite action number')
        if action['op'] == 'write' and not action['text'].isascii():
            raise ValueError('PyAutoGUI cannot faithfully type non-ASCII text')
        if action['op'] == 'scroll' and (('x' in action) != ('y' in action)):
            raise ValueError('Scroll coordinates must be a pair')
    return value


def classify_action(text, terminated):
    try:
        if not terminated:
            raise ValueError('Generation did not end with the configured EOS token')
        return dict(valid_schema=True, decision=parse_action(text), schema_error=None)
    except (ValueError, TypeError, KeyError) as error:
        return dict(valid_schema=False, decision=None, schema_error=str(error))
    except Exception as error:
        import jsonschema
        if not isinstance(error, jsonschema.ValidationError):
            raise
        return dict(valid_schema=False, decision=None, schema_error=error.message)


def action_code(decision):
    decision = parse_action(json.dumps(decision))
    if decision['mode'] != 'ACT':
        return None
    lines = ['import pyautogui', 'import time']
    for action in decision['actions']:
        fields = dict(action)
        op = fields.pop('op')
        if op == 'wait':
            lines.append(f"time.sleep({fields['seconds']!r})")
        elif op == 'hotkey':
            lines.append('pyautogui.hotkey(' + ', '.join(repr(k) for k in fields['keys']) + ')')
        else:
            if op == 'write':
                fields['message'] = fields.pop('text')
            if op == 'press':
                fields['keys'] = fields.pop('key')
            lines.append(f'pyautogui.{op}(' + ', '.join(f'{k}={v!r}' for k, v in fields.items()) + ')')
    return '\n'.join(lines)


def from_mas_actions(codes):
    """Parse only literal GUI calls. Never eval, drop code, or quantize coordinates."""
    if codes == ['DONE']:
        return dict(mode='FINISH', actions=[])
    if codes == ['FAIL']:
        return dict(mode='ABSTAIN', actions=[])
    if codes == ['WAIT']:
        return dict(mode='PROBE', actions=[])
    if not codes:
        raise ValueError('MAS supplied no executable final action')
    actions = []
    positional = {'click': ['x', 'y'], 'doubleClick': ['x', 'y'], 'rightClick': ['x', 'y'],
                  'moveTo': ['x', 'y'], 'dragTo': ['x', 'y'], 'scroll': ['clicks'],
                  'write': ['text'], 'press': ['key'], 'sleep': ['seconds']}
    for code in codes:
        if code == 'WAIT':
            raise ValueError('Mixed WAIT batch needs an explicit environment timing contract')
        for node in ast.parse(code).body:
            if isinstance(node, ast.Import) and all(a.name in {'pyautogui', 'time'} and not a.asname for a in node.names):
                continue
            if not isinstance(node, ast.Expr) or not isinstance(node.value, ast.Call):
                raise ValueError('Unsupported MAS statement: ' + ast.dump(node))
            call = node.value
            if not isinstance(call.func, ast.Attribute) or not isinstance(call.func.value, ast.Name):
                raise ValueError('Expected literal pyautogui/time call')
            module, op = call.func.value.id, call.func.attr
            if not ((module == 'time' and op == 'sleep') or (module == 'pyautogui' and op in {*positional, 'hotkey'} - {'sleep'})):
                raise ValueError(f'Unsupported MAS action: {module}.{op}')
            args = [ast.literal_eval(arg) for arg in call.args]
            fields = {}
            if op == 'hotkey':
                if call.keywords:
                    raise ValueError('Hotkey kwargs not supported')
                fields['keys'] = args
            else:
                if len(args) > len(positional[op]):
                    raise ValueError('Unsupported positional arguments')
                fields.update(zip(positional[op], args))
                for kw in call.keywords:
                    name = {'message': 'text', 'keys': 'key'}.get(kw.arg, kw.arg)
                    if name is None or name in fields:
                        raise ValueError('Duplicate or expanded argument')
                    fields[name] = ast.literal_eval(kw.value)
            actions.append(dict(op='wait' if op == 'sleep' else op, **fields))
    return parse_action(json.dumps(dict(mode='ACT', actions=actions)))


def action_prompt(instruction, history, domain):
    system = ('Control the desktop using only a compact JSON object with mode and actions. '
        'Coordinates are native pixels on the 1920x1080 screenshot, never normalized. '
        'ACT has one or more actions; PROBE, FINISH and ABSTAIN have an empty actions array. '
        'FINISH is only a claim and requires the original independent acceptance audit. '
        'Use literal GUI operations from this schema: ' + json.dumps(action_schema(), separators=(',', ':')))
    factual = [{k: row[k] for k in ('step', 'decision', 'feedback', 'schema_error') if k in row}
               for row in history[-2:]]
    return [dict(role='system', content=system), dict(role='user', content=(
        f'Application: {domain}\nTask: {instruction}\nActual executed history: '
        + json.dumps(factual, separators=(',', ':'))))]

