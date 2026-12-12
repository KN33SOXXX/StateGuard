"""Stage 7A B-Struct-v2. Canonicalize office syntax before the frozen semantic checks."""
from contextlib import contextmanager
from functools import lru_cache
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import sys
from unittest.mock import patch

from . import stage6b_adapter as paired
from . import stage6b_protocol as atoms
from . import stage6c_adapter as adapter
from . import stage6c_protocol as wire
from .stage6c_v2_protocol import canonical_target, canonical_target_bytes, install_desktop, validation_scope

SERVED_CONTEXT_TOKENS = 32768
MAX_COMPLETION_TOKENS = 1024
MAX_PROMPT_TOKENS = SERVED_CONTEXT_TOKENS - MAX_COMPLETION_TOKENS
_MANIFEST_SHA = {
    'train': '13eb6f2d3167fce2fee2aef8ceaed0f7447288df041ed277c5acf41090b9f841',
    'test': 'dc734dce1fadb5f8aefe90e73c04d7b3b7dfd3c0967da89e08784260a8a876bd',
}
_OFFICE_NAME = re.compile(r'(?:calc|writer|impress)_[a-z][a-z0-9_]*\Z')
_APP_FOR_EXTENSION = {
    '.docx': 'writer', '.doc': 'writer', '.odt': 'writer', '.rtf': 'writer',
    '.xlsx': 'calc', '.xls': 'calc', '.csv': 'calc', '.ods': 'calc',
    '.pptx': 'impress', '.ppt': 'impress', '.odp': 'impress',
}
_SIGNATURES = {
    'cli_run': 'cli_run(command, background?, wait_seconds?)',
    'open_app': 'open_app(app, file_path?)',
    'office_tool': 'office_tool(name, arguments=<JSON object>)',
    'edit_json': 'edit_json(path, operation, data=<JSON value>)',
}


def sampling(mode):
    if mode != 'json_object':
        raise ValueError('7A requires json_object')
    return dict(enable_thinking=False, temperature=0., top_p=1., seed=0, max_tokens=MAX_COMPLETION_TOKENS)


def response_format(mode):
    sampling(mode)
    return {'type': 'json_object'}


def system_prompt(menu, offered):
    rules = [
        'Use a single flat JSON decision. ACT.actions contains either 1-5 GUI atoms or exactly 1 offered tool. '
        'Never mix a tool and a GUI atom. Put each parameter on its action object only once.',
        'For FINISH, PROBE and ABSTAIN use an empty actions array. After a tool call observe its result '
        'before deciding on a GUI action.',
    ]
    if offered:
        rules.append('Offered tool signatures: ' + '; '.join(v for k, v in _SIGNATURES.items() if k in offered))
        if 'cli_run' in offered:
            rules.append('Example: {"thought":"I will list the local documents.","mode":"ACT",'
                         '"actions":[{"op":"cli_run","command":"ls ."}]}')
    return adapter.system_prompt(menu, offered) + '\n' + '\n'.join(rules)


def messages(base, snapshot, domain, task_id, offered, menu):
    return adapter.render_messages(base.messages, snapshot, 'B', domain, task_id, system_prompt(menu, offered))


@lru_cache(maxsize=1)
def _registered_domains():
    root = Path(__file__).resolve().parents[2] / 'manifests' / 'osworld_v1'
    domains = {}
    for split, digest in _MANIFEST_SHA.items():
        raw = (root / (split + '_manifest.json')).read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError('Unregistered OSWorld manifest')
        domains.update({r['id']: r['domain'] for r in json.loads(raw)['tasks']})
    return domains


@contextmanager
def binding(base, domain, task_id):
    """Bind one frozen task to its existing workspace or the guest Desktop default."""
    if _registered_domains().get(task_id) != domain or not domain:
        raise ValueError('Unregistered task/domain')
    tools = paired.tool_module(base)
    registered_domain, workspace = tools.REGISTRATION.get(task_id, (domain, tools.DESKTOP))
    if registered_domain != domain:
        raise ValueError('Office workspace and manifest domains differ')
    with patch.dict(tools.REGISTRATION, {task_id: (domain, workspace)}):
        tools.workspace(task_id, domain)
        offered = paired.task_tools(tools, domain, task_id)
        original = base.normalize_tool

        def checked(op, actual_domain, actual_id):
            if (actual_domain, actual_id) != (domain, task_id) or op['op'] not in offered:
                raise ValueError('Unregistered tool for this task')
            return original(op, actual_domain, actual_id)

        with patch.object(base, 'normalize_tool', checked), patch.object(tools, 'normalize_tool', checked):
            yield tools, offered


def _same(left, right):
    # In JSON true is distinct from 1. Compare nested objects independent of key order.
    return json.dumps(left, sort_keys=True) == json.dumps(right, sort_keys=True)


def _canonical_atom(raw, changes):
    if not isinstance(raw, dict):
        return raw
    tags = [v for k, v in raw.items() if atoms.key_id(k) in ('op', 'action', 'type')]
    if len(tags) != 1 or not isinstance(tags[0], str):
        return raw
    name = tags[0]
    fields = {k: v for k, v in raw.items() if atoms.key_id(k) not in ('op', 'action', 'type')}
    if _OFFICE_NAME.fullmatch(name):
        changes.append('native_office_name')
        if len(fields) == 1 and isinstance(fields.get('arguments'), dict):
            fields = fields['arguments']
        return {'op': 'office_tool', 'name': name, 'arguments': fields}
    op = atoms.op_name(raw)
    if op is None:
        return raw
    if op == 'office_tool' and set(fields) == {'arguments'}:
        wrapper = fields['arguments']
        if isinstance(wrapper, dict) and set(wrapper) == {'name', 'arguments'}:
            fields = wrapper
            changes.append('office_parameter_wrapper')
    aliases = {atoms.key_id(k): k for k in atoms.FIELDS[op]}
    aliases.update(atoms.ALIASES.get(op, {}))
    entries = []
    for k, v in fields.items():
        if op != 'office_tool' and atoms.key_id(k) in ('args', 'arguments', 'parameters'):
            if isinstance(v, str):
                try:
                    v = json.loads(v, object_pairs_hook=atoms.unique, parse_constant=atoms.bad_number)
                except ValueError:
                    return raw
                changes.append('encoded_parameter_object')
            if not isinstance(v, dict):
                return raw
            entries.extend(v.items())
        else:
            entries.append((k, v))
    result = {'op': op}
    for k, v in entries:
        key = aliases.get(atoms.key_id(k), k)
        if key in result:
            if not _same(v, result[key]):
                return raw  # Follow the original conflicting-fields diagnostic.
            changes.append('identical_parameter')
        else:
            result[key] = v
    if op == 'open_app' and isinstance(result.get('app'), str):
        label = result['app'].strip().lower()
        if label == 'visual studio code':
            result['app'] = 'vs_code'
            changes.append('application_display_name')
        elif label in ('libreoffice', 'soffice') and isinstance(result.get('file_path'), str):
            family = _APP_FOR_EXTENSION.get(PurePosixPath(result['file_path']).suffix.lower())
            if family:
                result['app'] = 'libreoffice_' + family
                changes.append('document_application')
    if op == 'cli_run' and isinstance(result.get('command'), str):
        # Canonical executable spelling only. Arguments still go through the full
        # original grammar, workspace confinement, and guest-side file checks.
        m = re.match(r'/(?:usr/)?bin/(ls|cat|wc|sort|uniq|find|head|tail|file|cp|mkdir|pwd|pdfinfo|pdftotext)(?= |$)',
                     result['command'])
        if m:
            result['command'] = m[1] + result['command'][m.end():]
            changes.append('office_executable_spelling')
    return result


def normalize(obj):
    changes = []
    value = dict(obj)
    raw = value.get('actions')
    mode = value['mode'].upper() if isinstance(value.get('mode'), str) else None
    if mode == 'FINISH' and ('actions' in value and
            (raw is None or raw == {} or raw == [None] or raw == [{}] or raw == [{'op': 'FINISH'}])):
        value['actions'] = []
        return value, ['empty_finish_placeholder']
    if not isinstance(raw, list):
        return value, changes
    ops = [_canonical_atom(a, changes) for a in raw]
    if len(ops) == 1 and isinstance(ops[0], dict):
        # Only redundant verbatim copies may be removed from the envelope.
        for k in set(value) - {'thought', 'mode', 'actions'}:
            if k in ops[0] and _same(value[k], ops[0][k]):
                del value[k]
                changes.append('identical_envelope_parameter')
    if (mode == 'ACT' and 2 <= len(ops) <= 5 and atoms.op_name(ops[0]) in atoms.TOOLS
            and all(atoms.op_name(a) in atoms.GUI for a in ops[1:])):
        ops = ops[:1]
        changes.append('defer_gui_after_tool')
    value['actions'] = ops
    return value, changes


def classify_choice(choice, validator):
    return wire.classify_choice(choice, validator, soft=True, normalize=normalize)


def public_response(raw):
    return wire.public_response(raw, soft=True, normalize=normalize)


def install_student(base, group, receipt_dir, *, reasoning_mode, domain, task_id):
    if group != 'B':
        raise ValueError('7A registration requires the B protocol')
    return adapter.student_context(base, group, receipt_dir, reasoning_mode, domain, task_id,
                                  soft=True, protocol=sys.modules[__name__], prompt_builder=system_prompt)
