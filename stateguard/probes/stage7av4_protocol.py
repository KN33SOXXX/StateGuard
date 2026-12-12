"""Hybrid office protocol with canonical application names and repeated-rejection feedback."""
from contextlib import contextmanager
import json
import re
import sys
from unittest.mock import patch

from . import stage6b_protocol as atoms
from . import stage7av3_protocol as previous
from .stage7av4_file_manager import guest_program
from .stage7av3_protocol import (
    MAX_COMPLETION_TOKENS, MAX_PROMPT_TOKENS, SERVED_CONTEXT_TOKENS, adapter, canonical_target,
    canonical_target_bytes, paired, response_format, sampling, validation_scope, wire,
)

APPS = ('files', 'libreoffice_writer', 'libreoffice_calc', 'libreoffice_impress', 'vs_code', 'chrome')
_ALIASES = {
    'file_manager':'files', 'file_explorer':'files', 'nautilus':'files', 'thunar':'files',
    'gnome_files':'files', 'org.gnome.nautilus':'files',
    'writer':'libreoffice_writer', 'calc':'libreoffice_calc', 'impress':'libreoffice_impress',
    'visual_studio_code':'vs_code', 'code':'vs_code', 'vscode':'vs_code',
    'chromium':'chrome', 'google_chrome':'chrome', 'chromium_browser':'chrome',
}


def application(value):
    if not isinstance(value, str):
        return value
    spelling = re.sub(r'[\s_-]+', '_', value.strip().lower())
    canonical = _ALIASES.get(spelling, spelling)
    return canonical if canonical in APPS else value


def _app_fields(atom, changes):
    if not isinstance(atom, dict) or atoms.op_name(atom) != 'open_app':
        return atom
    entries = []
    for k, val in atom.items():
        if atoms.key_id(k) not in ('args','arguments','parameters'):
            entries.append((k, val))
            continue
        if isinstance(val, str):
            try:
                val = json.loads(val, object_pairs_hook=atoms.unique, parse_constant=atoms.bad_number)
            except (ValueError, RecursionError):
                return atom
        if not isinstance(val, dict):
            return atom
        entries.extend(val.items())
    out = {}
    for key, value in entries:
        name = atoms.key_id(key)
        if name in ('app','appname','application','name'):
            key, value = 'app', application(value)
        elif name in ('filepath','path'):
            key = 'file_path'
            if value is None or value == '':
                value = None
        if key in out and not previous.v2._same(out[key], value):
            raise atoms.InvalidFinal('conflicting_fields')
        out[key] = value
    if 'file_path' in out and out['file_path'] is None:
        del out['file_path']
    if out != atom:
        changes.append('canonical_open_app_signature')
    return out


def normalize(obj):
    actions = obj.get('actions')
    if not isinstance(actions, list):
        return previous.normalize(obj)
    changes = []
    prepared = dict(obj, actions=[_app_fields(atom, changes) for atom in actions])
    result, other = previous.normalize(prepared)
    return result, changes + other


def classify_choice(choice, validator):
    return wire.classify_choice(choice, validator, soft=True, normalize=normalize, fingerprint_actions=True)


def public_response(raw):
    return wire.public_response(raw, soft=True, normalize=normalize, fingerprint_actions=True)


def system_prompt(menu, offered):
    prompt = previous.system_prompt(menu, offered)
    if 'open_app' not in offered:
        return prompt
    base = [line for line in prompt.splitlines() if not line.startswith(('open_app(app,','open_app can use only'))]
    base += ['open_app example: {"op":"open_app","app":"files"}. Only app is required. '
             'Optional file_path is a string for a local task document (an existing task folder for files).',
             'Registered app IDs: '+', '.join(APPS)+'. Use cli_run directly for an allowed local file or '
             'counting operation; opening a terminal is unnecessary.']
    return '\n'.join(base)


def messages(base, snapshot, domain, task_id, offered, menu):
    return adapter.render_messages(base.messages, snapshot, 'B', domain, task_id, system_prompt(menu, offered))


@contextmanager
def binding(base, domain, task_id):
    with previous.binding(base, domain, task_id) as (tools, offered):
        original_normalize = base.normalize_tool
        compile_native = tools.compile_tool

        def check(op, dom, tid):
            if op.get('op') != 'open_app':
                return original_normalize(op, dom, tid)
            if (dom, tid) != (domain, task_id) or 'open_app' not in offered or op.get('app') not in APPS:
                raise ValueError('Unregistered office application')
            if op['app'] != 'files':
                return original_normalize(op, dom, tid)
            if set(op)-{'op','app','file_path'}:
                raise ValueError('Unexpected folder parameter')
            workspace = tools.workspace(tid, dom)
            return tools.guest_path(op.get('file_path', workspace), base=workspace, task_id=tid)

        def compile_tool(op, dom=None, tid=None):
            if op.get('op') == 'open_app' and op.get('app') == 'files':
                folder = check(op, dom, tid)
                return tools.checked_guest_program(guest_program(folder), [folder])
            return compile_native(op, dom, tid)

        def apps():
            return list(APPS)

        with patch.multiple(base, offered_apps=apps, normalize_tool=check, compile_tool=compile_tool), \
                patch.multiple(tools, offered_apps=apps, normalize_tool=check, compile_tool=compile_tool), \
                patch.object(atoms, 'APP_NAMES', APPS):
            yield tools, offered


@contextmanager
def _registration(base, group, domain, task_id):
    if group != 'B':
        raise ValueError('The hybrid protocol requires group B')
    with binding(base, domain, task_id) as state:
        yield state


@contextmanager
def install_student(base, group, receipt_dir, *, reasoning_mode, domain, task_id):
    from .stage7av4_feedback import EscalatingHistory
    with patch.object(paired, 'bind', _registration), adapter.student_context(
            base, group, receipt_dir, reasoning_mode, domain, task_id, soft=True,
            protocol=sys.modules[__name__], prompt_builder=system_prompt, feedback_factory=EscalatingHistory):
        yield


@contextmanager
def install_desktop(base, group, *, domain, task_id, check_containment=None):
    with patch.object(paired, 'bind', _registration), paired.desktop_context(
            base, group, domain, task_id, check_containment):
        yield
