"""B-Struct-v2 with guest-document scope and task-local validation feedback."""
from contextlib import contextmanager
import re
import sys
from unittest.mock import patch

from . import stage6b_adapter as paired
from . import stage6c_adapter as adapter
from . import stage6c_protocol as wire
from . import stage7a_protocol as v2
from . import stage7av3_files as files
from . import stage7av3_office as office
from .stage7a_protocol import (
    MAX_COMPLETION_TOKENS, MAX_PROMPT_TOKENS, SERVED_CONTEXT_TOKENS,
    canonical_target, canonical_target_bytes, normalize, response_format, sampling, validation_scope,
)
from .stage7av3_feedback import RejectionHistory


def classify_choice(choice, validator):
    return wire.classify_choice(choice, validator, soft=True, normalize=normalize, fingerprint_actions=True)


def public_response(raw):
    return wire.public_response(raw, soft=True, normalize=normalize, fingerprint_actions=True)


def office_menu(tools, domain, original):
    rows = [s for s in original(domain).splitlines() if not s.startswith((
        'Each native LibreOffice operation', 'Examples of argument names', 'cli_run('))]
    rows += [
        'cli_run(command,background?,wait_seconds?) accepts literal local document paths. '
        'Relative paths use the current task folder. Desktop, Documents, Downloads, Pictures, Music, Videos '
        'and project are under /home/user. Use literal office documents for temporary file operations.',
        'Use ls, find, wc, cat, cp, mv, mkdir or local text filters. Examples: '
        'find . -type f -name "*.txt" -exec wc -l {} + ; grep -F Title notes.txt ; sed -n 1,5p notes.txt. '
        'Separate alternative examples are shown here. Within one command use a pipe or &&.',
    ]
    examples = office.menu(tools, domain)
    if examples:
        rows.append('Use {"op":"office_tool","name":"<function below>","arguments":{...}}. '
                    'Each line shows a native function followed by an example argument object. '
                    'Choose observed names, ranges and values for the current task.')
        rows.extend(examples)
    return '\n'.join(rows)


def system_prompt(menu, offered):
    lines = v2.system_prompt(menu, offered).splitlines()
    return '\n'.join(line for line in lines if not line.startswith('Use literal local paths;'))


def messages(base, snapshot, domain, task_id, offered, menu):
    return adapter.render_messages(base.messages, snapshot, 'B', domain, task_id, system_prompt(menu, offered))


def _formula_for_check(value):
    # The legacy policy forbids ':' to block external links. A syntactically
    # local A1:B2 range in a Calc formula should retain native spreadsheet meaning.
    if isinstance(value, str):
        return re.sub(r'(?<![\w./])([\$]?[A-Za-z]{1,3}[\$]?[1-9][0-9]{0,6}):'
                      r'([\$]?[A-Za-z]{1,3}[\$]?[1-9][0-9]{0,6})(?![\w./])', r'\1', value)
    if isinstance(value, list):
        return [_formula_for_check(item) for item in value]
    if isinstance(value, dict):
        return {k: _formula_for_check(v) for k, v in value.items()}
    return value


@contextmanager
def binding(base, domain, task_id):
    """Use the same guest policy for the student, native desktop, and offline export."""
    tools = paired.tool_module(base)
    original_path, original_command = tools.guest_path, tools.guest_command
    original_restrictions, original_args = tools.restrictions, tools.office_args
    original_checked = tools.checked_guest_program
    original_classify, original_menu = paired.classify, tools.domain_tool_prompt

    def guest_path(value, *, base=tools.DESKTOP, task_id=None, write=False, binding=False):
        return files.document_path(tools, original_path, value, base=base, task_id=task_id,
                                   write=write, binding=binding)

    def restrictions(op, dom=None, tid=None):
        if op['op'] != 'office_tool':
            return original_restrictions(op, dom, tid)
        family = op['name'].partition('_')[0]
        if family not in tools.FAMILIES or op['name'] not in tools.family_source(family)._WIRE_HANDLERS:
            raise ValueError('Unregistered native office operation')
        # The substitution is confined to the legacy external-reference check.
        # Native Office compilation always receives the original arguments.
        args = original_args(op)
        if family == 'calc':
            def local_check_arg(key, value):
                if 'formula' in key or isinstance(value, str) and value.lstrip().startswith('=') or key == 'values':
                    return _formula_for_check(value)
                return value
            for k, v in args.items():
                if _formula_for_check(v) != v and local_check_arg(k, v) != v:
                    safe = {k: local_check_arg(k, v) for k, v in args.items()}
                    with patch.object(tools, 'office_args', lambda _: safe):
                        return original_restrictions(op, dom, tid)
        return original_restrictions(op, dom, tid)

    # Reuse the frozen classifier; retain its public error taxonomy for
    # envelope/path failures. A subset of tool policy errors can additionally
    # be attributed to a malformed registered Office signature or unsupported
    # local command so the next prompt can give a specific correction.
    def classify(actual_base, group, action, schema, dom, tid):
        decision, envelope, semantic, reason = original_classify(actual_base, group, action, schema, dom, tid)
        if semantic and reason == 'native_office_policy' and len(action['actions']) == 1:
            op = action['actions'][0]
            if op['op'] == 'office_tool':
                try:
                    original_args(op)
                except (ValueError, TypeError, KeyError, AttributeError):
                    reason = 'native_office_arguments'
            elif op['op'] == 'cli_run':
                reason = 'local_file_command'
        return decision, envelope, semantic, reason

    with v2.binding(base, domain, task_id) as installed, patch.multiple(
            tools, guest_path=guest_path,
            guest_command=lambda command, dom=None, tid=None: files.guest_command(tools, original_command, command, dom, tid),
            restrictions=restrictions, checked_guest_program=lambda code, paths: files.checked_program(original_checked, code, paths),
            domain_tool_prompt=lambda dom: office_menu(tools, dom, original_menu)), patch.object(
                paired, 'classify', classify):
        yield installed


@contextmanager
def _registration(base, group, domain, task_id):
    if group != 'B':
        raise ValueError('The hybrid protocol requires group B')
    with binding(base, domain, task_id) as state:
        yield state


@contextmanager
def install_student(base, group, receipt_dir, *, reasoning_mode, domain, task_id):
    with patch.object(paired, 'bind', _registration), adapter.student_context(
            base, group, receipt_dir, reasoning_mode, domain, task_id, soft=True,
            protocol=sys.modules[__name__], prompt_builder=system_prompt, feedback_factory=RejectionHistory):
        yield


@contextmanager
def install_desktop(base, group, *, domain, task_id, check_containment=None):
    with patch.object(paired, 'bind', _registration), paired.desktop_context(
            base, group, domain, task_id, check_containment):
        yield
