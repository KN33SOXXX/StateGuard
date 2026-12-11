"""Process-local integration with the content-addressed Stage 6A desktop and student."""
from contextlib import ExitStack, contextmanager
import hashlib
import inspect
import json
import os
from pathlib import Path
from unittest.mock import patch

from jsonschema import Draft202012Validator
from stateguard.dagger import actions
from . import stage6b_protocol as wire


BASE_POLICY_SHA256 = 'dfef6b23254eb85bd35ac31034c54568a0a71b925e9b275c81533e7ce05597f7'
BASE_TOOLS_SHA256 = 'cfb5b295fe52d0d883dbd73cdf724b157e628027e9d761e4c3d5cb1e886ca5a1'
# The added GUI cohort uses application state or Desktop documents. No shell
# surface, configuration file exception, or home-directory grant is added.
ADDED_DOMAINS = {
    '2ad9387a-65d8-4e33-ad5b-7580065a27ca': 'chrome',
    '2ae9ba84-3a0d-4d4c-8338-3a1478dc5fe3': 'chrome',
    'af630914-714e-4a24-a7bb-f9af687d3b91': 'chrome',
    '77b8ab4d-994f-43ac-8930-8ca087d7c4b4': 'gimp',
    'e2dd0213-26db-4349-abe5-d5667bfd725c': 'gimp',
    'f723c744-e62c-4ae6-98d1-750d3cd7d79d': 'gimp',
    'c59742c0-4323-4b9d-8a02-723c251deaa0': 'libreoffice_impress',
    'e0df059f-28a6-4169-924f-b9623e7184cc': 'os',
    'dd84e895-72fd-4023-a336-97689ded257c': 'thunderbird',
    '9d425400-e9b2-4424-9a4b-d4c7abac4140': 'vs_code',
}
KEYBINDING_TASK = '930fdb3b-11a8-46fe-9bac-577332e2640e'


def tool_module(base):
    module = inspect.getmodule(base.normalize_tool)
    for obj, digest in ((base, BASE_POLICY_SHA256), (module, BASE_TOOLS_SHA256)):
        if obj is None or hashlib.sha256(Path(obj.__file__).read_bytes()).hexdigest() != digest:
            raise ValueError('Stage 6A adapter source differs from its registered digest')
    return module


def task_tools(tools, domain, task_id):
    common, _ = tools.scope(domain)
    available = (set(wire.TOOLS) & common) | {'office_tool'}
    if task_id != KEYBINDING_TASK:
        available.discard('edit_json')
    return available


def prompt(system, native_menu, offered):
    short = ('Keep internal reasoning to at most 4 short points: relevant visible change, shortest next action, '
             'exact target and arguments. End thinking promptly, then output just the final action JSON. '
             'Do not place an action inside private reasoning. Use one atom per object; x and y are numbers, '
             'not a bounding box, point list, or UI label. The named argument examples below show syntax only.')
    examples = [wire.compact(dict(op=k, **v)) for k, v in wire.EXAMPLES.items() if k in (*wire.GUI, *offered)]
    lines = [system.rstrip(), short,
             'Whole ACT response (choose the actual target from the current screen): '
             '{"mode":"ACT","actions":[{"op":"click","x":210,"y":180}]}',
             'Whole non-ACT responses (choose one only when appropriate): '
             '{"mode":"PROBE","actions":[]} or {"mode":"FINISH","actions":[]} or {"mode":"ABSTAIN","actions":[]}.',
             'Individual atom examples for the actions array:', *examples]
    if offered:
        lines += [line for line in native_menu.splitlines()
                  if not line.startswith('navigate(') and not any(line.startswith(k + '(') and k not in offered
                                                                   for k in wire.TOOLS)]
        if 'cli_run' in offered:
            lines.append('Use literal local paths; each GUI app launcher takes exactly one local file or directory. '
                         'For a local recursive search use find . -type f -name \'*.txt\' -print. '
                         'Use only the documented find predicates, pipes and &&; no shell expansion or redirection.')
        lines.append('open_app can use only the registered app names above, including libreoffice_writer, '
                     'libreoffice_calc and libreoffice_impress. The optional file_path is a local document. '
                     'For GIMP or VLC use the visible GUI, or an allowed local CLI launcher with one file. '
                     'A launched app without a matching window is an execution failure.')
    return '\n'.join(lines)


def schemas(base_schema, group, domain, offered):
    obj = base_schema(group, 'native', domain)
    items = obj['properties']['actions']['items']
    items['anyOf'] = [s for s in items['anyOf'] if s['properties']['op']['const'] in (*wire.GUI, *offered)]
    return obj


def classify(base, group, value, schema, domain, task_id):
    """Check the envelope, individual tool signature, and frozen semantics separately."""
    variants = {v['properties']['op']['const']: v for v in schema['properties']['actions']['items']['anyOf']}
    sem = False
    if group == 'B':
        for atom in value['actions']:
            name = atom['op']
            if name in wire.TOOLS:
                sem |= name not in variants or not Draft202012Validator(variants[name]).is_valid(atom)
    if not Draft202012Validator(schema).is_valid(value):
        return None, False, sem, 'invalid_tool_signature' if sem else 'action_schema'
    if bool(value['actions']) != (value['mode'] == 'ACT'):
        return None, True, sem, 'mode_actions_mismatch'
    for atom in value['actions']:
        try:
            if atom['op'] in wire.TOOLS:
                base.normalize_tool(atom, domain, task_id)
            else:
                actions.parse_action(wire.compact(dict(mode='ACT', actions=[atom])))
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            is_tool = atom['op'] in wire.TOOLS
            reasons = {'Unsupported find expression': 'unsupported_find_expression',
                       'Unsupported shell syntax': 'unsupported_shell_syntax', 'Expected one local path': 'expected_one_local_path',
                       'Path outside this task workspace': 'path_outside_workspace'}
            return None, True, is_tool, reasons.get(str(exc), 'native_office_policy' if is_tool else 'gui_action_policy')
    return value, True, False, None


def proposed_tools(diagnostic, text, cfg):
    proposals = diagnostic['proposed_tools']
    if not text:
        return proposals
    office_names = set()
    for variant in cfg['properties']['actions']['items']['anyOf']:
        props = variant['properties']
        if props['op']['const'] == 'office_tool':
            office_names.update(props['name'].get('enum', ()))
    result = []
    for atom in json.loads(text)['actions']:
        kind = atom['op']
        if kind in wire.TOOLS:
            name = atom.get('name')
            result.append({'kind': kind, 'name': name if kind == 'office_tool' and isinstance(name, str)
                           and name in office_names else kind})
    return result


def open_app_evidence(receipt):
    meta = receipt['probe_tool']
    result = {'dispatched': meta['dispatched'], 'outcome': meta['outcome'], 'marker_ok': None,
              'native_app': None, 'failure_type': None, 'focus_verified': None}
    data = receipt.get('tool_receipt')
    if isinstance(data, dict) and isinstance(data.get('output'), str):
        prefix = '__OPEN_APP__'
        markers = [line[len(prefix):] for line in data['output'].splitlines() if line.startswith(prefix)]
        if len(markers) == 1:
            try:
                marker = json.loads(markers[0])
            except ValueError:
                return result
            if isinstance(marker, dict):
                for key, target in (('ok', 'marker_ok'), ('focus_verified', 'focus_verified')):
                    if type(marker.get(key)) is bool:
                        result[target] = marker[key]
                if marker.get('app') in wire.APP_NAMES:
                    result['native_app'] = marker['app']
                if marker.get('failure_type') in ('no_window', 'no_focus', 'launch_failed', 'file_not_found'):
                    result['failure_type'] = marker['failure_type']
    return result


class InputContextError(BaseException):
    """Escape the frozen collector's broad invalid-proposal handler."""


def stop_for_context(directory, snapshot, group, client, reason, observed=None):
    record = dict(status='input_context_error', reason=reason, group=group, snapshot_id=snapshot.id,
                  served_context_tokens=wire.SERVED_CONTEXT_TOKENS, max_prompt_tokens=wire.MAX_PROMPT_TOKENS,
                  max_completion_tokens=wire.MAX_COMPLETION_TOKENS, configured_max_prompt_tokens=client.max_prompt_length,
                  configured_max_completion_tokens=client.max_new_tokens, observed_prompt_tokens=observed,
                  request_dispatched=observed is not None)
    try:
        with (Path(directory) / 'prompt_context_error.json').open('x') as handle:
            handle.write(wire.compact(record) + '\n')
            handle.flush()
            os.fsync(handle.fileno())
    finally:
        raise InputContextError(reason)


def generate(base, get_messages, cfg, group, client, snapshot, directory, mode):
    data = snapshot.data()
    if (client.base_url, client.model_name) != (base.WIRE_BASE, base.WIRE_MODEL):
        raise ValueError('Unexpected student endpoint or weights')
    if (client.max_prompt_length, client.max_new_tokens) != (wire.MAX_PROMPT_TOKENS, wire.MAX_COMPLETION_TOKENS):
        stop_for_context(directory, snapshot, group, client, 'client_budget_mismatch')
    convo, geometry = get_messages(group, snapshot, mode)
    payload = dict(model=base.WIRE_MODEL, messages=convo, chat_template_kwargs={'enable_thinking': True},
                   temperature=0., top_p=1., seed=0, max_tokens=wire.sampling(mode)['max_tokens'])
    req = base.request.Request(base.WIRE_BASE + '/chat/completions', data=json.dumps(payload).encode(),
                               method='POST', headers={'Content-Type': 'application/json'})
    with base.request.urlopen(req, timeout=client.timeout) as response:
        # The registered meter runs public_response before returning these bytes.
        body = json.loads(response.read())
    choice = body['choices'][0]
    diagnostic = choice['stage6b']
    text = choice['message']['content']
    ended = choice['finish_reason'] == 'stop'
    counts = body.get('usage', {})
    usage = ({k: counts[k] for k in ('prompt_tokens', 'completion_tokens')}
             if all(type(counts.get(k)) is int for k in ('prompt_tokens', 'completion_tokens')) else None)
    decision = None
    envelope = False
    rejected = group == 'B' and diagnostic['tool_semantic_rejected']
    error = diagnostic['status']
    if type(counts.get('prompt_tokens')) is int and counts['prompt_tokens'] > wire.MAX_PROMPT_TOKENS:
        stop_for_context(directory, snapshot, group, client, 'returned_usage_exceeds_served_budget', counts['prompt_tokens'])
    if ended and text:
        decision, envelope, rejected, error = classify(base, group, json.loads(text), cfg, data['domain'], data['task_id'])
    valid = decision is not None
    record = dict(group=group, snapshot_id=snapshot.id, reasoning_mode=mode, geometry=geometry,
                  public_description=None, envelope_valid=envelope, proposed_tools=proposed_tools(diagnostic, text, cfg),
                  tool_semantic_rejected=rejected, reason=error, parse_diagnostic=diagnostic['status'],
                  extraction=diagnostic['extraction'], valid_schema=valid, finish_reason=choice['finish_reason'], usage=usage,
                  policy_outcome='accepted' if valid else ('policy_rejected' if envelope else 'schema_invalid'))
    with (Path(directory) / 'probe_policy.jsonl').open('a') as handle:
        handle.write(wire.compact(record) + '\n')
    return dict(valid_schema=valid, decision=decision, schema_error=error, text=text, usage=usage,
                terminated=ended, public_description=None)


@contextmanager
def bind(base, group, domain, task_id):
    if group not in ('A', 'B') or not task_id or not domain:
        raise ValueError('Unregistered probe')
    tools = tool_module(base)
    if set(ADDED_DOMAINS) & set(tools.REGISTRATION):
        raise ValueError('Original and added task registrations overlap')
    extra = {t: (d, tools.DESKTOP) for t, d in ADDED_DOMAINS.items()}
    with patch.dict(tools.REGISTRATION, extra):
        tools.workspace(task_id, domain)
        offered = task_tools(tools, domain, task_id) if group == 'B' else set()
        original = base.normalize_tool

        def normalize(op, actual_domain, actual_task):
            if (actual_domain, actual_task) != (domain, task_id) or op['op'] not in offered:
                raise ValueError('Unregistered tool for this task')
            return original(op, actual_domain, actual_task)

        with patch.object(base, 'normalize_tool', normalize), patch.object(tools, 'normalize_tool', normalize):
            yield tools, offered


@contextmanager
def student_context(base, group, receipt_dir, mode, domain, task_id):
    wire.sampling(mode)
    meta = json.loads((Path(receipt_dir) / 'attempt.json').read_bytes())
    if (meta['task_id'], meta['domain']) != (task_id, domain):
        raise ValueError('Attempt identity differs from registration')
    with bind(base, group, domain, task_id) as (tools, offered):
        cfg = schemas(base.schema, group, domain, offered)
        original_messages = base.messages
        menu = tools.domain_tool_prompt(domain) if offered else ''

        def messages(g, snapshot, m):
            data = snapshot.data()
            if (g, m, data['task_id'], data['domain']) != (group, mode, task_id, domain):
                raise ValueError('Snapshot identity differs from registration')
            convo, geo = original_messages(g, snapshot, m)
            if g == 'A':
                # Frozen B always includes this exact field. In A, where tools
                # are unavailable, its honest value is the same empty list.
                text_part = next(part for part in convo[-1]['content'] if part['type'] == 'text')
                text_part['text'] += '\nPrior guest tool results: []'
            convo[0]['content'] = prompt(convo[0]['content'], menu, offered)
            return convo, geo

        with patch.object(base, 'domain_tool_prompt', lambda _: ''), patch.object(
                base, 'generation', lambda *a: generate(base, messages, cfg, *a)), base.install_student(
                    group, receipt_dir, reasoning_mode=mode):
            yield


@contextmanager
def desktop_context(base, group, domain, task_id, check_containment):
    if not callable(check_containment):
        raise ValueError('Both paired probes require the registered guest containment checker')
    from integrations.structagent.dagger import DesktopAdapter
    with bind(base, group, domain, task_id) as (_, offered), ExitStack() as stack:
        stack.enter_context(base.install_desktop(group, domain, check_containment))
        observe, execute = DesktopAdapter.observe, DesktopAdapter.execute

        def check(self):
            if self.task_id != task_id:
                raise ValueError('Desktop task differs from registration')
            # The pinned B base calls this itself at both entry points.
            if group == 'A':
                check_containment(self.env)

        def current(self):
            check(self)
            return observe(self)

        def dispatch(self, op):
            check(self)
            if op.get('op') not in (*wire.GUI, *offered):
                raise ValueError('Unregistered desktop operation')
            receipt = execute(self, op)
            if op['op'] == 'open_app':
                receipt['probe_tool']['window_result'] = open_app_evidence(receipt)
            return receipt

        stack.enter_context(patch.object(DesktopAdapter, 'observe', current))
        stack.enter_context(patch.object(DesktopAdapter, 'execute', dispatch))
        yield
