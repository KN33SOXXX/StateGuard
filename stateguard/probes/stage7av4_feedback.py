"""Per-attempt examples and a final user-message warning after repeated rejected actions."""
from . import stage6b_protocol as atoms
from .stage6b_adapter import InputContextError
from .stage7av3_feedback import RejectionHistory, rejection
from .stage7av3_office import EXAMPLES as OFFICE_EXAMPLES


def rejected_operation(diagnostic):
    for field in ('semantic_rejected_ops', 'proposed_ops', 'proposed_tools'):
        evidence = diagnostic.get(field, ())
        if evidence:
            names = {item.get('op', item.get('kind')) for item in evidence}
            if len(names) == 1:
                name = names.pop()
                if name in (*atoms.TOOLS, *atoms.GUI):
                    return name
            return None
    return None


def example_action(op, diagnostic, domain):
    if op == 'open_app':
        return {'op': op, 'app': 'libreoffice_writer'}
    if op == 'office_tool':
        family = domain.removeprefix('libreoffice_')
        default = {'calc': 'calc_set_cell', 'writer': 'writer_font_size', 'impress': 'impress_set_notes'}
        office_name = next((item['name'] for item in diagnostic.get('proposed_tools', ())
                            if item.get('name') in OFFICE_EXAMPLES), default.get(family, 'writer_font_size'))
        return {'op': op, 'name': office_name, 'arguments': OFFICE_EXAMPLES[office_name]}
    if op in atoms.EXAMPLES:
        return {'op': op, **atoms.EXAMPLES[op]}
    return None


class EscalatingHistory(RejectionHistory):
    """Keep reject identity out of the prompt and append the warning after all observations."""
    def __init__(self):
        super().__init__()
        self.last_call = None
        self.last_reject = None
        self.operation = None
        self.repeats = 0
        self.presented_warning = (None, 0, None)

    def describe_rejection(self, diagnostic, snapshot):
        code, hint = rejection(diagnostic)
        op = rejected_operation(diagnostic)
        example = example_action(op, diagnostic, snapshot.data()['domain'])
        if example is None:
            sample = {'thought': 'I will inspect the current view.', 'mode': 'PROBE', 'actions': []}
            label = 'Complete JSON example'
        else:
            sample = example
            label = 'One actions-array item, syntax example only'
        return code, f'{hint} Stay within the assigned guest task permissions. {label}: {atoms.compact(sample)}'

    def prepare_prompt(self, messages):
        super().confirm_prompt(messages)
        self.presented_warning = (None, 0, None)
        if self.repeats < 2:
            return
        if self.last_call not in self.presented or not messages or messages[-1].get('role') != 'user':
            raise InputContextError('repeated_rejection_missing_from_user_request')
        content = messages[-1]['content']
        if not isinstance(content, list) or not content or content[-1].get('type') != 'text':
            raise InputContextError('repeated_rejection_requires_final_user_text')
        prohibition = (f'Do not call {self.operation} again.' if self.operation else
                       'Do not repeat any action in that proposal.')
        alternatives = [tool for tool in ('cli_run', 'office_tool') if tool != self.operation]
        warning = (f'BLOCKED: This identical action has been rejected {self.repeats} consecutive times '
                   f'for the same reason. It will never be executed as submitted. {prohibition} '
                   f'Choose a different permitted operation from the menu ({" or ".join(alternatives)} if offered) '
                   'or a visible GUI action within the same task permissions. If none applies, use ABSTAIN.')
        content[-1]['text'] += '\n' + warning
        self.presented_warning = (self.last_call, self.repeats, self.operation)

    def record(self, call, snapshot, diagnostic):
        row = super().record(call, snapshot, diagnostic)
        prior_call, prior_repeats, prior_tool = self.presented_warning
        row.update(escalation_for_policy_call=prior_call, escalation_repeats=prior_repeats,
                   escalation_tool=prior_tool)
        if row['valid_schema'] or row['action_sha256'] is None:
            self.last_reject, self.operation, self.repeats = None, None, 0
        else:
            current = (row['action_sha256'], diagnostic['reason'])
            consecutive = self.last_call == call-1 and current == self.last_reject
            self.repeats = self.repeats + 1 if consecutive else 1
            self.last_reject = current
            self.operation = rejected_operation(diagnostic)
        self.last_call = call
        row['rejected_streak'] = self.repeats
        return row
