"""6C-v2 opt-in. A public string description is measured but never length-gated."""
from . import stage6c_protocol as previous
from .stage6c_protocol import MAX_COMPLETION_TOKENS, MAX_PROMPT_TOKENS, SERVED_CONTEXT_TOKENS, install_desktop, validation_scope


def sampling(mode):
    if mode != 'json_object':
        raise ValueError('6C-v2 requires the measured json_object response format')
    return previous.sampling(mode)


def response_format(mode):
    sampling(mode)
    return {'type': 'json_object'}


def classify_choice(choice, validator):
    return previous.classify_choice(choice, validator, soft=True)


def public_response(raw):
    return previous.public_response(raw, soft=True)


def canonical_target(thought, decision):
    return previous.canonical_target(thought, decision, soft=True)


def canonical_target_bytes(thought, decision):
    return canonical_target(thought, decision).encode('utf-8')


def install_student(base_policy, group, receipt_dir, *, reasoning_mode, domain, task_id):
    from .stage6c_adapter import student_context
    sampling(reasoning_mode)
    return student_context(base_policy, group, receipt_dir, reasoning_mode, domain, task_id, soft=True)
