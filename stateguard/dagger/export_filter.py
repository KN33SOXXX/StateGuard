"""Filter training targets without changing the behavior of the GUI policy."""
import re


PROBE_REJECTION_REASONS = {
    "recovery_wait_excluded", "probe_with_nonempty_controls_excluded", "probe_origin_unverified",
}

VERIFICATION_REASONS = {
    'takeover_no_progress_excluded', 'takeover_evidence_unverified',
    'teacher_action_not_executed', 'terminal_state_unverified',
}


def verified_prefix(record, target):
    """Use only the observed prefix of the teacher's actual, single-decision burst."""
    execution = record.get('execution') or []
    if not execution:
        return None, 'teacher_action_not_executed'
    if not isinstance(execution,list) or not all(isinstance(e,dict) for e in execution):
        return None, 'takeover_evidence_unverified'
    if not all(e.get('executed_by') == 'teacher_takeover' for e in execution):
        return None, 'teacher_action_not_executed'
    expected = target.get('actions', [])
    progress = []
    if target.get('mode') != 'ACT' or len(execution) > len(expected):
        return None, 'takeover_evidence_unverified'
    for i, event in enumerate(execution):
        evidence = event.get('progress_evidence') or {}
        flag = event.get('progress_observed')
        if (not isinstance(evidence,dict) or not isinstance(event.get('receipt'),dict)
                or type(event.get('operation_index')) is not int or event['operation_index'] != i
                or event.get('executed_action') != {'mode':'ACT','actions':[expected[i]]}
                or event['receipt'].get('executed') is not True or type(flag) is not bool
                or evidence.get('progress_observed') is not flag
                or evidence.get('status') != ('progress_observed' if flag else 'no_verified_progress')
                or evidence.get('complete') is not True or not event.get('before_ref') or not event.get('after_ref')
                or evidence.get('before_ref') != event['before_ref'] or evidence.get('after_ref') != event['after_ref']
                or (i == 0 and event['before_ref'] != record['student_input']['observation']['image_sha256'])
                or (i and execution[i-1]['after_ref'] != event['before_ref'])):
            return None, 'takeover_evidence_unverified'
        progress.append(flag)
    verified = record.get('verified_takeover') or {}
    if (not isinstance(verified,dict) or verified.get('complete') is not True
            or type(verified.get('landed_actions')) is not int or type(verified.get('progress_actions')) is not int
            or verified.get('landed_actions') != len(execution)
            or verified.get('progress_actions') != sum(progress) or record.get('progress_observed') is not any(progress)):
        return None, 'takeover_evidence_unverified'
    if not any(progress):
        return None, 'takeover_no_progress_excluded'
    return {'mode':'ACT','actions':expected[:len(execution)]}, None


def recovery_wait_response(response):
    """Interpret the native response paired with an outer WAIT, never its private reasoning alone."""
    if not isinstance(response, str):
        return None
    text = response.strip().lower()
    # The frozen actor compiler treats this sentinel anywhere in the response as IMPOSSIBLE.
    if "<impossible>" in text or text.startswith("done rejected by ledger;"):
        return True
    if "action:" in text:
        actions = text.rsplit("action:", 1)[1]
        names = re.findall(r"(?:^|\n\s*\n)\s*([a-z_]\w*)\s*\(", actions)
        if any(name in {"finished", "impossible", "fail"} for name in names):
            return True
        if "wait" in names:
            return False
    return None


def has_control_data(controls):
    """Test for an actual row after removing a native accessibility-table heading."""
    for line in controls.splitlines():
        cells = [cell.strip().lower() for cell in line.strip().split("\t")]
        if not any(cells):
            continue
        if cells[:2] in (["tag", "text"], ["index", "tag"]):
            continue
        return True
    return False


def probe_exclusion(target, controls, *, recovery_wait=None):
    if target["mode"] != "PROBE":
        return None
    if recovery_wait is True:
        return "recovery_wait_excluded"
    if has_control_data(controls):
        return "probe_with_nonempty_controls_excluded"
    if recovery_wait is not False:
        return "probe_origin_unverified"
    return None
