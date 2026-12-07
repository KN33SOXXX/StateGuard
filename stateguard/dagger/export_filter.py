"""Filter training targets without changing the behavior of the GUI policy."""
import re


PROBE_REJECTION_REASONS = {
    "recovery_wait_excluded", "probe_with_nonempty_controls_excluded", "probe_origin_unverified",
}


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
