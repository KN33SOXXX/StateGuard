"""Role grounding is training-only. Historical coordinates never become advice."""
from collections import Counter
import pytest

from scripts import stage8b_export as ex
from scripts import stage8b_online as online

POINT = dict(op="click", x=130, y=90)
BUTTON = ["push-button", "PRIVATE", [120, 80, 150, 95], [135, 88]]
ROWS = [["dialog", "SECRET", [0, 0, 100, 80], [50, 40]],
        ["table", "PII", [0, 0, 700, 800], [350, 400]], BUTTON]


@pytest.mark.parametrize("op", sorted(ex.POINT_OPS))
def test_point_uses_local_role_only(op):
    choice = dict(mode="ACT", actions=[dict(POINT, op=op)])
    counts = Counter()
    txt = ex.short_reason(choice, ROWS, counts=counts)
    assert "button" in txt and "dialog" not in txt and "table" not in txt
    assert all(word not in txt for word in ("SECRET", "PII", "PRIVATE", "130", "90", "uncertain"))
    assert ex.short_reason(choice, ROWS[::-1]) == txt
    assert ex.short_reason(choice, ROWS, {"trigger_source":"model"}, counts).startswith("Progress is uncertain.")
    assert counts == {"point_role":2, "alert_context":1}
    assert ex.short_reason(choice, ROWS, {"trigger_source":"rule"}) == txt


@pytest.mark.parametrize("xy,expected", [((120,80),"button"), ((150,80),None), ((149,95),None),
                                          ((130,94),"button"), ((-1,90),None), ((True,80),None)])
def test_half_open_pixels(xy, expected):
    assert ex.target_role(dict(POINT, x=xy[0], y=xy[1]), [BUTTON]) == expected


def test_ambiguous_or_unsafe_control_is_neutral():
    assert ex.target_role(POINT, [BUTTON, ["link", *BUTTON[1:]]]) is None
    assert ex.target_role(POINT, [["button SECRET", *BUTTON[1:]], [], ["button","",None,None]]) is None
    counts = Counter()
    assert "desktop" in ex.short_reason(dict(mode="ACT", actions=[POINT]), [], counts=counts)
    assert counts == {"point_neutral":1}
    assert ex.short_reason(ex.b.FINISH, ROWS) == ex.short_reason(ex.b.FINISH, [])


def test_teacher_advice_has_evidence_but_no_stale_positions():
    cmd = {"op":"cli_run","command":"PRIVATE"}
    hints = online.failure_traps([(0, [POINT,POINT,cmd]), (1,[cmd,cmd])])
    assert len(hints) == 2 and "repeated click" in hints[0] and "after cli_run" in hints[1]
    assert not any(x in str(hints) for x in ("130","90","PRIVATE","repeated cli_run"))
    with pytest.raises(ValueError):
        online.no_leaks({"target":hints[0]}, hints)


def test_no_repeat_fabricated_between_attempts_or_distinct_positions():
    cases = [(0,[POINT]), (0,[POINT,dict(POINT, x=150)]), (.5,[POINT,POINT])]
    assert "repeated" not in str(online.failure_traps(cases))
    assert "repeated" not in str(online.failure_traps([(0,[POINT,{},POINT])]))
    events = [dict(op=k) for k in ("press","wait","open_app","moveTo") for _ in range(2)]
    assert len(online.failure_traps([(0, events)])) == 3
