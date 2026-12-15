import pytest
from scripts.stage7b_ablation_gate import RUNTIME, WRITER, select

IDS = [WRITER] + [str(i) for i in range(19)]


def make(arm, full, p=3, rep=4):
    def rate(n):
        return dict(complete=True, numerator=n, denominator=10, rate=n / 10)
    result = {task: int(idx <= full) for idx, task in enumerate(IDS)}
    result["18"] = None
    return dict(status="complete", adapter_arm=arm, run_commit=RUNTIME, pipeline_commit="candidate",
                detector_mode="off", task_ids=list(IDS), native_scores=result, true_full=full,
                writer_full_removed=1, outcomes=dict(tasks=20), visible_progress_rate=rate(p),
                adjacent_repeat_rate=rate(rep), http_8110=0, http_8112=0, http_8114=17,
                teacher_http_calls=0, teacher_enabled=False, teacher_takeover=False)


@pytest.mark.parametrize("a,b,win,active", [
    ((6,), (6,), "ab1", False), ((7,), (6,), "ab1", True),
    ((5,), (7,), "ab2", True), ((7, 3, 1), (7, 4, 4), "ab2", True),
    ((8, 3, 4), (8, 3, 2), "ab2", True)])
def test_registered_selection(a, b, win, active):
    r = select({"ab1": make("ab1", *a), "ab2": make("ab2", *b)}, IDS, "candidate")
    assert r["triggered"] is active and r["winner"] == win and r["denominator"] == 20


@pytest.mark.parametrize("key,val", [("http_8110", 1), ("http_8112", 1), ("teacher_takeover", True),
                                      ("true_full", 7), ("task_ids", IDS[::-1]), ("detector_mode", "active")])
def test_reject_mixed_or_invalid_arms(key, val):
    arms = {a: make(a, 6) for a in ("ab1", "ab2")}
    arms["ab2"][key] = val
    with pytest.raises(ValueError):
        select(arms, IDS, "candidate")
