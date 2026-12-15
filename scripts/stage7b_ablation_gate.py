"""Fixed-pool C-v2 comparison. No new evaluation is requested below seven true successes."""
from fractions import Fraction
import math

WRITER = "8472fece-c7dd-4241-8d65-9b3cd1a0b568"
RUNTIME = "c4449436c9dc99a17110d72769f4215bef75bf59"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def ratio(report, field):
    metric = report[field]
    n, d = metric["numerator"], metric["denominator"]
    require(metric["complete"] is True and type(n) is int and type(d) is int and 0 <= n <= d,
            "Missing or impossible action counts")
    if not d:
        require(metric["rate"] is None, "Zero denominator reported as measurable")
        return None
    require(math.isclose(metric["rate"], n / d, rel_tol=1e-12), "Inconsistent ratio")
    return Fraction(n, d)


def select(reports, ids, revision):
    """Pair the frozen task IDs and recompute credit independently from native scores."""
    require(set(reports) == {"ab1", "ab2"} and len(set(ids)) == len(ids) == 20 and WRITER in ids,
            "Two arms and the fixed twenty tasks are required")
    credits, progress, repeat = {}, {}, {}
    for arm in ("ab1", "ab2"):
        r = reports[arm]
        require(r["status"] == "complete" and r["run_commit"] == RUNTIME and
                r["pipeline_commit"] == revision and r["adapter_arm"] == arm and
                r["detector_mode"] == "off" and r["task_ids"] == ids, "Unpaired or mixed execution")
        require(r["http_8110"] == r["http_8112"] == r["teacher_http_calls"] == 0 and
                r["teacher_takeover"] is False and r["teacher_enabled"] is False and r["http_8114"] > 0,
                "Unexpected service use")
        scores = r["native_scores"]
        require(set(scores) == set(ids) and all(v is None or type(v) in (int, float) and 0 <= v <= 1
                                               for v in scores.values()), "Native score mismatch")
        credits[arm] = sum(scores[t] == 1 and t != WRITER for t in ids)
        require(credits[arm] == r["true_full"] and r["writer_full_removed"] == int(scores[WRITER] == 1)
                and r["outcomes"]["tasks"] == 20, "Incorrect full-credit denominator or Writer correction")
        progress[arm] = ratio(r, "visible_progress_rate")
        repeat[arm] = ratio(r, "adjacent_repeat_rate")
    def key(arm):
        p, dup = progress[arm], repeat[arm]
        return credits[arm], p if p is not None else -1, -dup if dup is not None else -2
    winner = max(("ab1", "ab2"), key=key)
    return dict(winner=winner, corrected=credits, triggered=credits[winner] >= 7, minimum=7,
                run_commit=RUNTIME, pipeline_commit=revision, denominator=20,
                tie_break=["higher_visible_progress", "lower_adjacent_repeat", "ab1"],
                visible_progress={k: r["visible_progress_rate"] for k, r in reports.items()},
                adjacent_repeat={k: r["adjacent_repeat_rate"] for k, r in reports.items()})
