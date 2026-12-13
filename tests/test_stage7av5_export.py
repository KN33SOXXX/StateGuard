"""Regression coverage for the separate all-task and full-score denominators."""
import pytest

from scripts.stage7av5_export import four_task_gate


def receipt(full=8, other=5):
    rows = [(1, full), (0, other), (0, 0), (0, 0)]
    return dict(smoke=True, training_samples_written=0,
                tasks={str(i): [dict(native_score=s, non_wait=10, compiled_non_wait=n)]
                       for i, (s, n) in enumerate(rows)},
                totals=dict(non_wait=40, compiled_non_wait=full+other, bound_non_wait=40, terminal_required=1),
                random_real_frame=dict(image_tokens=2040, total_tokens=8192),
                modes=dict(FINISH=1), missing_bound_pre_action_observation=0)


def test_full_only_can_pass():
    result = four_task_gate(receipt())
    assert result["passed"] and result["full_threshold_met"] and not result["combined_threshold_met"]


def test_compilation_below_both_thresholds_stops():
    assert not four_task_gate(receipt(7))["passed"]


def test_combined_exact_threshold_passes():
    r = receipt(7, 7)
    for key in ("2", "3"):
        r["tasks"][key][0]["compiled_non_wait"] = 7
    r["totals"]["compiled_non_wait"] = 28
    result = four_task_gate(r)
    assert result["passed"] and not result["full_threshold_met"]


def test_empty_full_denominator_cannot_pass():
    r = receipt()
    r["tasks"]["0"][0]["native_score"] = 0
    r["totals"]["terminal_required"] = r["modes"]["FINISH"] = 0
    assert not four_task_gate(r)["passed"]


@pytest.mark.parametrize("section,key,value", [
    ("totals", "bound_non_wait", 39), ("modes", "FINISH", 0),
    ("random_real_frame", "image_tokens", 2039), ("random_real_frame", "total_tokens", 8193),
])
def test_no_compilation_override_for_missing_evidence(section, key, value):
    r = receipt()
    r[section][key] = value
    assert not four_task_gate(r)["passed"]


def test_only_four_task_dry_runs_are_eligible():
    r = receipt()
    r["training_samples_written"] = 1
    with pytest.raises(ValueError):
        four_task_gate(r)
