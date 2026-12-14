import pytest
from scripts.stage7b_gate import budgets, live_gate, validate_batches, wire_projection


def test_frozen_training_scope():
    batches = [list(range(4))] + [list(range(x, x + 10)) for x in range(4, 54, 10)]
    assert validate_batches(batches, range(54), [100]) == list(range(54))
    with pytest.raises(ValueError):
        validate_batches(batches, range(54), [53])
    batches[1][-1] = 1
    with pytest.raises(ValueError):
        validate_batches(batches, range(54), [])


def test_wire_binds_public_text_only():
    def body(text, url):
        return dict(messages=[dict(role="system", content="test"), dict(role="user", content=[
            dict(type="image_url", image_url=dict(url=url)), dict(type="text", text=text)])])
    a = wire_projection(body("a", "b"), 1)
    assert a == wire_projection(body("a", "c"), 1)
    assert a != wire_projection(body("b", "b"), 1)
    with pytest.raises(ValueError):
        wire_projection(dict(messages=[]), 1)


def test_meter_across_retries():
    rows = [dict(task_id=1, call_id=n, attempt_id=n % 2, step=n+2) for n in range(56)]
    assert budgets([[1]], rows[:6], rows[:55], rows[:54])["teacher_http_calls"] == 54
    for logical, physical, dispatched in [(rows[:7], [], []), ([], rows, []), ([], rows[:1], rows[:2]),
                                           ([], rows[:2], [rows[0]] * 2), ([], rows[:1], [dict(rows[0], attempt_id=4)]),
                                           ([dict(row, step=0) for row in rows[:4]], [], [])]:
        with pytest.raises(ValueError):
            budgets([[1]], logical, physical, dispatched)


def pilot():
    return dict(binding_rate=1, action_compilation_rate=.75, D1=dict(count=4),
                totals=dict(raw_proposed=10, raw_compiled=1, proposed=8, proposed_compiled=6,
                            landed=6, bound=6),
                teacher_burst_truncated_decisions=1, untruncated_action_compilation_rate=.1,
                zero_score_gui_visual_only_written=0, template_and_causal_audit_passed=True,
                replayed_samples=4, validated_templates=4,
                verified_token_ranges=dict(min_image_tokens=2040, max_image_tokens=2040,
                                           min_total_tokens=4050, max_total_tokens=8192),
                supervision_audit=dict(accepted_samples=4, image_truncations=0, prompt_mask_anomalies=0,
                                       private_fields_in_accepted_rows=0, heldout_tasks=0),
                passed=True)


def test_live_thresholds():
    data = pilot()
    scores = [1, 0, 0, None]
    result = live_gate(data, scores, 1800, 220)
    assert result["passed"] and result["overall_gate_passed"]
    assert result["teacher_burst_truncated_decisions"] == 1
    assert result["untruncated_action_compilation_rate"] == .1
    for update in (dict(binding_rate=.999), dict(D1=dict(count=3)),
                   dict(zero_score_gui_visual_only_written=1), dict(passed=False)):
        assert not live_gate(dict(data, **update), scores, 1, 10)["passed"]
    for timing in (1801, None, float("nan")):
        assert not live_gate(data, scores, timing, 0)["passed"]
    assert not live_gate(data, scores, 50, 221)["passed"]
    assert not live_gate(data, [0, 0, None, None], 50, 0)["passed"]


def test_compilation_failure_does_not_change_replay():
    data = pilot()
    data["totals"].update(proposed_compiled=5, landed=5, bound=5)
    data.update(action_compilation_rate=5/8, passed=False)
    result = live_gate(data, [1, 1, 0, 0], 1300, 68)
    assert result["template_and_causal_audit_passed"]
    assert not result["raw_action_compilation_passed"] and not result["overall_gate_passed"]


@pytest.mark.parametrize("section,key,value", [
    ("supervision_audit", "prompt_mask_anomalies", 1), ("supervision_audit", "heldout_tasks", 1),
    ("verified_token_ranges", "max_image_tokens", 2041), ("verified_token_ranges", "min_image_tokens", 2039),
    ("verified_token_ranges", "max_total_tokens", 8193), (None, "validated_templates", 3),
    (None, "replayed_samples", 3), (None, "template_and_causal_audit_passed", False)])
def test_replay_failure_does_not_change_compilation(section, key, value):
    data = pilot()
    (data[section] if section else data)[key] = value
    result = live_gate(data, [0]*4, 1200, 42)
    assert not result["template_and_causal_audit_passed"] and result["raw_action_compilation_passed"]
    assert not result["overall_gate_passed"]


def test_three_clean_samples_are_not_enough():
    data = pilot()
    data["D1"]["count"] = data["supervision_audit"]["accepted_samples"] = 3
    data.update(validated_templates=3, replayed_samples=3, passed=False)
    result = live_gate(data, [0]*4, 1200, 42)
    assert result["template_and_causal_audit_passed"] and result["raw_action_compilation_passed"]
    assert not result["overall_gate_passed"]
