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


def test_live_thresholds():
    data = dict(binding_rate=1, action_compilation_rate=.75, D1=dict(count=2),
                zero_score_visual_only_written=0, passed=True)
    scores = [1, 0, 0, None]
    assert live_gate(data, scores, 1800, 220)["passed"]
    for update in (dict(binding_rate=.999), dict(action_compilation_rate=.749), dict(D1=dict(count=1)),
                   dict(zero_score_visual_only_written=1), dict(passed=False)):
        assert not live_gate(dict(data, **update), scores, 1, 10)["passed"]
    for timing in (1801, None, float("nan")):
        assert not live_gate(data, scores, timing, 0)["passed"]
    assert not live_gate(data, scores, 50, 221)["passed"]
    assert not live_gate(data, [0, 0, None, None], 50, 0)["passed"]
