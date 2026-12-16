"""Offline checks for the training-only observation and recovery boundary."""
from concurrent.futures import ThreadPoolExecutor
import json
import sys
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts import stage8b_v2_isolation as guard


class Desktop:
    def __init__(self):
        self.sequence = 0
        self.capture = Mock(side_effect=[b"one", b"two", b"three", b"four"])
        self.env = SimpleNamespace(controller=SimpleNamespace(
            http_server="http://guest.invalid", get_screenshot=self.capture,
            get_accessibility_tree=Mock(side_effect=AssertionError("nested retry"))))

    def _capture_native_frame(self, initial):
        return self.env.controller.get_screenshot()

    def observe(self):
        self.sequence += 1
        return SimpleNamespace(sequence=self.sequence, image=self._capture_native_frame(self.sequence == 1),
                               controls=self.env.controller.get_accessibility_tree())


def transport(monkeypatch, statuses):
    def result(status):
        return SimpleNamespace(status_code=status, json=lambda: {"AT": "<desktop/>"})

    http = Mock(side_effect=[result(status) for status in statuses])
    monkeypatch.setitem(sys.modules, "requests", SimpleNamespace(get=http, RequestException=OSError))
    delays = []
    monkeypatch.setattr(guard.time, "sleep", delays.append)
    return http, delays


def test_http_500_recaptures_pair_and_never_reuses_prior_frame(tmp_path, monkeypatch):
    http, delays = transport(monkeypatch, [200, 500, 500, 200])
    original = Desktop.observe
    desktop = Desktop()
    policy = SimpleNamespace(visible_boxes=lambda obs: ("observed", 0, []))
    with guard.desktop_frames(Desktop, policy, tmp_path):
        assert desktop.observe().image == b"one"
        observation = desktop.observe()
        assert (observation.sequence, observation.image, observation.controls) == (2, b"four", "<desktop/>")
    assert original is Desktop.observe
    assert delays == [1.5, 3.0] and http.call_count == desktop.capture.call_count == 4
    assert all(c.args == ("http://guest.invalid/accessibility",) and not c.kwargs["allow_redirects"]
               for c in http.call_args_list)
    assert desktop.env.controller.get_accessibility_tree.call_count == 0
    rows = [json.loads(line) for line in (tmp_path / "at_spi_http.jsonl").read_text().splitlines()]
    assert [(r["sequence"], r["retry"]) for r in rows] == [(1, 0), (2, 0), (2, 1), (2, 2)]


def test_exhaustion_latches_even_if_collector_reobserves(tmp_path, monkeypatch):
    http, delays = transport(monkeypatch, [200, 500, 500, 500])
    desktop = Desktop()
    policy = SimpleNamespace(visible_boxes=Mock(return_value=("observed", 1, [])))
    with guard.desktop_frames(Desktop, policy, tmp_path):
        assert desktop.observe().sequence == 1
        with pytest.raises(guard.AtSpiUnavailable, match="http_500_exhausted"):
            desktop.observe()
        with pytest.raises(guard.AtSpiUnavailable, match="already_aborted"):
            desktop.observe()
    assert delays == [1.5, 3.0] and http.call_count == 4 and policy.visible_boxes.call_count == 1
    assert json.loads((tmp_path / "at_spi_failure.json").read_text())["sequence"] == 2


def test_no_geometry_no_dispatch(tmp_path, monkeypatch):
    http, delays = transport(monkeypatch, [200])
    with guard.desktop_frames(Desktop, SimpleNamespace(visible_boxes=lambda obs: ("unavailable",)), tmp_path):
        with pytest.raises(guard.AtSpiUnavailable, match="geometry_unavailable"):
            Desktop().observe()
    assert not delays and http.call_count == 1


def test_native_preparation_uses_successful_pair_only(tmp_path, monkeypatch):
    http, delays = transport(monkeypatch, [500, 200])
    env = Desktop().env
    module = SimpleNamespace(public_frame=lambda e, *_:
                             (e.controller.get_screenshot(), e.controller.get_accessibility_tree()))
    with guard.native_frames(module, tmp_path):
        assert module.public_frame(env, None, None, 1) == (b"two", "<desktop/>")
    assert http.call_count == 2 and delays == [1.5] and env.controller.get_accessibility_tree.call_count == 0


def test_native_missing_geometry_aborts(tmp_path, monkeypatch):
    transport(monkeypatch, [200])
    module = SimpleNamespace(public_frame=Mock(side_effect=ValueError("Missing observed AT-SPI geometry")))
    with guard.native_frames(module, tmp_path), pytest.raises(guard.AtSpiUnavailable):
        module.public_frame(Desktop().env, None, None, 1)
    assert json.loads((tmp_path / "at_spi_failure.json").read_text())["reason"] == "geometry_unavailable"


def failed_attempt(directory, error, method="observe"):
    desktop = directory / ("rollout_" + directory.name) / "desktop"
    desktop.mkdir(parents=True)
    (desktop / "first_failure.json").write_text(json.dumps(dict(method=method, error=repr(error))))
    (directory / "attempt.json").write_text(json.dumps(dict(
        status="failed", native_score=None, error=repr(error), http_8112=4, http_8114=8)))
    raise error


def test_failed_guest_exits_successfully_while_peer_finishes(tmp_path, monkeypatch):
    transport(monkeypatch, [500, 500, 500])
    failed, peer = tmp_path / "failed", tmp_path / "peer"
    failed.mkdir()
    peer.mkdir()
    started, released = Event(), Event()

    def wait_for_failed():
        started.set()
        assert released.wait(5)
        (peer / "attempt.json").write_text(json.dumps(dict(status="complete", native_score=1)))

    def fail():
        assert started.wait(5)
        try:
            with guard.desktop_frames(Desktop, None, failed):
                Desktop().observe()
        except guard.AtSpiUnavailable as error:
            failed_attempt(failed, RuntimeError(repr(error)))

    # The wave coordinator treats any uncaught episode exception as a nonzero exit.
    with ThreadPoolExecutor(max_workers=2) as pool:
        sibling = pool.submit(guard.isolated_episode, peer, wait_for_failed)
        child = pool.submit(guard.isolated_episode, failed, fail)
        try:
            assert child.result(timeout=5) is None and not sibling.done()
        finally:
            released.set()
        sibling.result(timeout=5)
    record = json.loads((failed / "attempt.json").read_text())
    assert record["status"] == "unscored" and record["native_status"] == "at_spi_unavailable"
    assert (record["http_8112"], record["http_8114"]) == (4, 8)
    assert json.loads((peer / "attempt.json").read_text())["native_score"] == 1


def test_post_action_observation_failure_is_also_unscored(tmp_path, monkeypatch):
    transport(monkeypatch, [200, 500, 500, 500])
    with guard.desktop_frames(Desktop, SimpleNamespace(visible_boxes=lambda obs: ("observed",)), tmp_path):
        desktop = Desktop()
        desktop.observe()
        with pytest.raises(guard.AtSpiUnavailable):
            desktop.observe()
    path = tmp_path / "attempt.json"
    guard.isolated_episode(tmp_path, lambda: path.write_text(json.dumps(
        dict(status="complete", native_status="observation_failure", native_score=None))))
    record = json.loads(path.read_text())
    assert (record["status"], record["native_status"]) == ("unscored", "at_spi_unavailable")


def test_reset_transport_failure_is_local(tmp_path):
    guard.isolated_episode(tmp_path, lambda: failed_attempt(tmp_path, TimeoutError(), "open_desktop"))
    assert json.loads((tmp_path / "attempt.json").read_text())["status"] == "unscored"


@pytest.mark.parametrize("marker,method,error", [
    ("boundary.json", "observe", TimeoutError()),
    ("model_service_error.json", "open_desktop", TimeoutError()),
    (None, "observe", ValueError("Geometry is not tied to this 1920x1080 snapshot")),
    (None, "open_desktop", ValueError("Task configuration changed")),
    (None, "label", TimeoutError()),
])
def test_safety_and_non_guest_failures_still_stop(tmp_path, marker, method, error):
    if marker:
        (tmp_path / marker).touch()
    with pytest.raises(type(error)):
        guard.isolated_episode(tmp_path, lambda: failed_attempt(tmp_path, error, method))


def test_only_one_retry_and_only_after_release():
    missing = dict(status="unscored", native_score=None, attempt_number=1, baseline_preserved=True)
    zero = dict(missing, status="scored", native_score=0)
    roster = {"bad": [missing], "peer": [zero], "fresh": []}
    assert guard.next_wave(roster, roster) == ["fresh"]
    roster["fresh"] = [zero]
    assert guard.next_wave(roster, roster) == ["bad"]
    roster["bad"].append(dict(missing, attempt_number=2))
    assert not guard.next_wave(roster, roster)
    roster["bad"] = [dict(missing, baseline_preserved=False)]
    with pytest.raises(ValueError):
        guard.next_wave(roster, roster)


def test_legacy_teacher_prepare_failure_is_local(tmp_path):
    path = tmp_path / "attempt.json"

    def dispatch():
        error = ValueError("No same-frame AT-SPI geometry")
        path.write_text(json.dumps(dict(status="failed", native_score=None, error=repr(error))))
        raise error

    guard.isolated_episode(tmp_path, dispatch)
    assert json.loads(path.read_text())["status"] == "unscored"


def test_no_500_exception_without_three_same_sequence_receipts(tmp_path):
    (tmp_path / "at_spi_failure.json").write_text('{"reason":"http_500_exhausted","sequence":1}')
    (tmp_path / "at_spi_http.jsonl").touch()
    with pytest.raises(ValueError, match="Uncorroborated"):
        guard.isolated_episode(tmp_path, lambda: failed_attempt(tmp_path, RuntimeError("AtSpiUnavailable()")))


def test_mismatched_geometry_cannot_be_swallowed_by_generic_reobservation(tmp_path, monkeypatch):
    transport(monkeypatch, [200])
    policy = SimpleNamespace(visible_boxes=Mock(side_effect=ValueError("mismatch")))

    def attempt():
        with guard.desktop_frames(Desktop, policy, tmp_path), pytest.raises(ValueError, match="mismatch"):
            Desktop().observe()
        (tmp_path / "attempt.json").write_text(json.dumps(dict(status="complete", native_score=1)))

    with pytest.raises(RuntimeError, match="boundary"):
        guard.isolated_episode(tmp_path, attempt)
