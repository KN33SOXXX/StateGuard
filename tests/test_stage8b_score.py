"""Exercise the JSON-lines finish response without running a desktop."""
from io import StringIO
import hashlib
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from integrations.structagent import dagger_worker as bridge
from stateguard.dagger.contracts import canonical


def test_nested_scalars():
    fields = bridge.score_payload({"v": (np.bool_(True), [np.int32(-7), np.float32(.25)]),
                                   "u": np.uint64(2**63), "z": None})
    assert json.loads(canonical(fields)) == {"v": [True, [-7, .25]], "u": 2**63, "z": None}
    assert type(fields["v"][0]) is bool and type(fields["u"]) is int
    assert type(fields["v"][1][1]) is float


@pytest.mark.parametrize("raw", [np.bool_(True), np.bool_(False), np.int64(0), np.float64(1),
                                 np.float32(.5), np.float64(np.nan), np.array([1])])
def test_native_finish_and_close(monkeypatch, tmp_path, raw):
    task = tmp_path / "task.json"
    task.write_bytes(b"{}")
    args = dict(directory=str(tmp_path), task_path=str(task), vm_image="unused",
                task_sha256=hashlib.sha256(task.read_bytes()).hexdigest(), native_acceptance=True)
    stream = StringIO()
    requests = [("open_desktop", args), ("finish", {}), ("close", {})]
    monkeypatch.setattr(sys, "stdin", StringIO("".join(
        json.dumps(dict(method=m, args=a, request_id=i)) + "\n" for i, (m, a) in enumerate(requests))))
    monkeypatch.setattr(sys, "stdout", stream)
    monkeypatch.setattr(bridge.signal, "signal", lambda *_: None)
    env = SimpleNamespace(provider=SimpleNamespace(container=SimpleNamespace(id="fixture")),
                          close=lambda: None, reset=lambda **kw: None, evaluate=lambda: raw)
    monkeypatch.setitem(sys.modules, "desktop_env.desktop_env", SimpleNamespace(DesktopEnv=lambda **kw: env))
    bridge.main()
    opened, result, closed = map(json.loads, stream.getvalue().splitlines())
    assert opened["ok"] and closed["ok"] and result["request_id"] == 1
    if isinstance(raw, np.ndarray) or not np.isfinite(raw):
        assert not result["ok"] and "value" not in result
    else:
        assert result["ok"] and result["value"]["task_success"] is bool(raw == 1.0)
        assert result["value"]["native_score"] == raw
        assert type(result["value"]["native_score"]) is type(raw.item())
