"""Attempt-local observation and recovery for the 8B-v2 training workers."""
from __future__ import annotations

from contextlib import contextmanager
import json
import time
from unittest.mock import patch


class AtSpiUnavailable(ValueError):
    """No usable AT-SPI tree for this frame. Discard the entire pair."""


def _fail(directory, sequence, reason):
    path = directory / "at_spi_failure.json"
    with path.open("x") as f:
        json.dump(dict(sequence=sequence, reason=reason), f)
    raise AtSpiUnavailable(reason)


def _pair(controller, screenshot, directory, sequence, deadline):
    """Use the guest's GET once per capture, bypassing its nested retry loop."""
    import requests

    # The collector may reobserve after a failed operation. It must not start
    # a second retry cycle for the failed frame or observe an earlier tree.
    if (directory / "at_spi_failure.json").exists():
        raise AtSpiUnavailable("attempt_already_aborted")
    for retry, delay in enumerate((0, 1.5, 3.0)):
        if deadline is not None and time.monotonic() + delay >= deadline:
            _fail(directory, sequence, "observation_deadline")
        if delay:
            time.sleep(delay)
        image = screenshot()
        timeout = 30 if deadline is None else min(30, deadline - time.monotonic())
        if timeout <= 0:
            _fail(directory, sequence, "observation_deadline")
        status = tree = None
        try:
            response = requests.get(controller.http_server + "/accessibility",
                                    timeout=timeout, allow_redirects=False)
            status = response.status_code
            if status == 200:
                payload = response.json()
                tree = payload.get("AT") if isinstance(payload, dict) else None
        except (requests.RequestException, json.JSONDecodeError):
            pass
        with (directory / "at_spi_http.jsonl").open("a") as f:
            f.write(json.dumps(dict(sequence=sequence, retry=retry, http_status=status,
                                    delay_seconds=delay)) + "\n")
        if status == 500 and retry < 2:
            continue
        if isinstance(tree, dict):
            tree = tree.get("AT_SPI", tree.get("accessibility_tree"))
        if not isinstance(tree, str) or not tree.lstrip().startswith("<"):
            _fail(directory, sequence, "http_500_exhausted" if status == 500 else "missing_tree")
        return image, tree


@contextmanager
def desktop_frames(adapter, policy, directory, deadline=None):
    """Run inside the frozen desktop context, after its containment checks."""
    observe = adapter.observe

    def paired(desktop):
        controller = desktop.env.controller
        capture = desktop._capture_native_frame
        pending = []

        # Original observe increments the sequence and checks containment
        # before invoking _capture_native_frame. Publish only a successful pair.
        def fresh(initial):
            image, tree = _pair(controller, lambda: capture(initial), directory,
                                desktop.sequence, deadline)
            pending.append(tree)
            return image

        with (patch.object(desktop, "_capture_native_frame", fresh),
              patch.object(controller, "get_accessibility_tree", pending.pop)):
            obs = observe(desktop)
        # The original policy checks image SHA, sequence and resolution. A
        # mismatched sidecar is a hard failure, not an environmental retry.
        try:
            if pending or obs.sequence != desktop.sequence:
                raise ValueError("Unexpected desktop observation order")
            status = policy.visible_boxes(vars(obs))[0]
        except Exception:
            # The generic collector can swallow a post-action exception and
            # reobserve. Preserve an integrity violation across that boundary.
            (directory / "at_spi_integrity_failure").touch()
            raise
        if status != "observed":
            _fail(directory, desktop.sequence, "geometry_unavailable")
        return obs

    with patch.object(adapter, "observe", paired):
        yield


@contextmanager
def native_frames(capture_module, directory, deadline=None):
    """Apply the same acquisition rule to Full MAS pre-action observations."""
    public_frame = capture_module.public_frame

    def paired(env, policy, path, sequence):
        controller = env.controller
        image, tree = _pair(controller, controller.get_screenshot, directory, sequence, deadline)
        with (patch.object(controller, "get_screenshot", iter([image]).__next__),
              patch.object(controller, "get_accessibility_tree", iter([tree]).__next__)):
            try:
                return public_frame(env, policy, path, sequence)
            except ValueError as error:
                if str(error) != "Missing observed AT-SPI geometry":
                    raise
                _fail(directory, sequence, "geometry_unavailable")

    with patch.object(capture_module, "public_frame", paired):
        yield


def _read(path):
    return json.loads(path.read_bytes())


def _hard_stop(directory):
    return any((directory / f).exists() for f in (
        "boundary.json", "model_service_error.json", "at_spi_integrity_failure"))


def isolated_episode(directory, run):
    """Return normally on corroborated guest failures so the sibling can finish.

    Preserve the runner's complete cost record, both HTTP ledgers and every
    bound action. Never turn an unrelated error or an existing score into a retry.
    """
    path = directory / "attempt.json"
    rollout = directory / ("rollout_" + directory.name)
    try:
        run()
    except Exception as exc:
        meta = _read(path)
        failure = rollout / "desktop/first_failure.json"
        if (_hard_stop(directory) or meta["status"] != "failed" or meta["native_score"] is not None
                or meta.get("error") != repr(exc)):
            raise
        if type(exc) is ValueError and str(exc) == "No same-frame AT-SPI geometry":
            pass
        elif failure.exists():
            rec = _read(failure)
            if (rec.get("method") not in ("open_desktop", "observe", "finish")
                    or rec.get("role", "desktop") != "desktop" or rec["error"] != repr(exc)):
                raise
            # A registration, security, malformed IPC or disk error can also
            # happen inside a desktop RPC. Such errors must stop the queue.
            if not any(tag in rec["error"] for tag in (
                    "AtSpiUnavailable(", "Native image contract changed:", "ConnectionError(",
                    "ConnectTimeout(", "ReadTimeout(", "TimeoutError(", "Worker EOF before",
                    "ConnectionResetError(", "BrokenPipeError(", "RemoteDisconnected(",
                    "Failed to start the virtual machine", "Failed to reset the environment")):
                raise
        else:
            raise
        meta.update(status="unscored", native_status="native_environment_failure")
    else:
        meta = _read(path)
        if _hard_stop(directory):
            raise RuntimeError("Collection boundary stop")
        if meta["native_score"] is not None:
            if (directory / "at_spi_failure.json").exists():
                raise RuntimeError("Scored an invalid observation")
            return
        if meta["status"] not in ("unscored", "complete"):
            raise RuntimeError("Incomplete native attempt")
        meta["status"] = "unscored"

    failure = directory / "at_spi_failure.json"
    if failure.exists():
        details = _read(failure)
        if details["reason"] == "http_500_exhausted":
            events = [json.loads(line) for line in (directory / "at_spi_http.jsonl").read_text().splitlines()]
            history = [(e["retry"], e["http_status"], e["delay_seconds"]) for e in events
                       if e["sequence"] == details["sequence"]]
            if history != [(0, 500, 0), (1, 500, 1.5), (2, 500, 3.0)]:
                raise ValueError("Uncorroborated AT-SPI failure")
        meta.update(native_status="at_spi_unavailable", at_spi_failure=details)
    temp = path.with_suffix(".isolated")
    temp.write_text(json.dumps(meta, allow_nan=False) + "\n")
    temp.replace(path)


def next_wave(task_ids, histories):
    """Finish the first pass, then retry only released, scoreless attempts once."""
    first, retries = [], []
    for tid in task_ids:
        past = histories[tid]
        if not past:
            first.append(tid)
            continue
        if (len(past) > 2 or (len(past) == 2 and past[0]["status"] != "unscored")
                or any(a["attempt_number"] != i or a.get("baseline_preserved") is not True
                       or a["status"] != ("unscored" if a["native_score"] is None else "scored")
                       for i, a in enumerate(past, 1))):
            raise ValueError("Invalid retry history or missing release receipt")
        if len(past) == 1 and past[0]["status"] == "unscored":
            retries.append(tid)
    return (first or retries)[:2]
