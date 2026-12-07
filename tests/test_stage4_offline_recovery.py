"""CPU-only collection boundary tests. On Server A, use the hash-pinned native loop itself."""
import ast
import datetime
import json
import logging
import os
from pathlib import Path
import signal
import sys
import textwrap
import time
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import full_mas_task as core
from stage4_offline_native import Recorder, collection_episode


def collection_loop(tmp_path, monkeypatch, recorder):
    native_root = Path(os.getenv("SG_NATIVE_TEST_ROOT", core.NATIVE))
    m2_root = Path(os.getenv("SG_M2_TEST_ROOT", core.M2))
    source = native_root/"lib_run_single.py"
    if source.exists() and (m2_root/"native_task.py").is_file():
        assert core.sha(source) == core.NATIVE_HASHES["lib_run_single.py"]
        assert core.sha(m2_root/"native_task.py") == core.M2_HASHES["native_task.py"]
        tree = ast.parse(source.read_text())
        fn = next(node for node in tree.body if getattr(node, "name", "") == "run_single_example")
        m2_tree = ast.parse((m2_root/"native_task.py").read_text())
        bounded = next(node for node in m2_tree.body if getattr(node, "name", "") == "bounded_source")
        scope = dict(ast=ast, textwrap=textwrap)
        exec(compile(ast.Module([bounded], []), str(m2_root/"native_task.py"), "exec"), scope)
        bound = scope["bounded_source"]
    else:
        # Portable equivalent of the two boundaries; the pinned production bytes
        # are selected above whenever the native checkout is installed.
        native_root = tmp_path
        source = tmp_path/"lib_run_single.py"
        source.write_text(
            "def run_single_example(agent, env, example, max_steps, instruction, args, example_result_dir, scores):\n"
            "    env.controller.start_recording()\n"
            "    try:\n"
            "        while _budget.next_decision():\n"
            "            _, actions = agent.predict(instruction, {})\n"
            "            for action in actions: _budget.outer_step(env, action, 0)\n"
            "    except _WallStop:\n        _budget.reason = 'seconds'\n"
            "    _budget.begin_scoring()\n"
            "    result = env.evaluate()\n"
            "    if result >= 0:\n"
            "        with open(os.path.join(example_result_dir, 'result.txt'), 'w') as out: out.write(str(result))\n"
            "    env.controller.end_recording(os.path.join(example_result_dir, 'recording.mp4'))\n")
        fn = ast.parse(source.read_text()).body[0]
        bound = lambda code: code
    lib = ModuleType("lib_run_single")
    log = logging.getLogger("native-recovery-test")
    lib.__dict__.update(__file__=str(source), setup_logger=lambda *_:log, logger=log,
            mind2web_eval=SimpleNamespace(is_mind2web_task=lambda x:False), _dump_agent_runtime_config=Mock(),
            time=SimpleNamespace(sleep=Mock()), os=os, datetime=datetime, _dump_eval_result_files=Mock(),
            log_task_completion=Mock(), write_trajectory_html=Mock(), teardown_logger=Mock())
    exec(compile(ast.Module([fn], []), str(source), "exec"), lib.__dict__)
    monkeypatch.setitem(sys.modules, "lib_run_single", lib)
    monkeypatch.setattr(core, "NATIVE", native_root)
    class WallStop(BaseException):
        pass
    opts = SimpleNamespace(temperature=0, top_p=.9, max_tokens=1500, screen_width=1920, screen_height=1080,
                           provider_name="docker", observation_type="screenshot", sleep_after_execution=0)
    native = SimpleNamespace(ACTIONS=30, WallStop=WallStop, EnvironmentCap=type("EnvironmentCap",(BaseException,),{}),
                             bounded_source=bound, native_entry=lambda *args:([], {}, opts))
    _, compiled, _, _, _ = core.bounded_loop(native, recorder.budget, tmp_path, None,
            policy_stop=(collection_episode.EpisodeStopped, recorder.record_policy_stop))
    return compiled, opts, WallStop


@pytest.mark.parametrize("failure,score", [("empty",.375), ("verifier_json",0.0), ("empty",-1),
                                         ("verifier_json","error"), ("wall",1.0), ("unrelated",None)])
def test_rollout_scoring_and_recording_boundaries(tmp_path, monkeypatch, failure, score):
    calls = []
    budget = SimpleNamespace(attempts=0, decisions=0, executed=0, outer=True, collecting=True, reason=None)
    def decide():
        budget.decisions += 1
        assert budget.decisions == 1, "No further policy step after a terminal error"
        return True
    def score_phase():
        budget.collecting = False
        calls.append("scoring")
    def outer_step(env, action, pause):
        budget.attempts += 1
        return env.step(action)
    budget.next_decision, budget.begin_scoring, budget.outer_step = decide, score_phase, outer_step
    recorder = Recorder(tmp_path, {}, True, budget)
    run, opts, wall = collection_loop(tmp_path, monkeypatch, recorder)
    def finish(path):
        assert calls.count("close") == 0, "Duplicate native recording close"
        calls.append("close")
        Path(path).write_bytes(b"recording")
    def evaluate():
        assert not budget.collecting
        calls.append("evaluate")
        if score == "error":
            raise ValueError("native evaluator unavailable")
        return score
    env = SimpleNamespace(vm_ip="mock", reset=Mock(), _get_obs=lambda:{}, evaluate=evaluate,
                          controller=SimpleNamespace(start_recording=lambda:calls.append("open"), end_recording=finish))
    env.step = lambda action: recorder.wrap_env(lambda *args:pytest.fail("Empty type reached the VM"))(env,action)
    def predict(*args, **kwargs):
        if failure == "wall":
            raise wall("seconds")
        if failure in {"verifier_json","unrelated"}:
            raise collection_episode.EpisodeStopped("verification_budget", audit_id="audit",
                    explanation=("Progressive verification unknown: JSONDecodeError: invalid JSON; attempt 3/3"
                                 if failure=="verifier_json" else "contradicted"))
        recorder.operations = ["type"]
        return "Action: type(content='')", ["import pyautogui\nimport time\n"]
    agent = SimpleNamespace(reset=Mock(),predict=predict)
    task = {"id":"test","evaluator":{"func":"native"}}
    old_handler = signal.getsignal(signal.SIGALRM)
    assert signal.getitimer(signal.ITIMER_REAL)[0] == 0
    def unexpected_timeout(*args):
        raise AssertionError("Outer deadline expired")
    try:
        signal.signal(signal.SIGALRM, unexpected_timeout)
        signal.setitimer(signal.ITIMER_REAL, 5)
        collection_episode.run_episode(agent, tmp_path, lambda:run(agent, env, task,25,"test",opts,str(tmp_path),[]),
                lambda:finish(tmp_path/"recording.mp4"), None, None, cleanup_seconds=.3)
        assert 0 < signal.getitimer(signal.ITIMER_REAL)[0] <= 5
        assert signal.getsignal(signal.SIGALRM) is unexpected_timeout
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old_handler)
    assert calls == (["open","close"] if failure=="unrelated" else ["open","scoring","evaluate","close"])
    if failure in {"empty","verifier_json"}:
        stop = json.loads((tmp_path/"policy_stop.json").read_text())
        assert stop["reason"] == ("empty_type_compiled_without_action" if failure=="empty"
                                  else "progressive_verifier_json_exhausted")
        assert stop["decision"]==1 and stop["environment_attempt"]==int(failure=="empty")
    else:
        assert not (tmp_path/"policy_stop.json").exists()
    if score in {-1,"error",None}:
        assert not (tmp_path/"result.txt").exists()
        assert "cleanup_error" not in json.loads((tmp_path/"termination.json").read_text())
    else:
        assert float((tmp_path/"result.txt").read_text()) == score


def test_shorter_recording_deadline_preserves_remaining_outer_time():
    original = signal.getsignal(signal.SIGALRM)
    assert signal.getitimer(signal.ITIMER_REAL)[0] == 0
    try:
        signal.signal(signal.SIGALRM, lambda *_:pytest.fail("Outer alarm should not fire"))
        signal.setitimer(signal.ITIMER_REAL, .6)
        with pytest.raises(collection_episode.EpisodeStopped, match="recording_cleanup_timeout"):
            with collection_episode.recording_deadline(.03):
                time.sleep(.5)
        assert 0 < signal.getitimer(signal.ITIMER_REAL)[0] < .59
        class OuterExpired(BaseException):
            pass
        def expire(*args):
            raise OuterExpired
        signal.signal(signal.SIGALRM, expire)
        signal.setitimer(signal.ITIMER_REAL, .03)
        with pytest.raises(OuterExpired), collection_episode.recording_deadline(.5):
            time.sleep(.4)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, original)
