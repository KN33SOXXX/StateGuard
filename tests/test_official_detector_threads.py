import importlib.util
import os
import subprocess
import sys

import pytest

from stateguard.dagger.detector_threads import (
    PROFILE, PROFILE_KEY, THREAD_ENV, configure_detector_torch, enable_official_cpu_profile,
)
from stateguard.dagger.runtime import worker_launch


def launch(tmp_path):
    config = dict(agent_path=str(tmp_path), harness_path=str(tmp_path), gui_python=sys.executable)
    return worker_launch(config, tmp_path)


def test_official_worker_exports_early_limits(monkeypatch, tmp_path):
    monkeypatch.delenv(PROFILE_KEY, raising=False)
    for key in THREAD_ENV:
        monkeypatch.setenv(key, '1')
    enable_official_cpu_profile()
    assert os.environ[PROFILE_KEY] == PROFILE
    assert {key: os.environ[key] for key in THREAD_ENV} == THREAD_ENV

    # An inherited environment change cannot silently alter child limits.
    monkeypatch.setenv('OPENBLAS_NUM_THREADS', '48')
    env = launch(tmp_path)['env']
    assert {key: env[key] for key in THREAD_ENV} == THREAD_ENV
    assert env[PROFILE_KEY] == PROFILE


def test_existing_workers_keep_their_thread_settings(monkeypatch, tmp_path):
    monkeypatch.delenv(PROFILE_KEY, raising=False)
    monkeypatch.setenv('OMP_NUM_THREADS', '1')
    monkeypatch.setenv('OPENBLAS_NUM_THREADS', '11')
    env = launch(tmp_path)['env']
    assert (env['OMP_NUM_THREADS'], env['OPENBLAS_NUM_THREADS']) == ('1', '11')
    configure_detector_torch(None)


@pytest.mark.skipif(any(importlib.util.find_spec(lib) is None for lib in ('torch', 'transformers', 'numpy')),
                    reason='frozen detector dependencies are optional')
def test_scorer_sets_torch_limits_before_opening_head(monkeypatch, tmp_path):
    monkeypatch.setenv(PROFILE_KEY, PROFILE)
    child = launch(tmp_path)
    # A missing local head stops construction before any model or tokenizer access.
    program = """
from stateguard.dagger.frozen_detector import StagnationScorer
from stateguard.dagger.detector_threads import configure_detector_torch
import torch
torch.set_num_threads(1)
try:
    StagnationScorer('.', 'absent-test-head.npz')
except FileNotFoundError as error:
    assert error.filename == 'absent-test-head.npz'
else:
    raise AssertionError('expected the absent local head to stop initialization')
assert (torch.get_num_threads(), torch.get_num_interop_threads()) == (4, 2)
configure_detector_torch(torch)
assert (torch.get_num_threads(), torch.get_num_interop_threads()) == (4, 2)
"""
    subprocess.run([sys.executable, '-B', '-c', program], cwd=child['cwd'], env=child['env'],
                   check=True, timeout=60)
