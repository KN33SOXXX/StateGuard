import importlib.util
import os
import subprocess
import sys

import pytest

from stateguard.dagger.detector_threads import THREAD_ENV, configure_detector_torch
from stateguard.dagger.runtime import worker_launch


@pytest.fixture
def clean_threads(monkeypatch):
    for name in THREAD_ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv('SG_DETECTOR_CPU_PROFILE', raising=False)


def launch(tmp_path):
    config = dict(agent_path=str(tmp_path), harness_path=str(tmp_path), gui_python=sys.executable)
    return worker_launch(config, tmp_path)


def test_default_worker_preserves_native_threads(clean_threads, tmp_path, monkeypatch):
    monkeypatch.setenv('SG_DETECTOR_CPU_PROFILE', 'official-osworld-4x2')
    env = launch(tmp_path)['env']
    assert env['TOKENIZERS_PARALLELISM'] == 'false'
    assert not any(key in env for key in THREAD_ENV if key != 'TOKENIZERS_PARALLELISM')
    # No PyTorch queries or setters are necessary on the default path.
    configure_detector_torch(None)


def test_explicit_settings_inherited_without_other_overrides(clean_threads, monkeypatch, tmp_path):
    for key in ('SG_DETECTOR_TORCH_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        monkeypatch.setenv(key, '16')
    env = launch(tmp_path)['env']
    assert all(env[key] == '16' for key in THREAD_ENV if key not in ('NUMEXPR_NUM_THREADS', 'TOKENIZERS_PARALLELISM'))
    assert 'NUMEXPR_NUM_THREADS' not in env
    assert env['TOKENIZERS_PARALLELISM'] == 'false'


@pytest.mark.parametrize('sg,omp,expected', [('16', '3', 16), (None, '7', 7), (None, '6,2', 6)])
def test_thread_count_precedence(clean_threads, monkeypatch, sg, omp, expected):
    if sg is not None:
        monkeypatch.setenv('SG_DETECTOR_TORCH_THREADS', sg)
    monkeypatch.setenv('OMP_NUM_THREADS', omp)
    class Torch:
        threads = 1

        def get_num_threads(self):
            return self.threads

        def set_num_threads(self, count):
            self.threads = count

    torch = Torch()
    configure_detector_torch(torch)
    assert torch.threads == expected


@pytest.mark.parametrize('invalid', ['0', 'four'])
def test_invalid_explicit_setting_is_reported(clean_threads, monkeypatch, invalid):
    monkeypatch.setenv('SG_DETECTOR_TORCH_THREADS', invalid)
    with pytest.raises(ValueError, match='positive integer'):
        configure_detector_torch(None)


@pytest.mark.parametrize('requested', [None, '16'])
@pytest.mark.skipif(any(importlib.util.find_spec(lib) is None for lib in ('torch', 'transformers', 'numpy')),
                    reason='frozen detector dependencies are optional')
def test_real_scorer_configures_only_requested_threads(clean_threads, monkeypatch, tmp_path, requested):
    if requested is not None:
        monkeypatch.setenv('SG_DETECTOR_TORCH_THREADS', requested)
    child = launch(tmp_path)
    program = """
import os
import torch
from stateguard.dagger.frozen_detector import StagnationScorer
before = (torch.get_num_threads(), torch.get_num_interop_threads())
try:
    StagnationScorer('.', 'absent-test-head.npz')
except FileNotFoundError as error:
    assert error.filename == 'absent-test-head.npz'
else:
    raise AssertionError('expected missing local head')
expected_intra = int(os.environ.get('SG_DETECTOR_TORCH_THREADS', before[0]))
assert (torch.get_num_threads(), torch.get_num_interop_threads()) == (expected_intra, before[1])
"""
    subprocess.run([sys.executable, '-B', '-c', program], cwd=child['cwd'], env=child['env'],
                   check=True, timeout=60)
