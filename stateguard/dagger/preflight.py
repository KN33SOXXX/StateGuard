"""The actual CPU worker startup path, with no VM or model construction."""
from __future__ import annotations

import os
from pathlib import Path

from .contracts import canonical
from .runtime import Worker


def deployment_preflight(config, directory):
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=False)
    parent_cuda = os.environ.get('CUDA_VISIBLE_DEVICES')
    source = Path(__file__).resolve().parents[2]
    vendor = Path(config['agent_path']).resolve()/'vendor/stateguard'
    result = dict(ipc_ready=False, desktop_ready=False, student_weights_loaded=False,
                  parent_cuda_before=parent_cuda, workers=[])
    try:
        for teacher in (False, True):
            worker = Worker(config, root/('teacher' if teacher else 'desktop'), None, teacher=teacher)
            try:
                identity = worker.request('identity', inspect_core=True)
                expected = {
                    'stateguard_package': vendor/'__init__.py',
                    'dagger_module': source/'stateguard/dagger/budget.py',
                    'worker_entry': source/'integrations/structagent/dagger_worker.py'}
                for key, path in expected.items():
                    if Path(identity[key]).resolve() != path.resolve():
                        raise ValueError('Wrong worker module origin: '+key)
                for name in ('stateguard.runtime.verification_debt',
                             'stateguard.verification.contracts', 'stateguard.verification.result'):
                    if Path(identity['core_modules'][name]).resolve() != (
                            vendor/Path(*name.split('.')[1:])).with_suffix('.py').resolve():
                        raise ValueError('Frozen teacher core replaced: '+name)
                if (not identity['bootstrap_before_dagger_import'] or identity['preexisting_dagger_modules']
                        or identity['cuda_visible_devices'] != '' or identity['desktop_ready']
                        or not identity['ipc_ready'] or Path(identity['cwd']).resolve() != worker.directory.resolve()):
                    raise ValueError('Worker bootstrap/readiness/isolation mismatch')
                result['workers'].append(dict(teacher_environment=teacher, identity=identity))
            except BaseException as exc:
                worker._failure(exc, 'identity_validation', worker.sequence)
                raise
            finally:
                worker.close()
            if worker.process.returncode != 0:
                raise RuntimeError('Worker did not close cleanly')
        if os.environ.get('CUDA_VISIBLE_DEVICES') != parent_cuda:
            raise RuntimeError('CPU worker environment leaked into parent')
        result.update(ipc_ready=True, parent_cuda_after=os.environ.get('CUDA_VISIBLE_DEVICES'))
        return result
    except BaseException as exc:
        result['error'] = repr(exc)
        raise
    finally:
        (root/'result.json').write_text(canonical(result))
