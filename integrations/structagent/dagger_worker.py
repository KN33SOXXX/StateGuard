"""JSON-lines bridge in the existing GUI/MAS Python environment, never a GPU trainer."""
from __future__ import annotations

import contextlib
from dataclasses import asdict
import hashlib
import json
import importlib
import os
import signal
from pathlib import Path
import sys
import traceback

# Keep the frozen MAS's regular StateGuard package first. A deployment may
# contain only the new DAgger subpackage, which cannot otherwise be found
# alongside the regular vendored package. Extend this worker's search path
# without replacing the teacher's runtime/verification modules.
_dagger_before_bootstrap = [name for name in sys.modules if name == 'stateguard.dagger' or name.startswith('stateguard.dagger.')]
with contextlib.redirect_stdout(sys.stderr):
    import stateguard
    _dagger_parent = str(Path(__file__).resolve().parents[2]/'stateguard')
    if _dagger_parent not in stateguard.__path__:
        stateguard.__path__.append(_dagger_parent)
    _bootstrap_before_import = not _dagger_before_bootstrap and 'stateguard.dagger' not in sys.modules
    from stateguard.dagger.budget import Budget
    from stateguard.dagger.contracts import Snapshot, canonical
    from integrations.structagent.dagger import DesktopAdapter, FusionTeacherBackend


def score_payload(value):
    """Normalize NumPy scalars at the IPC boundary after native evaluation."""
    if isinstance(value, dict):
        return {key: score_payload(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [score_payload(item) for item in value]
    # An evaluated NumPy scalar implies the evaluator already imported NumPy.
    np = sys.modules.get('numpy')
    if np is not None:
        if isinstance(value, np.bool_):
            return bool(value)
        if isinstance(value, np.integer):
            return int(value)
        if isinstance(value, np.floating):
            return float(value)
    return value


def main():
    def terminate(signum, frame):
        raise SystemExit('Worker terminated; closing only its owned environment')
    signal.signal(signal.SIGTERM, terminate)
    wire = sys.stdout
    desktop = teacher = None
    with contextlib.redirect_stdout(sys.stderr):
        try:
            for line in sys.stdin:
                request = json.loads(line)
                method, args = request['method'], request.get('args', {})
                try:
                    if method == 'identity':
                        core = {name:importlib.import_module(name).__file__ for name in (
                            'stateguard.runtime.verification_debt', 'stateguard.verification.contracts',
                            'stateguard.verification.result')} if args.get('inspect_core') else {}
                        value = dict(stateguard_package=stateguard.__file__,
                            dagger_module=sys.modules[Budget.__module__].__file__,
                            cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                            bootstrap_before_dagger_import=_bootstrap_before_import,
                            preexisting_dagger_modules=_dagger_before_bootstrap,
                            core_modules=core, worker_entry=__file__, argv=sys.argv,
                            cwd=os.getcwd(), pid=os.getpid(), ipc_ready=True,
                            desktop_ready=desktop is not None)
                    elif method == 'open_desktop':
                        if desktop is not None or teacher is not None:
                            raise ValueError('Worker already owns a runtime')
                        from desktop_env.desktop_env import DesktopEnv
                        raw = Path(args['task_path']).read_bytes()
                        if hashlib.sha256(raw).hexdigest() != args['task_sha256']:
                            raise ValueError('Task configuration changed')
                        env = DesktopEnv(provider_name='docker', path_to_vm=args['vm_image'],
                            cache_dir=str(Path(args['directory'])/'cache'), headless=True,
                            screen_size=(1920, 1080), require_a11y_tree=False, require_terminal=False)
                        (Path(args['directory'])/'owned_container.json').write_text(canonical(
                            dict(container_id=env.provider.container.id)))
                        try:
                            task_config = json.loads(raw)
                            task_id = task_config.get('id', Path(args['task_path']).stem)
                            env.reset(task_config=task_config)
                            desktop = DesktopAdapter(env, Path(args['directory'])/'observations',
                                native_acceptance=args['native_acceptance'], task_id=task_id,
                                attempt=os.environ.get('SG_CAL_ATTEMPT'),
                                capture_control_boxes=args.get('capture_control_boxes', False))
                        except BaseException:
                            env.close()
                            raise
                        value = dict(desktop_ready=True, container_id=env.provider.container.id)
                    elif method == 'open_teacher':
                        if desktop is not None or teacher is not None:
                            raise ValueError('Teacher must have a separate worker without a live VM')
                        budget = Budget(args['allowance'])
                        teacher = FusionTeacherBackend(args['directory'], budget=budget,
                            max_http_calls=budget.remaining('teacher_http_calls'),
                            deadline=budget.allowance['deadline_unix'],
                            gui_only=args.get('gui_only', True),
                            cache_ledger=args.get('cache_ledger', True),
                            perceiver_enabled=args.get('perceiver_enabled', False))
                        value = dict(ready=True, teacher_config=teacher.config_summary)
                    elif method == 'label':
                        value = teacher.label(Snapshot(canonical(args['snapshot']))).to_dict()
                    elif method == 'observe':
                        value = asdict(desktop.observe())
                    elif method == 'execute':
                        value = desktop.execute(args['operation'])
                    elif method == 'finish':
                        value = score_payload(desktop.finish())
                        # Keep non-finite or unsupported scores on the error path.
                        canonical(value)
                    elif method == 'close':
                        if desktop:
                            desktop.close()
                            desktop = None
                        value = dict(closed=True)
                    else:
                        raise ValueError('Unsupported bridge operation: ' + method)
                    response = dict(ok=True, value=value, request_id=request.get('request_id'))
                except Exception as exc:
                    traceback.print_exc(file=sys.stderr)
                    response = dict(ok=False, error=repr(exc), request_id=request.get('request_id'))
                wire.write(canonical(response)+'\n')
                wire.flush()
                if method == 'close':
                    break
        finally:
            if desktop:
                desktop.close()


if __name__ == '__main__':
    main()
