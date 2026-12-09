"""Separate, bounded GUI and training-only teacher processes using existing runtimes."""
from __future__ import annotations

import json
import os
from pathlib import Path
import select
import subprocess
import time

from .contracts import Observation, canonical
from .detector_threads import THREAD_ENV, configure_detector_environment
from .teacher import TeacherLabel


def worker_launch(config, directory, *, teacher=False, teacher_config=None):
    environment = dict(os.environ)
    if teacher:
        environment.update(config['teacher_environment'])
        tcfg = teacher_config or {}
        environment['PERCEIVER_ENABLED'] = '1' if tcfg.get('perceiver_enabled', False) else '0'
        if tcfg.get('gui_only', True):
            environment['DOMAIN_CODING_GATE'] = '1'
    environment.update(CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1',
        PYTHONPATH=os.pathsep.join([config['agent_path']+'/vendor',
            str(Path(__file__).resolve().parents[2]), config['agent_path'], config['harness_path']]))
    configure_detector_environment(environment)
    return dict(args=[config['gui_python'], '-m', 'integrations.structagent.dagger_worker'],
                cwd=str(Path(directory).resolve()), env=environment)


class Worker:
    def __init__(self, config, directory, budget, *, teacher=False, teacher_config=None):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        self.budget = budget
        self.config = config
        self.sequence = 0
        self.phase = 'worker_startup'
        self.first_failure = None
        self.buffer = b''
        self.closed = False
        self.launch = worker_launch(config, directory, teacher=teacher, teacher_config=teacher_config)
        (self.directory/'launch.json').write_text(canonical(dict(
            argv=self.launch['args'], cwd=self.launch['cwd'], teacher=teacher,
            teacher_config=teacher_config or {},
            environment={k:self.launch['env'].get(k) for k in
                ('PYTHONPATH', 'CUDA_VISIBLE_DEVICES', 'PYTHONDONTWRITEBYTECODE',
                 'HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE', *THREAD_ENV,
                 'PERCEIVER_ENABLED', 'DOMAIN_CODING_GATE')},
            parent_cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'))))
        self.log = (self.directory/'worker.log').open('x')
        self.process = None
        try:
            self.process = subprocess.Popen(**self.launch, stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, stderr=self.log, start_new_session=True, bufsize=0)
        except BaseException as exc:
            self._failure(exc, 'spawn', 0)
            self.log.close()
            raise

    def _failure(self, exc, method, request_id):
        row = dict(stage=self.phase, method=method, request_id=request_id, error=repr(exc),
            worker_exit_status=self.process.poll() if self.process else None,
            worker_state=('running' if self.process and self.process.poll() is None else 'exited_or_not_started'),
            worker_log=str((self.directory/'worker.log').resolve()))
        if self.first_failure is None:
            self.first_failure = row
            (self.directory/'first_failure.json').write_text(canonical(row))
        return row

    def _read_line(self, timeout):
        deadline = time.monotonic()+timeout
        while b'\n' not in self.buffer:
            remaining = deadline-time.monotonic()
            if remaining <= 0 or not select.select([self.process.stdout], [], [], remaining)[0]:
                raise TimeoutError('Worker response deadline exceeded')
            chunk = os.read(self.process.stdout.fileno(), 65536)
            if not chunk:
                try:
                    self.process.wait(timeout=.5)
                except subprocess.TimeoutExpired:
                    pass
                raise RuntimeError('Worker EOF before a complete response; inspect '+str(self.directory/'worker.log'))
            self.buffer += chunk
        line, self.buffer = self.buffer.split(b'\n', 1)
        return line

    def request(self, method, *, cleanup=False, **args):
        if self.budget is None and method not in {'identity', 'close'}:
            raise ValueError('Deployment preflight permits identity/close only')
        if not cleanup and self.budget is not None:
            self.budget.check_time()
        self.sequence += 1
        stem = self.directory/f'{self.sequence:05d}_{method}'
        request = dict(request_id=self.sequence, method=method, args=args)
        stem.with_suffix('.request.json').write_text(canonical(request))
        start = time.monotonic()
        response = dict(ok=False, error='request_interrupted')
        try:
            self.process.stdin.write((canonical(request)+'\n').encode())
            self.process.stdin.flush()
            timeout = self.config.get('close_timeout_seconds', 20) if cleanup else self.config.get(
                'ipc_timeout_seconds' if method == 'identity' else 'request_timeout_seconds',
                30 if method == 'identity' else 600)
            if self.budget is not None and not cleanup:
                timeout = min(timeout, max(0, self.budget.allowance['deadline_unix']-time.time()))
            response = json.loads(self._read_line(timeout))
            if response.get('request_id') != self.sequence:
                raise RuntimeError('Worker response request_id mismatch')
            if not response['ok']:
                raise RuntimeError(response['error'])
            if method == 'identity':
                self.phase = 'ipc_ready'
            elif method == 'open_desktop':
                if response['value'].get('desktop_ready') is not True:
                    raise RuntimeError('Worker did not confirm desktop_ready')
                self.phase = 'desktop_ready'
            return response['value']
        except BaseException as exc:
            response = dict(ok=False, **self._failure(exc, method, self.sequence))
            raise
        finally:
            stem.with_suffix('.response.json').write_text(canonical(dict(response=response,
                elapsed_seconds=time.monotonic()-start)))

    def close(self):
        if self.closed:
            return
        error = None
        had_failure = self.first_failure is not None
        try:
            if self.process.poll() is None:
                value = self.request('close', cleanup=True)
                if value != {'closed': True}:
                    raise RuntimeError('Invalid worker close response')
        except BaseException as exc:
            error = exc
            self._failure(exc, 'close', self.sequence)
            (self.directory/'cleanup_error.json').write_text(canonical(dict(error=repr(exc))))
        try:
            if self.process.poll() is None:
                try:
                    self.process.wait(timeout=self.config.get('exit_timeout_seconds', 5))
                except subprocess.TimeoutExpired:
                    self.process.terminate()
                    try:
                        self.process.wait(timeout=self.config.get('terminate_timeout_seconds', 20))
                    except subprocess.TimeoutExpired:
                        self.process.kill()
                        self.process.wait()
                        (self.directory/'cleanup_incomplete.json').write_text(canonical(dict(
                            reason='worker_did_not_exit_after_termination',
                            owned_container_record='owned_container.json', requires_operator_check=True)))
        except BaseException as exc:
            error = error or exc
            self._failure(exc, 'process_shutdown', self.sequence)
            (self.directory/'shutdown_error.json').write_text(canonical(dict(error=repr(exc))))
        finally:
            self.process.stdin.close()
            self.process.stdout.close()
            self.log.close()
            self.closed = True
            (self.directory/'closed.json').write_text(canonical(dict(
                worker_exit_status=self.process.returncode, first_failure=self.first_failure,
                ipc_ready=self.phase in {'ipc_ready', 'desktop_ready'}, desktop_ready=self.phase == 'desktop_ready')))
        if error is not None and not had_failure:
            raise error


class RemoteDesktop:
    def __init__(self, config, task, directory, budget, *, native_acceptance):
        self.budget = budget
        self.native_acceptance = native_acceptance
        budget.consume('episodes')
        self.worker = Worker(config, directory, budget)
        try:
            self.worker.request('open_desktop', task_path=task['task_path'], task_sha256=task['task_sha256'],
                vm_image=config['vm_image'], directory=str(directory), native_acceptance=native_acceptance,
                capture_control_boxes=config.get('capture_control_boxes', False))
        except BaseException:
            try:
                self.worker.close()
            except Exception:
                pass  # The worker log retains cleanup errors; preserve the opening failure.
            raise

    def observe(self):
        self.budget.consume('observations')
        return Observation(**self.worker.request('observe'))

    def execute(self, operation):
        self.budget.consume('environment_attempts')
        return self.worker.request('execute', operation=operation)

    def check_progress(self, operation, before, after, receipt):
        from integrations.structagent.dagger import DesktopAdapter
        from types import SimpleNamespace
        return DesktopAdapter.check_progress(SimpleNamespace(public_checkpoint=None), operation, before, after, receipt)

    def finish(self):
        if self.native_acceptance:
            self.budget.consume('native_evaluations')
        return self.worker.request('finish')

    def final_audit(self):
        return self.finish()

    def close(self):
        self.worker.close()


class RemoteTeacher:
    def __init__(self, config, directory, budget, *, teacher_config=None):
        self.budget = budget
        self.teacher_config = dict(teacher_config or {})
        self.worker = Worker(config, directory, budget, teacher=True, teacher_config=self.teacher_config)
        try:
            open_args = dict(allowance=str(budget.path.resolve()),
                             directory=str(Path(directory)/'labels'))
            for key in ('gui_only', 'cache_ledger', 'perceiver_enabled'):
                if key in self.teacher_config:
                    open_args[key] = self.teacher_config[key]
            self.open_info = self.worker.request('open_teacher', **open_args)
        except BaseException:
            try:
                self.worker.close()
            except Exception:
                pass
            raise

    def label(self, snapshot):
        self.budget.consume('teacher_queries')
        return TeacherLabel(**self.worker.request('label', snapshot=snapshot.data()))

    def close(self):
        self.worker.close()
