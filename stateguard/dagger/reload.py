"""Fresh-process adapter reload/protocol diagnostic, not GUI evaluation."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from .budget import Budget, BudgetedStudent
from .contracts import Snapshot, canonical


def reload_launch(config, directory, adapter):
    root = Path(directory).resolve()
    env = dict(os.environ)
    for name in config['runtime']['teacher_environment']:
        env.pop(name, None)
    env['CUDA_VISIBLE_DEVICES'] = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    env.update(PYTHONPATH=str(Path(__file__).resolve().parents[2]), DAGGER_TEACHER_ENABLED='0',
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    return dict(args=[sys.executable, '-m', 'stateguard.dagger.reload',
        '--config', str(root/'config.json'), '--example', str(root/'example.json'),
        '--adapter', str(adapter), '--output', str(root/'generation.json')], env=env, cwd=str(root))


def fresh_reload(config, budget, adapter, example, directory):
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=False)
    budget.check_time()
    if budget.remaining('student_calls') <= 0:
        raise ValueError('No remaining reload generation allowance')
    if os.environ.get('CUDA_VISIBLE_DEVICES') not in {str(g) for g in budget.allowance['gpu_ids']}:
        raise ValueError('Reload must retain the authorized student GPU, not CPU-worker CUDA hiding')
    (root/'config.json').write_text(canonical(config))
    (root/'example.json').write_text(canonical(example))
    launch = reload_launch(config, root, adapter)
    (root/'launch.json').write_text(canonical(dict(argv=launch['args'], cwd=launch['cwd'],
        cuda_visible_devices=launch['env'].get('CUDA_VISIBLE_DEVICES'),
        teacher_enabled=False, parent_pid=os.getpid())))
    start = time.monotonic()
    with (root/'worker.log').open('x') as log:
        process = subprocess.Popen(**launch, stdout=log, stderr=log)
        try:
            code = process.wait(timeout=max(.001, budget.allowance['deadline_unix']-time.time()))
            if code != 0:
                raise RuntimeError('Fresh reload failed; inspect '+str(root/'worker.log'))
            result = json.loads((root/'generation.json').read_text())
            if result['pid'] == os.getpid() or result['teacher_enabled'] or result['executed']:
                raise ValueError('Reload diagnostic was not independent')
            return result
        except BaseException:
            (root/'parent_failure.txt').write_text(traceback.format_exc())
            raise
        finally:
            try:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
            except Exception:
                (root/'shutdown_failure.txt').write_text(traceback.format_exc())
            (root/'process.json').write_text(canonical(dict(pid=process.pid,
                exit_status=process.returncode, elapsed_seconds=time.monotonic()-start)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('config', 'example', 'adapter', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    student = None
    try:
        config = json.loads(args.config.read_text())
        if os.environ.get('DAGGER_TEACHER_ENABLED') != '0':
            raise ValueError('Reload child must disable the teacher explicitly')
        budget = Budget(config['authorized_budget_path'])
        if budget.remaining('student_calls') <= 0:
            raise ValueError('No remaining reload generation allowance')
        if os.environ.get('CUDA_VISIBLE_DEVICES') not in {str(g) for g in budget.allowance['gpu_ids']}:
            raise ValueError('Reload GPU outside allowance')
        example = json.loads(args.example.read_text())
        snapshot = Snapshot(canonical(example['student_input']))
        if snapshot.id != example['snapshot_id']:
            raise ValueError('Reload snapshot mismatch')
        from .policy import HFStudent
        cfg = config['training']
        student = BudgetedStudent(HFStudent(cfg['model_path'], str(args.adapter),
            max_prompt_length=cfg['max_prompt_length'], max_new_tokens=cfg['max_completion_length']), budget)
        start = time.monotonic()
        result = student.generate(snapshot)
        if any(name == 'mm_agents' or name.startswith('mm_agents.') for name in sys.modules):
            raise ValueError('MAS imported during independent reload')
        result.update(pid=os.getpid(), teacher_enabled=False, teacher_takeover=False, executed=False,
            diagnostic_only=True, gui_post_test=False, effectiveness_claim=False,
            adapter=str(args.adapter), source_snapshot_id=snapshot.id, elapsed_seconds=time.monotonic()-start)
        args.output.write_text(canonical(result))
    except BaseException:
        args.output.with_name('first_failure.txt').write_text(traceback.format_exc())
        raise
    finally:
        if student is not None:
            try:
                student.close()
            except Exception:
                args.output.with_name('cleanup_failure.txt').write_text(traceback.format_exc())


if __name__ == '__main__':
    main()
