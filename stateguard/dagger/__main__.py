"""Explicit preflight, calibration, bounded DAgger training and independent evaluation."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time

from .contracts import canonical, digest
from .budget import ResourceLimit
from .evaluation import calibrate
from .stagnation import DetectorConfig


class ResourceDeadline(ResourceLimit):
    """Not swallowed by model retry handlers or collector best-effort fallbacks."""


@contextmanager
def resource_deadline(deadline):
    def stop(signum, frame):
        raise ResourceDeadline('Explicit resource deadline reached')
    previous = signal.signal(signal.SIGALRM, stop)
    signal.setitimer(signal.ITIMER_REAL, max(.001, deadline-time.time()))
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def work_deadline(config, allowance):
    reserve = config.get('cleanup_reserve_seconds', 0)
    if reserve < 0 or reserve != allowance.get('cleanup_reserve_seconds', 0):
        raise ValueError('Cleanup reserve must match the explicit allowance')
    deadline = allowance['deadline_unix']-reserve
    if deadline <= time.time():
        raise ResourceDeadline('No authorized work time remains before cleanup reserve')
    return deadline


def validate_config(config, *, check_paths=False):
    if config['initial_adapter'] is not None:
        raise ValueError('S0 cannot be the offline warmup adapter')
    if config['rounds'] < 1 or config['training']['updates_per_round'] < 1:
        raise ValueError('Explicit finite rounds and updates are required')
    if not 0 <= config['evaluation']['minimum_success_rate'] <= 1:
        raise ValueError('Invalid predeclared success constraint')
    values = [t for ids in config['splits'].values() for t in ids]
    if len(values) != len(set(values)) or set(values) & set(config['excluded_main60_ids']):
        raise ValueError('Overlapping splits or prohibited old main60 tasks')
    if {t['id'] for t in config['tasks']} != set(values):
        raise ValueError('Task manifest and splits differ')
    for task in config['tasks']:
        if task['id'] not in config['splits'][task['split']]:
            raise ValueError('Task in wrong split')
        if check_paths:
            raw = Path(task['task_path']).read_bytes()
            actual = json.loads(raw)
            if hashlib.sha256(raw).hexdigest() != task['task_sha256'] or actual['instruction'] != task['instruction']:
                raise ValueError('Task content changed: '+task['id'])
    from .live import controller_settings
    DetectorConfig(**controller_settings(config, config['detector']['mode']))
    if config['episode_limits']['takeover_events'] or config['episode_limits']['takeover_actions']:
        raise ValueError('This direct first-round launcher never enables teacher takeovers')
    return dict(status='configuration_valid', config_version=digest(config),
        live_authorized=config.get('authorized_budget_path') is not None,
        initial_aggregate=0, offline_warmup=False,
        new_training_updates_planned=config['rounds']*config['training']['updates_per_round'],
        paths_checked=check_paths, teacher_during_independent_eval=False)


def source_manifest():
    root = Path(__file__).resolve().parents[2]
    paths = list((root/'stateguard/dagger').glob('*.py')) + list((root/'integrations/structagent').glob('dagger*.py'))
    head = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=root, text=True, capture_output=True)
    return dict(head=head.stdout.strip() if head.returncode == 0 else None,
        files={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['preflight', 'deployment-preflight', 'minimal',
                                        'collect-calibration', 'calibrate', 'train', 'eval'])
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--check-paths', action='store_true')
    parser.add_argument('--calibration-rows', type=Path)
    parser.add_argument('--adapter', type=Path)
    parser.add_argument('--groups', default='ABCDE')
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    preflight = validate_config(config, check_paths=args.check_paths or args.mode in {
        'train', 'minimal', 'eval', 'collect-calibration'})
    if args.mode == 'preflight':
        print(canonical(preflight))
        return
    if args.output is None or args.output.exists():
        parser.error('--output must be a new path; prior results are never overwritten')
    from .preflight import deployment_preflight
    if args.mode == 'deployment-preflight':
        print(canonical(deployment_preflight(config['runtime'], args.output)))
        return
    if args.mode == 'calibrate':
        if args.calibration_rows is None:
            parser.error('--calibration-rows required; no fabricated calibration labels')
        rows = [json.loads(line) for line in args.calibration_rows.read_text().splitlines()]
        result = calibrate(rows, config['splits']['calibration'],
            max_false_positive_rate=config['evaluation']['max_false_positive_rate'])
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x') as handle:
            handle.write(canonical(result)+'\n')
        return
    from .live import LiveRuntime
    from .rounds import collect_calibration, evaluate_groups, run_rounds
    if args.mode == 'eval' and args.adapter:
        manifest_path = args.adapter.resolve().parent/'manifest.json'
        manifest = json.loads(manifest_path.read_text())
        if manifest.get('objective') != 'masked_teacher_cross_entropy' or manifest.get('offline_warmup') is not False:
            raise ValueError('Learned evaluation groups require a traceable direct-DAgger adapter')
    from .budget import Budget
    budget = Budget(config.get('authorized_budget_path'))
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if visible not in {str(g) for g in budget.allowance['gpu_ids']}:
        parser.error('Set CUDA_VISIBLE_DEVICES to one authorized GPU3-6')
    if config.get('workflow') == 'minimal_engineering' and (
            args.mode != 'minimal' or budget.allowance.get('workflow') != 'minimal_engineering'):
        parser.error('Minimal configuration requires explicit authorization for the minimal workflow')
    if config.get('workflow') == 'minimal_engineering':
        if not config.get('required_carryover') or budget.allowance.get('carryover') != config['required_carryover']:
            parser.error('Minimal attempt must preserve the specified prior allowance and usage')
        if budget.remaining('episodes') < 1 or budget.remaining('updates') < 1:
            parser.error('No complete minimal attempt remains; do not reload weights or retry')
    config['source']['implementation'] = source_manifest()
    runtime = None
    try:
        with resource_deadline(work_deadline(config, budget.allowance)):
            deployment_preflight(config['runtime'], args.output.with_name(args.output.name+'_deployment_preflight'))
            runtime = LiveRuntime(config)
            if args.mode == 'minimal':
                from .minimal import run_minimal
                result = run_minimal(config, config['tasks'], runtime, args.output)
            elif args.mode == 'train':
                result = run_rounds(config, config['tasks'], runtime, args.output)
            elif args.mode == 'collect-calibration':
                result = collect_calibration(config, config['tasks'], runtime, args.output)
            else:
                result = evaluate_groups(config, config['tasks'], runtime, args.output,
                    str(args.adapter.resolve()) if args.adapter else None, tuple(args.groups))
            print(canonical(result))
    finally:
        if runtime is not None:
            try:
                runtime.close()
            except Exception as exc:
                args.output.mkdir(parents=True, exist_ok=True)
                (args.output/'launcher_cleanup_error.json').write_text(canonical(dict(error=repr(exc))))


if __name__ == '__main__':
    main()
