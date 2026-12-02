"""Empty-start, student-first DAgger rounds. All model/VM work is injected and bounded."""
from __future__ import annotations

from pathlib import Path
import json
import time
import traceback

from .contracts import Journal, digest
from .data import Aggregate
from .evaluation import select_checkpoint, summarize


def accounting(runtime):
    return runtime.accounting() if hasattr(runtime, 'accounting') else {'kind':'mock_no_live_resources'}


def budget_receipt(runtime, before):
    after = accounting(runtime)
    return dict(before=before, after=after, consumed={
        k:v-before.get(k, 0) for k,v in after.items() if isinstance(v, (int, float))})


def run_rounds(config, tasks, runtime, directory):
    journal = Journal(directory)
    split_tasks = {split:[t['id'] for t in tasks if t['split'] == split]
                   for split in ('train', 'calibration', 'validation', 'test')}
    aggregate = Aggregate(Path(directory)/'aggregate', split_tasks)
    if aggregate.examples or config.get('initial_adapter') is not None:
        raise ValueError('Direct DAgger starts with S0 and an empty aggregate, no offline warmup')
    adapter, version = None, 'S0'
    validations = []
    started = time.monotonic()
    budget_before = accounting(runtime)
    journal.save('run_manifest.json', dict(config=config, config_version=digest(config),
        tasks=tasks, task_version=digest(tasks), initial_data_count=0,
        objective='masked_teacher_cross_entropy', offline_warmup=False))

    def validation(round_id):
        episodes = []
        for index, task in enumerate(t for t in tasks if t['split'] == 'validation'):
            _, result = runtime.collect(task, adapter, version, round_id,
                Path(directory)/f'validation_{round_id}_{index}', mode='eval', detector_mode='off')
            episodes.append(result)
        row = dict(round_id=round_id, split='validation', student_version=version, adapter=adapter,
            task_version=digest(split_tasks['validation']), summary=summarize(episodes))
        validations.append(row)
        journal.append('validation.jsonl', row)

    try:
        validation(-1)
        for round_id in range(config['rounds']):
            count_before = len(aggregate.examples)
            for index, task in enumerate(t for t in tasks if t['split'] == 'train'):
                records, _ = runtime.collect(task, adapter, version, round_id,
                    Path(directory)/f'train_{round_id}_{index}', mode='train',
                    detector_mode=config['detector']['mode'])
                for record in records:
                    accepted, reason = aggregate.add(record)
                    journal.append('export_audit.jsonl', dict(decision_id=record['decision_id'],
                        accepted=accepted, reason=reason))
            new = len(aggregate.examples)-count_before
            aggregate.write_export_summary(print_summary=True)
            replay = aggregate.replay(round_id, config['replay_examples'], config['seed']+round_id) if new else []
            journal.save(f'round_{round_id}_inputs.json', dict(student_version=version, adapter=adapter,
                data_version=aggregate.version, new_examples=new, total_examples=len(aggregate.examples),
                replay_examples=[r['example_id'] for r in replay], config_version=digest(config),
                task_version=digest(tasks), controller=config['detector'], source=config['source']))
            if replay:
                update = runtime.update(replay, adapter, Path(directory)/f'update_{round_id}')
                if update['status'] != 'exported':
                    raise RuntimeError('Updater did not export a policy')
                adapter = update['adapter']
                version = 'S'+str(round_id+1)
                reload_result = runtime.verify_reload(adapter, replay[0], Path(directory)/f'reload_{round_id}')
                if not reload_result['valid_schema'] or not reload_result['terminated']:
                    raise RuntimeError('Reloaded policy did not generate a complete legal action')
                journal.save(f'reload_{round_id}.json', reload_result)
            else:
                update = dict(status='skipped', reason='no_usable_new_teacher_targets', adapter=adapter)
            journal.save(f'round_{round_id}_result.json', dict(update=update, student_version=version,
                data_version=aggregate.version, new_examples=new, no_effectiveness_claim=True))
            validation(round_id)
        selection = select_checkpoint(validations,
            minimum_success_rate=config['evaluation']['minimum_success_rate'])
        result = dict(status='completed', final_adapter=adapter, final_student_version=version,
            data_version=aggregate.version, selection=selection, test_evaluated=False,
            independent_improvement_proven=False, elapsed_seconds=time.monotonic()-started)
        journal.save('result.json', result)
        return result
    except BaseException:
        (Path(directory)/'first_failure.txt').write_text(traceback.format_exc())
        raise
    finally:
        journal.save('resource_usage.json', budget_receipt(runtime, budget_before))
        runtime.close()


def evaluate_groups(config, tasks, runtime, directory, adapter, groups=('A', 'B', 'C', 'D', 'E')):
    if not groups or set(groups)-set('ABCDE'):
        raise ValueError('Unknown comparison groups')
    if any(g in 'CDE' for g in groups) and adapter is None:
        raise ValueError('Learned groups require an exported DAgger adapter')
    journal = Journal(directory)
    journal.save('protocol.json', dict(groups=list(groups), config=config, tasks=tasks,
        config_version=digest(config), task_version=digest(tasks), adapter=adapter,
        teacher_enabled=False, takeover_enabled=False))
    results = {}
    budget_before = accounting(runtime)
    try:
        for group in groups:
            current_adapter = None if group in 'AB' else adapter
            detector_mode = 'off' if group in 'AC' else ('rules' if group == 'E' else 'active')
            episodes = []
            for index, task in enumerate(t for t in tasks if t['split'] == 'test'):
                attempt_dir = Path(directory)/f'{group}_{index}'
                started = time.monotonic()
                try:
                    _, result = runtime.collect(task, current_adapter, 'S0' if group in 'AB' else 'SK', 0,
                        attempt_dir, mode='eval', detector_mode=detector_mode)
                except BaseException:
                    result_path = attempt_dir/'result.json'
                    result = json.loads(result_path.read_text()) if result_path.exists() else dict(
                        mode='eval', teacher_enabled=False, status='setup_or_runtime_error',
                        native_score=None, task_success=None, cost={}, cost_completeness='unknown',
                        elapsed_seconds=time.monotonic()-started)
                    episodes.append(result)
                    results[group] = summarize(episodes)
                    journal.save(group+'.json', results[group])
                    journal.save('partial_results.json', results)
                    raise
                episodes.append(result)
            results[group] = summarize(episodes)
            journal.save(group+'.json', results[group])
        journal.save('results.json', results)
        return results
    except BaseException:
        (Path(directory)/'first_failure.txt').write_text(traceback.format_exc())
        raise
    finally:
        journal.save('resource_usage.json', budget_receipt(runtime, budget_before))
        runtime.close()


def collect_calibration(config, tasks, runtime, directory):
    journal = Journal(directory)
    budget_before = accounting(runtime)
    journal.save('protocol.json', dict(config=config, teacher_enabled=False, student_version='S0',
        split='calibration', labels_are_not_fabricated=True))
    try:
        for index, task in enumerate(t for t in tasks if t['split'] == 'calibration'):
            records, result = runtime.collect(task, None, 'S0', 0,
                Path(directory)/f'calibration_{index}', mode='calibration', detector_mode='shadow')
            journal.append('episodes.jsonl', result)
            for record in records:
                refs = [e['after_ref'] for e in record['execution'] if e.get('after_ref')]
                for signal in record['post_action_signal']:
                    if signal['status'] == 'scored':
                        journal.append('calibration_candidates.jsonl', dict(
                            task_id=task['id'], split='calibration', decision_id=record['decision_id'],
                            window_id=signal['window_id'], event=signal['event'],
                            detector_version=signal['detector_version'], preprocessing=signal['preprocessing'],
                            detector_runtime=signal['detector_runtime'],
                            p_stagnant=signal['p_stagnant'], evidence_refs=refs,
                            stagnant=None, label_source=None))
    except BaseException:
        (Path(directory)/'first_failure.txt').write_text(traceback.format_exc())
        raise
    finally:
        journal.save('resource_usage.json', budget_receipt(runtime, budget_before))
        runtime.close()
    return dict(status='shadow_collected_requires_public_evidence_labels', active_enabled=False)
