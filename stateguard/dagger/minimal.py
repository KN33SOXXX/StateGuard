"""One real student episode, one update and one fresh reload; no GUI post-test."""
from pathlib import Path
import traceback
import time

from .contracts import Journal, digest
from .data import Aggregate
from .rounds import accounting, budget_receipt


def run_minimal(config, tasks, runtime, directory):
    if (len(tasks) != 1 or tasks[0]['split'] != 'train' or config['initial_adapter'] is not None
            or config['rounds'] != 1 or config['training']['updates_per_round'] != 1
            or config['detector']['mode'] != 'shadow'):
        raise ValueError('Minimal engineering loop requires one training task, empty start, one update, shadow')
    root = Path(directory)
    journal = Journal(root)
    aggregate = Aggregate(root/'aggregate', config['splits'])
    if aggregate.examples:
        raise ValueError('Initial aggregate must be empty')
    journal.save('run_manifest.json', dict(config=config, config_version=digest(config),
        initial_data_count=0, offline_warmup=False, objective='masked_teacher_cross_entropy',
        gui_pre_test=False, gui_post_test=False, reload_acceptance='weights_and_output_protocol_only'))
    before = accounting(runtime)
    started = time.monotonic()
    stage = 'sampling'
    result = dict(status='running', sampling='not_run', teacher_labels='not_run',
        parameter_update='not_run', export='not_run', reload='not_run',
        effectiveness_evaluation='not_run', independent_improvement_proven=False)
    try:
        records, episode = runtime.collect(tasks[0], None, 'S0', 0, root/'rollout',
            mode='train', detector_mode='shadow', defer_teacher_labels=True)
        executed = sum(e['executed_by'] == 'student' and bool(e['receipt'].get('executed'))
                       for row in records for e in row['execution'])
        result.update(sampling='passed' if executed else 'no_confirmed_student_action',
                      confirmed_student_actions=executed, episode_status=episode['status'])
        if not executed:
            result['status'] = 'stopped_without_update'
            return result
        stage = 'teacher_labels'
        records = runtime.label_visited_states(records, root/'teacher_labels')
        for record in records:
            accepted, reason = aggregate.add(record)
            journal.append('export_audit.jsonl', dict(decision_id=record['decision_id'],
                accepted=accepted, reason=reason))
        aggregate.write_export_summary(print_summary=True)
        result.update(teacher_labels='accepted' if aggregate.examples else 'no_usable_targets',
                      accepted_examples=len(aggregate.examples))
        if not aggregate.examples:
            result['status'] = 'stopped_without_update'
            return result
        replay = aggregate.replay(0, config['replay_examples'], config['seed'])
        stage = 'parameter_update_and_export'
        update = runtime.update(replay, None, root/'update')
        if update['status'] != 'exported' or update['updates'] != 1:
            raise RuntimeError('Expected exactly one exported parameter update')
        result.update(parameter_update='passed', export='passed', adapter=update['adapter'],
                      actual_updates=update['updates'])
        stage = 'reload'
        reload_result = runtime.verify_reload_fresh(update['adapter'], replay[0], root/'reload')
        if not reload_result['valid_schema'] or not reload_result['terminated']:
            raise RuntimeError('Fresh reload did not generate a legal EOS-terminated action')
        result.update(reload='passed', status='engineering_loop_passed')
        return result
    except BaseException as exc:
        result.update(status='failed', failure_stage=stage, error=repr(exc))
        if stage == 'parameter_update_and_export':
            result['confirmed_optimizer_steps'] = len(list((root/'update').glob('optimizer_*.json')))
        (root/'first_failure.txt').write_text(traceback.format_exc())
        raise
    finally:
        result['elapsed_seconds'] = time.monotonic()-started
        journal.save('result.json', result)
        journal.save('resource_usage.json', budget_receipt(runtime, before))
        try:
            runtime.close()
        except Exception:
            (root/'cleanup_failure.txt').write_text(traceback.format_exc())
