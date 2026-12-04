"""Resume only Group B batches 2–8 under the explicit release of its first-ten coverage gate."""
import argparse
import fcntl
import hashlib
import os
from pathlib import Path
import signal
import sys
import time


HEAD = '83a479f0fb55ec960fc6966080975fd267c77b82'
PAPER = Path('/data/qin/projects/StructAgent-opd-pilot-20261125/paper_runs/osworld_v1')
CODE = PAPER / 'official_v1_code'
MANIFEST_SHA = 'dc734dce1fadb5f8aefe90e73c04d7b3b7dfd3c0967da89e08784260a8a876bd'
A_REPORT_SHA = 'b7f7be78c0a0e9f26742d6ced664f70460033b45be80606edb94694f1ec208c7'
B_CANARY_SHA = 'a30f0158cbb2e28f32e7d53235c5f67185f192c9522fcb76285b2e6aff885d54'
B_CONFIG_SHA = '74b977ba347cea27915bd410725a2901f0927dfcb49d34ed93a7caf860f78df4'
FIRST_TEN_SHA = 'cf91d1bc9a68bc88926755e917801eb09e8409bd88a51cb3a24ec0853080bf66'
RELEASE = dict(
    run_commit=HEAD, group='B', authorized_batches=list(range(2, 9)),
    user_instruction='续跑 Group B（剩余 70 题）并通宵衔接阶段 3B（Full MAS）',
    gate='scored_coverage_at_least_95pct', gate_passed=False,
    first_ten_scored_windows=257, first_ten_action_windows=274,
    canary_sha256=B_CANARY_SHA, first_ten_task_attempt_ids_sha256=FIRST_TEN_SHA,
    test_manifest_sha256=MANIFEST_SHA, group_a_report_sha256=A_REPORT_SHA,
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_evidence(root, metrics):
    require(metrics.sha(root.parent/'group_a/report.json') == A_REPORT_SHA, 'Group A report changed')
    require(metrics.sha(root/'canary.json') == B_CANARY_SHA, 'Published failed Group B canary changed')
    require(metrics.sha(root/'run_config.json') == B_CONFIG_SHA, 'Group B run configuration changed')
    canary = metrics.read(root/'canary.json')
    failed = {name for name, passed in canary['checks'].items() if passed is not True}
    require(canary['passed'] is False and failed == {RELEASE['gate']}, 'Unreleased canary failure')
    r = canary['metrics']['scored_coverage']
    require((r['numerator'], r['denominator']) == (257, 274), 'Unexpected first-ten detector coverage')


def verify_first_ten(tasks, histories, metrics):
    identity = hashlib.sha256()
    for task in tasks[:10]:
        past = histories.get(task['id'], [])
        require(len(past) == 1 and past[0]['status'] == 'scored' and metrics.checked_score(past[0]) is not None
                and past[0]['group'] == 'B' and past[0]['task_id'] == task['id'] and past[0]['run_commit'] == HEAD
                and past[0]['test_manifest_sha256'] == MANIFEST_SHA,
                'First-ten task is missing its original single scored Group B attempt')
        identity.update(f"{task['id']}\t{past[0]['attempt_id']}\n".encode())
    require(identity.hexdigest() == FIRST_TEN_SHA, 'Initial ten task/attempt IDs differ from frozen canary')


def checkpoint(root, tasks, histories, batch, cfg, metrics):
    ids = [t['id'] for t in tasks[(batch-1)*10:batch*10]]
    terminal = [histories[tid][-1] for tid in ids]
    require(all(row['status'] in {'scored', 'env_unrecoverable'} for row in terminal),
            'Logical batch has unfinished tasks')
    value = dict(group='B', run_commit=HEAD, test_manifest_sha256=MANIFEST_SHA, batch=batch,
                 vm_probe_report_sha256=cfg['vm_probe_report_sha256'], vm_probe_run_commit=cfg['vm_probe_run_commit'],
                 task_ids=ids, final_attempts=[row['attempt_id'] for row in terminal],
                 outcomes=metrics.performance(terminal))
    path = root/'checkpoints'/f'batch_{batch:02d}.json'
    if path.exists():
        require(metrics.read(path) == value, 'Existing checkpoint disagrees with native terminal results')
    else:
        metrics.save(path, value)


def remaining_batch(tasks, histories, batch, queue, run_wave):
    require(2 <= batch <= 8, 'Only the seventy remaining Group B tasks are released')
    ids = [t['id'] for t in tasks[(batch-1)*10:batch*10]]
    for attempt_number in range(1, 4):
        while True:
            ready = queue.next_wave(ids, histories, attempt_number, 2)
            if not ready:
                break
            histories = run_wave(batch, ready)
            require(all(len(histories[tid]) == attempt_number for tid in ready),
                    'Native wave did not register the selected attempts')
    return histories


def released_wave(native, client, root, tasks, queue, batch, ids):
    """Same native episode, recovery, accounting and host interfaces as test-wave."""
    allowed = {r['id']: r for r in tasks[(batch-1)*10:batch*10]}
    require(2 <= batch <= 8 and 1 <= len(ids) <= 2 and len(set(ids)) == len(ids)
            and set(ids) <= set(allowed), 'Invalid batch or wave selection')
    require(native.sha(root/'canary.json') == B_CANARY_SHA and native.sha(root/'run_config.json') == B_CONFIG_SHA,
            'Released evidence changed during continuation')
    with (root.parent/'wave.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(native.private_config('B', HEAD) == root, 'Unexpected Group B runtime root')
        require(native.settings('B', HEAD) == (2, '16'), 'Frozen Branch 1 settings changed')
        for tid in ids:
            prior = native.histories(root, tid)
            require(not native.terminal(prior) and len(prior) < 3
                    and not any(a['status'] in {'running','queued','interrupted','boundary_stop'} for a in prior),
                    'Previous native attempt is terminal, unfinished, or requires boundary review')
        selected = [allowed[tid] for tid in ids]
        before = native.preflight(client, HEAD, 'B', selected)
        started = time.time()
        try:
            native.run_pair('B', selected, client, HEAD, batch)
        finally:
            native.build_index('B', tasks, HEAD)
        after = native.host_boundary(client)
        native.append(root/'waves.jsonl', dict(group='B', batch=batch, task_ids=ids, run_commit=HEAD,
                      thread_profile='16', concurrency=2, start_unix=started, end_unix=time.time(),
                      before=before['check'], after=after, docker=before['docker'],
                      host_root_bytes_used_change=before['check']['host']['root_free_bytes']-after['host']['root_free_bytes']))
    return queue.index_by_task(root, tasks, HEAD, MANIFEST_SHA)


def run(check_only):
    require(os.environ.get('SG_PAPER_ROOT') == str(PAPER), 'Set SG_PAPER_ROOT to the original experiment path')
    sys.path[:0] = [str(CODE/'scripts'), str(CODE)]
    import official_test_runner as native
    import official_ab_queue as queue
    import osworld_test_metrics as metrics

    native.activate_cpu_profile('16')
    sys.addaudithook(native.Firewall().audit)
    def terminate(*_):
        raise SystemExit(143)
    signal.signal(signal.SIGTERM, terminate)
    native.pinned(HEAD)
    root = native.group_root('B')
    require(root == PAPER/'official_test/group_b', 'Unexpected native output root')
    tasks = native.frozen_rows()
    require(len(tasks) == 80 and native.sha(native.MANIFEST) == MANIFEST_SHA, 'Different frozen test manifest')
    verify_evidence(root, metrics)
    cfg = metrics.read(root/'run_config.json')
    require(native.run_config('B', HEAD) == cfg, 'Active native configuration differs from original Group B')
    require(native.settings('B', HEAD) == (2, '16'), 'Continuation requires Branch 1')
    with (root.parent/'queues.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        original = {t['id']:native.histories(root, t['id']) for t in tasks[:10]}
        verify_first_ten(tasks, original, metrics)
        if check_only:
            print('Verified original gate, 80-task manifest, frozen runtime, and first ten attempt identities.', flush=True)
            return
        import docker
        client = docker.from_env()
        with (root.parent/'wave.lock').open('a') as wave_lock:
            fcntl.flock(wave_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            native.recover(client, 'B', HEAD, tasks)
            native.preflight(client, HEAD, 'B', tasks)
        history = queue.index_by_task(root, tasks, HEAD, MANIFEST_SHA)
        verify_first_ten(tasks, history, metrics)
        release_file = root/'canary_continuation.json'
        if release_file.exists():
            require(metrics.read(release_file) == RELEASE, 'A different release receipt already exists')
        else:
            metrics.save(release_file, RELEASE)
        checkpoint(root, tasks, history, 1, cfg, metrics)
        def wave(batch, ids):
            return released_wave(native, client, root, tasks, queue, batch, ids)
        for batch in range(2, 9):
            history = remaining_batch(tasks, history, batch, queue, wave)
            checkpoint(root, tasks, history, batch, cfg, metrics)
        verify_evidence(root, metrics)
        report = metrics.make_report(root, native.MANIFEST, CODE, 'report')
        require(report['task_count'] == 80 and report['status'] == 'complete'
                and report['all_attempt_metrics']['http_8112']['calls'] == 0, 'Incomplete or invalid Group B report')
        report['canary_continuation'] = RELEASE
        metrics.save(root/'report.json', report)
        text = metrics.comparison(metrics.read(root.parent/'group_a/report.json'), report)
        text += ('\nGroup B continued after explicit authorization following first-ten detector scoring '
                 'coverage of 257/274 (93.80%), below the 95% gate. The original canary remains failed.\n')
        metrics.save(root.parent/'b_vs_a_80tasks_summary.md', text)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('check', 'run'))
    args = parser.parse_args()
    run(args.mode == 'check')
