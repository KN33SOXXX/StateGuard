"""Offline tests. No Docker, guest, network or model is used."""
import copy
import hashlib
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
from contextlib import ExitStack

import continue_group_b as continuation

WORKSPACE = Path(__file__).resolve().parents[2]
STAGED = WORKSPACE/'server_a_contract'
SCRIPTS = STAGED/'code/scripts'
if not SCRIPTS.exists():
    SCRIPTS = continuation.CODE/'scripts'
sys.path.insert(0, str(SCRIPTS))
import official_ab_queue as queue
import osworld_test_metrics as metrics


def archived_inputs():
    for source in (STAGED, continuation.PAPER/'official_test'):
        if all((source/rel).is_file() for rel in
               ('group_b/canary.json','group_a/report.json','group_b/run_config.json')):
            return source
    raise unittest.SkipTest('These two integration cases require the archived first-ten receipts')


class ContinuationTests(unittest.TestCase):
    def test_only_archived_failure_is_released(self):
        source = archived_inputs()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/'group_b'
            root.mkdir()
            (root.parent/'group_a').mkdir()
            for rel in ('group_b/canary.json','group_a/report.json','group_b/run_config.json'):
                shutil.copyfile(source/rel, root.parent/rel)
            continuation.verify_evidence(root, metrics)
            path = root/'canary.json'
            self.assertFalse(metrics.read(path)['passed'])
            changed = metrics.read(path)
            changed['checks']['teacher_http_zero'] = False
            metrics.save(path, changed)
            with self.assertRaises(ValueError):
                continuation.verify_evidence(root, metrics)

    def test_first_ten_attempts_bound_to_original_ids(self):
        tasks = [dict(id=str(i)) for i in range(10)]
        history = {t['id']:[dict(task_id=t['id'],group='B',attempt_id='old'+t['id'],status='scored',
                                native_score=0,run_commit=continuation.HEAD,test_manifest_sha256=continuation.MANIFEST_SHA)] for t in tasks}
        ids = ''.join(str(i)+'\told'+str(i)+'\n' for i in range(10)).encode()
        with patch.object(continuation,'FIRST_TEN_SHA',hashlib.sha256(ids).hexdigest()):
            continuation.verify_first_ten(tasks,history,metrics)
            history['8'][0]['attempt_id'] = 'replacement'
            with self.assertRaises(ValueError):
                continuation.verify_first_ten(tasks,history,metrics)

    def test_resume_after_partial_wave(self):
        tasks = [dict(id=str(i)) for i in range(80)]
        history = {str(i):[dict(status='scored',native_score=0)] for i in range(11)}
        history['11'] = [dict(status='unscored_interrupted',native_score=None)]
        history['12'] = [dict(status='unscored',native_score=None),dict(status='unscored',native_score=None),
                         dict(status='env_unrecoverable',native_score=None)]
        calls = []
        def wave(batch, ids):
            self.assertEqual(batch,2)
            self.assertTrue(1 <= len(ids) <= 2)
            self.assertLessEqual(set(ids), set(str(i) for i in range(11,20))-{'12'})
            calls.extend(ids)
            for tid in ids:
                seq = history.setdefault(tid,[])
                if tid=='13' and len(seq)<2:
                    seq.append(dict(status='unscored',native_score=None))
                else:
                    seq.append(dict(status='scored',native_score=.5))
            return history
        final = continuation.remaining_batch(tasks,history,2,queue,wave)
        self.assertEqual(calls.count('11'),1)
        self.assertEqual(calls.count('13'),3)
        self.assertTrue(all(len(v)<=3 for v in final.values()))
        fails = Mock(side_effect=AssertionError('no further wave expected'))
        self.assertEqual(continuation.remaining_batch(tasks,final,2,queue,fails), final)
        fails.assert_not_called()
        with self.assertRaises(ValueError):
            continuation.remaining_batch(tasks,final,1,queue,fails)

    def test_wave_cannot_select_first_ten_or_completed_task(self):
        tasks = [dict(id=str(i)) for i in range(80)]
        native = Mock()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/'group_b'
            root.mkdir()
            for ids in (['0'],['10','10'],['10','11','12'],[]):
                with self.assertRaises(ValueError):
                    continuation.released_wave(native,None,root,tasks,queue,2,ids)
            native.run_pair.assert_not_called()
            hashes = {'canary.json':continuation.B_CANARY_SHA,'run_config.json':continuation.B_CONFIG_SHA}
            native.sha.side_effect = lambda p:hashes[p.name]
            native.private_config.return_value = root
            native.settings.return_value = (2,'16')
            native.terminal.return_value = True
            with self.assertRaises(ValueError):
                continuation.released_wave(native,None,root,tasks,queue,2,['10'])
            native.run_pair.assert_not_called()

    def test_full_orchestration_writes_paired_reports_once_results_exist(self):
        # Run the external orchestration against in-memory native workers and real archived public inputs.
        source = archived_inputs()
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as mocks:
            paper = Path(tmp)
            group = paper/'official_test/group_b'
            group.mkdir(parents=True)
            (group.parent/'group_a').mkdir()
            for rel in ('group_b/canary.json','group_a/report.json','group_b/run_config.json'):
                shutil.copyfile(source/rel,group.parent/rel)
            a = metrics.read(group.parent/'group_a/report.json')
            tasks = [dict(id=r['id']) for r in a['task_results']]
            history = {}
            def store(tid):
                history[tid] = [dict(task_id=tid,group='B',attempt_id='original-'+tid,
                                     status='scored',native_score=0,run_commit=continuation.HEAD,
                                     test_manifest_sha256=continuation.MANIFEST_SHA)]
            for task in tasks[:10]:
                store(task['id'])
            digest = hashlib.sha256(''.join(t['id']+'\toriginal-'+t['id']+'\n' for t in tasks[:10]).encode()).hexdigest()
            native, docker = Mock(), Mock()
            native.group_root.return_value=group
            native.frozen_rows.return_value=tasks
            native.sha.return_value=continuation.MANIFEST_SHA
            native.run_config.return_value=metrics.read(group/'run_config.json')
            native.settings.return_value=(2,'16')
            native.histories.side_effect=lambda root,tid: history.get(tid,[])
            dispatch=[]
            def wave(_native, _client, _root, _tasks, _queue, batch, ids):
                dispatch.extend(ids)
                for tid in ids:
                    self.assertNotIn(tid,history)
                    store(tid)
                return history
            def fake_report(*_):
                self.assertEqual(len(history),80)
                result=copy.deepcopy(a)
                result['group']='B'
                return result
            mocks.enter_context(patch.dict(os.environ,SG_PAPER_ROOT=str(paper)))
            mocks.enter_context(patch.object(continuation,'PAPER',paper))
            mocks.enter_context(patch.object(continuation,'FIRST_TEN_SHA',digest))
            mocks.enter_context(patch.object(sys,'path',sys.path.copy()))
            mocks.enter_context(patch.dict(sys.modules,{'official_test_runner':native,'docker':docker}))
            mocks.enter_context(patch.object(sys,'addaudithook'))
            mocks.enter_context(patch.object(continuation.signal,'signal'))
            mocks.enter_context(patch.object(queue,'index_by_task',return_value=history))
            mocks.enter_context(patch.object(metrics,'make_report',side_effect=fake_report))
            mocks.enter_context(patch.object(continuation,'released_wave',side_effect=wave))
            continuation.run(False)
            self.assertEqual(dispatch,[t['id'] for t in tasks[10:]])
            self.assertEqual(metrics.sha(group/'canary.json'),continuation.B_CANARY_SHA)
            self.assertFalse(metrics.read(group/'report.json')['canary_continuation']['gate_passed'])
            self.assertIn('257/274',(group.parent/'b_vs_a_80tasks_summary.md').read_text())
            self.assertEqual(len(list((group/'checkpoints').glob('batch_*.json'))),8)
            continuation.run(False)
            self.assertEqual(len(dispatch),70)


if __name__=='__main__':
    unittest.main()
