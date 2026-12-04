import json
from pathlib import Path
import unittest
from unittest.mock import patch
import tempfile

import full_mas_queue as queue


class FullMasQueueTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name) / ("a" * 32)
        self.directory.mkdir()
        self.meta = dict(attempt_id=self.directory.name, attempt_number=1, group="Full MAS",
                         created_unix=1, status="running", task_id="task", domain="gimp")
        self.meta_file = self.directory / "attempt.json"

    def test_retry_only_unscored_tasks(self):
        ids = ["one", "two", "three", "four"]
        history = {"one":[{"native_score":0.0}], "two":[{"native_score":0.5}],
                   "three":[{"native_score":None}], "four":[]}
        self.assertEqual(queue.ready_for_attempt(ids,history,1), ["four"])
        self.assertEqual(queue.ready_for_attempt(ids,history,2), ["three"])
        self.assertEqual(queue.ready_for_attempt(ids,history,3), [])

    def test_recover_without_spending_and_exhaust_at_three(self):
        self.meta.update(status="queued", attempt_number=3)
        queue.save(self.meta_file, self.meta)
        queue.finish_missing(self.directory,"launch_interrupted")
        recovered = queue.read(self.meta_file)
        self.assertIsNone(recovered["native_score"])
        self.assertTrue(recovered["http_dispatch_count_complete"])
        self.assertEqual(recovered["incomplete_progress_fields"], [])
        queue.exhaust(self.directory,[{"error":"launch_interrupted"}]*2)
        self.assertEqual(queue.read(self.meta_file)["status"], "env_unrecoverable")
        self.assertTrue(queue.read(self.meta_file)["same_failure_all_attempts"])

    def test_recover_native_score_and_partial_progress(self):
        receipts = self.directory / "results/pyautogui/screenshot/agent/gimp/task"
        receipts.mkdir(parents=True)
        (receipts/"result.txt").write_text("0.25")
        queue.save(self.meta_file,self.meta)
        journal = self.directory/"environment_actions.jsonl"
        events=[{"stage":stage,"decision":2,"action":"click","attempt":n}
                for n,stage in [(1,"attempt"),(1,"returned"),(2,"attempt"),(2,"returned")]]
        journal.write_text("".join(json.dumps(x)+"\n" for x in events))
        queue.finish_missing(self.directory,"interrupted")
        r=queue.read(self.meta_file)
        self.assertEqual((r["native_score"],r["status"],r["decisions"]),(0.25,"scored",2))
        self.assertEqual((r["environment_attempts"],r["executed_actions"],r["repeated_actions"]),(2,2,1))
        self.assertIsNone(r["done_claimed"])
        self.assertFalse(r["http_dispatch_count_complete"])
        self.assertIn("decisions",r["incomplete_progress_fields"])

    def test_protect_existing_worker(self):
        queue.save(self.meta_file,self.meta)
        with patch.object(queue,"incomplete_identity_alive",return_value=True):
            with self.assertRaisesRegex(ValueError,"still alive"):
                queue.finish_missing(self.directory,"interrupted")
        self.assertEqual(queue.read(self.meta_file)["status"],"running")

    def test_malformed_score_stops(self):
        self.meta.update(native_result_dir="result")
        queue.save(self.meta_file,self.meta)
        (self.directory/"result").mkdir()
        (self.directory/"result/result.txt").write_text("nan")
        with self.assertRaisesRegex(ValueError,"Malformed"):
            queue.finish_missing(self.directory,"interrupted")


if __name__ == "__main__":
    unittest.main()
