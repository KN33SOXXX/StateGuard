"""CPU-only tests for fixed budgets, exact thought masks and order evidence."""
import json
import unittest

from scripts import stage7b_ablation_train as ab
from stateguard.dagger.training import compute_training_steps, fresh_training_config


def example(thought='Click the file.', mode='ACT', *, merged=False):
    actions = [] if mode == 'FINISH' else [{'op': 'click', 'x': 120, 'y': 90}]
    target = json.dumps(dict(thought=thought, mode=mode, actions=actions),
                        separators=(',', ':'), ensure_ascii=False)
    text = target + ab.END
    spans = [(i, i + 1) for i in range(len(text))]
    if merged:
        point = text.index('.","mode"')
        spans[point:point + 4] = [(point, point + 4)]
    ids = list(range(50, 50 + len(spans)))
    row = dict(prompt_tokens=8, total_tokens=8 + len(ids), target_tokens=len(ids),
               mask_thought_loss=True, labels_sha256=ab.label_digest([-100] * 8 + ids), target=target)
    return row, ids, spans


class Budget(unittest.TestCase):
    def test_sensor_and_updater_agree(self):
        for arm, steps, warm, lr, decay, dropout in [('ab1', 22, 4, 1.5e-5, 0., 0.),
                                                   ('ab2', 28, 5, 1e-5, .01, .05)]:
            cfg = ab.training_config(fresh_training_config, arm, 168, 'base')
            self.assertEqual(compute_training_steps(168, cfg), steps)
            self.assertEqual(cfg['max_updates_per_round'], steps)
            self.assertEqual(cfg['warmup_steps'], warm)
            self.assertEqual(cfg['learning_rate'], lr)
            self.assertEqual(cfg['weight_decay'], decay)
            self.assertEqual(cfg['lora_dropout'], dropout)
            self.assertEqual(cfg['seed'], 0)
            self.assertTrue(cfg['shuffle'])
            self.assertFalse(cfg['resume_from_previous_adapter'])

    def test_invalid_arm_and_count(self):
        for arm, n in [('ab1', 167), ('ab2', 212), ('extra', 168)]:
            with self.assertRaises(ValueError):
                ab.training_config(fresh_training_config, arm, n, 'base')

    def test_schedules_match_actual_update_sums(self):
        import math
        for arm, n, warm, peak, expected in [('ab1', 22, 4, 1.5e-5, .000165),
                                            ('ab2', 28, 5, 1e-5, .00014)]:
            rates = [peak * j / warm for j in range(warm)]
            rates.extend(peak * math.cos(math.pi * j / (2 * (n - warm))) ** 2 for j in range(n - warm))
            rows = [dict(step=k + 1, examples_in_update=8, learning_rate_used=v) for k, v in enumerate(rates)]
            self.assertAlmostEqual(ab.check_budget(arm, rows), expected, places=12)
            rows[1]['learning_rate_used'] = peak
            with self.assertRaises(ValueError):
                ab.check_budget(arm, rows)

    def test_sampling_receipt_verifies_first_epoch(self):
        order = list(range(168, 0, -1)) + list(range(1, 9))
        self.assertEqual(ab.check_order('ab1', order)['source_counts'], {'D0': 127, 'D1': 49})
        for bad in [sorted(order[:168]) + order[168:], order[:-1], order[:-1] + [1], [1] * 176]:
            with self.assertRaises(ValueError):
                ab.check_order('ab1', bad)


class Supervision(unittest.TestCase):
    def test_exactly_tier_one_of_second_arm_in_mode_b(self):
        for arm, mode in [('ab1', 'A'), ('ab1', 'B'), ('ab2', 'A'), ('ab2', 'B')]:
            expected = 49 if (arm, mode) == ('ab2', 'B') else 0
            rows = [{} for _ in range(168 - expected)] + [{'mask_thought_loss': True}] * expected
            self.assertEqual(sum(ab.check_marker(x, arm, mode, i) for i, x in enumerate(rows, 1)), expected)

    def test_reject_missing_flag_and_anchor_flag(self):
        for i, flag in [(119, True), (120, False), (120, 1), (169, True)]:
            with self.assertRaises(ValueError):
                ab.check_marker({'mask_thought_loss': flag}, 'ab2', 'B', i)

    def test_untouched_labels_for_raw_arm(self):
        row, ids, spans = example()
        row.pop('mask_thought_loss')
        labels, proof = ab.supervised_labels(row, ids, spans)
        self.assertEqual(labels, [-100] * 8 + ids)
        self.assertEqual(proof['masked_tokens'], 0)
        self.assertEqual(proof['effective_labels_sha256'], row['labels_sha256'])

    def test_only_escaped_value_masked(self):
        for mode in ['ACT', 'FINISH']:
            thought = 'Choose "mode" then 点按\\tab.'
            row, ids, spans = example(thought, mode)
            labels, proof = ab.supervised_labels(row, ids, spans)
            start = len('{"thought":"')
            end = start + len(json.dumps(thought, ensure_ascii=False)) - 2
            self.assertEqual(labels[:8 + start], [-100] * 8 + ids[:start])
            self.assertEqual(labels[8 + start:8 + end], [-100] * (end - start))
            self.assertEqual(labels[8 + end:], ids[end:])
            self.assertEqual(proof['masked_tokens'], end - start)
            self.assertEqual(proof['kept_boundary_tokens'], 0)

    def test_punctuation_merged_with_delimiters_kept(self):
        row, ids, spans = example(merged=True)
        labels, proof = ab.supervised_labels(row, ids, spans)
        point = row['target'].index('.","mode"')
        self.assertEqual(labels[8 + point:], ids[point:])
        self.assertEqual(proof['kept_boundary_tokens'], 1)
        self.assertEqual(proof['masked_tokens'], len('Click the file'))

    def test_changed_teacher_token_under_mask_fails(self):
        row, ids, spans = example()
        ids[14] += 100
        with self.assertRaises(ValueError):
            ab.supervised_labels(row, ids, spans)

    def test_bad_offsets_rejected(self):
        row, ids, spans = example()
        spans[15] = (16, 17)
        with self.assertRaises(ValueError):
            ab.supervised_labels(row, ids, spans)


if __name__ == '__main__':
    unittest.main()
