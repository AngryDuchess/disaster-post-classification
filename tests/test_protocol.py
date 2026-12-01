"""Scientific correctness checks for duplicate handling and prediction accounting."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from common import LABELS, classification_metrics, normalize_text
from prepare_humaid import make_text_disjoint


def row(identity, text, label):
    return {'row_id': identity, 'text': text, 'label': label}


class ProtocolTests(unittest.TestCase):
    def test_held_out_duplicates_take_priority_and_conflicts_are_removed(self):
        a, b = LABELS[:2]
        data = {
            'train': [row('train1', 'Shared https://a.org', a),
                      row('train2', 'Conflict', a), row('train3', 'Unique', a)],
            'dev': [row('dev1', 'Shared https://b.org', a), row('dev2', 'Conflict', b)],
            'test': [row('test1', 'Shared https://c.org', a),
                     row('test2', 'Shared https://d.org', a)],
        }
        clean, removals = make_text_disjoint(data)
        self.assertEqual([r['row_id'] for r in clean['train']], ['train3'])
        self.assertEqual(clean['dev'], [])
        self.assertEqual([r['row_id'] for r in clean['test']], ['test1'])
        self.assertEqual(sum(map(len, removals.values())), 5)

    def test_invalid_predictions_are_counted_as_errors(self):
        a, b = LABELS[:2]
        metrics = classification_metrics([a, a, b], [a, 'invented label', b])
        self.assertAlmostEqual(metrics['accuracy'], 2 / 3)
        self.assertEqual(metrics['invalid_outputs'], 1)
        self.assertEqual(metrics['per_class'][a]['false_negatives'], 1)
        self.assertEqual(sum(map(sum, metrics['confusion_matrix'])), 3)
        self.assertAlmostEqual(metrics['macro_f1'], (2 / 3 + 1) / len(LABELS))

    def test_empty_or_misaligned_evaluation_fails(self):
        for gold, prediction in [([], []), ([LABELS[0]], [])]:
            with self.assertRaises(ValueError):
                classification_metrics(gold, prediction)

    def test_normalization_preserves_words_and_masks_only_specific_fields(self):
        self.assertEqual(normalize_text('@A NEED Water https://x.org'),
                         normalize_text('@B need water https://y.org'))
        self.assertNotEqual(normalize_text('need water'), normalize_text('offer water'))

    def test_paired_bootstrap_f1_matches_shared_metrics(self):
        import numpy as np
        from compare_runs import paired_bootstrap, per_class_f1
        rng = np.random.default_rng(0)
        gold = rng.integers(0, len(LABELS), 500)
        pred = np.where(rng.random(500) < 0.6, gold, rng.integers(0, len(LABELS), 500))
        shared = classification_metrics([LABELS[i] for i in gold], [LABELS[i] for i in pred])
        self.assertAlmostEqual(per_class_f1(gold, pred).mean(), shared['macro_f1'])
        self.assertEqual(paired_bootstrap(gold, pred, pred, repeats=20)['ci95'], [0.0, 0.0])


if __name__ == '__main__':
    unittest.main()
