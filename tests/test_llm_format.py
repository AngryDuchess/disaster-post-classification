"""Checks for the LLM arm: strict output parsing, invalid-output scoring, loss masking."""
import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from common import LABELS, classification_metrics
from llm_common import MODELS, PROMPT, answer_text, parse_label, parse_label_lenient
from run_llm import INVALID, bootstrap_intervals


class LlmFormatTests(unittest.TestCase):
    def test_prompt_lists_every_label_once(self):
        for label in LABELS:
            self.assertEqual(PROMPT.count(label), 1)
        self.assertEqual(PROMPT.count('{tweet}'), 1)

    def test_strict_parse_accepts_only_a_single_valid_json_object(self):
        label = LABELS[3]
        self.assertEqual(parse_label(answer_text(label)), label)
        self.assertEqual(parse_label(f'  {answer_text(label)}\n'), label)
        self.assertIsNone(parse_label(f'Sure! {answer_text(label)}'))
        self.assertIsNone(parse_label('{"humanitarian_label": "earthquake"}'))
        self.assertIsNone(parse_label('{"label": "%s"}' % label))
        self.assertIsNone(parse_label('["%s"]' % label))
        self.assertIsNone(parse_label(label))
        self.assertEqual(parse_label_lenient(f'Sure! {answer_text(label)} done'), label)

    def test_invalid_outputs_lower_scores_in_metrics_and_bootstrap(self):
        gold = [LABELS[0], LABELS[1]] * 50
        perfect = classification_metrics(gold, gold)
        with_invalid = classification_metrics(gold, [INVALID] + gold[1:])
        self.assertEqual(with_invalid['invalid_outputs'], 1)
        self.assertLess(with_invalid['macro_f1'], perfect['macro_f1'])
        interval = bootstrap_intervals(gold, [INVALID] * 100, repeats=20)
        self.assertEqual(interval['macro_f1'], [0.0, 0.0])

    def test_comparison_scoring_matches_shared_metrics_with_invalid_outputs(self):
        import numpy as np
        from compare_runs import event_bootstrap, per_class_f1
        rng = np.random.default_rng(0)
        k = len(LABELS)
        gold = rng.integers(0, k, 400)
        pred = np.where(rng.random(400) < 0.7, gold, rng.integers(0, k + 1, 400))  # k = invalid
        names = LABELS + [INVALID]
        shared = classification_metrics([LABELS[g] for g in gold], [names[p] for p in pred])
        self.assertAlmostEqual(per_class_f1(gold, pred).mean(), shared['macro_f1'])
        cluster = rng.integers(0, 5, 400)
        result = event_bootstrap(cluster, gold, pred, gold, repeats=50)
        self.assertAlmostEqual(result['observed'], shared['macro_f1'] - 1.0)
        same = event_bootstrap(cluster, gold, pred, pred, repeats=50)
        self.assertEqual(same['ci95'], [0.0, 0.0])

    def test_multiple_llm_seeds_keep_distinct_baseline_and_matched_pairs(self):
        from compare_runs import llm_pairings
        llms = {'lora/seed42', 'lora/seed43', 'qlora/seed42', 'qlora/seed43', 'zeroshot'}
        runs = llms | {'tfidf_logreg', 'tiny/seed42', 'tiny/seed43', 'small/seed42'}
        classifiers, head_to_head = llm_pairings(runs, llms, 'tfidf_logreg')
        for llm in llms:
            self.assertEqual(classifiers[f'{llm} - tfidf_logreg'], (llm, 'tfidf_logreg'))
        for seed in ['seed42', 'seed43']:
            for mode in ['lora', 'qlora']:
                self.assertEqual(classifiers[f'{mode} - tiny ({seed})'],
                                 (f'{mode}/{seed}', f'tiny/{seed}'))
            self.assertEqual(head_to_head[f'qlora - lora ({seed})'],
                             (f'qlora/{seed}', f'lora/{seed}'))
        self.assertNotIn('lora - small (seed43)', classifiers)
        self.assertEqual(classifiers['zeroshot - tiny (seed42)'],
                         ('zeroshot', 'tiny/seed42'))
        self.assertEqual(len(head_to_head), 2)

    def test_comparison_rejects_changed_gold_even_with_identical_row_ids(self):
        from unittest.mock import patch
        import compare_runs
        reference = [{'row_id': str(i), 'gold': label, 'prediction': label,
                      'events': ['event']} for i, label in enumerate(LABELS)]
        altered = [dict(r) for r in reference]
        altered[0]['gold'] = LABELS[1]
        runs = {'tfidf_logreg': reference, 'lora/seed43': altered}
        with patch.object(sys, 'argv', ['compare_runs.py']), \
                patch.object(compare_runs, 'load_runs', return_value=(runs, {'lora/seed43'})):
            with self.assertRaisesRegex(SystemExit, 'different gold labels'):
                compare_runs.main()

    def test_summary_labels_each_seed_and_accepts_seedless_zero_shot(self):
        import json
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        import summarize_results
        from common import PRIORITY_LABELS
        metrics = {'accuracy': 0.7, 'macro_f1': 0.6, 'invalid_outputs': 0,
                   'per_class': {label: {'recall': 0.5} for label in PRIORITY_LABELS}}
        cost = {'train_memory': {}, 'adapter_bytes': 0, 'fit_wall_seconds': 0,
                'whole_split_throughput_posts_per_second': 1, 'single_post_warm_p50_ms': 1000}
        records = [({'mode': 'lora', 'seed': seed, 'base_precision': 'bf16'},
                    f'model_lora_official_seed{seed}_dev.json') for seed in [42, 43]]
        records += [({'mode': 'zeroshot_bf16', 'base_precision': 'bf16'},
                     'model_zeroshot_official_dev.json')]
        models = {name: {'kind': 'generative_llm', 'runs': seeds, 'accuracy_mean': 0.7,
                         'macro_f1_mean': 0.6, 'macro_f1_sd': sd, 'macro_f1_min_max': [0.6, 0.6],
                         'per_class_recall_mean': {label: 0.5 for label in PRIORITY_LABELS}}
                  for name, seeds, sd in [('lora', ['seed42', 'seed43'], 0),
                                          ('zeroshot', ['no training'], None)]}
        with TemporaryDirectory() as directory:
            root = Path(directory)
            folder = root / 'results/llm'
            folder.mkdir(parents=True)
            for config, filename in records:
                (folder / filename).write_text(json.dumps({
                    'config': config, 'metrics': metrics, 'bootstrap_95pct_ci': {'macro_f1': [0.5, 0.7]},
                    'lenient_parse_diagnostic': {'invalid_outputs': 0}, 'parameters': {},
                    'cost': cost, 'environment': {'device': 'cpu'}}))
            (root / 'results/comparison_official_dev.json').write_text(json.dumps(
                {'models': models, 'method': 'Synthetic test fixture.'}))
            with patch.object(summarize_results, 'ROOT', root):
                summarize_results.summarize_llm()
            summary = (root / 'results/LLM_RESULTS.md').read_text()
            self.assertIn('| lora seed 42 |', summary)
            self.assertIn('| lora seed 43 |', summary)
            self.assertIn('| zeroshot_bf16 (no training) |', summary)
            self.assertIn('| lora | 2 |', summary)

    @unittest.skipUnless(
        (Path(os.environ.get('HF_HOME', Path(__file__).resolve().parents[1] / 'artifacts/hf'))
         / 'hub/models--HuggingFaceTB--SmolLM2-135M-Instruct').exists(),
        'dry-run tokenizer not cached')
    def test_loss_is_masked_to_answer_tokens(self):
        from llm_common import encode_example, load_tokenizer
        tokenizer = load_tokenizer(MODELS['smollm2_135m_instruct'])
        label = LABELS[5]
        example = encode_example(tokenizer, 'Bridge closed after the flood', label)
        answer_ids = [t for t in example['labels'] if t != -100]
        self.assertEqual(len(example['labels']), len(example['input_ids']))
        self.assertIn(answer_text(label), tokenizer.decode(answer_ids))
        self.assertNotIn('Bridge', tokenizer.decode(answer_ids))
        self.assertFalse(example['truncated'])
        long_tweet = ' '.join(f'@user{i}' for i in range(300)) + ' bridge collapsed'
        cut = encode_example(tokenizer, long_tweet, label, max_length=512)
        self.assertTrue(cut['truncated'])
        self.assertLessEqual(len(cut['input_ids']), 512)
        self.assertEqual([t for t in cut['labels'] if t != -100], answer_ids)


if __name__ == '__main__':
    unittest.main()
