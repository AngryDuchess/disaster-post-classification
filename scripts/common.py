"""Shared data rules and metrics for the crisis-classification experiments."""
import hashlib
import json
import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LABELS = sorted([
    'caution_and_advice', 'displaced_people_and_evacuations',
    'infrastructure_and_utility_damage', 'injured_or_dead_people',
    'missing_or_found_people', 'not_humanitarian', 'other_relevant_information',
    'requests_or_urgent_needs', 'rescue_volunteering_or_donation_effort',
    'sympathy_and_support',
])
# Analysis categories, not a clinically or operationally validated safety taxonomy.
PRIORITY_LABELS = [
    'injured_or_dead_people', 'missing_or_found_people', 'requests_or_urgent_needs',
]


def normalize_text(text):
    """Conservative deterministic key; this does NOT detect semantic paraphrases."""
    text = unicodedata.normalize('NFKC', text).casefold()
    text = re.sub(r'https?://\S+|www\.\S+', 'HTTPURL', text)
    text = re.sub(r'(?<!\w)@[\w]+', '@USER', text)
    return ' '.join(text.split())


def digest(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def file_digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path):
    with Path(path).open() as f:
        return [json.loads(line) for line in f if line.strip()]


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')


def classification_metrics(gold, predictions):
    """Score every input row, including invalid generative outputs as errors."""
    import numpy as np
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

    if not gold or len(gold) != len(predictions):
        raise ValueError('Need equally sized, nonempty gold and prediction lists.')
    if set(gold) - set(LABELS):
        raise ValueError('Gold labels outside the fixed label space.')
    invalid = '__invalid_output__'
    pred = [p if p in LABELS else invalid for p in predictions]
    report = classification_report(gold, pred, labels=LABELS, output_dict=True,
                                   zero_division=0)
    matrix = confusion_matrix(gold, pred, labels=LABELS + [invalid])
    per_class = {}
    for i, label in enumerate(LABELS):
        tp = int(matrix[i, i])
        per_class[label] = {
            **report[label], 'support': int(report[label]['support']),
            'true_positives': tp,
            'false_negatives': int(matrix[i].sum()) - tp,
            'false_positives': int(matrix[:, i].sum()) - tp,
        }
    return {
        'n': len(gold), 'accuracy': float(accuracy_score(gold, pred)),
        'macro_f1': float(np.mean([per_class[l]['f1-score'] for l in LABELS])),
        'weighted_f1': report['weighted avg']['f1-score'],
        'invalid_outputs': sum(p == invalid for p in pred),
        'per_class': per_class,
        'confusion_matrix_labels': LABELS + [invalid],
        'confusion_matrix': matrix.tolist(),
    }
