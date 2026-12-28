"""Classification metrics. No accuracy figure is claimed for the deployed
model until evaluate.py is run on a labelled held-out set and the output
is committed; this module only computes metrics from given labels."""
from collections import Counter

def classification_metrics(y_true, y_pred, labels=None):
    labels = labels or sorted(set(y_true) | set(y_pred))
    total = len(y_true)
    accuracy = sum(1 for a, b in zip(y_true, y_pred) if a == b) / total if total else 0.0
    per_class = {}
    for label in labels:
        tp = sum(1 for a, b in zip(y_true, y_pred) if a == label and b == label)
        fp = sum(1 for a, b in zip(y_true, y_pred) if a != label and b == label)
        fn = sum(1 for a, b in zip(y_true, y_pred) if a == label and b != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {'precision': precision, 'recall': recall, 'f1': f1, 'support': tp + fn}
    macro_f1 = sum(v['f1'] for v in per_class.values()) / len(per_class) if per_class else 0.0
    confusion = Counter(zip(y_true, y_pred))
    return {'accuracy': accuracy, 'macro_f1': macro_f1, 'per_class': per_class, 'confusion': {f'{a}->{b}': n for (a, b), n in confusion.items()}, 'samples': total}

DISCLAIMER = ('This tool is for educational screening only and is not a diagnosis. '
              'Predictions can be wrong, especially on field photos unlike the training data. '
              'Confirm with a qualified agronomist or plant pathologist before treatment.')
