import numpy as np


def pr_auc(probability, target):
    """Exact tie-aware PR curve with trapezoidal area, not average precision."""
    y = target.reshape(-1).astype(bool)
    score = probability.reshape(-1)
    positives = int(y.sum())
    if positives == 0:
        return 0.0
    order = np.argsort(-score, kind='stable')
    sorted_score, sorted_y = score[order], y[order]
    ends = np.r_[np.flatnonzero(np.diff(sorted_score)), len(score) - 1]
    tp = np.cumsum(sorted_y, dtype=np.int64)[ends]
    precision = np.r_[1.0, tp / (ends + 1)]
    recall = np.r_[0.0, tp / positives]
    return float(np.trapezoid(precision, recall))
