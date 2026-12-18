def precision_recall(tp, fp, fn):
    return {'precision': tp / (tp + fp) if tp + fp else float(fn == 0),
            'recall': tp / (tp + fn) if tp + fn else 1.0}
