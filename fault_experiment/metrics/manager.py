import numpy as np
from .overlap import counts, overlap
from .precision_recall import precision_recall
from .hd95 import hd95
from .pr_auc import pr_auc


class MetricManager:
    names = ('dice', 'iou', 'precision', 'recall', 'hd95', 'pr_auc')

    def __init__(self, config):
        if config['aggregation'] != 'macro_volume' or config['pr_auc_method'] != 'exact_trapezoid':
            raise ValueError('Unsupported metric protocol')
        self.threshold, self.spacing = config['threshold'], np.array(config['spacing'])

    def case(self, probability, target):
        if probability.shape != target.shape or probability.ndim != 3:
            raise ValueError('Metrics require matching D,H,W volumes')
        if not np.isfinite(probability).all() or probability.min() < 0 or probability.max() > 1:
            raise ValueError('Invalid probability volume')
        if not np.isin(target, [0, 1]).all():
            raise ValueError('Non-binary ground truth')
        prediction, target = probability >= self.threshold, target.astype(bool)
        tp, fp, fn = counts(prediction, target)
        result = overlap(tp, fp, fn) | precision_recall(tp, fp, fn)
        result.update(hd95=hd95(prediction, target, self.spacing), pr_auc=pr_auc(probability, target),
                      tp=tp, fp=fp, fn=fn, empty_prediction=not bool(prediction.any()), empty_target=not bool(target.any()))
        return result

    def aggregate(self, rows):
        if not rows:
            raise ValueError('Empty evaluation split')
        return {key: float(np.mean([r[key] for r in rows])) for key in self.names}
