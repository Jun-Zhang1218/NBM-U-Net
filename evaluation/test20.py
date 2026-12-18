"""Frozen six-metric Test20 case scoring and unweighted macro aggregation."""
import math
from pathlib import Path

import numpy as np

from fault_experiment.datasets.faultseg import read_volume
from fault_experiment.metrics.hd95 import hd95
from fault_experiment.metrics.overlap import counts, overlap
from fault_experiment.metrics.precision_recall import precision_recall

METRICS = ("dice", "iou", "precision", "recall", "mcc", "hd95")


def case_metrics(probability, target, config):
    assert probability.shape == target.shape == (128, 128, 128)
    assert np.isfinite(probability).all() and 0 <= probability.min() <= probability.max() <= 1
    pred, gt = probability >= .5, target.astype(bool)
    tp, fp, fn = map(int, counts(pred, gt))
    tn = pred.size - tp - fp - fn
    den = math.sqrt(float(tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))
    return dict(**overlap(tp, fp, fn), **precision_recall(tp, fp, fn),
                mcc=(tp*tn-fp*fn)/den if den else 0.,
                hd95=float(hd95(pred, gt, np.array(config["evaluation"]["spacing"]))),
                tp=tp, fp=fp, fn=fn, tn=tn)


def score(probabilities, records, config):
    rows = []
    assert len(records) == 20
    for row in records:
        case = row["id"]
        target = read_volume(row["label"], config, row["label_sha256"]).astype(bool)
        prob = np.load(Path(probabilities) / f"{case}_probability.npy", allow_pickle=False)
        rows.append({"case_id": case, **case_metrics(prob, target, config)})
    macro = {name: math.fsum(float(r[name]) for r in rows)/20 for name in METRICS}
    return {"threshold": .5, "per_volume": rows, "macro": macro}
