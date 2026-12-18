"""Official Thebe boundary pipeline with fixed native RNG state."""
import ctypes
import importlib
from pathlib import Path
import sys
import threading

import numpy as np

from datasets.thebe import crossline, open_chunks
from runtime import ROOT

_LOCK = threading.Lock()


def load_matcher():
    source = ROOT / "evaluation/.bsds"
    if not source.is_dir():
        raise FileNotFoundError("Build the native matcher with evaluation/build_bsds.py")
    sys.path.insert(0, str(source))
    cp = importlib.import_module("bsds.correspond_pixels")
    bsds = importlib.import_module("bsds.evaluate_boundaries")
    if source.resolve() not in Path(cp.__file__).resolve().parents:
        raise ImportError("Loaded a different BSDS package")
    library = ctypes.CDLL(cp.__file__)
    obj = ctypes.c_char.in_dll(library, "_ZN6Random4randE")
    reseed = getattr(library, "_ZN6Random6reseedEm")
    reseed.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
    reseed.restype = None
    original = cp.correspond_pixels

    def fixed_match(img0, img1, max_dist=.0075, outlier_cost=100.):
        with _LOCK:
            reseed(ctypes.addressof(obj), 42)
            return original(img0, img1, max_dist=max_dist, outlier_cost=outlier_cost)

    return cp, bsds, fixed_match


def boundary_counts(bsds, pred, truth, thresholds, shape, max_dist):
    import cv2
    cv2.setNumThreads(1)
    size = tuple(reversed(shape))
    pred = cv2.resize(np.ascontiguousarray(pred), size, interpolation=cv2.INTER_LINEAR)
    truth = (cv2.resize(truth.astype(np.float32), size, interpolation=cv2.INTER_LINEAR) > .5).astype(np.float32)
    counts = np.zeros((4, len(thresholds)), float)
    for i in range(len(thresholds)):
        values = bsds.evaluate_boundaries(pred, truth, thresholds=thresholds[i:i+1],
                                          max_dist=max_dist, apply_thinning=False)
        counts[:, i] = [a[0] for a in values[:4]]
    return counts


def aggregate(bsds, cached, thresholds):
    original = bsds.evaluate_boundaries
    bsds.evaluate_boundaries = lambda pred, gt, **kw: tuple(cached[int(pred)]) + (thresholds,)
    try:
        samples, curve, total = bsds.pr_evaluation(len(thresholds), list(cached), lambda j: None,
                                                   lambda j: j, apply_thinning=False)
    finally:
        bsds.evaluate_boundaries = original
    return {"AP": float(total.area_pr), "ODS": float(total.f1), "OIS": float(total.best_f1),
            "thresholds": thresholds.tolist(), "curve": [r._asdict() for r in curve],
            "crosslines": [r._asdict() for r in samples]}


def score(path, root, protocol):
    assert protocol["native_seed"] == 42 and not protocol["thinning"] and protocol["outlier_cost"] == 100
    cp, bsds, fixed = load_matcher()
    chunks = open_chunks(root, "fault", protocol)
    lo, hi = protocol["roi"]
    p = np.load(path, mmap_mode="r", allow_pickle=False)
    crosslines, inlines, _ = protocol["raw_shape"]
    if p.shape != (crosslines, hi-lo, inlines) or p.dtype != np.float32:
        raise ValueError("Use the Thebe ROI probability array from inference.py")
    thresholds = np.asarray(protocol["thresholds"], dtype=float)
    original = cp.correspond_pixels
    cp.correspond_pixels = fixed
    try:
        cached = {j: boundary_counts(bsds, p[j], crossline(chunks, j, lo, hi), thresholds,
                                     protocol["shape"], protocol["max_dist"])
                  for j in protocol["crosslines"]}
    finally:
        cp.correspond_pixels = original
    result = aggregate(bsds, cached, thresholds)
    result.update(raw_counts={j: counts.tolist() for j, counts in cached.items()})
    return result
