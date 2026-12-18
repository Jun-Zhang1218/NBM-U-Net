import numpy as np


class ZScoreNormalize:
    def __init__(self, eps=1e-6):
        self.eps = eps

    def __call__(self, x):
        # Population standard deviation, one channel and one patch at a time.
        return ((x - x.mean(dtype=np.float64)) / (x.std(dtype=np.float64) + self.eps)).astype(np.float32)
