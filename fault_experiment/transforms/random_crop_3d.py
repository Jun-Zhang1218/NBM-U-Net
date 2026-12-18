import numpy as np


class RandomCrop3D:
    def __init__(self, shape, positive_probability):
        self.shape = tuple(shape)
        self.positive_probability = positive_probability

    def __call__(self, x, y, rng):
        if x.shape != y.shape or any(s < k for s, k in zip(x.shape, self.shape)):
            raise ValueError('Input and label must match and be at least patch size')
        if x.shape == self.shape:
            return x, y
        point = None
        if rng.random() < self.positive_probability:
            positives = np.flatnonzero(y)
            if positives.size:
                point = np.unravel_index(rng.choice(positives), y.shape)
        starts = []
        for axis, (size, patch) in enumerate(zip(x.shape, self.shape)):
            lo, hi = 0, size - patch
            if point is not None:
                # Jitter over all legal origins retaining the selected positive voxel.
                lo = max(lo, point[axis] - patch + 1)
                hi = min(hi, point[axis])
            starts.append(int(rng.integers(lo, hi + 1)))
        slices = tuple(slice(start, start + size) for start, size in zip(starts, self.shape))
        return x[slices], y[slices]
