import numpy as np


class RandomGaussianNoise:
    def __init__(self, enabled, probability, sigma_min, sigma_max):
        self.enabled, self.probability = enabled, probability
        self.bounds = (sigma_min, sigma_max)

    def __call__(self, x, rng):
        if self.enabled and rng.random() < self.probability:
            sigma = rng.uniform(*self.bounds)
            x = x + rng.normal(0, sigma, x.shape).astype(np.float32)
        return x
