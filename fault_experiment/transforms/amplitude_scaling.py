class RandomAmplitudeScale:
    def __init__(self, enabled, probability, min_scale, max_scale):
        self.enabled, self.probability = enabled, probability
        self.bounds = (min_scale, max_scale)

    def __call__(self, x, rng):
        return x * rng.uniform(*self.bounds) if self.enabled and rng.random() < self.probability else x
