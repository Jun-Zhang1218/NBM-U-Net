import numpy as np
import torch
from .random_crop_3d import RandomCrop3D
from .normalization import ZScoreNormalize
from .amplitude_scaling import RandomAmplitudeScale
from .gaussian_noise import RandomGaussianNoise


class TrainTransform:
    def __init__(self, config):
        aug = config['augmentation']
        self.crop = RandomCrop3D(config['data']['patch_size'], aug['random_crop']['positive_probability'] if aug['random_crop']['fault_aware'] else 0)
        self.normalize = ZScoreNormalize(config['normalization']['eps'])
        self.scale = RandomAmplitudeScale(**aug['amplitude_scale'])
        self.noise = RandomGaussianNoise(**aug['gaussian_noise'])
        self.enabled = aug['enabled']
        self.crop_enabled = aug['random_crop']['enabled']

    def __call__(self, x, y, rng):
        if self.crop_enabled:
            x, y = self.crop(x, y, rng)
        x = self.normalize(x)
        if self.enabled:
            x = self.noise(self.scale(x, rng), rng)
        return torch.from_numpy(np.ascontiguousarray(x[None], dtype=np.float32)), torch.from_numpy(np.ascontiguousarray(y[None], dtype=np.float32))
