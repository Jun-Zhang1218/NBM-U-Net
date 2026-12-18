from itertools import product
import numpy as np
import torch
from ..transforms.normalization import ZScoreNormalize


def origins(length, patch, stride):
    if not 0 < stride <= patch:
        raise ValueError('Stride must cover the volume without gaps')
    positions = list(range(0, max(length - patch, 0) + 1, stride))
    if positions[-1] != max(0, length - patch):
        positions.append(length - patch)
    return positions


@torch.no_grad()
def predict_volume(model, raw, config, device, return_logits=False):
    model.eval()
    patch = config['data']['patch_size']
    stride = config['evaluation']['stride']
    original_shape = raw.shape
    padding = [(0, max(0, p - s)) for p, s in zip(patch, raw.shape)]
    raw = np.pad(raw, padding, mode='edge') if any(b for a, b in padding) else raw
    result, count = np.zeros(raw.shape, np.float32), np.zeros(raw.shape, np.float32)
    normalize = ZScoreNormalize(config['normalization']['eps'])
    for start in product(*(origins(s, p, t) for s, p, t in zip(raw.shape, patch, stride))):
        region = tuple(slice(a, a + b) for a, b in zip(start, patch))
        x = torch.from_numpy(normalize(raw[region])[None, None]).to(device)
        logits = model(x).float()[0, 0].cpu().numpy()
        probability = torch.from_numpy(logits).sigmoid().numpy()
        result[region] += probability
        count[region] += 1
    assert (count > 0).all()
    region = tuple(slice(0, n) for n in original_shape)
    probability = (result / count)[region]
    if return_logits:
        if np.all(count == 1) and raw.shape == tuple(patch):
            return probability, logits[region]
        eps = config['evaluation']['logit_eps']
        bounded = np.clip(probability, eps, 1 - eps)
        return probability, np.log(bounded / (1 - bounded))
    return probability
