import torch
from torch import nn


class AngleLoss(nn.Module):
    def __init__(self, spacing=(1, 1, 1), eps=1e-6):
        super().__init__()
        self.spacing, self.eps = tuple(spacing), eps

    def forward(self, p):
        gradients = torch.gradient(p, spacing=self.spacing, dim=(2, 3, 4), edge_order=1)
        gradient = torch.cat(gradients, dim=1)
        magnitude = torch.sqrt(gradient.square().sum(dim=1, keepdim=True) + self.eps**2)
        normal = gradient / magnitude
        terms = []
        for axis in (2, 3, 4):
            a, b = [slice(None)] * 5, [slice(None)] * 5
            a[axis], b[axis] = slice(1, None), slice(None, -1)
            a, b = tuple(a), tuple(b)
            cosine = (normal[a] * normal[b]).sum(dim=1, keepdim=True).clamp(-1, 1)
            weight = (magnitude[a] - self.eps).clamp_min(0) * (magnitude[b] - self.eps).clamp_min(0)
            terms.append(((1 - cosine) * weight).sum() / (weight.sum() + self.eps))
        return torch.stack(terms).mean()
