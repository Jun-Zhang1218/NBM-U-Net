import torch
from torch import nn


class DeterministicMaxPool3d(nn.Module):
    """Exact k=2,s=2,no-padding MaxPool3d including first-index tie breaking."""
    def forward(self, x):
        b, c, d, h, w = x.shape
        d, h, w = d // 2, h // 2, w // 2
        x = x[:, :, :d * 2, :h * 2, :w * 2]
        blocks = x.reshape(b, c, d, 2, h, 2, w, 2).permute(0, 1, 2, 4, 6, 3, 5, 7)
        return blocks.reshape(b, c, d, h, w, 8).max(dim=-1).values


class DeterministicNearest3d(nn.Module):
    """Nearest-neighbor indexing; deterministic index_select backward in PyTorch."""
    def forward(self, encoder_features, x):
        for axis, target in enumerate(encoder_features.shape[2:], start=2):
            indices = torch.div(torch.arange(target, device=x.device) * x.shape[axis], target, rounding_mode='floor')
            x = x.index_select(axis, indices)
        return x
