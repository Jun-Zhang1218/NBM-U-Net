import torch
from torch import nn
from torch.nn import functional as F


class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0):
        super().__init__()
        self.alpha, self.gamma = alpha, gamma

    def forward(self, logits, target):
        bce = F.binary_cross_entropy_with_logits(logits, target, reduction='none')
        p = torch.sigmoid(logits)
        pt = p * target + (1 - p) * (1 - target)
        alpha = self.alpha * target + (1 - self.alpha) * (1 - target)
        return (alpha * (1 - pt).pow(self.gamma) * bce).mean()
