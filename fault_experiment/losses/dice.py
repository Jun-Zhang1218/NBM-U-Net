from torch import nn


class DiceLoss(nn.Module):
    def __init__(self, eps=1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, probability, target):
        axes = tuple(range(2, probability.ndim))
        intersection = (probability * target).sum(axes)
        denominator = probability.sum(axes) + target.sum(axes)
        return (1 - (2 * intersection + self.eps) / (denominator + self.eps)).mean()
