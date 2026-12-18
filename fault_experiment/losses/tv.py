from torch import nn


class TVLoss(nn.Module):
    def __init__(self, spacing=(1, 1, 1)):
        super().__init__()
        self.spacing = spacing

    def forward(self, p):
        return sum(p.diff(dim=axis).abs().mean() / spacing for axis, spacing in zip((2, 3, 4), self.spacing))
