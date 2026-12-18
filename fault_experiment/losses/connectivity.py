import torch
from torch import nn
from torch.nn import functional as F


class ConnectivityLoss(nn.Module):
    def __init__(self, kernel_size=5, threshold=0.3):
        super().__init__()
        if kernel_size % 2 != 1:
            raise ValueError('Connectivity kernel must be odd')
        self.kernel, self.threshold = kernel_size, threshold
        self.register_buffer('box', torch.ones(1, 1, kernel_size, kernel_size, kernel_size))

    def forward(self, p):
        # CUDA AvgPool3d backward is nondeterministic. A fixed box convolution
        # computes the identical local mean while preserving deterministic mode.
        weights = self.box.to(dtype=p.dtype)
        summed = F.conv3d(p, weights, padding=self.kernel // 2)
        count = F.conv3d(torch.ones_like(p), weights, padding=self.kernel // 2)
        local = summed / count
        return (F.relu(self.threshold - local) * p).mean()
