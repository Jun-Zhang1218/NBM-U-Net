import torch
from torch import nn
from .bce import BCELoss
from .focal import FocalLoss
from .dice import DiceLoss
from .connectivity import ConnectivityLoss
from .angle import AngleLoss
from .tv import TVLoss


class CombinedLoss(nn.Module):
    def __init__(self, config, spacing):
        super().__init__()
        self.config = config
        self.parts = nn.ModuleDict(dict(bce=BCELoss(), focal=FocalLoss(config['focal_alpha'], config['focal_gamma']),
                                  dice=DiceLoss(config['eps']), conn=ConnectivityLoss(config['conn_kernel_size'], config['conn_threshold']),
                                  angle=AngleLoss(spacing, config['eps']), tv=TVLoss(spacing)))

    def forward(self, logits, target):
        logits, target = logits.float(), target.float()
        p = torch.sigmoid(logits)
        values, total = {}, logits.new_zeros(())
        for name, module in self.parts.items():
            weight = self.config[name + '_weight']
            if name in ('conn', 'angle', 'tv'):
                weight *= self.config['lambda_struct']
            if weight == 0:
                values[name] = logits.new_zeros(())
                continue
            if name in ('bce', 'focal'):
                value = module(logits, target)
            elif name == 'dice':
                value = module(p, target)
            else:
                value = module(p)
            values[name] = value
            total = total + weight * value
        return total, values
