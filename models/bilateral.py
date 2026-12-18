"""Bilateral matching at the first decoder stage."""
import torch
from torch import nn
from torch.nn import functional as F

DIRECTIONS = ((1, 0), (0, 1), (1, 1), (1, -1))
DELTAS = (-2, -1, 0, 1, 2)


def shift(x, dx, dy, dz):
    """out[p] = x[p+(dx,dy,dz)], zero outside; never circular padding."""
    out = torch.zeros_like(x)
    dst, src = [], []
    for size, offset in zip(x.shape[-3:], (dz, dy, dx)):
        if abs(offset) >= size:
            return out + x.sum() * 0
        dst.append(slice(max(0, -offset), min(size, size-offset)))
        src.append(slice(max(0, offset), min(size, size+offset)))
    out[(..., *dst)] = x[(..., *src)]
    return out


def direction(normal):
    n = normal.detach()
    horizontal = n[..., :2]
    axes = n.new_tensor(DIRECTIONS)
    axes = F.normalize(axes, dim=-1)
    scores = torch.einsum('bdhwc,ac->badhw', horizontal, axes).abs()
    # argmax first index is the frozen tie rule in the declared axis order.
    return scores.argmax(1), torch.linalg.vector_norm(horizontal, dim=-1) >= .2


def _cross_channels(c):
    c0 = c[:, 2]
    star = c[:, [0, 1, 3, 4]].max(1).values
    return c0, star, star-c0


class BackgroundBilateral(nn.Module):
    def __init__(self):
        super().__init__()
        # Addition does not consume the backbone/dropout RNG stream.
        with torch.random.fork_rng(devices=[]):
            self.match = nn.Conv3d(128, 16, 1, bias=True)
            self.output = nn.Conv3d(3, 128, 1, bias=True)
            nn.init.zeros_(self.output.weight)
            nn.init.zeros_(self.output.bias)

    def components(self, features, normal):
        assert features.ndim == 5 and features.shape[1] == 128
        assert normal.shape == (features.shape[0], *features.shape[2:], 3)
        z = F.normalize(self.match(features), p=2, dim=1, eps=1e-12)
        chosen, usable = direction(normal)
        ones = torch.ones_like(z[:, :1])
        result = z.new_zeros((z.shape[0], 3, *z.shape[2:]))
        valid = torch.zeros_like(usable)
        for i, (ax, ay) in enumerate(DIRECTIONS):
            minus = shift(z, -ax, -ay, 0)
            c = []
            mask = shift(ones, -2*ax, -2*ay, 0).bool() & shift(ones, -ax, -ay, 0).bool() & shift(ones, ax, ay, 0).bool()
            for delta in DELTAS:
                rp = shift(z, ax, ay, delta)
                c.append((minus*rp).sum(1))
                for dx, dy in ((ax, ay), (-ax, -ay), (2*ax, 2*ay)):
                    mask = mask & shift(ones, dx, dy, delta).bool()
            e = torch.stack(_cross_channels(torch.stack(c, 1)), 1)
            selected = mask[:, 0] & usable & (chosen == i)
            result = result + e * selected[:, None]
            valid = valid | selected
        residual = self.output(result) * valid[:, None]
        return residual, result, valid

    def forward(self, features, normal):
        return features + self.components(features, normal)[0]


def install(model):
    from .normal_head import install as fixed_install, module
    fixed_install(model)
    model.background_bilateral = BackgroundBilateral()
    def after_decoder(_block, _args, output):
        return model.background_bilateral(output, module(model).latest_normal)
    model.decoders[0].register_forward_hook(after_decoder)
    return model
