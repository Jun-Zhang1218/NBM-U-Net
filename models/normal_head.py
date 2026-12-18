"""Locally supervised normal head with the frozen fixed-grid sampler."""
import itertools
import torch
from torch import nn
from torch.nn import functional as F


def canonical_normal(raw):
    """Unit xyz normal, sign fixed by dominant component; ties y, x, z.

    The chart seam is predeclared and prediction-only. A zero-length vector
    falls back to e_y. It is not possible to choose a globally smooth signed
    representative of an unoriented plane; seams are explicitly tested.
    """
    length = torch.linalg.vector_norm(raw, dim=-1, keepdim=True)
    fallback = torch.zeros_like(raw)
    fallback[..., 1] = 1
    n = torch.where(length > 1e-8, raw / length.clamp_min(1e-8), fallback)
    ordered = n[..., [1, 0, 2]]
    dominant = ordered.abs().argmax(-1, keepdim=True)
    selected = ordered.gather(-1, dominant)
    return n * torch.where(selected < 0, -torch.ones_like(selected), torch.ones_like(selected))


class _Trilinear(torch.autograd.Function):
    """Memory-bounded trilinear sampler, with explicit deterministic backward.

    Output is B,N,C. Each corner is recomputed in backward; sampled corner
    tensors are not retained eight times. Only first derivatives are needed
    by S1. Floor indices are discrete; coordinate gradients use the usual
    piecewise trilinear derivative (right derivative at integer knots).
    """
    @staticmethod
    def forward(ctx, features, xyz):
        b, c, d, h, w = features.shape
        assert xyz.shape[0] == b and xyz.shape[-1] == 3
        assert features.dtype == xyz.dtype and features.device == xyz.device
        flat = features.permute(0, 2, 3, 4, 1).reshape(-1, c)
        q = xyz.reshape(b, -1, 3)
        low = q.floor().long(); fraction = q - low.to(q.dtype)
        output = features.new_zeros((b * q.shape[1], c))
        for corner in itertools.product((0, 1), repeat=3):
            index, valid, weight, _ = _corner(low, fraction, corner, d, h, w)
            values = flat.index_select(0, index)
            output.add_(values * (weight * valid).reshape(-1, 1))
        ctx.save_for_backward(features, xyz)
        return output.reshape(b, -1, c)

    @staticmethod
    def backward(ctx, grad_output):
        features, xyz = ctx.saved_tensors
        if not torch.are_deterministic_algorithms_enabled():
            raise RuntimeError('S1 sampler requires deterministic algorithms enabled')
        b, c, d, h, w = features.shape
        flat = features.permute(0, 2, 3, 4, 1).reshape(-1, c)
        q = xyz.reshape(b, -1, 3)
        low = q.floor().long(); fraction = q - low.to(q.dtype)
        grad = grad_output.reshape(-1, c)
        gx = torch.zeros_like(flat) if ctx.needs_input_grad[0] else None
        gq = torch.zeros_like(q) if ctx.needs_input_grad[1] else None
        for corner in itertools.product((0, 1), repeat=3):
            index, valid, weight, terms = _corner(low, fraction, corner, d, h, w)
            if gx is not None:
                # Sorting/reduction is handled by PyTorch's deterministic CUDA
                # index_add path. Indexing the voxel dimension avoids expanding
                # indices across channels. No floating atomic scatter is used
                # outside PyTorch's determinism contract.
                gx.index_add_(0, index, grad * (weight * valid).reshape(-1, 1))
            if gq is not None:
                dot = (flat.index_select(0, index) * grad).sum(-1).reshape_as(weight) * valid
                for axis in range(3):
                    other = [i for i in range(3) if i != axis]
                    derivative = (1 if corner[axis] else -1) * terms[..., other[0]] * terms[..., other[1]]
                    gq[..., axis].add_(dot * derivative)
        if gx is not None:
            gx = gx.reshape(b, d, h, w, c).permute(0, 4, 1, 2, 3).contiguous()
        return gx, None if gq is None else gq.reshape_as(xyz)


def _corner(low, fraction, corner, d, h, w):
    offset = low.new_tensor(corner)
    position = low + offset
    x, y, z = position.unbind(-1)
    valid = (x >= 0) & (x < w) & (y >= 0) & (y < h) & (z >= 0) & (z < d)
    batch = torch.arange(low.shape[0], device=low.device).reshape(-1, 1)
    index = (batch * (d*h*w) + z.clamp(0,d-1)*h*w + y.clamp(0,h-1)*w + x.clamp(0,w-1)).reshape(-1)
    terms = torch.where(offset.bool(), fraction, 1-fraction)
    weight = terms[..., 0] * terms[..., 1] * terms[..., 2]
    return index, valid, weight, terms


def sample_volume(features, xyz):
    return _Trilinear.apply(features, xyz)


def coordinates(normal_xyz):
    """normal B,D,H,W,3 -> coordinates B,27,D*H*W,3, in xyz."""
    b, d, h, w, _ = normal_xyz.shape
    normal = normal_xyz
    frame = torch.eye(3, dtype=normal.dtype, device=normal.device).expand(b,d,h,w,3,3)
    zz, yy, xx = torch.meshgrid(*[torch.arange(n, device=normal.device, dtype=normal.dtype) for n in (d,h,w)], indexing='ij')
    center = torch.stack((xx,yy,zz), -1).reshape(1,1,-1,3)
    # Conv3d kernel flatten: z outermost, x innermost. Spatial axes are not reversed in weights.
    offsets = normal.new_tensor([(x,y,z) for z,y,x in itertools.product((-1,0,1),repeat=3)])
    rotated = torch.einsum('bsvj,kv->bksj', frame.reshape(b,-1,3,3).transpose(-1,-2), offsets)
    return center + rotated, normal


def rotated_conv(features, normal_xyz, weight, bias=None):
    q, _ = coordinates(normal_xyz)
    b, c, d, h, w = features.shape
    values = sample_volume(features, q.reshape(b,-1,3)).reshape(b,27,d*h*w,c)
    out = torch.einsum('bksc,ock->bos', values, weight.flatten(2))
    if bias is not None: out = out + bias[None,:,None]
    return out.reshape(b,weight.shape[0],d,h,w)


class FaultSteerConv3d(nn.Module):
    def __init__(self, original):
        super().__init__()
        assert isinstance(original, nn.Conv3d)
        assert original.kernel_size == (3,3,3) and original.padding == (1,1,1)
        assert original.stride == original.dilation == (1,1,1) and original.groups == 1
        assert original.padding_mode == 'zeros'
        self.in_channels, self.out_channels = original.in_channels, original.out_channels
        self.weight = original.weight
        self.bias = original.bias
        with torch.random.fork_rng(devices=[]):
            self.normal_head = nn.Conv3d(self.in_channels, 3, 1, bias=True)
            nn.init.zeros_(self.normal_head.weight)
            nn.init.zeros_(self.normal_head.bias)
            with torch.no_grad(): self.normal_head.bias[1] = 1
        self.offset_groups = 1
        self.sampling_step = 1.0  # fixed scalar, not a parameter or adaptive scale
        self.latest_normal = None

    def forward(self, features):
        raw = self.normal_head(features).permute(0,2,3,4,1)
        normal = canonical_normal(raw)
        self.latest_normal = normal
        return rotated_conv(features, normal, self.weight, self.bias)


def install(model):
    """Replace exactly the second Conv3d of the first (1/4) decoder block."""
    block = model.decoders[0].basic_module.SingleConv2
    block.conv = FaultSteerConv3d(block.conv)
    return model


def module(model):
    return model.decoders[0].basic_module.SingleConv2.conv
