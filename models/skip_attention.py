"""Detached three-channel evidence conditions the second decoder skip."""
import types
import torch
from torch import nn
from .bilateral import install as install_bilateral
from fault_experiment.models.deterministic_ops import DeterministicNearest3d


class SkipAttention(nn.Module):
    def __init__(self):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            self.hidden = nn.Conv3d(64+128+3, 32, 1)
            self.output = nn.Conv3d(32, 1, 1)
            nn.init.zeros_(self.output.weight)
            nn.init.zeros_(self.output.bias)
        self.upsample = DeterministicNearest3d()
        self.latest_factor = None
        self.latest_evidence = None

    def forward(self, skip, deep, evidence):
        assert skip.shape[1] == 64 and deep.shape[1] == 128
        assert skip.shape[0] == deep.shape[0] == evidence.shape[0]
        assert skip.shape[2:] == deep.shape[2:]
        assert evidence.shape[1] == 3
        assert tuple(2*s for s in evidence.shape[2:]) == skip.shape[2:]
        # Explicit detach at the gate boundary, independent of cache behavior.
        e = self.upsample(skip, evidence.detach())
        e = e * 1
        self.latest_evidence = e.detach()
        logits = self.output(torch.relu(self.hidden(torch.cat((skip, deep, e), 1))))
        # At zero logits factor=1 exactly. Explicit two-sided magnitude chooses
        # d|x|/dx=+1 at x=0 instead of torch.abs's zero subgradient. Both nonzero
        # half-lines can learn; there is no flat clipped identity half-line.
        # This pre-training repair preserves (0,1], identity init and parameters.
        magnitude = torch.where(logits >= 0, logits, -logits)
        factor = 2*torch.sigmoid(-magnitude)
        self.latest_factor = factor.detach()
        return skip + (factor-1)*skip


def install(model):
    install_bilateral(model)
    model.skip_attention = SkipAttention()
    matching = model.background_bilateral
    original_components = matching.components
    model._e2_pending = None
    model._e2_counts = dict(matching=0, gate=0)

    def begin(_model, _args):
        assert model._e2_pending is None, 'Unconsumed/stale evidence'
        model._e2_counts = dict(matching=0, gate=0)

    def capture(_matching, features, normal):
        assert model._e2_pending is None
        result = original_components(features, normal)
        model._e2_pending = result[1].detach()
        model._e2_counts['matching'] += 1
        return result

    def joining(encoder_features, x):
        assert model._e2_pending is not None, 'Gate before decoder0 evidence'
        gated = model.skip_attention(encoder_features, x, model._e2_pending)
        model._e2_pending = None
        model._e2_counts['gate'] += 1
        return torch.cat((gated, x), dim=1)

    def finished(_model, _args, output):
        assert model._e2_pending is None and model._e2_counts == dict(matching=1,gate=1)

    matching.components = types.MethodType(capture, matching)
    model.decoders[1].joining = joining
    model.register_forward_pre_hook(begin)
    model.register_forward_hook(finished)
    return model
