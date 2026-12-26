"""Calibrate decisions on frozen transport. Fit only on the training scenes."""
import json

import torch
from torch import nn


def moments(x, w):
    """Weighted variance / Bernoulli variance, per candidate label.

    0 means identical evidence across times. 1 means sharp contradictory votes.
    Missing samples (all-zero probability vector) do not enter either moment.
    """
    u = x.float()
    w = w.flatten()[None,:,None] * (u.amax(-1,keepdim=True) > 0)
    w = w / w.sum(1,keepdim=True).clamp_min(1e-9)
    # Model probabilities are stored in FP16. Remove small rounding errors.
    u = u/u.sum(-1,keepdim=True).clamp_min(1e-8)
    p = (w*u).sum(1)
    var = (w*(u-p[:,None,:]).square()).sum(1)
    return p, (var/(p*(1-p)).clamp_min(1e-8)).clamp(0.,1.)


class Risk(nn.Module):
    """Share class utilities across all horizons including t=0."""
    def __init__(self, adapt):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(18))
        self.conflict = nn.Parameter(torch.zeros(18),requires_grad=adapt)

    def forward(self, p, disagreement):
        adjusted = p * (self.bias + self.conflict*disagreement).exp()
        return adjusted/adjusted.sum(-1,keepdim=True).clamp_min(1e-8)


class Head(nn.Module):
    def __init__(self, weights, adapt):
        super().__init__()
        self.risk = Risk(adapt)
        self.register_buffer('weights',weights)

    def forward(self, x, k):
        return self.risk(*moments(x, self.weights[k]))

    def record(self):
        return dict(bias=self.risk.bias.tolist(),conflict=self.risk.conflict.tolist(),
                    weights=self.weights.tolist())


def make_heads(root, path, sha, fold, train_scenes):
    ref = json.loads((root/(path.stem+'.json')).read_text())
    if (sha != ref['sha256'] or ref['fold'] != fold or sorted(set(train_scenes)) != ref['train_scenes']):
        raise ValueError('Unexpected pre-trained route checkpoint or split')
    weights = torch.tensor(ref['routes']['blind']).squeeze(-1).softmax(1)
    static = torch.zeros_like(weights)
    static[:,::3] = torch.tensor(ref['routes']['static']).squeeze(-1).softmax(1)
    return dict(calibrated=Head(weights,False), uncertainty=Head(weights,True),
                current_only=Head(static,False))
