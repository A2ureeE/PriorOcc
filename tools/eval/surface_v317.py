"""Use the shift-invariant component of the 17 logits as a ray support signal."""
import torch
from torch.nn import functional as F

from tools.eval import category_v290 as base

TASKS = ('occupancy', 'displaced', 'clear', 'roll')
MODES = ('aux','absolute','mean','ordered')


def shift(z, coeff, phi):
    if (z.shape != (len(phi), 17) or coeff.shape != (len(phi), 5, 17)
            or phi.shape != (len(z), 88, 5)):
        raise ValueError('Expected the existing six sets of 17 coefficients per ray')
    return z.mean(-1, keepdim=True) + (coeff.mean(-1)[:, None, :] * phi).sum(-1)


def weights(p, y):
    if p.ndim != 2 or p.shape != y.shape:
        raise ValueError('Unpaired probabilities and geometry')
    w = p.sqrt() * (y < 18)
    return w / w.sum(-1, keepdim=True).clamp_min(1.e-20)


def supervised(z, coeff, phi, p, y):
    w = weights(p, y)
    elem = F.binary_cross_entropy_with_logits(shift(z, coeff, phi), (y < 17).float(), reduction='none')
    return (elem*w).sum() / w.sum().clamp_min(1.e-20)


def gate(mode, p, valid, s):
    if (mode not in MODES or p.shape != valid.shape or p.shape != s.shape
            or p.ndim != 2 or valid.dtype != torch.bool):
        raise ValueError('Unregistered support and probability')
    if mode == 'aux':
        return torch.ones_like(p)
    if mode == 'absolute':
        return s
    w = p * valid
    total = w.sum(1, keepdim=True)
    mean = (w * s).sum(1, keepdim=True) / total.clamp_min(1.e-20)
    if mode == 'mean':
        return mean.expand_as(s)
    # Near-zero-support rays fall back to the original budget.
    return torch.where(mean > 1.e-20, s / mean.clamp_min(1.e-20), 1.)


def evidence(net, camera, modes=MODES, check=False):
    image = base.shift(camera.image) if net.kind == 'displaced' else camera.image
    z, coeff, phi = net.field(image, camera.direction, camera.origin, camera.p)
    i, d = torch.where(camera.valid)
    scores = base.evaluate(z, coeff, phi, i, d)
    support = shift(z, coeff, phi).sigmoid()
    if check:
        torch.testing.assert_close(support[i, d], scores.mean(-1).sigmoid(), rtol=2.e-5, atol=2.e-6)
    mass = camera.p[i, d, None] * scores.softmax(1)
    cues = {}
    for mode in modes:
        value = mass * gate(mode, camera.p, camera.valid, support)[i, d, None]
        if check:
            total = value.new_zeros(len(z)).index_add_(0, i, value.sum(1))
            expected = camera.p * camera.valid
            if mode in ('mean', 'absolute'):
                expected = expected * support
            torch.testing.assert_close(total, expected.sum(1), rtol=2.e-5, atol=2.e-6)
        # Original ungated depth in the denominator. Silenced mass provides no vote.
        cues[mode] = base.aggregate(camera.p, camera.site, i, d, value).half()
    return cues
