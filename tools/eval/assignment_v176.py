"""A two-location, all-class assignment objective with a fixed-margin derivative.

Rows are two annotated depths on one camera ray. Each row is given mass 1/2;
each class retains its current local mass s_c = (q_a(c)+q_b(c))/2. For given
interaction offsets z, the normalized probability of depth a given c is

    t_c = sigmoid(z_c - lambda),    sum_c s_c t_c = 1/2.

The current solution is known directly from q_a and q_b. The implicit
derivative of lambda is the s_c t_c (1-t_c)-weighted mean offset. We need
only that derivative, never the root solver or its graph in training.

The constraint describes a *local differential* in each training pair.
Overlapping pairs and shared parameters do not conserve test-time marginals.
"""
from typing import NamedTuple

import torch
from torch.nn import functional as F


class Local(NamedTuple):
    logit: torch.Tensor
    weight: torch.Tensor
    gain: torch.Tensor


def state(logq):
    """Log odds, normalized tangent weights and endpoint gains in natural logs."""
    if logq.ndim != 3 or logq.shape[1:] != (2, 17):
        raise ValueError('Need two full class log-distributions per example')
    a, b = logq.detach().unbind(1)
    total = torch.logaddexp(a, b)
    # s*t*(1-t) = q_a*q_b/(2*(q_a+q_b)). Normalize in log space.
    w = (a+b-total).softmax(-1)
    return Local(a-b, w, logq.detach()-total[:, None, :]+0.6931471805599453)


def local_logits(interaction, current, projected):
    """Evaluate the exact value with the fixed-margin first derivative.

    A finite-difference check must hold s fixed and solve for lambda again,
    not re-estimate s from the perturbed predictions.
    """
    if interaction.shape != current.logit.shape or not isinstance(projected, bool):
        raise ValueError('Unaligned low-rank difference or unknown derivative')
    offset = interaction-interaction.detach()
    if projected:
        offset = offset-(current.weight*offset).sum(-1, keepdim=True)
    return current.logit+offset


def objective(logit, ca, cb):
    """A sum over two endpoints and a mean over pairs.

    At q_a=q_b this gives the same first derivative as the original pair loss.
    Its scalar value at equality is 2*log(2), not log(2).
    """
    a = logit.gather(1, ca[:, None]).flatten()
    b = logit.gather(1, cb[:, None]).flatten()
    return (F.softplus(-a)+F.softplus(b)).sum()/max(1, len(a))


def contrast(pack, pairs, bins, hw):
    """Gather exactly the training pairs. No dense class x depth expansion."""
    anchor, _, u, v, lifter = pack
    if (pairs.ndim != 2 or pairs.size(1) != 5 or pairs.dtype != torch.long
            or anchor.ndim != 4 or anchor.size(1) != 17 or anchor.size(2)*anchor.size(3) != hw
            or not torch.is_tensor(u) or u.ndim != 2 or u.shape[0] != len(anchor)*bins*hw
            or v.shape != (len(anchor)*hw, u.size(1), 17)):
        raise ValueError('Expected ordinary RGB student factors and five-column pair labels')
    p, a, b, ca, cb = pairs.unbind(1)
    start = (p//hw)*(bins*hw)+p%hw
    dtype = torch.promote_types(torch.promote_types(u.dtype, v.dtype), torch.float32)
    with torch.autocast(device_type=u.device.type, enabled=False):
        pair_u = torch.stack([u[start+a*hw], u[start+b*hw]], 1).to(dtype)
        offsets = lifter.j_scale.to(dtype)*torch.bmm(pair_u, v[p].to(dtype))
        with torch.no_grad():
            base = anchor.movedim(1, -1).reshape(-1, 17)[p].to(dtype)
            logq = F.log_softmax(base[:, None, :]+offsets, -1)
            local = state(logq)
    return offsets[:, 0]-offsets[:, 1], local, ca, cb


def loss(pack, pairs, bins, hw, *, projected=True):
    z, local, ca, cb = contrast(pack, pairs, bins, hw)
    logits = local_logits(z, local, projected)
    value = objective(logits, ca, cb)
    with torch.no_grad():
        # Minimize diagnostics overhead: only one transfer to host in the training step.
        a = local.logit.gather(1, ca[:, None]).flatten()
        b = local.logit.gather(1, cb[:, None]).flatten()
        n = max(len(a), 1)
        correction = (b.sigmoid()-(-a).sigmoid()).abs().sum()/n
        wins = ((a-b) > 1.e-6).float().sum()/n
        gain_a = local.gain[:, 0].gather(1, ca[:, None]).flatten()
        gain_b = local.gain[:, 1].gather(1, cb[:, None]).flatten()
        both = ((gain_a > 0) & (gain_b > 0)).float().sum()/n
        stats = dict(v176_shift=correction, v176_win=wins, v176_positive=both)
    return value, stats
