"""Training-only class/depth supervision on the student's actual retained support.

No target, mask, future, history, or external image is accepted. An unlabelled
teacher score volume is sampled by its current *training* token and ego XYZ.
"""
from typing import NamedTuple

import torch

HW = 16*44
COUNT = 6*HW
D = 88
CELLS = 200*200*16
MODES = ('paired', 'flat', 'joint', 'spatial')


class Points(NamedTuple):
    q: torch.Tensor
    mass: torch.Tensor
    pixel: torch.Tensor
    count: int
    depth: torch.Tensor
    xyz: torch.Tensor


class Capture:
    sites = None

    def at_sites(self, q, mass, pixel, count, depth, xyz):
        if (self.sites is not None or count % COUNT or not len(pixel)
                or q.shape != (len(pixel), 17) or mass.shape != pixel.shape
                or depth.shape != pixel.shape or xyz.shape != (len(pixel), 3)):
            raise ValueError('Require exactly one current six-camera lift per batch')
        self.sites = Points(q, mass.detach(), pixel, count, depth, xyz.detach())
        return q


def addresses(points, batch):
    """Match the physical voxel at each retained depth of each current image."""
    if points.count != batch*COUNT or batch < 1:
        raise ValueError('Wrong camera count')
    x, y, z = points.xyz.float().unbind(-1)
    i, j, k = [((a+b)/.4).floor().long() for a, b in ((x, 40.), (y, 40.), (z, 1.))]
    sample = points.pixel//COUNT
    ok = ((i >= 0) & (i < 200) & (j >= 0) & (j < 200) & (k >= 0) & (k < 16)
          & (sample >= 0) & (sample < batch))
    # Invalid addresses deliberately cause index_select to fail before any
    # neighbouring voxel or different frame can be used.
    slot = (i*200+j)*16+k
    return sample, slot, ok


class Archive:
    """One CPU memory map and a small, sparse transfer to the working device."""
    def __init__(self, logits, tokens):
        if (not tokens or len(set(tokens)) != len(tokens)
                or logits.shape != (len(tokens), 200, 200, 16, 18)
                or logits.device.type != 'cpu' or logits.dtype != torch.float16
                or not logits.is_contiguous() or logits.requires_grad):
            raise ValueError('Offline current teacher with a unique token index required')
        self.table = logits.view(-1, 18)
        self.index = {token: i for i, token in enumerate(tokens)}

    @torch.no_grad()
    def lookup(self, tokens, points):
        if len(tokens) != len(set(tokens)) or not set(tokens) <= self.index.keys():
            raise ValueError('Unknown or repeated training token')
        sample, slot, ok = addresses(points, len(tokens))
        rows = sample.new_tensor([self.index[t] for t in tokens])
        chosen = rows.index_select(0, sample)*CELLS+slot
        indices = chosen.masked_fill(~ok, -1).cpu()
        logits = self.table.index_select(0, indices).to(slot.device)
        return logits.float().softmax(-1), sample*CELLS+slot


def summed(a, pixel, count):
    return a.new_zeros((count, a.shape[1])).index_add_(0, pixel, a)


def weights(points):
    w = points.mass.detach()[:, None]
    return w/summed(w, points.pixel, points.count).index_select(0, points.pixel)


def mix(q, r, w, pixel, count, flat=False):
    """Destroy teacher class placement only, preserving site gate and class totals."""
    gate = r.sum(-1, keepdim=True)
    if flat:
        total = summed(w*r, pixel, count)
        avg = total/total.sum(-1, keepdim=True).clamp_min(1.e-30)
        r = gate*avg.index_select(0, pixel)
    return (1.-.5*gate)*q+.5*r


@torch.no_grad()
def project(b, q, w, pixel, count, rounds=4):
    """Preserve q's weighted class totals, then quantify the final rounding.

    Four matrix-scaling steps preserve log cross ratios exactly in real
    arithmetic. The final mass transfer fixes the remaining column error
    with the least possible L1 change, never subtracting from a deficit.
    """
    def total(a):
        return summed(w*a, pixel, count)

    wanted = total(q)
    fit = b
    for _ in range(rounds):
        ratio = wanted/total(fit).clamp_min(1.e-30)
        fit = fit*ratio.index_select(0, pixel)
        fit = fit/fit.sum(-1, keepdim=True).clamp_min(1.e-30)
    got = total(fit)
    keep = (wanted/got.clamp_min(1.e-30)).clamp_max(1.)
    deficit = (wanted-got).clamp_min(0.)
    share = deficit/deficit.sum(-1, keepdim=True).clamp_min(1.e-30)
    removed = fit*(1.-keep.index_select(0, pixel))
    target = fit-removed+removed.sum(-1, keepdim=True)*share.index_select(0, pixel)
    # Both exact solutions coincide when all columns already agree. In
    # float32 an O(eps) excess can lack a corresponding positive deficit.
    target = target/target.sum(-1, keepdim=True).clamp_min(1.e-30)
    repair = (w*removed).sum()/count
    return target, repair


def centered(q, u, v, gain, w, pixel, count):
    """Double-center logit interaction, keeping the live q as forward value.

    Differentiating the log ratios removes any direct dependence on the class
    intercept or depth probability. The shared factors may still move either
    marginal at the next network step.
    """
    u = u-summed(w*u, pixel, count).index_select(0, pixel)
    v = v-v.mean(-1, keepdim=True)
    raw = gain*torch.bmm(u[:, None, :], v.index_select(0, pixel)).squeeze(1)
    return (q.detach().clamp_min(1.e-30).log()+(raw-raw.detach())).log_softmax(-1)


def loss(points, joint, y, teacher, slot, arm):
    """All four interventions use the same live sites and detached row weights."""
    q, _, pixel, count, depth, _ = points
    if (arm not in MODES or q.dtype != torch.float32 or len(y)*COUNT != count
            or teacher.shape != (len(q), 18) or slot.shape != pixel.shape
            or teacher.dtype != torch.float32 or points.mass.dtype != torch.float32
            or teacher.requires_grad):
        raise ValueError('Malformed transfer inputs')
    w = weights(points)
    repair = q.new_zeros(())
    if arm == 'spatial':
        if y.shape[1:] != (200, 200, 16, 18):
            raise ValueError('Unexpected spatial output grid')
        pred = y.reshape(-1, 18).index_select(0, slot).float().log_softmax(-1)
        base = pred.detach().exp()
        target = .5*(base+teacher)
    else:
        base = q.detach()
        target = mix(base, teacher[:, :17], w, pixel, count, arm == 'flat')
        if arm in ('paired', 'flat'):
            target, repair = project(target, base, w, pixel, count)
            _, _, u, v, lifter = joint
            idx = ((pixel//HW)*D+depth)*HW+pixel%HW
            pred = centered(q, u.index_select(0, idx).float(), v.float(), lifter.j_scale.float(),
                            w, pixel, count)
        else:
            pred = q.clamp_min(1.e-30).log()
    kl = (w*target*(target.clamp_min(1.e-30).log()-pred)).sum()/count
    with torch.no_grad():
        shift = summed(w*(target-base), pixel, count)
        stats = dict(v214_gate=(w*(1.-teacher[:, 17:])).sum()/count,
                     v214_sites=q.new_tensor(len(q)/count), v214_repair=repair,
                     v214_max_shift=shift.abs().amax(), v214_shift=.5*shift.abs().sum()/count,
                     v214_moved=.5*(w*(target-base).abs()).sum()/count,
                     v214_row_error=(target.sum(-1)-1.).abs().amax())
    return kl, stats
