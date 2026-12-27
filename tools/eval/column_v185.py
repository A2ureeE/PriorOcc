"""Offline structural probes for a factorized v150 spatial field. No labels or poses."""
from typing import NamedTuple

import torch
import torch.nn.functional as F


def fold_depth(fpn, depth):
    """Compose the final FPN convolution and the depth/context 1x1 affine map."""
    if (fpn.kernel_size != (3, 3) or depth.kernel_size != (1, 1)
            or fpn.groups != 1 or depth.groups != 1 or fpn.out_channels != depth.in_channels
            or fpn.bias is None or depth.bias is None or depth.stride != (1, 1) or depth.padding != (0, 0)):
        raise ValueError('Expected dense, successive affine projections')
    point = depth.weight[:, :, 0, 0]
    weight = (point @ fpn.weight.flatten(1)).view(len(point), fpn.in_channels, 3, 3)
    return weight, depth.bias+point @ fpn.bias


def collapse_visual(ctx, mass, col, pixel, other, weight):
    """Move ONLY the visual columns of a linear 1x1 stem ahead of scatter."""
    ch = ctx.size(1)
    if (len(ctx.shape) != 4 or len(other) != 1 or weight.shape[1:] != (ch+other.size(1), 1, 1)
            or not (mass.shape == col.shape == pixel.shape)):
        raise ValueError('Unaligned visual projection')
    raw = F.conv2d(ctx, weight[:, :ch]).movedim(1, -1).reshape(-1, len(weight))
    rest = F.conv2d(other, weight[:, ch:])
    a = raw.new_zeros((rest.size(2)*rest.size(3), len(weight)))
    a.index_add_(0, col, mass[:, None]*raw[pixel])
    return rest+a.view(1, *rest.shape[2:], -1).movedim(-1, 1)


def interaction_spectrum(u, v, p):
    """Squared singular values of centered interaction logits, weighted by depth mass.

    Rows and columns that can be absorbed by the unary terms are removed.
    Only two by two matrices are needed for a rank-two lift.
    """
    if u.ndim != 3 or v.ndim != 3 or u.shape[:2] != p.shape or u.shape[0] != v.shape[0] or (
            u.shape[-1] != 2 or v.shape[1] != 2):
        raise ValueError('Expected [ray,depth,2] and [ray,2,class]')
    p, u, v = p.double(), u.double(), v.double()
    p = p/p.sum(1, keepdim=True).clamp_min(1.e-20)
    u = u-(p[:, :, None]*u).sum(1, keepdim=True)
    v = v-v.mean(2, keepdim=True)
    x = u.transpose(1, 2) @ (p[:, :, None]*u)
    y = v @ v.transpose(1, 2)
    trace = (x*y).sum((1, 2))
    det = (torch.linalg.det(x)*torch.linalg.det(y)).clamp_min(0)
    delta = (trace.square()-4*det).clamp_min(0).sqrt()
    return torch.stack(((trace+delta)/2, (trace-delta).clamp_min(0)/2), 1)


class Code(NamedTuple):
    """All per-height occupancy masses and one class distribution per interval."""
    occupied: torch.Tensor    # [pillars, height]
    classes: torch.Tensor     # [pillars, regions, class]
    cut: torch.Tensor         # [pillars, regions-1], exclusive


MODES = ('single', 'lower4', 'quarters', 'adaptive2')


def normalized(x):
    return x/x.sum(-1, keepdim=True).clamp_min(1.e-30)


def sum_log(x):
    return (x*normalized(x).clamp_min(1.e-30).log2()).sum(-1)


def encode(prob, mode):
    """Project onto conditional class distributions shared inside a height interval.

    With a given partition, the normalized sum is the exact forward-KL minimizer.
    For adaptive2, select the partition minimizing that KL in each pillar.
    """
    if mode not in MODES or prob.ndim != 3 or prob.shape[1:] != (16, 18):
        raise ValueError('Expected [pillars,16,18] and a known partition')
    p = prob[:, :, :17]
    n = len(prob)
    if mode == 'adaptive2':
        left = p.cumsum(1)[:, :-1]
        # Sum in reverse to keep tiny high-level mass when most evidence is low.
        right = p.flip(1).cumsum(1).flip(1)[:, 1:]
        j = (sum_log(left)+sum_log(right)).argmax(1)
        ids = torch.arange(n, device=p.device)
        values = torch.stack((left[ids, j], right[ids, j]), 1)
        cut = (j[:, None]+1).byte()
    else:
        boundaries = dict(single=(), lower4=(4,), quarters=(4, 8, 12))[mode]
        cut = torch.tensor(boundaries, device=p.device, dtype=torch.uint8).expand(n, -1)
        values = torch.stack([p[:, i:j].sum(1) for i, j in zip((0, *boundaries), (*boundaries, 16))], 1)
    return Code(p.sum(-1), normalized(values), cut)


def decode(code, indices):
    """Decode only requested x,y,z. Negative flat indices stand for unavailable votes."""
    safe = indices.clamp_min(0)
    i, z = safe//16, safe % 16
    k = (z[:, None] >= code.cut[i]).sum(1)
    hit = code.occupied[i, z].clamp(0, 1)[:, None]
    prob = torch.cat([hit*code.classes[i, k], 1-hit], 1)
    return prob*(indices >= 0)[:, None]


def distortion(prob, code, chunk=2048):
    """Report total variation and conditional KL in bits, weighted by occupied mass."""
    mass = prob[:, :, :17].sum(dtype=torch.float64)
    bits = prob.new_zeros((), dtype=torch.float64)
    variation = bits.clone()
    residual = 0.
    for start in range(0, len(prob), chunk):
        end = min(len(prob), start+chunk)
        ids = torch.arange(16*start, 16*end, device=prob.device)
        x = prob[start:end, :, :17]
        y = decode(code, ids).view(-1, 16, 18)[:, :, :17]
        residual = max(residual, float((x.sum(1)-y.sum(1)).abs().max()),
                       float((x.sum(2)-y.sum(2)).abs().max()))
        bits += (x*(x.clamp_min(1.e-30).log2()-y.clamp_min(1.e-30).log2())).sum(dtype=torch.float64)
        variation += .5*(x-y).abs().sum(dtype=torch.float64)
    return dict(bits=float(bits/mass), tv_pct=100.*float(variation/mass), marginal_error=residual)


def margin(votes, bias):
    """Precomputable bound from one 18-vector. Unavailable sources have margin zero."""
    x = votes/votes.sum(-1, keepdim=True).clamp_min(1.e-8)
    weighted = x*bias.exp()
    return weighted[..., 17]-weighted[..., :17].amax(-1)


def safe_free(margins, route, eps=2.e-5):
    """A positive weighted sum implies every occupied class loses to free."""
    if margins.shape[-1] != 4 or route.shape != (4,) or eps < 0:
        raise ValueError('Need four nonnegative path weights from softmax')
    return (margins*route.softmax(0)).sum(-1) > eps


class ClassCode(NamedTuple):
    """Opposite compression axis. Preserve every height for selected classes."""
    ids: torch.Tensor         # [pillar, K] shared by all heights
    values: torch.Tensor      # [pillar, z, K]
    free: torch.Tensor        # [pillar, z]
    ceiling: torch.Tensor     # [pillar, z], largest omitted class


CHOICES = {'peak2': (2, False), 'peak4': (4, False), 'mean4': (4, True), 'peak6': (6, False)}


def select_classes(prob, mode):
    if mode not in CHOICES or prob.ndim != 3 or prob.shape[1:] != (16, 18):
        raise ValueError('Expected [pillars,16,18] and a class policy')
    k, pooled = CHOICES[mode]
    p = prob/prob.sum(-1, keepdim=True).clamp_min(1.e-8)
    occupied = p[:, :, :17]
    measure = occupied.mean(1) if pooled else occupied.amax(1)
    ids = measure.topk(k, dim=-1).indices
    idx = ids[:, None].expand(-1, 16, -1)
    chosen = occupied.gather(2, idx)
    ceiling = occupied.scatter(2, idx, 0.).amax(-1)
    return ClassCode(ids.byte(), chosen, p[:, :, 17].contiguous(), ceiling)


def intervals(code, indices):
    """Read stored fields only. Unavailable sources have exactly zero mass."""
    valid = indices >= 0
    i = indices.clamp_min(0)//16
    z = indices % 16
    ids = code.ids[i].long()
    values = code.values[i, z]*valid[:, None]
    free = code.free[i, z]*valid
    cap = code.ceiling[i, z]*valid
    omitted = (valid.to(free.dtype)-free-values.sum(1)).clamp_min(0)/(17-ids.size(1))
    lo = values.new_zeros((len(i), 17)).scatter(1, ids, values)
    hi = cap[:, None].expand(-1, 17).scatter(1, ids, values)
    estimate = omitted[:, None].expand(-1, 17).scatter(1, ids, values)
    return lo, hi, free, torch.cat((estimate, free[:, None]), 1)


def branch(lo, hi, weights, active, g, s):
    """Interval enclosure of (w0*a+w1*b) exp(g |a-b|+s (a-b))."""
    left = (lo[:, 0]-hi[:, 1])*active[:, None]
    right = (hi[:, 0]-lo[:, 1])*active[:, None]
    low, high = left.abs()*g+left*s, right.abs()*g+right*s
    kink = (left <= 0) & (right >= 0)
    minimum = torch.minimum(low, high)
    maximum = torch.maximum(low, high)
    minimum = torch.where(kink, minimum.clamp_max(0), minimum)
    maximum = torch.where(kink, maximum.clamp_min(0), maximum)
    return ((lo*weights[:, None]).sum(1)*minimum.exp(),
            (hi*weights[:, None]).sum(1)*maximum.exp())


def certify(head, k, lo, hi, free, active, eps=2.e-5):
    """Return a definite label or -1 for each position needing the original vote."""
    if (head.mode != 'flux' or head.occupancy.mode != 'dual' or eps < 0
            or lo.shape != hi.shape or lo.shape[1:] != (4, 17) or active.shape != lo.shape[:2]
            or free.shape != active.shape or active.dtype != torch.bool):
        raise ValueError('Expected fixed_flux intervals and valid sources')
    gate = head.occupancy
    w, b = gate.routes[k].softmax(0), gate.bias.exp()
    fl = (free*w).sum(1)*b[17]
    known_free = fl > ((hi*w[:, None]).sum(1)*b[:17]).amax(1)+eps
    known_occ = fl+eps < ((lo*w[:, None]).sum(1)*b[:17]).amax(1)
    route = head.routes[k].softmax(0)
    semantic = head.bias[:17].exp()
    g = head.agreement[k][:, head.groups[:17]]
    s = head.direction[k][:, head.groups[:17]]
    a, b = branch(lo[:, :2], hi[:, :2], route[:2], active[:, :2].all(1), g[0], s[0])
    u, v = branch(lo[:, 2:], hi[:, 2:], route[2:], active[:, 2:].all(1), g[1], s[1])
    best, cls = ((a+u)*semantic).max(1)
    runner = ((b+v)*semantic).scatter(1, cls[:, None], -1.).amax(1)
    certain = known_occ & (best > runner+eps)
    return torch.where(known_free, 17, torch.where(certain, cls, -1))
