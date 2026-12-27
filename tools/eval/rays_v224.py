"""Allocation controls on v211 rays. Target labels enter scoring only."""
from typing import NamedTuple

import numpy as np
import torch

from tools.eval import donor_v224 as d, ownership_v221 as role, space_v211 as space

N = 6*16*44
D = 88
DONORS = ('ego', 'rigid', 'dual_rigid')
VARIANTS = ('raw', 'aligned', 'neighbor', 'near_first', 'reverse', 'independent')
F = np.zeros(256, bool)
F[list(d.MOVABLE)] = True
assert d.MOVABLE == role.MOVABLE


class Rays(NamedTuple):
    slot: np.ndarray
    active: torch.Tensor
    weights: torch.Tensor


def build(k, pose, feature, weight, bias):
    """Frozen encoder's own first 88 logits. No occupancy predictor."""
    xyz = space.frustum(torch.from_numpy(k[None]), torch.from_numpy(pose[None]))
    flat = xyz.permute(0, 2, 3, 1, 4).reshape(N, D, 3)
    q = (flat-flat.new_tensor([-40., -40., -1.]))/flat.new_tensor([.4, .4, 6.4])
    a, b, c = q.long().unbind(-1)
    active = (a >= 0) & (a < 200) & (b >= 0) & (b < 200) & (c == 0)
    # A strict 16-level target lattice. Out-of-range retained sites get
    # a neutral score, never a fabricated semantic label.
    a, b, c = ((flat-flat.new_tensor([-40., -40., -1.]))/.4).floor().long().unbind(-1)
    valid = (a >= 0) & (a < 200) & (b >= 0) & (b < 200) & (c >= 0) & (c < 16)
    s = ((a*200+b)*16+c).masked_fill(~valid | ~active, d.SIZE)
    logits = torch.nn.functional.conv2d(feature, weight, bias)
    depth = role.flatten(logits[:, :D].softmax(1))
    if depth.shape != (N, D) or not depth.isfinite().all():
        raise ValueError('Unexpected camera depth distribution')
    return Rays(s.numpy(), active, depth)


def adjacent(score):
    """Exchange adjacent 16-pixel image cells within each row and camera."""
    return score.view(6, 16, 22, 2, D).flip(3).reshape(N, D)


def same_budget(deltas):
    """Satisfy all individual capacities by scaling *down*, per ray."""
    budget = torch.stack([x.abs().sum(-1, keepdim=True) for x in deltas])
    least = budget.amin(0)
    matched = [x*(least/torch.where(b > 0, b, torch.ones_like(b))) for x, b in zip(deltas, budget)]
    err = max(float((x.abs().sum(-1, keepdim=True)-least).abs().max()) for x in matched)
    return matched, err


def allocate(rays, fields):
    """Use neutral class shares, with no information from the scored frame."""
    slot, active, depth = rays
    # Equal mass in each role. Each class within a role also has the same
    # strictly positive probability. Values do not depend on GT frequency.
    logits = torch.from_numpy(np.log(np.where(F[:17], 1./16., 1./18.))).float().expand(N, 17)
    def plan(u):
        return role.assign(depth, active, u, logits, mode='symmetric')
    monotone = plan(torch.linspace(1., 0., D).expand(N, D))
    mass, share = monotone.mass, monotone.share
    if (share-.5).abs().max() > 2.e-7:
        raise ValueError('Foreground marginal changed')
    result, checks = {}, {}
    for mode in DONORS:
        code = np.append(fields[mode], np.uint8(d.UNKNOWN))[slot]
        score = torch.from_numpy(np.where(code < 17, F[code], .5).astype(np.float32))
        direct, shifted = plan(score), plan(adjacent(score))
        matched, err = same_budget((direct.delta, shifted.delta, monotone.delta))
        a, b, c = matched
        changes = dict(raw=direct.delta, aligned=a, neighbor=b, near_first=c,
                       reverse=-a, independent=torch.zeros_like(a))
        # delta is foreground mass moved, with its negative moved from
        # background. The class total for each of the 17 classes follows
        # from multiplying by the ray-constant conditional within a group.
        residual = max(float(x.sum(-1).abs().max()) for x in changes.values())
        bound = max(float((x.abs()-.5*mass).max()) for x in changes.values())
        if max(err, residual, bound) > 1.e-6 or not all(x.isfinite().all() for x in changes.values()):
            raise ValueError('Unequal movement budget or changed margins')
        result[mode] = {name: delta.numpy() for name, delta in changes.items()}
        checks[mode] = dict(budget=err, margin=residual, negative=bound,
                            raw=float(.5*direct.delta.abs().sum()), equal=float(.5*a.abs().sum()))
    return mass.numpy(), result, checks


def labels(raw, visible, slot, low, known, entered):
    """Find the nearest nonempty hit and the next visible opposite role.

    Do not jump over an invisible nearer occupied hit to invent a visible
    first surface. Visibility is the dataset's six-view union, not a
    guarantee of visibility from the camera casting this particular ray.
    """
    padded = np.append(raw, np.uint8(d.UNKNOWN))
    mask = np.append(visible, False)
    code = padded[slot]
    occ, valid = code < 17, mask[slot]
    first = occ.argmax(1)
    i = np.arange(len(first))
    near = code[i, first]
    good = (near < 17) & valid[i, first]
    later = occ & valid & (F[code] != F[near, None]) & (np.arange(D) > first[:, None])
    good &= later.any(1)
    a = i[good]
    j, k = first[a], later[a].argmax(1)
    n, m = code[a, j], code[a, k]
    # Normalize order to foreground then background for scoring.
    fg = np.where(F[n], j, k)
    bg = np.where(F[n], k, j)
    front, back = code[a, fg], code[a, bg]
    if not (F[front] & ~F[back] & (back < 17)).all():
        raise ValueError('Mislabeled ordered pair')
    mobile_first = F[n]
    car = (n == 4)
    floor = (m >= 11) & (m <= 14)
    ix = slot[a, j]
    lower = car & low[ix]
    farther = k-j >= 4
    groups = dict(mobile_first=mobile_first, background_first=~mobile_first,
                  noncar=mobile_first & ~car, car=car, car_ground=car & floor,
                  car_other=car & ~floor, low=lower, low_known=lower & known[ix],
                  low_other=lower & ~known[ix], higher=car & ~lower, entered=car & entered[ix],
                  near=car & ~farther, mid=car & farther & (k-j < 10), far=car & (k-j >= 10),
                  low_ge2=lower & farther, low_ge5=lower & (k-j >= 10),
                  low_ge2_ground=lower & farther & floor, low_ge2_other=lower & farther & ~floor)
    return a, fg, bg, groups


def score(mass, result, pairs):
    """Absolute support includes neutral and unobserved donors."""
    row, fg, bg, groups = pairs
    x, y = mass[row, fg], mass[row, bg]
    if (x <= 0).any() or (y <= 0).any():
        raise ValueError('Degenerate depth mass at a scored site')
    bottleneck = np.minimum(x, y)
    names = [k for k in groups if groups[k].any()]
    if not names:
        return
    masks = np.stack([groups[k] for k in names]).astype(np.float64)
    fields = ('n', 'win', 'eligible', 'foreground', 'background', 'brier', 'mobile_delta',
              'static_delta', 'mass_mobile', 'mass_static', 'min_mass', 'weighted_margin', 'shift')
    for mode, arms in result.items():
        for arm, delta in arms.items():
            da, db = delta[row, fg], delta[row, bg]
            positive = .5+da/x
            negative = .5+db/y
            delta_probability = positive-negative
            win = (delta_probability > 1.e-6)+.5*(np.abs(delta_probability) <= 1.e-6)
            brier = .5*((1.-positive)**2+negative**2)
            shift = .5*np.abs(delta[row]).sum(1)
            data = np.stack([np.ones_like(x), win, shift > 1.e-7, positive, negative, brier,
                             da, -db, x, y, bottleneck, bottleneck*delta_probability, shift], 1)
            if not np.isfinite(data).all():
                raise ValueError('Invalid conditional probabilities')
            for name, counters in zip(names, masks@data):
                yield dict(donor=mode, control=arm, group=name, **dict(zip(fields, counters)))
