"""Inputs and targets for the train-scene diagnostics. No neural training here.

A row is one 16x16 cell of one camera. Preserve all cells while extracting
predictors. Select the target support only after computing all predictors.
"""
from typing import NamedTuple

import numpy as np


# Conservative overlap. No sky/train claim for nuScenes. Unshared categories
# remain in the original 17-way classification and the residual group.
NU = ((3, 4, 10), (7,), (2, 6), (11,), (13,), (14,), (15,), (16,))
CITY = ((13, 14, 15), (11, 12), (17, 18), (0,), (1,), (9,), (2, 3, 4), (8,))
GROUPS = ('vehicle', 'person', 'two_wheel', 'road', 'sidewalk', 'terrain',
          'manmade', 'vegetation', 'remainder')
DYNAMIC = (2, 3, 4, 5, 6, 7, 9, 10)
SHIFTS = ('aligned', 'half_row', 'neighbor', 'h8', 'v8')
RIDGE = 1.e-4


def groups(p, table, residual=False):
    packed = np.stack([p[..., list(ids)].sum(-1) for ids in table], -1)
    if residual:
        rest = sorted(set(range(p.shape[-1])).difference(*table))
        packed = np.concatenate([packed, p[..., rest].sum(-1, keepdims=True)], -1)
    return packed


def variation(x, y):
    return .5*np.abs(x-y).sum(-1)


def confidence(p):
    order = np.partition(p, -2, axis=-1)
    return (order[:, -1], order[:, -1]-order[:, -2],
            -(p*np.log(np.maximum(p, 1.e-12))).sum(-1)/np.log(p.shape[-1]))


def neighbors(features):
    """Four within-camera neighbors, replicating the edge at an image boundary."""
    shape = features.shape
    x = features.reshape(-1, 16, 44, shape[-1])
    iy, ix = np.arange(16), np.arange(44)
    return tuple(z.reshape(shape) for z in (x[:, (iy-1).clip(0)], x[:, (iy+1).clip(max=15)],
                                             x[:, :, (ix-1).clip(0)], x[:, :, (ix+1).clip(max=43)]))


def cell_mean(p):
    return np.broadcast_to(p.reshape(-1, 44, p.shape[-1]).mean(1, keepdims=True),
                           (len(p)//44, 44, p.shape[-1])).reshape(p.shape)


def student(x):
    p = x['anchor']
    s = x['average']
    a, b = x['q'][:, 0], x['q'][:, 1]
    d = x['candidate'].astype(np.float32)
    mask = (d >= 0).astype(np.float32)
    m = x['mass']
    if (len(p) % 4224 or p.shape[1] != 17 or d.shape != (len(p), 2)
            or (m < 0).any() or (m[:, 1] > m[:, 0]).any()
            or ((d[:, 1] >= 0) & (np.abs(d[:, 0]-d[:, 1]) < 4)).any()
            or not np.allclose(p.sum(1), 1., rtol=0., atol=2.e-6)
            or not np.allclose(x['q'].sum(-1), mask, rtol=0., atol=2.e-6)):
        raise ValueError('Expected complete camera cells and pre-selected candidates')
    logp = np.log(np.maximum(p, 1.e-12))
    j = np.arange(len(p)) % 4224
    cam, row, col = j//704, (j//44)%16, j%44
    pos = col/21.5-1.
    location = (np.eye(6)[cam], np.eye(16)[row], pos, pos*pos)
    # Include the semantic neighborhood and depth discontinuities already
    # available to the student, not just its predicted class.
    pn = neighbors(p)
    near = (np.mean(pn, axis=0), *(variation(p, other) for other in pn))
    dn = neighbors(x['profile'][:, -1:])
    dz = tuple((v-x['profile'][:, -1:]) for v in dn)
    gap = (d[:, 1]-d[:, 0])*mask[:, 1]/88.
    rel = m[:, 1]/np.maximum(m.sum(1), 1.e-8)
    data = np.column_stack([np.ones(len(p)), p, (logp-logp.mean(1, keepdims=True))/10.,
                            p*p, np.sqrt(p), np.eye(17)[p.argmax(1)], cell_mean(p), *near,
                            s, a, b, *confidence(p), *confidence(s), *confidence(a), *confidence(b),
                            variation(a, b), variation(a, s), variation(b, s),
                            *location, mask, d.clip(0)/88., gap, np.abs(gap), m, rel,
                            x['band'], x['profile'], *dz, *(np.abs(v) for v in dz)])
    return data.astype(np.float32)


def quadrants(soft, mode):
    """TL, BL, TR, BR, sampled within a view. Every perturbation is fixed.

    Alternate directions by even/odd cell, keeping 8px and 16px tests within
    image bounds. Half-row wraps only inside its own camera row.
    """
    if (soft.ndim != 4 or soft.shape[1:] != (19, 32, 88)
            or len(soft) % 6 or mode not in SHIFTS):
        raise ValueError('Require six-camera 8x8 teacher distributions')
    y, x = np.arange(16), np.arange(44)
    sy, sx = 2*y, 2*x
    if mode == 'half_row':
        sx = (sx+44)%88
    if mode == 'neighbor':
        sx = 2*(x ^ 1)
    if mode == 'h8':
        sx += 1-2*(x%2)
    if mode == 'v8':
        sy += 1-2*(y%2)
    view = soft.transpose(0, 2, 3, 1)
    return np.stack([view[:, sy[:, None]+dy, sx[None, :]+dx].reshape(-1, 19)
                     for dx in (0, 1) for dy in (0, 1)], 1)


def descriptors(quad, q):
    """Aggregate class overlap, within-cell boundary and competition features."""
    raw = quad.mean(1)
    shared = groups(quad, CITY)
    pieces = [raw, *confidence(raw), shared.mean(1).sum(1)]
    boundary = np.stack([variation(quad[:, a], quad[:, b]) for a in range(4)
                         for b in range(a+1, 4)], -1)
    compatible = (shared[:, :, None, :]*q[:, None, :, :]).sum(-1)
    agreement = compatible.mean(1)
    competition = compatible[:, :, 2]-compatible[:, :, 3]
    compare = np.column_stack([agreement, compatible.max(1), competition.min(1),
                               competition.max(1), np.abs(competition).mean(1)])
    mean = np.column_stack(pieces)
    detail = np.column_stack([boundary, boundary.max(1), boundary.mean(1),
                              np.std(quad, axis=1).sum(-1)])
    return mean, compare, detail


def design(x, soft):
    """All controls are fitted again on their own perturbed training inputs."""
    # Preserve FP16 cache entries exactly but accumulate 19 probabilities
    # in FP32, matching the original teacher check and the capture path.
    soft = soft.astype(np.float32, copy=False)
    if (len(x['anchor']) != len(soft)*704 or not np.isfinite(soft).all()
            or (soft < 0).any() or not np.allclose(soft.sum(1), 1., atol=.002, rtol=0.)):
        raise ValueError('Invalid soft teacher')
    soft = soft/soft.sum(1, keepdims=True)
    q = groups(np.stack([x['anchor'], x['average'], x['q'][:, 0], x['q'][:, 1]], 1), NU)
    parts, arms = [], {}
    offset = 0
    def add(v):
        nonlocal offset
        parts.append(v.astype(np.float32, copy=False))
        begin = offset
        offset += v.shape[1]
        return np.arange(begin, offset)
    arms['student'] = add(student(x))
    for name in SHIFTS:
        quad = quadrants(soft, name)
        mean, compatibility, edges = descriptors(quad, q)
        if name == 'aligned':
            row = add(cell_mean(mean[:, :19]))
            arms['row'] = np.r_[arms['student'], row]
            coarse = add(groups(mean[:, :19], CITY, True))
            arms['groups'] = np.r_[arms['row'], coarse]
        t, c, e = add(mean), add(compatibility), add(edges)
        if name == 'aligned':
            arms['mean'] = np.r_[arms['row'], t]
            arms['compatible'] = np.r_[arms['row'], t, c]
        arms[name] = np.r_[arms['row'], t, c, e]
    result = np.column_stack(parts)
    if result.shape[1] != offset or not np.isfinite(result).all():
        raise ValueError('Invalid diagnostic design')
    return result, arms


class Task(NamedTuple):
    names: tuple
    take: np.ndarray
    target: np.ndarray


def observations(x, y):
    """Targets may select the analysis population but no design column."""
    label, depth = y['hc'].astype(np.int32), y['hd'].astype(np.int32)
    d = x['candidate'].astype(np.int32)
    land = y['land'].astype(np.int32)
    valid = label >= 0
    n = valid.sum(1)
    seen = n > 0
    have = d[:, 0] >= 0
    two = d[:, 1] >= 0
    denom = np.maximum(n, 1)
    mix = np.where(valid, label, 17).min(1) != label.max(1)
    gap = np.where(valid, depth, -1).max(1)-np.where(valid, depth, 88).min(1)
    counts = np.zeros((len(n), 17), np.float32)
    ids, k = np.where(valid)
    np.add.at(counts, (ids, label[ids, k]), 1.)
    proportions = counts/denom[:, None]
    # First visible quadrant endpoint in each pre-declared candidate band.
    distance = np.abs(depth[:, :, None]-d[:, None, :])
    exact, near = [((distance <= tol) & valid[:, :, None] & (d[:, None, :] >= 0)).sum(1)
                   for tol in (0, 1)]
    support = near.sum(1)
    if (support > n).any():
        raise ValueError('Overlapping distance bands')
    winner = x['q'][:, 0].argmax(1)
    place = have & (land[:, 0] >= 0)
    other = two & place & (land[:, 1] >= 0)
    answer = (land < 17) & (land >= 0)
    center = y['center_c'] >= 0
    offset = np.abs(y['center_d'].astype(np.int32)-d[:, 0])
    tasks = dict(
        labels=Task(('class17',), seen, proportions),
        surface=Task(('first_exact', 'first_near'), seen & have,
                     np.column_stack([exact[:, 0]/denom, near[:, 0]/denom])),
        center=Task(('center_near',), center & have, (offset[:, None] <= 1).astype(float)),
        boundary=Task(('class_edge', 'depth_edge'), n >= 2, np.column_stack([mix, gap >= 4]).astype(float)),
        landing=Task(('occupied', 'correct'), place, np.column_stack(
            [answer[:, 0], land[:, 0] == winner]).astype(float)),
        contest=Task(('rival_near',), two & (support > 0), near[:, 1:]/np.maximum(1, support[:, None])),
        contrast=Task(('rival_occupied',), other & (answer[:, 0] != answer[:, 1]), answer[:, 1:].astype(float)))
    # These groups are for reporting only. In particular, one observed
    # category does not imply one physical object or one surface.
    sets = dict(all=np.ones(len(n), bool), single=seen & ~mix, single4=(n == 4) & ~mix,
                mixed=seen & mix, dynamic=np.isin(label, DYNAMIC).any(1),
                pedestrian=(label == 7).any(1), vehicle=np.isin(label, NU[0]).any(1),
                road=(label == 11).any(1), bus=(label == 3).any(1), truck=(label == 10).any(1),
                no_quadrant=~seen)
    if 'same_vehicle' in y:
        selected = y['same_vehicle']
        if (selected & ~(sets['single4'] & sets['vehicle'])).any():
            raise ValueError('Vehicle instance support is inconsistent')
        sets.update(same_vehicle=selected, same_vehicle_depth=selected & (gap > 0))
    return tasks, sets
