"""Account for changes in retained correct-class mass at observed first-hit targets.

This is an input-side score in percentage points, not an IoU decomposition.
The optional counterfactual replaces the conditional with the retained depth
average of the very same student, without moving any depth or class marginal.
"""
from collections import defaultdict
from typing import NamedTuple

import numpy as np

from tools.eval import check_v161 as audit, summarize_v166 as cross


class Evidence(NamedTuple):
    live: np.ndarray
    mass: np.ndarray
    prior: np.ndarray
    average: np.ndarray
    delivered: np.ndarray


def strata(frame, pixel, label, pair_frame, pair_pixel):
    """0 = one visible class, 1 = multiple classes at one depth, 2 = pair."""
    ray = frame.astype(np.int64)*4224+pixel
    pair = pair_frame.astype(np.int64)*4224+pair_pixel
    count = ray.max()+1
    if len(pair) and pair.max() >= count:
        raise ValueError('Pair outside annotated cells')
    smallest = np.full(count, 17, np.uint8)
    np.minimum.at(smallest, ray, label)
    category = np.zeros(count, np.int8)
    category[ray[smallest[ray] != label]] = 1
    if not np.all(category[pair] == 1):
        raise ValueError('Expected mixed categories on an inter-class pair')
    category[pair] = 2
    return category[ray]


def components(a, b):
    """Symmetric common-support identity plus the two support changes.

    Q, M and S are respectively the delivered semantic probability, the raw
    depth mass and the retained semantic marginal at the target. On common
    support, d(M*Q) equals avg(Q)*dM + avg(M)*dS + avg(M)*d(Q-S).
    """
    ok = a.live & b.live
    left = a.live & ~b.live
    right = b.live & ~a.live
    if (not all(x.shape == ok.shape for x in (*a, *b)) or ok.ndim != 1 or ok.dtype != bool
            or any(np.any((x < 0) | (x > 1.000002) | ~np.isfinite(x)) for x in (*a[1:], *b[1:]))):
        raise ValueError('Invalid target probabilities')
    x, y = a.mass*a.delivered, b.mass*b.delivered
    pos, neg = x*left, -y*right
    total_a, total_b = x*a.live, y*b.live
    w = .5*ok*(a.mass+b.mass)
    depth = .5*ok*(a.mass-b.mass)*(a.delivered+b.delivered)
    prior = w*(a.prior-b.prior)
    marginal = w*(a.average-b.average)
    assign = w*((a.delivered-a.average)-(b.delivered-b.average))
    delta = total_a-total_b
    err = delta-(pos+neg+depth+marginal+assign)
    if not np.isfinite(err).all() or np.max(np.abs(err)) > 2.e-14:
        raise ValueError('Mass accounting mismatch')
    return dict(common=ok, only_a=left, only_b=right, none=~(a.live | b.live),
                score_a=total_a, score_b=total_b, delta=delta,
                support_gain=pos, support_loss=neg, support=pos+neg,
                depth=depth, marginal=marginal, assignment=assign,
                anchor=prior, rest_of_marginal=marginal-prior)


def read(path, key):
    with np.load(path, allow_pickle=False) as z:
        q = z['havg'].astype(np.float64)
        actual = q if key == 'avg' else z['hraw'].astype(np.float64)
        return Evidence(z['hlive'], z['hmass'].astype(np.float64),
                        z['hprior'].astype(np.float64), q, actual)


def groups(path):
    with np.load(path, allow_pickle=False) as z:
        frame, pixel, c = z['hf'], z['hp'], z['hc']
        layout = strata(frame, pixel, c, z['pfm'], z['pp'])
    region = np.full(int(frame.max())+1, -1, dtype=np.int32)
    for i, span in enumerate(audit.CASES.values()):
        region[list(span)] = i
    if np.any(region[frame] < 0) or np.any(c >= 17):
        raise ValueError('Unexpected site in development set')
    return (region[frame]*17+c)*3+layout


def pooled(group, values):
    """Compute independently pooled values before producing any contrasts."""
    n = len(audit.SCENES)
    x = np.bincount(group, weights=values, minlength=n*17*3).reshape(n, 17, 3)
    for dim in range(3):
        x = np.concatenate((x, x.sum(dim, keepdims=True)), axis=dim)
    return x


def aggregate(group, a, b):
    values = components(a, b)
    count = pooled(group, None)
    table = {k: pooled(group, v) for k, v in values.items()}
    if not np.array_equal(count, sum(table[k] for k in ('common', 'only_a', 'only_b', 'none'))):
        raise ValueError('Support partition mismatch')
    for k, v in table.items():
        if values[k].dtype != bool:
            table[k] = 100.*v/np.maximum(count, 1)
    return dict(n=count, **table)


def report(name, seed, stats):
    layouts = ('single_class', 'mixed_same_depth', 'paired_ray', 'all')
    for scene, label, layer in np.argwhere(stats['n'] > 0):
        if scene != 4 and label != 17 and (label not in (2, 3, 4, 7, 10) or layer != 3):
            continue
        entry = {k: float(v[scene, label, layer]) for k, v in stats.items()}
        if (abs(entry['delta']-sum(entry[k] for k in ('support', 'depth', 'marginal', 'assignment'))) > 1.e-10
                or abs(entry['marginal']-entry['anchor']-entry['rest_of_marginal']) > 1.e-10):
            raise ValueError('Pooled score accounting mismatch')
        yield dict(name=name, seed=seed, scene=(*audit.SCENES, 'all')[scene],
                   label=(*audit.LABELS, 'all')[label], scope=layouts[layer], **entry)


def study(files, flat, full):
    """Do not mix seed observations. Each seed has its own retained support."""
    bank = defaultdict(list)
    for seed in audit.SEEDS:
        group = groups(files['reflect', seed])
        for name in ('before', *(cross.ARMS if full else cross.ARMS[:1])):
            x = read(files[name, seed], 'raw')
            y = x._replace(delivered=x.average)
            bank[name+'_latent_minus_avg'].append(aggregate(group, x, y))
            del x, y
        comparisons = {'reflect_minus_before': ('reflect', 'before')}
        if full:
            comparisons.update({k: (cross.ARMS[to], cross.ARMS[base])
                                for k, (base, to) in cross.DIRECT.items()})
        for name, (candidate, reference) in comparisons.items():
            x = read(files[candidate, seed], 'avg' if candidate in flat else 'raw')
            y = read(files[reference, seed], 'avg' if reference in flat else 'raw')
            bank[name].append(aggregate(group, x, y))
            del x, y
    for name, (a, b) in bank.items():
        if not np.array_equal(a['n'], b['n']):
            raise ValueError('Annotation counts changed across seeds')
        yield from report(name, 0, a)
        yield from report(name, 1, b)
        yield from report(name, 'mean', {k: .5*(a[k]+b[k]) for k in a})
