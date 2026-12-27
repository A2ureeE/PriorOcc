"""Stratify retained-site accuracy and mass without fitting or changing any student."""
import numpy as np

from tools.eval import check_v161 as audit, surface_mass_v170 as accounting


TYPES = ('single_class', 'mixed_same_depth', 'paired_ray', 'all')
SHOW = (2, 3, 4, 6, 7, 8, 10, 11, 13, 17)


def buckets(x):
    return (('mass_x88', ('[1,2)', '[2,4)', '[4,+inf)'),
             np.searchsorted((2., 4.), x['hmass'].astype(np.float64)*88., side='right')),
            ('depth_rank', ('first', 'other'), (x['hdepth'] != x['hd']).astype(np.int8)),
            ('depth_m', ('[1,10)', '[10,20)', '[20,30)', '[30,45)'),
             np.searchsorted((10., 20., 30.), 1.25+.5*x['hd'], side='right')))


def endpoints(x):
    """Map every eligible pair endpoint to its first-hit score.

    A repeated pixel-depth-class hit can have multiple quadrant occurrences,
    all with the same score. For this analysis each pair contributes twice.
    """
    def key(frame, p, d, c):
        return ((frame.astype(np.int64)*4224+p)*88+d)*17+c
    hit = key(x['hf'], x['hp'], x['hd'], x['hc'])
    order = np.argsort(hit)
    target = hit[order]

    def side(depth, label):
        desired = key(x['pfm'], x['pp'], x[depth], x[label])
        loc = np.searchsorted(target, desired)
        if np.any(loc >= len(order)) or np.any(target[loc] != desired):
            raise ValueError('No identical quadrant endpoint')
        return order[loc]

    a, b = side('pn', 'pc'), side('pf', 'py')
    if not np.array_equal(x['hlive'][a] & x['hlive'][b], x['plive']):
        raise ValueError('Different pair and hit support')
    a, b = a[x['plive']], b[x['plive']]
    return np.r_[a, b], np.r_[b, a]


def pack(x, pick):
    c = x['hc'][pick]
    p = x['hmass'][pick].astype(np.float64)
    raw = x['hraw'][pick].astype(np.float64)
    avg = x['havg'][pick].astype(np.float64)
    if np.any((raw <= 0) | (avg <= 0) | (p*88 < 1.-1.e-5)):
        raise ValueError('Expected retained, positive truth-site probabilities')
    result = dict(depth_prob=p, raw_hit=x['hraw_label'][pick] == c,
                  avg_hit=x['havg_label'][pick] == c, raw_prob=raw, avg_prob=avg,
                  raw_mass=p*raw, avg_mass=p*avg, delta=p*(raw-avg),
                  bits=np.log2(raw/avg))
    return c, result


def reduce(mode, seed, classes, types, axis, labels, group, scores):
    if (np.any(group < 0) or np.any(group >= len(labels)) or np.any(classes >= 17)
            or np.any(types < 0) or np.any(types >= 3)):
        raise ValueError('Unexpected class, layout or bucket')
    k = len(labels)
    code = (types.astype(np.int64)*17+classes)*k+group

    def pooled(weights):
        x = np.bincount(code, weights=weights, minlength=3*17*k).reshape(3, 17, k)
        for d in range(2):
            x = np.concatenate((x, x.sum(d, keepdims=True)), axis=d)
        return x

    n = pooled(None)
    total = n.sum(-1)
    arrays = {key: pooled(values) for key, values in scores.items()}
    for i, j, b in np.argwhere(n > 0):
        if j not in SHOW or (axis.startswith('pair_') and i != 2):
            continue
        count = int(n[i, j, b])
        fields = {key: float(v[i, j, b])*(1. if key.endswith('bits') else 100.)/count
                  for key, v in arrays.items()}
        yield dict(mode=mode, seed=seed, scope=TYPES[i], label=(*audit.LABELS, 'all')[j],
                   axis=axis, bucket=labels[b], n=count, share=100.*count/total[i, j], **fields)


def rows(x, mode, seed):
    layout = accounting.strata(x['hf'], x['hp'], x['hc'], x['pfm'], x['pp'])
    live = x['hlive']
    c, values = pack(x, live)
    for axis, names, group in buckets(x):
        yield from reduce(mode, seed, c, layout[live], axis, names, group[live], values)
    del c, values
    ab, ba = endpoints(x)
    if len(ab):
        c, values = pack(x, ab)
        first = x['hmass'][ab]
        second = x['hmass'][ba]
        yield from reduce(mode, seed, c, layout[ab], 'pair_mass_rank', ('higher', 'lower', 'tie'),
                          np.where(first == second, 2, first < second), values)
        gap = np.abs(x['hd'][ab].astype(np.int16)-x['hd'][ba])*.5
        yield from reduce(mode, seed, c, layout[ab], 'pair_gap_m', ('(0,1]', '(1,4]', '(4,+inf)'),
                          np.searchsorted((1., 4.), gap, side='left'), values)


def means(rows):
    group = ('mode', 'scope', 'label', 'axis', 'bucket')
    pairs = {}
    for r in rows:
        key = tuple(r[k] for k in group)
        if r['seed'] in pairs.setdefault(key, {}):
            raise ValueError('Duplicate seed')
        pairs[key][r['seed']] = r
    for studies in pairs.values():
        if set(studies) != {0, 1}:
            continue
        x, y = studies[0], studies[1]
        result = dict(x, seed='mean')
        for k in x:
            if k not in group and k != 'seed':
                result[k] = .5*(x[k]+y[k])
        yield result
