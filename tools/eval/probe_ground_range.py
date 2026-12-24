"""Can we remove repeated depth weighting without losing geometric alignment?"""
import argparse
import csv
from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F


a = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name('probe_ground_margin.py'))))
m, g = a.m, a.g
TEST = range(329000, 329064)
MODES = ('native', 'local', 'mean', 'uniform', 'native_mean', 'low', 'high', 'offset', 'blank')


def support(p, q, grid):
    """Purely coarse observations. No teacher, fitted row predictor or image labels."""
    pair = F.grid_sample(q[:, 11:15:2], grid[..., :2], align_corners=False)
    mass = F.grid_sample(p[:, None], grid[:, None], align_corners=False)[:, 0]
    inside = (grid.abs() <= 1).all(-1)[:, None]
    average = (mass*inside).sum((-2, -1), True)/inside.sum((-2, -1), True).clamp_min(1)
    # Interpolate the same undivided signed prediction at 4 vertical sites.
    signed = (q[:, 13:14]-q[:, 11:12]).repeat_interleave(4, dim=2)
    value = F.grid_sample(signed, grid[..., :2], align_corners=False)
    weighted = .5*torch.cat((1-value, 1+value), 1)*pair.sum(1, True)
    return pair, mass, inside*average, weighted


def observe(seed, p, q, layout=None):
    height = a.height(p, q)
    grid = m.grid(seed, height)
    pair, mass, mean, weighted = support(p, q, grid)
    inside = (grid.abs() <= 1).all(-1)[:, None]
    def changed(site):
        _, _, avg, votes = support(p, q, site)
        return votes*avg
    shifted = grid.clone()
    shifted[..., 0] += 2./q.shape[-1]
    coarse = [pair*mass, weighted*mass, weighted*mean, weighted*inside/p.shape[1],
              pair*mean, changed(m.grid(seed, height-.1)), changed(m.grid(seed, height+.1)),
              changed(shifted), weighted.mean((-2, -1), True)*mean]
    return torch.cat(coarse), height


BOUND_MODES = ('native', 'bounded', 'soft', 'single', 'twice', 'offset', 'reversed', 'inverted')


def floor_margin(pair, parts=4):
    """Worst signed advantage for one class in any equal-area part of a patch.

    If a fraction q of a patch is assigned to a class, one part of size 1/k
    has fraction >= 1-k*(1-q). Count only the advantage guaranteed above 1/2.
    For learned, blurred scores this is a sensitivity test, not a certificate.
    """
    if parts < 1:
        raise ValueError('Expected positive part count')
    return (1.-2.*parts*(1.-pair)).relu()


def observe_bounds(seed, p, q, layout=None):
    h = a.height(p, q)
    grid = m.grid(seed, h)
    def sample(z, site=grid):
        return F.grid_sample(z, site[..., :2], align_corners=False)
    pair = q[:, 11:15:2]
    shifted = grid.clone()
    shifted[..., 1] += 2./q.shape[-2]
    cert = floor_margin(pair)
    # Each treatment has the same fixed scale, no calibration on the test split.
    variants = [sample(pair), sample(cert), floor_margin(sample(pair)),
                sample(floor_margin(pair, 1)), sample(floor_margin(pair, 2)),
                sample(cert, shifted), sample(cert).flip(1), sample(floor_margin(1-pair.flip(1)))]
    return torch.cat(variants)/p.shape[1], h


def report(output, bounds=False):
    ids, read, modes = (range(330000, 330064), observe_bounds, BOUND_MODES) if bounds else (TEST, observe, MODES)
    reference, candidate = ('native', 'bounded') if bounds else ('local', 'mean')
    nets = g.road.fit(m.dataset(m.TRAIN, 'train', 'baseline'))
    test = {}
    for case in a.CASES:
        test[case] = a.collect(nets, ids, case, observe=read)
        print(case, flush=True)
    with output.open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['mode', 'case', 'from', 'metric', 'before', 'after', 'delta',
                    'low95', 'high95', 'seed0', 'seed1', 'seed2'])
        def predictions(name):
            return {c: a.labels(data, name, (4., 4.), modes) for c, data in test.items()}
        local = predictions(reference)
        for name in modes:
            labels = predictions(name)
            for case in a.CASES:
                for tag, vals in a.comparison(test, case, labels['bend'], labels[case]):
                    w.writerow([name, case, 'original', tag, *[f'{x:.5f}' for x in vals]])
                if name != candidate:
                    continue
                delta = a.s.paired_metrics(a.metrics(test[case], local[case])[0],
                                           a.metrics(test[case], labels[case])[0])
                fields = ['miou', 'road', 'sidewalk']
                if case in m.pair.CASES:
                    def matched(x):
                        return a.matched(test['bend'], test[case], x['bend'], x[case])
                    for i, field in enumerate(('visible_both', 'hidden_both')):
                        delta[field] = g.bench.paired_rate(matched(local)[:, :, i], matched(labels)[:, :, i])
                        fields.append(field)
                for field in fields:
                    r = delta[field]
                    vals = [r['before'], r['after'], r['delta'], *r['interval'], *r['seeds']]
                    w.writerow([name, case, reference, field, *[f'{x:.5f}' for x in vals]])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('output', type=Path)
    ap.add_argument('--bounds', action='store_true')
    args = ap.parse_args()
    torch.set_num_threads(1)
    report(args.output, args.bounds)
