"""Calibrate a single intercept per estimator without looking at test labels."""
import argparse
import csv
from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np
import torch


p = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name('probe_ground_parallax.py'))))
a, s, m, g, cam = p.a, p.s, p.m, p.g, p.cam
TEST = range(344000, 344064)
CONFIRM = range(345000, 345096)
OFFSETS = (0., .25, .5, .75, 1., 1.5, 2., 3., 4.)
METHODS = ('history', 'regular', 'single', 'exchange')


def observe(seed, d, q, layout, models):
    height = a.height(d, q)
    grid = m.grid(seed, height)
    stride = p.speed(seed)
    depth, pair = p.sequence(seed, layout, d, q, stride)
    rays = p.viewpoints(grid, stride)
    vis = cam.depth_support(depth, rays).max(0).values
    values = []
    for mode, nets in models.items():
        current = mode == 'single'
        maps = pair[:1].expand_as(pair) if current else pair
        coords = rays[:1].expand_as(rays) if current else rays
        values.append(p.estimate(nets, maps, coords, vis))
    values.append(vis.expand_as(values[0]))
    return torch.stack(values).reshape(len(values), len(p.SEEDS), s.NY, s.NX), height


def predict(record, method, offset, gain=4.):
    original = torch.from_numpy(record['labels'])
    if offset is None:
        return original.numpy()
    gap = torch.from_numpy(record['gap'])
    table = torch.from_numpy(record['evidence'])
    raw = table[:, METHODS.index(method)].T
    return cam.classify(original, gap, raw+offset*table[:, -1].T, gain).numpy()


def feasible(change, both):
    # Counts of newly assigned sidewalks minus lost sidewalks per GT group.
    if both and max(change[1], change[2]) > 0:
        return False
    return min(change[3]+change[5], change[4]+change[6], change[5], change[6]) >= 0


def tune(cal, method, both=False):
    """Select on pooled recall by layout and mean mIoU. No change is eligible."""
    best, choice = 0., (0., None)
    grid = ((g, j/4.) for g in (.5, 1., 2., 4., 8.) for j in range(17))
    for gain, offset in (grid if both else [(4., b) for b in OFFSETS]):
        gains = []
        for r in cal.values():
            new = predict(r, method, offset, gain)
            walk = (new == 13).astype(np.int8)-(r['labels'] == 13).astype(np.int8)
            change = np.bincount(r['group']+1, weights=walk.sum(0), minlength=7)
            if not feasible(change, both):
                break
            hist, _ = a.metrics(r, new)
            delta = s.metrics(hist.sum(1))['miou']-s.metrics(r['hist'].sum(1))['miou']
            if both and delta.mean() < 0:
                break
            gains.append(float(delta.mean()))
        if len(gains) == len(cal) and np.mean(gains) > best:
            best, choice = np.mean(gains), (gain, offset)
    return choice


def run(path, both=False):
    data = p.training()
    models = {mode: [p.fit(data, seed, mode) for seed in p.SEEDS] for mode in METHODS}
    del data
    nets = g.road.fit(m.dataset(m.TRAIN, 'train', 'baseline'))

    def gather(ids):
        def read(*args):
            return observe(*args, models)
        return {case: a.collect(nets, ids, case, observe=read) for case in a.CASES}

    cal = gather(a.CAL)
    choices = {mode: tune(cal, mode, both) for mode in METHODS}
    print('Calibration (gain, offset)', choices, flush=True)
    del cal
    test = gather(CONFIRM if both else TEST)
    with path.open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['mode', 'setting', 'gain', 'offset', 'case', 'metric', 'before', 'after', 'delta',
                         'low95', 'high95', 'seed0', 'seed1', 'seed2'])

        def score(name, tag, gain, value, reference=None):
            base = predict(test['bend'], name, value, gain)
            for case, rec in test.items():
                new = predict(rec, name, value, gain)
                for metric, row in a.comparison(test, case, base, new, reference=reference):
                    writer.writerow([name, tag, gain, 'off' if value is None else value, case,
                                     metric, *[f'{x:.5f}' for x in row]])

        for name, (gain, offset) in choices.items():
            score(name, 'raw', 4., 0.)
            score(name, 'joint' if both else 'protected', gain, offset)
            if both and name != 'history':
                reference = {case: predict(rec, name, offset, gain) for case, rec in test.items()}
                score('history', 'vs_'+name, *choices['history'], reference=reference)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('output', type=Path)
    ap.add_argument('--both', action='store_true', help='Constrain both classes on calibration, new test scenes')
    args = ap.parse_args()
    torch.set_num_threads(1)
    run(args.output, args.both)
