"""Compare grounded class contrast, spatial extent and semantic pairing before 3D decoding."""
import argparse
import csv
from pathlib import Path
import random
import runpy
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

probe = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name('probe_class_ownership.py'))))
g, s, r = probe.g, probe.s, probe.r
SPAN = SimpleNamespace(
    train=range(300000, 300048), test=range(301000, 301064), layout='bend', prefix='span',
    cases=probe.CASES,
    modes=('ordered', 'directional', 'surface', 'blind', 'contrast', 'unpaired'),
    pairs=(('ordered', 'directional'), ('directional', 'surface'), ('directional', 'blind'),
           ('directional', 'contrast'), ('ordered', 'contrast'), ('blind', 'surface'),
           ('surface', 'contrast'), ('unpaired', 'contrast')))
LINE = SimpleNamespace(
    train=range(304000, 304048), test=range(305000, 305064), layout='train', prefix='line',
    cases=(*probe.CASES, 'transverse'),
    modes=('ordered', 'directional', 'along', 'square', 'unpaired', 'blind'),
    pairs=(('ordered', 'along'), ('directional', 'along'), ('directional', 'square'),
           ('square', 'along'), ('unpaired', 'along'), ('blind', 'along')))

SUPPORT = SimpleNamespace(
    train=range(308000, 308048), test=range(309000, 309064), layout='train', prefix='support',
    cases=LINE.cases,
    modes=('ordered', 'directional', 'along', 'local', 'supported', 'unpaired'),
    pairs=(('ordered', 'supported'), ('directional', 'supported'), ('along', 'supported'),
           ('local', 'supported'), ('unpaired', 'supported'), ('directional', 'along')))


def varied(seed, x, y):
    """Training only. Vary the shape, width and angle of the divided road."""
    if seed % 3 == 0:
        return g.bend(seed, x, y)
    rng = random.Random(seed+67081)
    if seed % 3 == 1:
        split = (rng.uniform(-2, 2)+rng.uniform(-.16, .16)*y+
                 rng.uniform(.2, 1.7)*torch.sin(y/rng.uniform(4., 13.)))
        return g.bend(seed, x, y) & ((x-split).abs() >= rng.uniform(.4, 1.4))
    cross = (y-rng.uniform(10., 35.)-x*rng.uniform(-.5, .5)).abs()
    return g.bend(seed, x, y) | (cross < rng.uniform(2., 4.))


def transverse(seed, x, y):
    """An unobserved transverse interruption of the same 1.6 m width."""
    pos = random.Random(seed+9187).uniform(12., 32.)
    return g.bend(seed, x, y) & ((y-pos-.18*x).abs() >= .8)


def read(x, side, mode, study):
    """Keep the physical hits, other classes and signed side evidence unchanged."""
    if mode not in study.modes:
        raise ValueError(mode)
    hit = r.class_surface(x)
    if mode not in probe.MODES:
        ground = hit[:, 11:15]
        if study is SPAN:
            smooth = F.avg_pool2d(ground, (1, 17), 1, (0, 8), count_include_pad=False)
            smooth = F.avg_pool2d(smooth, (17, 1), 1, (8, 0), count_include_pad=False)
            if mode in ('contrast', 'unpaired'):
                smooth = smooth - smooth.mean(1, keepdim=True)
        else:
            # Simulator tensor is [B, class, forward, lateral].
            smooth = F.avg_pool2d(ground, (17, 1), 1, (8, 0), count_include_pad=False)
            if mode == 'square':
                smooth = F.avg_pool2d(smooth, (1, 17), 1, (0, 8), count_include_pad=False)
        if study is SUPPORT and mode in ('supported', 'unpaired', 'local'):
            # A zero local hit must remain zero even when the road occupies
            # the rest of the column. The control sees no neighbouring cells.
            context = ground if mode == 'local' else smooth
            smooth = context*ground/(ground.sum(1, keepdim=True)+1e-6)
        if mode == 'blind':
            smooth = smooth.mean(1, keepdim=True)
        hit = torch.cat((hit[:, :11], ground+smooth, hit[:, 15:]), 1)
    return torch.cat((hit+side, hit-side), 1)


def dataset(ids, case, mode, study):
    rule = mode if mode in probe.MODES else 'directional'
    if mode == 'unpaired':
        rule = 'independent'
    return s.prepare(ids, 'subcell-balanced-lean', 'yaw' if case == 'yaw' else 'clean',
                     perturbed=True, dense=True, volume=True,
                     layout=dict(junction=g.junction, median=g.median, train=varied,
                                 transverse=transverse).get(case, g.bend),
                     split_override=lambda _, p, q: probe.split(p, q, rule),
                     surface_reader=lambda x, side: read(x, side, mode, study),
                     input_transform=lambda p, q: g.bench.corrupt(p, q, case))


def run(folder, mode, study):
    train = dataset(study.train, study.layout, mode, study)
    nets = g.road.fit(train)
    del train
    result = dict(train=np.array(study.train), test=np.array(study.test))
    for case in study.cases:
        data = dataset(study.test, case, mode, study)
        group_case = 'median' if case == 'transverse' else case
        groups = g.groups(study.test, data, group_case) if group_case in ('bend', 'junction', 'median') else None
        rows, counts = zip(*(probe.score(net, data, groups) for net in nets))
        h = np.stack(rows)
        result[case] = h
        if groups is not None:
            result[case+'_counts'] = np.stack(counts)
        m = s.metrics(h.sum(1))
        print(mode, case, *(f'{k}={m[k].mean():.3f}' for k in
              ('miou', 'road', 'sidewalk', 'pedestrian', 'geometry', 'ped_precision', 'ped_recall')),
              flush=True)
        del data
    np.savez_compressed(folder/f'{study.prefix}_{mode}.npz', **result)


def summarize(folder, output, study):
    results = {}
    for name in study.modes:
        with np.load(folder/f'{study.prefix}_{name}.npz', allow_pickle=False) as data:
            if not np.array_equal(data['train'], study.train) or not np.array_equal(data['test'], study.test):
                raise ValueError('Incompatible split')
            results[name] = dict(data)
    with output.open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['case', 'from', 'to', 'metric', 'before', 'after', 'delta',
                         'low95', 'high95', 'seed0', 'seed1', 'seed2'])
        for case in study.cases:
            for before, after in study.pairs:
                a, b = results[before], results[after]
                stats = s.paired_metrics(a[case], b[case])
                groups = []
                if case+'_counts' in a:
                    groups = ['visible_road', 'hidden_road', 'visible_walk', 'hidden_walk']
                    if case in ('median', 'transverse'):
                        groups += ['visible_strip', 'hidden_strip']
                    for i, key in enumerate(groups):
                        stats[key] = g.bench.paired_rate(a[case+'_counts'][:, :, i],
                                                         b[case+'_counts'][:, :, i])
                for name in ('miou', *s.NAMES, 'ped_precision', 'ped_recall', 'geometry',
                             'missed', 'false_fill', 'wrong_class', 'ped_to_free', 'ped_from_free',
                             'ped_tp', 'ped_fp', 'ped_fn', *groups):
                    row = stats[name]
                    interval = row['interval'] if row['interval'] is not None else ['', '']
                    values = [row['before'], row['after'], row['delta'], *interval, *row['seeds']]
                    writer.writerow([case, before, after, name,
                                     *['' if x == '' else f'{x:.5f}' for x in values]])


if __name__ == '__main__':
    torch.set_num_threads(1)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('folder', type=Path)
    ap.add_argument('modes', nargs='*')
    ap.add_argument('--summary', type=Path)
    study_flags = ap.add_mutually_exclusive_group()
    study_flags.add_argument('--line', action='store_true', help='Mixed layouts and a transverse strip')
    study_flags.add_argument('--support', action='store_true', help='Local support on a new split')
    args = ap.parse_args()
    study = SUPPORT if args.support else LINE if args.line else SPAN
    args.folder.mkdir(parents=True, exist_ok=True)
    if set(args.modes) - set(study.modes):
        ap.error('Unknown mode')
    if args.modes or not args.summary:
        for name in args.modes or study.modes:
            run(args.folder, name, study)
    if args.summary:
        summarize(args.folder, args.summary, study)
