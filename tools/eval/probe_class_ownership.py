"""Do semantic/depth correspondences help at identical XYZ locations?

All variants share the same noisy low-resolution distributions, calibrated
rays and angular placement. No extra pixel observations or 3D labels are
available to the assignment rules.
"""
import argparse
import csv
from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np
import torch

g = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name('probe_ground_context.py'))))
s, r = g.s, g.r
TRAIN, TEST = range(288000, 288048), range(289000, 289064)
CASES = ('bend', 'junction', 'median', 'yaw', 'weak', 'missing')
MODES = ('independent', 'ordered', 'directional')


def split(p, q, mode):
    if mode not in (*MODES, 'reverse'):
        raise ValueError(mode)
    sign = {'reverse': -1., 'independent': 0.}.get(mode, 1.)
    return r.ownership_split(p, q, 'ordered' if mode == 'ordered' else 'directional', sign)


def dataset(ids, case, mode):
    return s.prepare(ids, 'subcell-balanced-lean', 'yaw' if case == 'yaw' else 'clean',
                     perturbed=True, dense=True, volume=True,
                     layout=dict(junction=g.junction, median=g.median).get(case, g.bend),
                     split_override=lambda _, p, q: split(p, q, mode),
                     input_transform=lambda p, q: g.bench.corrupt(p, q, case))


@torch.no_grad()
def score(net, data, groups):
    labels = torch.cat([net(data, rows).argmax(1)
                        for rows in torch.arange(len(data.col)).split(16384)])
    return g.histograms(data, labels, len(TEST)), (
        g.counts(data, labels, groups, len(TEST)) if groups is not None else None)


def run(folder, mode):
    train = dataset(TRAIN, 'bend', mode)
    nets = g.road.fit(train)
    del train
    result = dict(train=np.array(TRAIN), test=np.array(TEST))
    for case in CASES:
        variants = [mode]
        if mode == 'directional' and case in ('bend', 'yaw'):
            variants += ['independent', 'ordered', 'reverse']
        for trial in variants:
            data = dataset(TEST, case, trial)
            groups = g.groups(TEST, data, case) if case in ('bend', 'junction', 'median') else None
            rows, counts = zip(*(score(net, data, groups) for net in nets))
            h = np.stack(rows)
            key = case if trial == mode else case+'_'+trial
            result[key] = h
            if groups is not None:
                result[key+'_counts'] = np.stack(counts)
            m = s.metrics(h.sum(1))
            print(mode, case, trial, *(f'{k}={m[k].mean():.3f}' for k in
                  ('miou', 'pedestrian', 'road', 'sidewalk', 'geometry')), flush=True)
            del data
    np.savez_compressed(folder/f'ownership_{mode}.npz', **result)


def summarize(folder, output):
    results = {}
    for name in MODES:
        with np.load(folder/f'ownership_{name}.npz', allow_pickle=False) as data:
            if not np.array_equal(data['train'], TRAIN) or not np.array_equal(data['test'], TEST):
                raise ValueError('Incompatible split')
            results[name] = dict(data)
    with output.open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['case', 'from', 'to', 'metric', 'before', 'after', 'delta',
                         'low95', 'high95', 'seed0', 'seed1', 'seed2'])
        for case in CASES:
            h = {m: (results[m], case) for m in MODES}
            pairs = [('independent', 'ordered'), ('independent', 'directional'),
                     ('ordered', 'directional')]
            if case in ('bend', 'yaw'):
                for control in ('independent', 'ordered', 'reverse'):
                    h['fixed_'+control] = results['directional'], case+'_'+control
                    pairs.append(('fixed_'+control, 'directional'))
            for before, after in pairs:
                a, u = h[before]
                b, v = h[after]
                stats = s.paired_metrics(a[u], b[v])
                groups = []
                if u+'_counts' in a:
                    groups = ['visible_road', 'hidden_road', 'visible_walk', 'hidden_walk']
                    if case == 'median':
                        groups += ['visible_strip', 'hidden_strip']
                    for i, key in enumerate(groups):
                        stats[key] = g.bench.paired_rate(a[u+'_counts'][:, :, i], b[v+'_counts'][:, :, i])
                for name in ('miou', *s.NAMES, 'ped_precision', 'ped_recall', 'geometry', *groups):
                    row = stats[name]
                    values = [row['before'], row['after'], row['delta'], *row['interval'], *row['seeds']]
                    writer.writerow([case, before, after, name, *[f'{x:.5f}' for x in values]])


if __name__ == '__main__':
    torch.set_num_threads(1)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('folder', type=Path)
    ap.add_argument('modes', nargs='*')
    ap.add_argument('--summary', type=Path)
    args = ap.parse_args()
    if set(args.modes) - set(MODES):
        ap.error('Unknown mode')
    args.folder.mkdir(parents=True, exist_ok=True)
    if args.modes or not args.summary:
        for mode in args.modes or MODES:
            run(args.folder, mode)
    if args.summary:
        summarize(args.folder, args.summary)
