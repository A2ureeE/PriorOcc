"""Compare depth pruning rules at fixed weights with whole-scene uncertainty."""
import argparse
import csv
from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np
import torch


bench = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name('probe_surface_context.py'))))
study, ray = bench.study, bench.ray
TRAIN, TEST = range(220000, 220040), range(222000, 222064)
MODES = ('dense', 'depth12', 'matched', 'joint', 'scalar', 'bounded')
CASES = ('clean', 'yaw', 'broad')
REFIT = ('dense', 'joint', 'bounded', 'joint_fit', 'bounded_fit', 'joint_mix', 'dense_mix')


def select(p, assoc, valid, side, mode):
    if mode == 'dense':
        return torch.ones_like(valid)
    if mode == 'scalar':
        # Same test without class identity. Preserve marginal depth and sides.
        assoc = ray.Assignment(assoc.rank, torch.zeros_like(assoc.tilt))
        mode = 'bounded'
    keep = ray.ray_support(p, assoc, side, mode='bounded' if mode == 'matched' else mode)
    if mode == 'matched':
        # Identical in-grid count on every ray. Expensive sorting for diagnostics only.
        k = (keep & valid).sum(1, keepdim=True)
        order = p.masked_fill(~valid, -1.).argsort(1, descending=True)
        keep = order.argsort(1) < k
    return keep


def dataset(ids, case, mode, totals):
    source = iter(ids)
    def support(p, q, assoc, valid):
        side = ray.surface_sides(p)
        selection = ('joint' if next(source) % 2 else 'dense') if mode == 'mix' else mode
        keep = select(p, assoc, valid, side, selection)
        used = valid & keep
        side = side.abs()
        totals.append(torch.stack((valid.sum(), used.sum(), p[valid].sum(), p[used].sum(),
                                   side[valid].sum(), side[used].sum())))
        return keep
    def broaden(p, q):
        # More diffuse depth, with the class distribution and labels held fixed.
        return .6*p + .4*p.mean((-2, -1), keepdim=True)
    return study.prepare(ids, 'subcell-balanced-lean', case, perturbed=True, dense=True,
                         volume=True, depth_filter=broaden if case == 'broad' else None,
                         select_points=support)


def run(directory, modes, train_ids=TRAIN, test_ids=TEST):
    training = 'mix' if modes[0].endswith('_mix') else (
        modes[0].split('_')[0] if modes[0].endswith('_fit') else 'dense')
    train = dataset(train_ids, 'clean', training, [])
    nets = [study.fit(train, seed, bench.STEPS, grouped=True, stratified=True)
            for seed in range(bench.SEEDS)]
    del train
    for mode in modes:
        result = dict(scenes=np.asarray(test_ids), train=np.asarray(train_ids), steps=bench.STEPS)
        for case in CASES:
            totals, bands, voxels = [], [], []
            data = dataset(test_ids, case, mode.split('_')[0], totals)
            hist = np.stack([study.evaluate(net, data, range_reports=bands, pedestrian_rows=voxels)
                             for net in nets])
            result[case] = np.stack(bands)
            result[case+'_counts'] = torch.stack(totals).double().numpy()
            args = SimpleNamespace(start=test_ids.start, test=len(test_ids), perturbed=True)
            owners = bench.people.people(args, case, data)
            misses = np.zeros((bench.SEEDS, len(test_ids), 2), dtype=np.int64)
            for seed, correct in enumerate(voxels):
                for scene, _, _, _, tp in bench.people.coverage(owners, correct):
                    misses[seed, scene-test_ids.start] += (1, int(tp == 0))
            result[case+'_misses'] = misses
            stat = study.metrics(hist.sum(1))
            n, k = result[case+'_counts'].sum(0)[:2]
            print(mode, case, f'points={100*k/n:.2f}%', *(f'{x}={stat[x].mean():.3f}'
                  for x in ('miou', 'geometry', 'pedestrian', 'motorcycle')), flush=True)
            del data
        np.savez_compressed(directory/(mode+'.npz'), **result)


def summarize(directory, output):
    pairs = [('dense', m) for m in MODES[1:]] + [(m, 'bounded') for m in MODES[1:-1]]
    bench.summarize(directory, output, modes=MODES, train_ids=TRAIN, test_ids=TEST,
                    conditions=CASES, pairs=pairs)
    with output.with_name(output.stem+'_cost.csv').open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['case', 'mode', 'in_grid', 'used', 'points_pct', 'depth_pct', 'sides_pct'])
        for case in CASES:
            for mode in MODES:
                with np.load(directory/(mode+'.npz'), allow_pickle=False) as result:
                    counts = result[case+'_counts']
                if mode == 'matched':
                    matched = counts[:, 1]
                if mode == 'bounded' and not np.array_equal(matched, counts[:, 1]):
                    raise ValueError('Different projection budgets')
                v = counts.sum(0)
                writer.writerow([case, mode, int(v[0]), int(v[1]),
                                 *[f'{x:.5f}' for x in 100*v[1::2]/v[::2]]])


if __name__ == '__main__':
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('modes', nargs='*')
    parser.add_argument('--summary', type=Path)
    parser.add_argument('--refit', action='store_true', help='Use a new split and refit the readout')
    args = parser.parse_args()
    modes = REFIT if args.refit else MODES
    if (not args.modes and not args.summary) or set(args.modes)-set(modes):
        parser.error('Specify modes from ' + ', '.join(modes))
    if args.refit:
        args.directory = args.directory/'refit'
    args.directory.mkdir(parents=True, exist_ok=True)
    if args.refit:
        train, test = range(240000, 240048), range(242000, 242064)
        for group in (REFIT[:3], REFIT[3:4], REFIT[4:5], REFIT[5:]):
            chosen = [m for m in group if m in args.modes]
            if chosen:
                run(args.directory, chosen, train, test)
        if args.summary:
            pairs = [('dense', m) for m in REFIT[1:]] + [
                ('joint', 'joint_fit'), ('bounded', 'bounded_fit'),
                ('joint', 'joint_mix'), ('dense_mix', 'joint_mix')]
            bench.summarize(args.directory, args.summary, modes=REFIT, train_ids=train,
                            test_ids=test, conditions=CASES, pairs=pairs)
    else:
        if args.modes:
            run(args.directory, args.modes)
        if args.summary:
            summarize(args.directory, args.summary)
