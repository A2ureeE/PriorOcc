"""Separate the effects of angular placement and class ownership at fixed marginals.

Uses disjoint depth/semantic observations in a pinhole simulation. No labels
from the held-out pixels are used to generate a quadrant distribution.
"""
import argparse
import csv
from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np
import torch


g = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name('probe_ground_context.py'))))
s, r, sim = g.s, g.r, g.s.sim
TRAIN, TEST = range(284000, 284040), range(285000, 285048)
MODES = ('base', 'pair', 'position', 'joint', 'neighbor')
CASES = ('bend', 'junction', 'yaw', 'missing')


def quadrant_counts(values, mask, bins):
    quadrant = (sim.U // 4) % 2 + 2*((sim.V // 4) % 2)
    keys = (quadrant[mask]*bins + values[mask])*sim.H*sim.W + sim.CELL[mask]
    return torch.bincount(keys, minlength=4*bins*sim.H*sim.W).reshape(
        4, bins, sim.H, sim.W).float()/20.


def observations(seed, case, layout, p, q, rendered=None):
    z, label = sim.render(seed, varied=case == 'yaw', layout=layout) if rendered is None else rendered
    dep, sem, _ = sim.pixel_split(seed)
    d = quadrant_counts(((z-1)/.5).floor().long(), dep, sim.D)
    c = quadrant_counts(label, sem, sim.C)
    # Identical depth error and bin blur in each quadrant. Synthetic depth
    # tails and the neighbourhood part of the semantic blur carry no positions.
    pieces = [s.perturb(x, q, seed)[0] for x in d.split(1)]
    signal = .90*torch.cat(pieces)
    visible = .95*.50*c
    if case == 'missing':
        visible[:, 7] = 0.
    def distribute(total, observed):
        extra = total - observed.sum(0, keepdim=True)
        if extra.min() < -1e-5:
            raise ValueError('Different noise or observation masks')
        counts = observed + extra.clamp_min(0.)/4
        return (counts/counts.sum(0, keepdim=True).clamp_min(1e-12)).unsqueeze(0)
    return distribute(p, signal), distribute(q, visible)


def dataset(ids, case, mode):
    layout = g.junction if case == 'junction' else g.bend

    def project(seed, p, q):
        old, offsets = r.subcell_split(p, q)
        if mode == 'base':
            return old, offsets
        if mode == 'neighbor':
            return old, r.neighbor_offsets(p)
        ds, cs = observations(seed, case, layout, p, q)
        if mode == 'half':
            ds, cs = ((x+.25)/2 for x in (ds, cs))
        pair, angles = r.spatial_split(p, q, ds, cs, flip=mode == 'flip')
        if mode == 'pair':
            return pair, offsets
        if mode == 'position':
            return old, angles
        if mode == 'independent':
            return r._split(p, q, torch.zeros_like(q)), angles
        if mode == 'opposite':
            return pair, tuple(-x for x in angles)
        if mode not in ('joint', 'half', 'flip'):
            raise ValueError(mode)
        return pair, angles

    return s.prepare(ids, 'subcell-balanced-lean', 'yaw' if case == 'yaw' else 'clean',
                     perturbed=True, dense=True, volume=True, layout=layout,
                     split_override=project, input_transform=lambda p, q: g.bench.corrupt(p, q, case))


def run(folder, mode):
    train = dataset(TRAIN, 'bend', mode)
    nets = g.road.fit(train)
    del train
    result = dict(train=np.array(TRAIN), test=np.array(TEST))
    for case in CASES:
        variants = [mode]
        if mode == 'joint' and case in ('bend', 'yaw'):
            variants += ['flip', 'opposite', 'independent', 'half']
        for trial in variants:
            data = dataset(TEST, case, trial)
            h = np.stack([s.evaluate(net, data) for net in nets])
            result[case if trial == mode else case+'_'+trial] = h
            m = s.metrics(h.sum(1))
            print(mode, case, trial, *(f'{k}={m[k].mean():.3f}' for k in
                  ('miou', 'pedestrian', 'road', 'sidewalk', 'geometry')), flush=True)
            del data
    np.savez_compressed(folder/f'sites_{mode}.npz', **result)


def summarize(folder, output):
    results = {}
    for name in MODES:
        with np.load(folder/f'sites_{name}.npz', allow_pickle=False) as data:
            if not np.array_equal(data['train'], TRAIN) or not np.array_equal(data['test'], TEST):
                raise ValueError('Incompatible split')
            results[name] = dict(data)
    with output.open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['case', 'from', 'to', 'metric', 'before', 'after', 'delta',
                         'low95', 'high95', 'seed0', 'seed1', 'seed2'])
        for case in CASES:
            h = {m: results[m][case] for m in MODES}
            pairs = [('base', m) for m in MODES[1:]] + [(m, 'joint') for m in
                      ('pair', 'position', 'neighbor')]
            if case in ('bend', 'yaw'):
                for control in ('flip', 'opposite', 'independent', 'half'):
                    h[control] = results['joint'][case+'_'+control]
                    pairs.append((control, 'joint'))
                pairs.append(('base', 'half'))
            for before, after in pairs:
                stats = s.paired_metrics(h[before], h[after])
                for name in ('miou', *s.NAMES, 'ped_precision', 'ped_recall', 'geometry'):
                    v = stats[name]
                    values = [v['before'], v['after'], v['delta'], *v['interval'], *v['seeds']]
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
