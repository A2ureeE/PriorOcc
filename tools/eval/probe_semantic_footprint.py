"""Matched directional pooling and semantic footprint controls on the CPU simulator."""
import argparse
from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np
import torch

suite = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name('probe_paired_rays.py'))))
r, s, m, probe = suite.r, suite.s, suite.m, suite.probe
foot = SimpleNamespace(**runpy.run_path(str(s.PLUGIN/'models/model_utils/semantic_footprint.py')))
CASES = suite.CASES
MODES = ('base', 'dense', 'conditional', 'depth', 'mass', 'independent', 'point', 'light', 'tri', 'tri22', 'trimass')
TRAIN = range(374000, 374048)
TEST = range(375000, 375064)


def lift(points, d, q, context, assignment, offsets, mode):
    xyz = r.place_within_cell(points, offsets).flatten(0, 1)
    if mode == 'point':
        def keep(depth, prior, assoc, valid):
            scores = foot.priority(depth, assoc, r.surface_sides(depth), 'conditional')
            sel = scores.topk(depth.size(1)//4, dim=1, sorted=False).indices
            return torch.zeros_like(valid).scatter_(1, sel, True)
        return s.lift(xyz[None], d, q, context, assignment, passage='balanced', select_points=keep)
    policy = {'independent': 'mass', 'light': 'conditional'}.get(mode, mode)
    if mode.startswith('tri'):
        policy = 'mass' if mode == 'trimass' else 'conditional'
    f = foot.footprint(xyz, d, assignment, r.surface_sides(d), s.GRID, policy,
                       bins={'dense': d.size(1), 'light': 12, 'tri22': 22}.get(mode), triangle=mode.startswith('tri'))
    keep = f.index >= 0
    if mode == 'tri_trim':
        keep = foot.keep_sites(f, assignment, .1)
    live = torch.where(keep.flatten())[0]
    bev = f.index.flatten()[live]
    idx = live % (q.size(-2)*q.size(-1))

    def reduce(weights, features):
        return s.pool(weights, features.permute(0, 2, 3, 1), live, idx, bev,
                      (1, 1, s.NY, s.NX, features.size(1)), None, None).squeeze(2)

    base = reduce(f.depth, torch.cat((context, q), 1))
    column = base[:, 2:]
    if mode not in ('independent', 'tri_shared'):
        column = (column+reduce(f.ordered, q*assignment.tilt)).clamp_min(0)
    hit = r.class_surface(column/column.sum(1, True).clamp_min(1.))
    side = r.passage_code(reduce(f.sides, q))
    return torch.cat((base[:, :2], hit+side, hit-side), 1), column


def dataset(ids, case, mode):
    layout = dict(train=m.training_cross, junction=probe.g.junction, median=probe.g.median,
                  transverse=m.span.transverse).get(case, probe.g.bend)

    def angular(points, depth, semantic, context, assignment, offsets):
        return lift(points, depth, semantic, context, assignment, offsets, mode)

    return s.prepare(ids, 'subcell-balanced-lean', 'yaw' if case == 'yaw' else 'clean',
                     perturbed=True, dense=True, volume=True, layout=layout,
                     split_override=lambda seed, d, q: r.directional_split(d, q),
                     input_transform=lambda d, q: probe.g.bench.corrupt(d, q, case),
                     lift_override=None if mode == 'base' else angular)


def run(folder, mode, train_ids=TRAIN, test_ids=TEST):
    train = dataset(train_ids, 'train', mode)
    nets = probe.g.road.fit(train)
    print('Fitted', mode, flush=True)
    del train
    results = dict(train=np.array(train_ids), test=np.array(test_ids))
    anchor = {}
    for case in CASES:
        data = dataset(test_ids, case, mode)
        output = suite.evaluate(nets, data, test_ids, case, anchor)
        results.update(output)
        metrics = s.metrics(output[case].sum(1))
        print(mode, case, *(f'{k}={metrics[k].mean():.3f}' for k in
                            ('miou', 'road', 'sidewalk', 'pedestrian', 'geometry')), flush=True)
        del data
    np.savez_compressed(folder/f'footprint_{mode}.npz', **results)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('folder', type=Path)
    ap.add_argument('modes', nargs='*')
    ap.add_argument('--summary', type=Path)
    ap.add_argument('--repeat', action='store_true', help='Fresh fitting and scene IDs for the triangle controls')
    args = ap.parse_args()
    modes, train, test = MODES, TRAIN, TEST
    if args.repeat:
        modes = ('base', 'tri', 'trimass', 'tri_shared')
        train, test = range(376000, 376048), range(377000, 377064)
    if set(args.modes)-set(modes):
        ap.error('Unknown angular arrangement')
    torch.set_num_threads(1)
    args.folder.mkdir(parents=True, exist_ok=True)
    if args.modes or not args.summary:
        for name in args.modes or modes:
            run(args.folder, name, train, test)
    if args.summary:
        pairs = [('trimass', 'tri')]
        if args.repeat:
            pairs.append(('tri_shared', 'tri'))
        else:
            pairs += [('independent', 'mass'), ('depth', 'conditional'), ('mass', 'conditional'),
                      ('point', 'conditional'), ('dense', 'conditional'), ('conditional', 'light'),
                      ('conditional', 'tri'), ('tri22', 'tri')]
        suite.summarize(args.folder, args.summary, modes, prefix='footprint', train=train, test=test,
                        extra=pairs)
