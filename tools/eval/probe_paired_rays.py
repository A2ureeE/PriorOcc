"""Compare two angular sites to a matched positional control on simulated solids."""
import argparse
import csv
from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np
import torch

study = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name('probe_depth_rows.py'))))
s, m, probe = study.s, study.m, study.probe
r = probe.g.r
pair = SimpleNamespace(**runpy.run_path(str(s.PLUGIN/'models/model_utils/paired_rays.py')))
TRAIN = range(372000, 372048)
TEST = range(373000, 373064)
CASES = ('bend', 'junction', 'median', 'transverse', 'yaw', 'weak', 'missing')
MODES = ('base', 'same', 'separate', 'full')


def scatter(points, weights, features):
    """One view in the simulator. Leading dimension is the number of angular sites."""
    k, _, h, w = features.shape
    xyz = points.reshape(-1, 3)
    grid = ((xyz-xyz.new_tensor([-28., 0., -1.]))/xyz.new_tensor([.4, .4, 6.4])).floor().long()
    x, y, z = grid.unbind(1)
    live = torch.where((x >= 0) & (x < s.NX) & (y >= 0) & (y < s.NY) & (z == 0))[0]
    bev = y[live]*s.NX+x[live]
    index = live//(weights.numel()//k)*h*w+live % (h*w)
    return s.pool(weights, features.permute(0, 2, 3, 1), live, index, bev,
                  (1, 1, s.NY, s.NX, features.size(1)), None, None).squeeze(2)


def lift(points, d, q, context, assignment, offsets, mode):
    rays = pair.separate_rays(d, q, assignment, offsets)
    sites = torch.cat([r.place_within_cell(points, xy) for xy in zip(rays.x, rays.y)])
    depth, semantic = rays.depth[:, 0], rays.semantic[:, 0]
    if mode == 'full':
        base = scatter(sites, depth, torch.cat((context.expand(2, -1, -1, -1), semantic), 1))
        ctx, column = base[:, :2], base[:, 2:]
        side = r.passage_code(scatter(sites, r.surface_sides(depth), semantic))
    else:
        original = r.place_within_cell(points, offsets)
        ctx = scatter(original, d, context)
        side = r.passage_code(scatter(original, r.surface_sides(d), q))
        if mode == 'same':
            # Exact per-depth class conditional at BOTH sites. This isolates
            # the effect of moving different classes to different locations.
            shared = q.expand_as(semantic)
            column = scatter(sites, depth, shared)
            column += scatter(sites, depth*assignment.rank, shared*assignment.tilt)
        else:
            if mode != 'separate':
                raise ValueError(mode)
            column = scatter(sites, depth, semantic)
    column = column.clamp_min(0)
    hit = r.class_surface(column/column.sum(1, True).clamp_min(1.))
    return torch.cat((ctx, hit+side, hit-side), 1), column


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


@torch.no_grad()
def evaluate(nets, data, ids, case, anchor):
    target = data.target[:, 1]
    scene = data.col//((s.NX+2)*(s.NY+2))
    preds = torch.stack([torch.cat([net(data, rows).argmax(1)
                                    for rows in torch.arange(len(target)).split(16384)]) for net in nets])
    hist = np.stack([probe.g.histograms(data, y, len(ids)) for y in preds])
    if case == 'bend':
        anchor.update(truth=target, pred=preds, col=data.col)
    result = {case: hist}
    if case in ('median', 'transverse'):
        assert torch.equal(anchor['col'], data.col)
        # All counterfactual sites, not restricted to those directly visible.
        changed = (target == 13) & (anchor['truth'] == 11)
        joint = (preds == 13) & (anchor['pred'] == 11)
        result[case+'_paired'] = np.stack([torch.bincount(scene[changed & ok], minlength=len(ids))
                                           for ok in joint])
        result[case+'_total'] = torch.bincount(scene[changed], minlength=len(ids)).numpy()
    return result


def run(folder, mode):
    train = dataset(TRAIN, 'train', mode)
    nets = probe.g.road.fit(train)
    print('Fitted', mode, flush=True)
    del train
    results = dict(train=np.array(TRAIN), test=np.array(TEST))
    anchor = {}
    for case in CASES:
        data = dataset(TEST, case, mode)
        output = evaluate(nets, data, TEST, case, anchor)
        results.update(output)
        metrics = s.metrics(output[case].sum(1))
        print(mode, case, *(f'{k}={metrics[k].mean():.3f}' for k in
                            ('miou', 'road', 'sidewalk', 'pedestrian', 'geometry')), flush=True)
        del data
    np.savez_compressed(folder/f'paired_{mode}.npz', **results)


def paired_change(left, right, case):
    """Bootstrap identical scene draws across all three fits, including zero-count scenes."""
    totals = left[case+'_total']
    if not np.array_equal(totals, right[case+'_total']) or not totals.sum():
        raise ValueError('Unmatched counterfactual sites')
    n = len(totals)
    count = np.random.default_rng(9381).multinomial(n, np.full(n, 1./n), size=2048)
    a, b = (x[case+'_paired'] for x in (left, right))
    diff = 100*(b-a).sum(1)/totals.sum()
    draws = 100*(count @ (b-a).mean(0))/np.maximum(count @ totals, 1)
    return dict(before=100*a.sum(1).mean()/totals.sum(), after=100*b.sum(1).mean()/totals.sum(),
                delta=diff.mean(), seeds=diff, interval=np.quantile(draws, [.025, .975]))


def summarize(folder, output, modes=MODES, *, prefix='paired', train=TRAIN, test=TEST, extra=None,
              reference='base', cases=CASES):
    data = {}
    for name in modes:
        with np.load(folder/f'{prefix}_{name}.npz', allow_pickle=False) as archive:
            if not np.array_equal(archive['train'], train) or not np.array_equal(archive['test'], test):
                raise ValueError('Unmatched train/test IDs')
            data[name] = dict(archive)
    comparisons = [(reference, k) for k in modes if k != reference]
    comparisons += [('same', 'separate'), ('separate', 'full')] if extra is None else extra
    with output.open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['case', 'reference', 'candidate', 'metric', 'before', 'after',
                         'delta', 'low95', 'high95', 'seed0', 'seed1', 'seed2'])
        for case in cases:
            for ref, alt in comparisons:
                a, b = data[ref], data[alt]
                stats = s.paired_metrics(a[case], b[case])
                if case in ('median', 'transverse'):
                    stats['both_correct'] = paired_change(a, b, case)
                for key, val in stats.items():
                    if val['interval'] is None:
                        continue
                    scores = [val['before'], val['after'], val['delta'], *val['interval'], *val['seeds']]
                    writer.writerow([case, ref, alt, key, *[f'{v:.5f}' for v in scores]])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('folder', type=Path)
    ap.add_argument('modes', nargs='*')
    ap.add_argument('--summary', type=Path)
    args = ap.parse_args()
    if set(args.modes)-set(MODES):
        ap.error('Unknown angular arrangement')
    torch.set_num_threads(1)
    args.folder.mkdir(parents=True, exist_ok=True)
    if args.modes or not args.summary:
        for name in args.modes or MODES:
            run(args.folder, name)
    if args.summary:
        summarize(args.folder, args.summary)
