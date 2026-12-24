"""Can a frozen 3D head absorb the effect of a three-frame 2D teacher?

Score all classes after physically editing two rows in a copy of the head.
Only the fit split ever sees teacher logits.
"""
import argparse
from copy import deepcopy
import csv
from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F


p = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name('probe_ground_parallax.py'))))
fold = p.module('projects/mmdet3d_plugin/models/model_utils/ground_refit.py')
m, g, s = p.m, p.g, p.s
FIT = range(349000, 349048)
TEST = range(350000, 350064)
# Fixed synthetic ground z=0 in this simulator. Every XY at this height
# (including non-ground objects) is included. Never a mask from test labels.
LEVEL = 2


@torch.no_grad()
def features(net, data):
    ids = torch.where(data.target[:, 0] == LEVEL)[0]
    stored = []
    hook = net.layers[-1].register_forward_pre_hook(lambda _, args: stored.append(args[0]))
    x, logits = [], []
    try:
        for group in ids.split(16384):
            logits.append(net(data, group))
            inverse = data.col[group].unique(return_inverse=True)[1]
            x.append(stored.pop()[inverse])
    finally:
        hook.remove()
    return ids, torch.cat(x), torch.cat(logits)


@torch.no_grad()
def teacher(net, data, ids):
    maps = []
    for seed in FIT:
        layout = m.training_cross
        item = p.sim.scene(seed, layout=layout)
        d, q, _ = s.perturb(item.p[None], item.q[None], seed)
        d = .9*d+.05*d.mean((-2, -1), keepdim=True)+.05/p.sim.D
        q = .95*q+.05/17
        stride = p.speed(seed)
        depth, pair = p.sequence(seed, layout, d, q, stride)
        rays = p.viewpoints(m.grid(seed, p.a.height(d, q)), stride)
        w = p.cam.depth_support(depth, rays).max(0).values
        index = p.cam.cell_indices(rays[..., :2], pair.shape[-2:])
        logit = p.cam.evidence(pair, index, net)
        # Use the calibration chosen before this experiment, including
        # the intercept and gain. Teacher corrections are not test inputs.
        maps.append((2*w*(logit+1)).reshape(s.NY, s.NX).T)
    return F.pad(torch.stack(maps), (1, 1, 1, 1)).flatten()[data.col[ids]]


def permute_flips(signal, scene, winner, seed):
    """Keep sign, number of changes and original winner in each scene."""
    shuffled = signal.clone()
    generator = torch.Generator().manual_seed(12400+seed)
    for i in scene.unique():
        for k in (11, 13):
            ids = torch.where((scene == i) & (winner == k))[0]
            shuffled[ids] = signal[ids[torch.randperm(len(ids), generator=generator)]]
    return shuffled


def fit(nets):
    data = m.dataset(FIT, 'cross_train', 'baseline')
    train = p.training()
    layers = []
    for net, seed in zip(nets, p.SEEDS):
        ids, x, logits = features(net, data)
        changes = teacher(p.fit(train, seed, 'exchange'), data, ids)
        labels = data.target[ids, 1]
        desired = fold.targets(logits, labels, changes)
        scene = data.col[ids]//((s.NX+2)*(s.NY+2))
        desired['shuffled'] = permute_flips(desired['flip'], scene, logits.argmax(1), seed)
        weights = fold.fit_change(x, torch.stack(list(desired.values()), 1))
        copies = {'base': net.layers[-1]}
        for name, update in zip(desired, weights.T):
            copies[name] = deepcopy(net.layers[-1])
            fold.update_layer(copies[name], LEVEL, update)
        layers.append(copies)
    return layers


def summary(hist, pred, gt, group, scene, n):
    counts = []
    for i in range(6):
        take = (group == i) | ((group == i+2) if i in (2, 3) else False)
        total = torch.bincount(scene[take], minlength=n)
        hit = torch.bincount(scene[take & (gt == pred)], minlength=n)
        counts.append(torch.stack((total, hit), 1))
    return hist, torch.stack(counts, 1).numpy(), pred.byte()


@torch.no_grad()
def score(data, case, net, variants, ids):
    """Re-use exact counts only for heights with untouched parameters."""
    index, x, logits = features(net, data)
    gt = data.target[index, 1]
    scene = data.col[index]//((s.NX+2)*(s.NY+2))
    def histogram(pred):
        flat = 324*scene+18*gt+pred
        return torch.bincount(flat, minlength=len(ids)*324).view(-1, 18, 18).numpy()
    old = logits.argmax(1)
    frozen = s.evaluate(net, data)-histogram(old)
    assert (frozen >= 0).all()
    group = torch.full_like(gt, -1)
    ground = (gt == 11) | (gt == 13)
    names = 'median' if case == 'transverse' else case
    group[ground] = g.groups(ids, data, names) % 6
    result = {}
    for name, layer in variants.items():
        # Execute the actual revised rows, including every competitor.
        layer_logits = torch.cat([layer(batch).reshape(-1, s.NZ, 18)[:, LEVEL].clone()
                                  for batch in x.split(8192)])
        pred = layer_logits.argmax(1)
        if name == 'base':
            torch.testing.assert_close(layer_logits, logits)
            assert torch.equal(old, pred)
        hist = frozen+histogram(pred)
        result[name] = summary(hist, pred, gt, group, scene, len(ids))
    return result, (gt, scene, group, data.col[index])


def rates(base, meta, anchor, reference='base'):
    truth, scene, group, positions = meta
    if anchor is not None:
        base_truth, base_pos, bend = anchor
        assert torch.equal(positions, base_pos)
        assert torch.equal(group >= 4, base_truth != truth)
        assert (base_truth[group >= 4] == 11).all()
    for name in base[0]:
        if name == 'base':
            continue
        if reference != 'base' and name != 'flip':
            continue
        def aggregate(key):
            hist, counts, pred = zip(*(row[key] for row in base))
            return np.stack(hist), np.stack(counts), torch.stack(pred)
        a, ca, pa = aggregate(reference)
        b, cb, pb = aggregate(name)
        stats = s.paired_metrics(a, b)
        for k, key in enumerate(p.a.NAMES):
            if ca[:, :, k, 0].sum():
                stats[key] = g.bench.paired_rate(ca[:, :, k], cb[:, :, k])
        if anchor is not None:
            def pairs(key, y, value):
                both = (bend[key] == 11) & (y == 13)
                chosen = group == value
                total = torch.bincount(scene[chosen], minlength=a.shape[1])
                hit = torch.stack([torch.bincount(scene[chosen & ok], minlength=a.shape[1])
                                   for ok in both])
                return torch.stack((total.expand_as(hit), hit), -1).numpy()
            for k, tag in enumerate(('visible_both', 'hidden_both')):
                stats[tag] = g.bench.paired_rate(pairs(reference, pa, k+4), pairs(name, pb, k+4))
        for key in ('miou', 'road', 'sidewalk', 'pedestrian', 'geometry',
                    *p.a.NAMES, 'visible_both', 'hidden_both'):
            if key in stats:
                v = stats[key]
                label = name if reference == 'base' else 'flip_vs_'+reference
                yield label, key, [v['before'], v['after'], v['delta'], *v['interval'], *v['seeds']]


def run(path):
    nets = g.road.fit(m.dataset(m.TRAIN, 'train', 'baseline'))
    assert len(nets) == len(p.SEEDS)
    variants = fit(nets)
    print('Fitted', flush=True)
    report(path, TEST, list(zip(nets, variants)), score, ('base', 'shuffled'))


def report(path, ids, models, evaluate, references=('base',)):
    with path.open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['mode', 'case', 'metric', 'before', 'after', 'delta', 'low95', 'high95',
                         'seed0', 'seed1', 'seed2'])
        for case in p.a.CASES:
            data = m.dataset(ids, case, 'baseline')
            records = []
            for args in models:
                result, meta = evaluate(data, case, *args, ids)
                records.append(result)
            if case == 'bend':
                anchor = meta[0], meta[-1], {k: torch.stack([r[k][-1] for r in records]) for k in records[0]}
            pair = anchor if case in m.pair.CASES else None
            for ref in references:
                for name, metric, row in rates(records, meta, pair, ref):
                    writer.writerow([name, case, metric, *[f'{n:.5f}' for n in row]])
            print(case, flush=True)
            del data


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('output', type=Path)
    args = ap.parse_args()
    torch.set_num_threads(1)
    run(args.output)
