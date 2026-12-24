"""Paired ground-only decisions at fixed weights on synthetic layouts.

The classifier never sees the layout parameters or the visibility labels.
Only the inference comparison between classes 11 and 13 can change.
"""
import argparse
import csv
from pathlib import Path
import random
import runpy
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F


road = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name('probe_road_loss.py'))))
s, r, bench = road.s, road.r, road.bench
CASES = ('bend', 'straight', 'junction', 'median', 'native', 'sparse', 'leak')
MODES = ('base', 'bias', 'vote_tuned', 'local', 'context', 'square', 'along', 'across',
         'mirror', 'reverse')
TRAIN, CAL, TEST = range(260000, 260048), range(261000, 261016), range(266000, 266064)


def bend(seed, x, y):
    """Independent of boxes: translated, turning road, with variable width."""
    rng = random.Random(seed+811705)
    width = rng.uniform(2.6, 6.0)
    offset = rng.uniform(-2., 2.)
    slope = rng.uniform(-.22, .22)
    curve = rng.uniform(-.006, .006)
    centre = offset + slope*(y-5.) + curve*(y-5.).square()
    return (x-centre).abs() < width


def junction(seed, x, y):
    """Add a crossing road; these intersections are held out from training."""
    rng = random.Random(seed+47189)
    return bend(seed, x, y) | ((y-rng.uniform(12., 32.)-x*rng.uniform(-.35,.35)).abs()
                                < rng.uniform(1.8, 4.5))


def median(seed, x, y):
    """A narrow non-road strip divides the roadway in this adverse case."""
    return bend(seed, x, y) & ((x - 1.6*torch.sin(y/9.)).abs() >= .8)


def dataset(ids, case):
    layout = dict(straight=None, junction=junction, median=median).get(case, bend)
    hits = []

    def read(x, side):
        hits.append(x[:, 11:14:2])
        return bench.read('balanced', x, side)

    def select(p, q, assoc, valid):
        return r.ray_support(p, assoc, r.surface_sides(p))

    # Keep the same semantic floor on the no-depth-tail control. Both
    # interpolation and averaging a constant preserve the constant.
    def semantic_floor(p, q):
        return p, .95*q + .05/17

    def leak(p, q):
        # A systematic 2D mistake, applied before both paths, not to the labels.
        q = q.clone()
        q[:, 11] += .20*q[:, 13]
        q[:, 13] *= .80
        return p, q

    data = s.prepare(ids, 'subcell-balanced-lean', 'clean', perturbed=True, volume=True,
                     dense=case != 'native', surface_reader=read, layout=layout,
                     select_points=select if case == 'sparse' else None,
                     input_transform=dict(native=semantic_floor, leak=leak).get(case))
    return data, torch.cat(hits)


def groups(ids, data, case):
    """Visibility of true road/sidewalk cells for evaluation only."""
    rows = []
    cols = data.col.split(data.counts)
    truth = data.target[:, 1].split(data.counts)
    for seed, idx, gt in zip(ids, cols, truth):
        mask = (gt == 11) | (gt == 13)
        local = idx[mask] % ((s.NX+2)*(s.NY+2))
        rng = torch.Generator().manual_seed(843105 + seed)
        shift = .4*torch.rand(2, generator=rng)-.2
        x = .4*(local//(s.NY+2)-.5)-28-shift[0]
        y = .4*(local%(s.NY+2)-.5)-shift[1]
        blocked = road.blocked(x, y, s.sim.objects(seed))
        kind = 2*(gt[mask] == 13).long() + blocked.long()
        if case == 'median':
            strip = (gt[mask] == 13) & bend(seed, x, y)
            kind += 2*strip.long()
        rows.append((seed-ids.start)*6 + kind)
    return torch.cat(rows)


def samples(field, col):
    # Projected priors use Y,X. The readout indexes padded X,Y.
    return F.pad(field, (1, 1, 1, 1)).transpose(1, 2).reshape(-1)[col]


@torch.no_grad()
def predictions(net, data, count):
    logits = torch.cat([net(data, rows) for rows in torch.arange(len(data.col)).split(16384)])
    labels = logits.argmax(1)
    take = (labels == 11) | (labels == 13)
    col = data.col[take]
    margin = logits[take, 11] - logits[take, 13]
    # Control: use only the classifier's own original predicted labels.
    n = count*(s.NX+2)*(s.NY+2)
    vote = torch.stack([torch.bincount(col[labels[take] == c], minlength=n) for c in (11, 13)], 1)
    vote = vote.view(count, s.NX+2, s.NY+2, 2)[:, 1:-1, 1:-1].permute(0, 3, 2, 1)
    return labels, take, col, margin, samples(r.ground_context(vote, 'along', False), col)


def histograms(data, labels, count):
    pairs = data.target[:, 1]*18 + labels
    scene = data.col // ((s.NX+2)*(s.NY+2))
    return torch.bincount(scene*324+pairs, minlength=count*324).view(count, 18, 18).numpy()


def calibration(net, data):
    """Tune intercept and vote strength jointly, on separate calibration scenes."""
    labels, take, _, margin, vote = predictions(net, data, len(CAL))
    gt = data.target[:, 1]
    fixed = torch.bincount(gt[~take]*18 + labels[~take], minlength=324).reshape(18, 18)
    truth = gt[take]
    bias = torch.arange(-24, 25)/4
    def best(weight):
        # Sweep the thresholds with exact ties assigned to class 11.
        h = fixed.repeat(len(bias), 1, 1)
        z = margin + weight*vote
        for c in truth.unique():
            values = z[truth == c].sort().values
            walk = torch.searchsorted(values, -bias)
            h[:, c, 13] += walk
            h[:, c, 11] += len(values)-walk
        score = s.metrics(h.numpy())['miou']
        i = score.argmax()
        return score[i], float(bias[i]), weight
    rows = [best(w) for w in (0., .125, .25, .5, 1., 2., 4.)]
    return rows[0][1], *max(rows, key=lambda x: x[0])[1:]


def counts(data, pred, group, n):
    gt = data.target[:, 1]
    ground = (gt == 11) | (gt == 13)
    right = (pred[ground] == gt[ground])
    out = torch.stack([torch.bincount(v, minlength=6*n) for v in (group, group[right])],
                      1).reshape(n, 6, 2)
    out[:, 2:4] += out[:, 4:6]
    return out.numpy()


def run(folder, cases):
    train, _ = dataset(TRAIN, 'bend')
    nets = road.fit(train)
    del train
    cal, _ = dataset(CAL, 'bend')
    settings = [calibration(net, cal) for net in nets]
    del cal
    print('Calibration (bias, 3D vote bias, slope)', settings, flush=True)
    for case in cases:
        data, p = dataset(TEST, case)
        obs = groups(TEST, data, case)
        maps = {k: r.ground_context(p, k, forward_x=False)
                for k in ('context', 'along', 'across', 'local', 'reverse')}
        maps.update(mirror=maps['along'].flip(-1), square=r.ground_odds(p, 13))
        result = dict(settings=np.array(settings), test=np.array(TEST))
        for net, (bias, intercept, weight) in zip(nets, settings):
            labels, take, col, margin, vote = predictions(net, data, len(TEST))
            values = dict(base=0., bias=bias, vote_tuned=weight*vote+intercept)
            values.update({k: samples(v, col) for k, v in maps.items()})
            for mode in MODES:
                corrected = labels.clone()
                corrected[take] = r.ground_labels(labels[take], margin, values[mode])
                if mode == 'base' and not torch.equal(corrected, labels):
                    raise ValueError('The baseline labels changed')
                result.setdefault(mode, []).append(histograms(data, corrected, len(TEST)))
                result.setdefault(mode+'_counts', []).append(counts(data, corrected, obs, len(TEST)))
        for mode in MODES:
            m = s.metrics(np.asarray(result[mode]).sum(1))
            print(case, mode, *(f'{k}={m[k].mean():.3f}' for k in ('miou','road','sidewalk')), flush=True)
        np.savez_compressed(folder/f'ground_{case}.npz', **result)
        del data


def summarize(folder, output):
    pairs = [('base', m) for m in MODES[1:]] + [(m, 'along') for m in
             ('bias', 'vote_tuned', 'context', 'square', 'across', 'mirror')]
    paired_report(folder, output, CASES, TEST, 'ground', pairs)


def paired_report(folder, output, cases, expected_ids, stem, pairs):
    with output.open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['case', 'from', 'to', 'metric', 'before', 'after', 'delta',
                         'low95', 'high95', *[f'seed{i}' for i in range(bench.SEEDS)]])
        for case in cases:
            with np.load(folder/f'{stem}_{case}.npz', allow_pickle=False) as a:
                if not np.array_equal(a['test'], expected_ids):
                    raise ValueError('Wrong test split')
                groups = ['visible_road', 'hidden_road', 'visible_walk', 'hidden_walk']
                if case == 'median':
                    groups += ['visible_strip', 'hidden_strip']
                for base, mode in pairs:
                    stats = s.paired_metrics(a[base], a[mode])
                    other = [i for i in range(18) if i not in (11, 13)]
                    if not np.array_equal(a[base][..., other], a[mode][..., other]):
                        raise ValueError('Changed a protected prediction column')
                    for i, label in enumerate(groups):
                        stats[label] = bench.paired_rate(a[base+'_counts'][:, :, i], a[mode+'_counts'][:, :, i])
                    for label in ('miou', 'road', 'sidewalk', *groups):
                        v = stats[label]
                        values = [v['before'], v['after'], v['delta'], *v['interval'], *v['seeds']]
                        writer.writerow([case, base, mode, label, *[f'{x:.5f}' for x in values]])


if __name__ == '__main__':
    torch.set_num_threads(1)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('folder', type=Path)
    ap.add_argument('cases', nargs='*')
    ap.add_argument('--summary', type=Path)
    args = ap.parse_args()
    if set(args.cases)-set(CASES):
        ap.error('Unknown case')
    args.folder.mkdir(parents=True, exist_ok=True)
    if args.cases or not args.summary:
        run(args.folder, args.cases or CASES)
    if args.summary:
        summarize(args.folder, args.summary)
