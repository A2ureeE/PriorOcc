"""Isolate road vs sidewalk without changing any other voxel decision."""
import argparse
import csv
from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F


m = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name('probe_ground_rows.py'))))
s, g, k = m.s, m.g, m.kernel
CAL, TEST = range(321000, 321024), range(322000, 322064)
CASES = ('bend', 'junction', 'median', 'transverse')
CONTROLS = ('constant', 'native', 'rows', 'blurred', 'reverse', 'flat', 'offset')


def height(p, q, fallback=1.6, *, fit_offset=False):
    slope = (torch.arange(16)*16-74)[None, None, :, None]/530
    bins = (torch.arange(88)*.5+1.25)[None, :, None, None]
    return k.estimate_height(q, p, slope, bins, fallback, fit_offset=fit_offset)[0]


def votes(seed, p, q, layout):
    # The native control sees just the same noisy coarse tensors as the
    # baseline. All other row tests are information probes, not SegFormer.
    rows, coarse = m.observations(seed, layout, False)
    inferred = height(p, q)
    grid = m.grid(seed, inferred)
    sampled = F.grid_sample(q[:, 11:15:2], grid[..., :2], align_corners=False)
    mass = F.grid_sample(p[:, None], grid[:, None], align_corners=False)[:, 0]
    def query(a, site=grid):
        return k.query_ground(q, p, a, site, saturate=False)[:, ::2]
    smooth = .475*(rows+F.avg_pool2d(coarse, 3, 1, 1, count_include_pad=False))
    raw = [torch.ones_like(sampled)/100, sampled*mass, query(rows), query(smooth),
           query(rows.flip(1)), query(rows.mean(1, True).expand_as(rows)),
           query(rows, m.grid(seed, 1.5))]
    return torch.cat(raw, 0), inferred


@torch.no_grad()
def collect(nets, ids, case, observe=votes, input_transform=None):
    layout = dict(bend=g.bend, junction=g.junction, median=g.median, transverse=m.span.transverse)[case]
    values, heights = [], []
    def split(seed, p, q):
        obs, inferred = observe(seed, p, q, layout)
        values.append(F.pad(obs, (1, 1, 1, 1)).permute(3, 2, 0, 1).reshape(-1, len(obs), obs.size(1)))
        heights.append(inferred)
        return m.span.probe.split(p, q, 'directional')
    data = s.prepare(ids, 'subcell-balanced-lean', 'clean', perturbed=True, dense=True,
                     volume=True, layout=layout, split_override=split, input_transform=input_transform)
    truth = data.target[:, 1]
    labels, margins, hist = [], [], []
    for net in nets:
        scores = torch.cat([net(data, rows) for rows in torch.arange(len(data.col)).split(16384)])
        pred = scores.argmax(1)
        hist.append(g.histograms(data, pred, len(ids)))
        labels.append(pred)
        margins.append(scores[:, 11]-scores[:, 13])
        del scores
    labels = torch.stack(labels)
    ground = (truth == 11) | (truth == 13)
    take = ground | ((labels == 11) | (labels == 13)).any(0)
    groups = g.groups(ids, data, 'median' if case == 'transverse' else case)
    group = torch.full_like(truth, -1)
    group[ground] = groups % 6
    return dict(labels=labels[:, take].numpy().astype('uint8'),
                gap=torch.stack(margins)[:, take].numpy(), truth=truth[take].numpy().astype('uint8'),
                group=group[take].numpy().astype('int8'),
                scene=(data.col[take]//((s.NX+2)*(s.NY+2))).numpy().astype('int32'),
                evidence=torch.cat(values)[data.col[take]].numpy(),
                index=torch.where(take)[0].numpy(), heights=torch.stack(heights).numpy(),
                hist=np.stack(hist))


def run(folder):
    data = m.dataset(m.TRAIN, 'train', 'baseline')
    nets = g.road.fit(data)
    del data
    for tag, ids in [('cal', CAL), ('test', TEST)]:
        for case in CASES:
            results = collect(nets, ids, case)
            np.savez(folder/f'margin_{tag}_{case}.npz', **results)
            print(tag, case, 'height error', np.abs(results['heights']-1.6).mean(), flush=True)


GAINS = (0., .125, .25, .5, 1., 2., 4., 8.)
NAMES = ('visible_road', 'hidden_road', 'visible_walk', 'hidden_walk',
         'visible_strip', 'hidden_strip')


def inputs(folder, tag):
    out = {}
    for case in CASES:
        with np.load(folder/f'margin_{tag}_{case}.npz', allow_pickle=False) as f:
            out[case] = dict(f)
    return out


def tune(cal, name, controls=CONTROLS):
    """Choose identical coefficients across all layouts and classifier seeds."""
    grid = [(a, b) for a in GAINS for b in GAINS]
    results = []
    ok = np.ones(len(grid), dtype=bool)
    for data in cal.values():
        truth = data['truth']
        pred = data['labels']
        mask = (pred == 11) | (pred == 13)
        h = data['hist'].sum(1).astype(float)
        tp = np.diagonal(h, axis1=-2, axis2=-1)
        union = h.sum(-2)+h.sum(-1)-tp
        signal = np.log1p(100*data['evidence'][:, controls.index(name)])
        group = data['group']
        # Count road assignments per target, before and after. Retain
        # predictions of other classes even when the truth is ground.
        weight = np.stack([np.ones_like(truth), truth == 11, truth == 13,
                           (group == 2) | (group == 4), (group == 3) | (group == 5),
                           group == 4, group == 5]).T.astype('float32')
        before = (pred == 11).astype('float32') @ weight
        values = []
        for i, (a, b) in enumerate(grid):
            new = (data['gap']+a*signal[:, 0]-b*signal[:, 1] >= 0) & mask
            change = new.astype('float32') @ weight - before
            total, road, walk = change.T[:3]
            ok[i] &= (change[:, 3:].sum(0) <= 0).all()
            score = ((tp[:, 11]+road)/(union[:, 11]+total-road)
                     + (tp[:, 13]-walk)/(union[:, 13]-total+walk))
            values.append(score.mean())
        results.append(values)
    score = np.mean(results, axis=0)
    return dict(free=grid[score.argmax()], protected=grid[np.where(ok, score, -1.).argmax()])


def labels(data, name, gains, controls=CONTROLS):
    old = torch.from_numpy(data['labels'])
    gap = torch.from_numpy(data['gap'])
    evidence = torch.from_numpy(data['evidence'][:, controls.index(name)])
    return k.ground_margin(old, gap, evidence, *gains).numpy()


def metrics(data, current):
    old, gt, scene, group = (data[key] for key in ('labels', 'truth', 'scene', 'group'))
    h = data['hist'].copy()
    n = h.shape[1]
    assert np.array_equal(current[(old != 11) & (old != 13)], old[(old != 11) & (old != 13)])
    for i in range(len(current)):
        change = (current[i] == 11).astype('int32')-(old[i] == 11).astype('int32')
        delta = np.bincount(18*scene+gt, weights=change, minlength=n*18).reshape(n, 18).astype('int64')
        h[i, :, :, 11] += delta
        h[i, :, :, 13] -= delta
    counts = []
    for i in range(6):
        take = (group == i) | ((group == i+2) if i in (2, 3) else False)
        total = np.bincount(scene[take], minlength=n)
        true = [np.bincount(scene[take & (x == gt)], minlength=n) for x in current]
        counts.append(np.stack([np.broadcast_to(total, (len(current), n)), true], -1))
    assert (h >= 0).all()
    return h, np.stack(counts, 2)


def matched(bend, edited, old, new):
    mask = edited['group'] >= 4
    key = edited['index'][mask]
    row = np.searchsorted(bend['index'], key)
    assert np.array_equal(bend['index'][row], key) and (bend['truth'][row] == 11).all()
    before, after = old[:, row], new[:, mask]
    group = edited['scene'][mask]*2+(edited['group'][mask]-4)
    n = old.shape[0]
    correct = (before == 11) & (after == 13)
    scenes = edited['hist'].shape[1]
    bins = 2*scenes
    total = np.broadcast_to(np.bincount(group, minlength=bins), (n, bins))
    hit = [np.bincount(group[x], minlength=bins) for x in correct]
    return np.stack([total, hit], -1).reshape(n, scenes, 2, 2)


def comparison(test, case, base, new, reference=None):
    record = test[case]
    original = test['bend']['labels'] if reference is None else reference['bend']
    old = record['labels'] if reference is None else reference[case]
    a, ca = metrics(record, old)
    b, cb = metrics(record, new)
    stats = s.paired_metrics(a, b)
    keys = ['miou', 'road', 'sidewalk', 'pedestrian', 'geometry']
    for i, tag in enumerate(NAMES):
        if ca[:, :, i, 0].sum():
            stats[tag] = g.bench.paired_rate(ca[:, :, i], cb[:, :, i])
            keys.append(tag)
    if case in m.pair.CASES:
        prev = matched(test['bend'], record, original, old)
        cur = matched(test['bend'], record, base, new)
        for i, tag in enumerate(('visible_both', 'hidden_both')):
            stats[tag] = g.bench.paired_rate(prev[:, :, i], cur[:, :, i])
            keys.append(tag)
    for tag in keys:
        v = stats[tag]
        values = [v['before'], v['after'], v['delta'], *v['interval'], *v['seeds']]
        yield tag, values


def report(folder, output):
    cal = inputs(folder, 'cal')
    choices = {name: tune(cal, name) for name in ('constant', 'native', 'rows', 'blurred')}
    del cal
    test = inputs(folder, 'test')
    print('Calibration', choices, flush=True)
    with output.open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['mode', 'criterion', 'road_gain', 'walk_gain', 'case', 'metric',
                    'before', 'after', 'delta', 'low95', 'high95', 'seed0', 'seed1', 'seed2'])
        for name in CONTROLS:
            for criterion, gains in choices.get(name, choices['rows']).items():
                base = labels(test['bend'], name, gains)
                for case, record in test.items():
                    new = labels(record, name, gains)
                    for tag, values in comparison(test, case, base, new):
                        w.writerow([name, criterion, *gains, case, tag, *[f'{x:.5f}' for x in values]])


if __name__ == '__main__':
    torch.set_num_threads(1)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('folder', type=Path)
    ap.add_argument('--summary', type=Path)
    args = ap.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    if args.summary:
        report(args.folder, args.summary)
    else:
        run(args.folder)
