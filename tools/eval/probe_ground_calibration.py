"""Compare 2D support and predicted-3D votes at equal calibration cost.

A fixed slope/intercept per fit. Ground-truth groups are used only to select
parameters on calibration scenes and to measure the final errors.
"""
import argparse
from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np
import torch

g = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name('probe_ground_context.py'))))
CAL = dict(bend=range(270000, 270016), median=range(271000, 271016))
TEST = range(274000, 274064)
CASES = ('bend', 'junction', 'median', 'leak')
POLICIES = ('vote', 'along', 'peak')
SLOPES = (0., .125, .25, .5, 1., 2., 4.)
BIAS = torch.arange(-120, 121)/20


def collect(net, data, pair, ids, group):
    labels, take, col, margin, vote = g.predictions(net, data, len(ids))
    # Thin structures might have a strong pixel but lose by voting area.
    peak = torch.nn.functional.max_pool2d(pair, (21, 7), 1, (10, 3))
    contrast = peak[:, 0].log1p() - peak[:, 1].log1p()
    fields = dict(vote=vote, along=g.samples(g.r.ground_context(pair, 'along', False), col),
                  peak=g.samples(contrast, col))
    truth = data.target[:, 1]
    subgroup = torch.full_like(truth, -1)
    subgroup[(truth == 11) | (truth == 13)] = group % 6
    return SimpleNamespace(labels=labels, take=take, margin=margin, fields=fields,
                           truth=truth[take], original=labels[take], subgroup=subgroup[take],
                           fixed=torch.bincount(truth[~take]*18+labels[~take], minlength=324).view(18, 18))


def sweep(sample, policy, slope, bias=BIAS):
    """Compute all confusion matrices and per-group recall constraints exactly.

    The classifier assigns a tie to road. At a given slope the number of
    predicted sidewalks is the rank of -bias in the sorted margins.
    """
    h = sample.fixed.repeat(len(bias), 1, 1)
    margin = sample.margin + slope*sample.fields[policy]

    def walk(mask):
        return torch.searchsorted(margin[mask].sort().values, -bias)

    for c in sample.truth.unique():
        mask = sample.truth == c
        n = walk(mask)
        h[:, c, 13] += n
        h[:, c, 11] += mask.sum()-n
    ok = torch.ones(len(bias), dtype=torch.bool)
    for i in range(6):
        mask = sample.subgroup == i
        n = walk(mask)
        old = (sample.original[mask] == 13).sum()
        ok &= (n <= old if i < 2 else n >= old)
    return h.numpy(), ok.numpy()


def choose(samples, policy):
    rows = []
    for k in SLOPES:
        curves = [sweep(x, policy, k) for x in samples]
        score = g.s.metrics(sum(h for h, _ in curves))['miou']
        keep = np.logical_and.reduce([valid for _, valid in curves])
        for i, b in enumerate(BIAS.tolist()):
            rows.append((float(score[i]), bool(keep[i]), k, b))

    def best(guard):
        # If scores tie, prefer smaller corrections. Zero always reproduces baseline.
        row = max((x for x in rows if x[1] or not guard), key=lambda x: (x[0], -x[2], -abs(x[3])))
        return row[2:]
    return best(False), best(True)


def run(folder):
    train, _ = g.dataset(g.TRAIN, 'bend')
    nets = g.road.fit(train)
    del train
    samples = [[] for _ in nets]
    for case, ids in CAL.items():
        data, pair = g.dataset(ids, case)
        group = g.groups(ids, data, case)
        for fit, net in zip(samples, nets):
            fit.append(collect(net, data, pair, ids, group))
        del data
    settings = {p: np.array([choose(fit, p) for fit in samples]) for p in POLICIES}
    del samples
    print('Per fit [unconstrained, constrained] (scale, intercept)', settings, flush=True)
    for case in CASES:
        data, pair = g.dataset(TEST, case)
        group = g.groups(TEST, data, case)
        result = dict(test=np.array(TEST), **settings)
        for i, net in enumerate(nets):
            x = collect(net, data, pair, TEST, group)
            changes = dict(base=(x.margin, 0.), fixed=(x.margin, x.fields['along']))
            for p in POLICIES:
                for suffix, (k, b) in zip(('_max', '_guard'), settings[p][i]):
                    changes[p+suffix] = (x.margin + k*x.fields[p], b)
            for key, (margin, delta) in changes.items():
                pred = x.labels.clone()
                pred[x.take] = g.r.ground_labels(x.original, margin, delta)
                if key == 'base' and not torch.equal(x.labels, pred):
                    raise ValueError('Changed original labels')
                result.setdefault(key, []).append(g.histograms(data, pred, len(TEST)))
                result.setdefault(key+'_counts', []).append(g.counts(data, pred, group, len(TEST)))
        np.savez_compressed(folder/f'guard_{case}.npz', **result)
        print(case, 'complete', flush=True)
        del data


def summarize(folder, output):
    pairs = [('base', 'fixed')]
    for suffix in ('_max', '_guard'):
        pairs += [('base', p+suffix) for p in POLICIES]
        pairs += [('vote'+suffix, p+suffix) for p in ('along', 'peak')]
    g.paired_report(folder, output, CASES, TEST, 'guard', pairs)


if __name__ == '__main__':
    torch.set_num_threads(1)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('folder', type=Path)
    ap.add_argument('--summary', type=Path)
    args = ap.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    if args.summary:
        summarize(args.folder, args.summary)
    else:
        run(args.folder)
