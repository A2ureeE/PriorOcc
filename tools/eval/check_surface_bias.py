"""Check road/sidewalk separation at a matched recall on fresh calibration scenes."""
import argparse
import csv
from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np
import torch


span = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name('probe_surface_span.py'))))
plan, s, g = span.LINE, span.s, span.g
CAL = range(306000, 306032)
TEST = plan.test
CASES = ('bend', 'junction', 'median', 'transverse')
MODES = ('directional', 'along', 'square')
BIAS = np.arange(-120, 121, dtype=np.float32)/20
ZERO = len(BIAS)//2
GROUPS = ('visible_road', 'hidden_road', 'visible_walk', 'hidden_walk', 'visible_strip', 'hidden_strip')


@torch.no_grad()
def measure(net, data, group):
    logits = torch.cat([net(data, rows) for rows in torch.arange(len(data.col)).split(16384)])
    labels = logits.argmax(1)
    truth = data.target[:, 1]
    eligible = (labels == 11) | (labels == 13)
    ground = (truth == 11) | (truth == 13)
    n = len(data.counts)
    hist = g.histograms(data, labels, n)
    counts = g.counts(data, labels, group, n)
    # Only the road/sidewalk decision may change. Record the exact switch
    # point on the fixed grid of additive biases to score[11] - score[13].
    scene = data.col // ((s.NX+2)*(s.NY+2))
    cut = torch.bucketize(logits[eligible, 13]-logits[eligible, 11], torch.from_numpy(BIAS))
    semantic = (scene[eligible]*24 + truth[eligible])
    field = torch.zeros_like(truth)
    field[ground] = 18 + group % 6
    subsets = scene[eligible]*24 + field[eligible]
    valid = ground[eligible]
    bins = len(BIAS)+1
    keys = torch.cat((semantic*bins+cut, subsets[valid]*bins+cut[valid]))
    votes = torch.bincount(keys, minlength=n*24*bins).view(n, 24, bins).numpy()
    switched = votes[..., :-1].cumsum(-1)
    delta = (switched-switched[..., ZERO:ZERO+1]).astype(np.int32)
    if not np.array_equal(switched[:, :18, ZERO], hist[:, :, 11]):
        raise ValueError('Mismatch at zero bias')
    return hist, counts, delta


def run(folder, mode):
    train = span.dataset(plan.train, plan.layout, mode, plan)
    nets = g.road.fit(train)
    del train
    result = {}
    with np.load(folder/f'line_{mode}.npz', allow_pickle=False) as prev:
        for case in CASES:
            for prefix, ids in (('cal_', CAL), ('', TEST)):
                data = span.dataset(ids, case, mode, plan)
                group = g.groups(ids, data, 'median' if case == 'transverse' else case)
                for suffix, rows in zip(('', '_counts', '_delta'),
                                        zip(*(measure(net, data, group) for net in nets))):
                    key = prefix+case+suffix
                    result[key] = np.stack(rows)
                    if not prefix and suffix != '_delta' and not np.array_equal(prev[key], result[key]):
                        raise ValueError('Reference changed')
                del data
            print('Checked', mode, case, flush=True)
    np.savez_compressed(folder/f'bias_{mode}.npz', **result)


def group_changes(delta):
    # The two strip subsets are also included in the corresponding sidewalk
    # totals in g.counts. A switch to road hurts a true sidewalk, and vice versa.
    group = delta[..., 18:, :].copy()
    group[..., 2:4, :] += group[..., 4:6, :]
    group[..., 2:, :] *= -1
    return group


def at(data, key, index):
    h = data[key].copy()
    c = data[key+'_counts'].copy()
    change = data[key+'_delta'][..., index]
    h[..., 11] += change[..., :18]
    h[..., 13] -= change[..., :18]
    c[..., 1] += group_changes(change[..., None])[..., 0]
    return h, c


def choose(data, reference):
    """Fit one scalar across all four layouts and all three initializations."""
    ok = np.ones(len(BIAS), dtype=bool)
    means = []
    for case in CASES:
        key = 'cal_'+case
        # Keep sidewalk recall in each visible and hidden group (including
        # the two narrow subgroups) at least at the reference model's value.
        counts = data[key+'_counts'].sum((0, 1))
        base = reference[key+'_counts'].sum((0, 1))
        if not np.array_equal(counts[:, 0], base[:, 0]):
            raise ValueError('Different group support')
        diff = data[key+'_delta'].sum((0, 1))
        ok &= ((counts[2:, 1, None] + group_changes(diff)[2:]) >= base[2:, 1, None]).all(0)
        hist = np.repeat(data[key].sum(1)[:, None], len(BIAS), axis=1)
        delta = data[key+'_delta'].sum(1)[:, :18].transpose(0, 2, 1)
        hist[..., 11] += delta
        hist[..., 13] -= delta
        means.append(s.metrics(hist)['miou'].mean(0))
    if not ok.any():
        raise ValueError('No feasible bias in range')
    mean = np.mean(means, axis=0)
    return dict(free=int(mean.argmax()), matched=int(np.where(ok, mean, -np.inf).argmax()))


def summarize(folder, output):
    results = {}
    for mode in MODES:
        with np.load(folder/f'bias_{mode}.npz', allow_pickle=False) as data:
            results[mode] = dict(data)
    ref = results['directional']
    picks = {m: choose(results[m], ref) for m in MODES}
    print({k: {p: float(BIAS[i]) for p, i in a.items()} for k, a in picks.items()})
    with output.open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['case', 'model', 'criterion', 'ref_bias', 'bias', 'metric', 'before', 'after',
                    'delta', 'low95', 'high95', 'seed0', 'seed1', 'seed2'])
        for case in CASES:
            for mode in MODES:
                for criterion in ('free', 'matched'):
                    j = picks[mode][criterion]
                    i = ZERO if mode == 'directional' else picks['directional'][criterion]
                    base, groups = at(ref, case, i)
                    current, other = at(results[mode], case, j)
                    stats = s.paired_metrics(base, current)
                    for k, name in enumerate(GROUPS):
                        if groups[:, :, k, 0].sum():
                            stats[name] = g.bench.paired_rate(groups[:, :, k], other[:, :, k])
                    for name in ('miou', 'road', 'sidewalk', 'pedestrian', 'geometry', *GROUPS):
                        if name in stats:
                            v = stats[name]
                            row = [v['before'], v['after'], v['delta'], *v['interval'], *v['seeds']]
                            w.writerow([case, mode, criterion, BIAS[i], BIAS[j], name,
                                        *[f'{x:.5f}' for x in row]])


if __name__ == '__main__':
    torch.set_num_threads(1)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('folder', type=Path, help='Directory containing the --line experiment archives')
    ap.add_argument('--summary', type=Path)
    args = ap.parse_args()
    if args.summary:
        summarize(args.folder, args.summary)
    else:
        for name in MODES:
            run(args.folder, name)
