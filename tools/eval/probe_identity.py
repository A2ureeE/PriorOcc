"""Identify which part of the lost non-ground signal helps road recognition."""
import argparse
import csv
from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np
import torch

road = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name('probe_road_loss.py'))))
s = road.s
MODES = ('bounded', 'restore', 'anonymous', 'displaced')


def distribute(delta, mode):
    """Change only the positive addition to non-ground readout channels."""
    if mode == 'restore':
        return delta
    if mode == 'anonymous':
        # Independence model with the same channel sums and same local amount.
        marginal = delta.sum((1, 2), keepdim=True)
        return delta.sum(-1, keepdim=True) * (marginal / marginal.sum(-1, keepdim=True).clamp_min(1e-12))
    if mode == 'displaced':
        return delta.roll(delta.shape[2]//2, 2)
    raise ValueError(mode)


def intervene(dense, sparse, mode):
    if mode == 'bounded':
        return road.combine(dense, sparse, mode)
    if mode == 'restore':
        return road.combine(dense, sparse, 'non_ground')
    c, x, side, gain = sparse
    hit = x * gain
    _, full, _, full_gain = dense
    diff = full * full_gain - hit
    diff[..., [road.ROAD, road.WALK]] = 0.
    real = diff[:, 1:-1, 1:-1]
    target = hit[:, 1:-1, 1:-1]
    target.add_(real.clamp_max(0.) + distribute(real.clamp_min(0.), mode))
    return torch.cat((c, hit+side, hit-side), -1).reshape(-1, 36)


def run(folder, label):
    train, test = road.SPLITS[label]
    nets = road.fit(road.probe.dataset(train, 'clean', 'dense', []))
    data, dense = road.inputs(test, 'dense')
    other, sparse = road.inputs(test, 'bounded')
    assert torch.equal(data.col, other.col) and torch.equal(data.target, other.target)
    del other
    hidden = road.ground(test)[:, 3].astype(bool)
    result = {}
    for mode in MODES:
        data.features = intervene(dense, sparse, mode)
        h, preds = road.audit(nets, data)
        result[mode] = h.sum(2)
        result[mode+'_hidden'] = (preds[:, hidden] == 11).mean(1)*100.
        m = s.metrics(h.sum((1, 2)))
        print(label, mode, *(f'{k}={m[k].mean():.4f}' for k in ('road','miou')),
              'hidden recall', result[mode+'_hidden'], flush=True)
    np.savez_compressed(folder/f'identity_{label}.npz', **result)


def summarize(folder, output):
    with output.open('w', newline='') as f:
        out = csv.writer(f, lineterminator='\n')
        out.writerow(['split', 'mode', 'miou', 'road', 'hidden_recall', 'sidewalk',
                      'pedestrian', 'geometry', 'road_vs_anonymous', 'low95', 'high95'])
        for label in road.SPLITS:
            with np.load(folder/f'identity_{label}.npz', allow_pickle=False) as saved:
                for mode in MODES:
                    h = saved[mode]
                    m = s.metrics(h.sum(1))
                    # Does restoring the correct composition improve on the
                    # same local amount with scene-average composition?
                    row = s.paired_metrics(saved['anonymous'], h)['road']
                    values = [m['miou'].mean(), m['road'].mean(), saved[mode+'_hidden'].mean(),
                              m['sidewalk'].mean(), m['pedestrian'].mean(), m['geometry'].mean(),
                              row['delta'], *row['interval']]
                    out.writerow([label, mode, *[f'{v:.5f}' for v in values]])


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
        for split in road.SPLITS:
            run(args.folder, split)
