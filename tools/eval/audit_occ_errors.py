"""Separate false occupancy, missed occupancy and wrong class from spatial error.

Only probes valid frustum voxels. The lateral edge is defined in the ground
plane, so all road voxels do not become boundaries by construction.
"""
import argparse
import csv
from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

audit = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name('audit_class_ownership.py'))))
s, probe = audit.s, audit.probe
FREE = 17
SUBSETS = ('all', 'road', 'sidewalk', 'pedestrian', 'car', 'motorcycle', 'near', 'far',
           'hidden_road', 'visible_road')
GROUPS = ('total', 'interface', 'exterior', 'interior', 'border')
FIELDS = ('n', 'correct', 'wrong', 'miss', 'to_walk', 'to_road', 'uncertain_wrong', 'uncertain_miss',
          'nearby_wrong', 'nearby_miss', 'vertical_wrong', 'vertical_miss')
FP_FIELDS = ('n', 'from_free', 'from_class', 'adjacent_free', 'adjacent_class', 'vertical_free',
             'vertical_class', 'within_2_free', 'within_2_class', 'uncertain_free', 'uncertain_class')


def maps(col, level, truth, pred):
    flat = (col % ((s.NX+2)*(s.NY+2)))*s.NZ + level
    volume = torch.full(((s.NX+2)*(s.NY+2)*s.NZ, 2), -1, dtype=torch.long)
    volume[flat] = torch.stack([truth, pred], 1)
    hops = torch.tensor([s.NZ*(s.NY+2), -s.NZ*(s.NY+2), s.NZ, -s.NZ])
    adjacent = volume[flat[:, None]+hops]
    actual = adjacent[..., 0]
    different = (actual >= 0) & (actual != truth[:, None])
    interface = (different & (actual != FREE)).any(-1)
    outside = different.any(-1) & ~interface
    inside = (actual == truth[:, None]).all(-1)
    border = ~(interface | outside | inside)
    groups = torch.stack([torch.ones_like(inside), interface, outside, inside, border], 1)
    vertical = volume[flat[:, None]+torch.tensor([-1, 1])]
    vertical[level == 0, 0] = -1
    vertical[level == s.NZ-1, 1] = -1
    return groups, adjacent, vertical, volume.view(s.NX+2, s.NY+2, s.NZ, 2)


def count_scene(col, lvl, truth, pred, uncertain, row, hidden):
    groups, near, vertical, volume = maps(col, lvl, truth, pred)
    other = (truth != pred)
    wrong = other & (pred != FREE)
    miss = pred == FREE
    match = (near[..., 1] == truth[:, None]).any(-1)
    up = (vertical[..., 1] == truth[:, None]).any(-1)
    lost = torch.stack([torch.ones_like(other), ~other, wrong, miss, wrong & (pred == 13),
                        wrong & (pred == 11), uncertain & wrong, uncertain & miss,
                        match & wrong, match & miss, up & wrong, up & miss], 1)
    occupied = truth != FREE
    masks = [occupied, *(truth == v for v in (11, 13, 7, 4, 6)), *row.position.T,
             (truth == 11) & hidden, (truth == 11) & ~hidden]
    rows = []
    for mask in masks:
        rows.append(groups[mask].float().T @ lost[mask].float())
    # For predictions, ask if the predicted class exists within one or
    # two horizontal lattice steps at the same height. No unknown voxels vote.
    fp = (pred != FREE) & other
    free = truth[fp] == FREE
    label = pred[fp]
    same = (near[fp, :, 0] == label[:, None]).any(1)
    same_z = (vertical[fp, :, 0] == label[:, None]).any(1)
    x, y, z = ((col[fp]//(s.NY+2)) % (s.NX+2), col[fp] % (s.NY+2), lvl[fp])
    step = torch.tensor([(i, j) for i in range(-2, 3) for j in range(-2, 3)
                         if 0 < i*i+j*j <= 4])
    around = volume[(x[:, None]+step[:, 0]).clamp(0, s.NX+1),
                    (y[:, None]+step[:, 1]).clamp(0, s.NY+1), z[:, None], 0]
    within = (around == label[:, None]).any(1)
    data = torch.stack([torch.ones_like(free), free, ~free, same & free, same & ~free,
                        same_z & free, same_z & ~free, within & free, within & ~free,
                        uncertain[fp] & free, uncertain[fp] & ~free], 1)
    fps = [data.sum(0)] + [data[label == c].sum(0) for c in (11, 13, 7, 4, 6)]
    return torch.stack(rows).long().numpy(), torch.stack(fps).numpy()


@torch.no_grad()
def analyze(net, data, case, samples):
    h, counts, fp = [], [], []
    hidden = None
    if case == 'bend':
        ground = probe.g.groups(probe.TEST, data, case)
        hidden = torch.zeros_like(data.col, dtype=torch.bool)
        hidden[(data.target[:, 1] == 11) | (data.target[:, 1] == 13)] = (ground % 6 == 1)
    start = 0
    for n, sample in zip(data.counts, samples):
        end = start+n
        pred = torch.cat([net(data, rows) for rows in torch.arange(start, end).split(16384)])
        label = pred.argmax(-1)
        top = pred.softmax(-1).topk(2).values
        uncertain = top[:, 0]-top[:, 1] < .1
        lvl, truth = data.target[start:end].T
        h.append(torch.bincount(truth*18+label, minlength=324).view(18, 18).numpy())
        stats, extras = count_scene(data.col[start:end], lvl, truth, label, uncertain, sample,
                                    hidden[start:end] if hidden is not None else torch.zeros_like(label).bool())
        counts.append(stats)
        fp.append(extras)
        start = end
    return np.stack(h), np.stack(counts), np.stack(fp)


def run(folder, refs=None):
    train = probe.dataset(probe.TRAIN, 'bend', 'directional')
    nets = probe.g.road.fit(train)
    del train
    for case in ('bend', 'yaw'):
        samples = [audit.examples(seed, case) for seed in probe.TEST]
        data = probe.dataset(probe.TEST, case, 'directional')
        h, counts, fp = map(np.stack, zip(*(analyze(net, data, case, samples) for net in nets)))
        if refs:
            with np.load(refs/'ownership_directional.npz', allow_pickle=False) as old:
                if not np.array_equal(h, old[case]):
                    raise ValueError('Changed reference predictions')
        np.savez_compressed(folder/f'errors_{case}.npz', hist=h, counts=counts, fp=fp)
        print('Scored', case, flush=True)
        del data


def summarize(folder, prefix):
    with open(str(prefix)+'_targets.csv', 'w', newline='') as f, open(
            str(prefix)+'_false_positives.csv', 'w', newline='') as fp:
        targets = csv.writer(f, lineterminator='\n')
        extras = csv.writer(fp, lineterminator='\n')
        targets.writerow(['case', 'target', 'group', *FIELDS])
        extras.writerow(['case', 'prediction', *FP_FIELDS])
        for case in ('bend', 'yaw'):
            with np.load(folder/f'errors_{case}.npz', allow_pickle=False) as a:
                counts = a['counts'].sum((0, 1))
                false = a['fp'].sum((0, 1))
                if not np.array_equal(counts[:, 0], counts[:, 1:].sum(1)):
                    raise ValueError('Disjoint edge bins did not sum to the total')
                if counts[0, 0, 2] != false[0, 2]:
                    raise ValueError('Wrong-class predictions counted inconsistently')
                for i, name in enumerate(SUBSETS):
                    if case != 'bend' and name.endswith('_road'):
                        continue
                    for j, group in enumerate(GROUPS):
                        targets.writerow([case, name, group, *counts[i, j]])
                for i, name in enumerate(SUBSETS[:6]):
                    extras.writerow([case, name, *false[i]])


if __name__ == '__main__':
    torch.set_num_threads(1)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('folder', type=Path)
    ap.add_argument('--refs', type=Path)
    ap.add_argument('--summary', type=Path)
    args = ap.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    if args.summary:
        summarize(args.folder, args.summary)
    else:
        run(args.folder, args.refs)
