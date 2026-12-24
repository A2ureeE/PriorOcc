"""Audit same-cell near/far pairs on disjoint held-out rays and actual XYZ rows."""
import argparse
import csv
from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np
import torch

probe = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name('probe_class_ownership.py'))))
s, g, sim = probe.s, probe.g, probe.s.sim
CASES = ('bend', 'yaw')
NAMES = ('both', 'near', 'far', 'swapped', 'conditional_both', 'conditional_near', 'conditional_far')


def examples(seed, case):
    scene = sim.scene(seed, varied=case == 'yaw', layout=g.bend)
    p, q, offset = s.perturb(scene.p[None], scene.q[None], seed)
    p = .90*p + .05*p.mean((-2, -1), keepdim=True) + .05/sim.D
    q = .95*q + .05/17
    ids, gt = s.volume_targets(seed, offset, case == 'yaw', layout=g.bend)
    x, y, z = sim.X[scene.test_pixels], sim.Y[scene.test_pixels], scene.test_depth
    i = ((z*x+28+offset[0])/.4).floor().long()
    j = ((z+offset[1])/.4).floor().long()
    k = ((1.6-z*y)/.4+2.5).floor().long()
    voxel = (i*s.NY+j)*s.NZ+k
    loc = torch.searchsorted(ids, voxel).clamp_max(len(ids)-1)
    valid = (i >= 0) & (i < s.NX) & (j >= 0) & (j < s.NY) & (k >= 0) & (k < s.NZ)
    # A surface may fall just outside the object after 0.4m discretization.
    valid &= (ids[loc] == voxel) & (gt[loc] == scene.y)
    key = scene.cell[valid].double()*50 + z[valid]
    rows = torch.where(valid)[0][key.argsort(stable=True)]
    cell, label, d = scene.cell[rows], scene.y[rows], scene.d[rows]
    n = torch.bincount(cell, minlength=sim.H*sim.W)
    start = n.cumsum(0)-n
    near = start[cell]
    eligible = (d > d[near]) & (label != label[near])
    far = torch.full_like(n, len(cell))
    far.scatter_reduce_(0, cell[eligible], torch.where(eligible)[0], reduce='amin')
    keep = far < len(cell)
    pair = torch.stack((start[keep], far[keep]), 1)
    return SimpleNamespace(p=p, q=q, cell=cell[pair], depth=d[pair], label=label[pair],
                           position=loc[rows[pair]], size=len(ids))


def conditional(scene, mode):
    a, _ = probe.split(scene.p, scene.q, mode)
    q = scene.q[0].flatten(1).T[scene.cell]
    tilt = a.tilt[0].flatten(1).T[scene.cell]
    rank = a.rank[0].flatten(1)[scene.depth, scene.cell]
    return (q*(1+rank[..., None]*tilt)).argmax(-1)


@torch.no_grad()
def audit(net, data, scenes, mode):
    pos = torch.cat([x.position+int(i) for x, i in zip(scenes, np.cumsum([0, *data.counts[:-1]]))])
    truth = torch.cat([x.label for x in scenes])
    if not torch.equal(data.target[pos, 1], truth):
        raise ValueError('Ray and volume labels disagree')
    pred = net(data, pos.flatten()).argmax(-1).view_as(truth)
    im = torch.cat([conditional(x, mode) for x in scenes])
    hit, direct = pred == truth, im == truth
    scores = torch.stack((hit.all(1), hit[:, 0], hit[:, 1], (pred == truth.flip(1)).all(1),
                          direct.all(1), direct[:, 0], direct[:, 1]), 1)
    lengths = [len(x.position) for x in scenes]
    return np.stack([torch.stack([torch.full((len(NAMES),), len(x)), x.sum(0)], -1).numpy()
                     for x in scores.split(lengths)])


def run(folder):
    train = probe.dataset(probe.TRAIN, 'bend', 'directional')
    nets = g.road.fit(train)
    del train
    for case in CASES:
        scenes = [examples(seed, case) for seed in probe.TEST]
        result = {}
        for mode in ('independent', 'ordered', 'reverse', 'directional'):
            data = probe.dataset(probe.TEST, case, mode)
            if data.counts != [x.size for x in scenes]:
                raise ValueError('Inconsistent scenes')
            result[mode] = np.stack([audit(net, data, scenes, mode) for net in nets])
            totals = result[mode].sum(1)
            print(case, mode, totals[0, 0, 0], (100*totals[..., 1]/totals[..., 0]).mean(0).round(3),
                  flush=True)
            del data
        np.savez_compressed(folder/f'pairs_{case}.npz', **result)


def summarize(folder, output):
    with output.open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['case', 'pairs', 'from', 'to', 'metric', 'before', 'after', 'delta',
                         'low95', 'high95'])
        for case in CASES:
            with np.load(folder/f'pairs_{case}.npz', allow_pickle=False) as data:
                for src in ('independent', 'ordered', 'reverse'):
                    for i, name in enumerate(NAMES):
                        a, b = (data[mode][:, :, i] for mode in (src, 'directional'))
                        row = g.bench.paired_rate(a, b)
                        values = [row['before'], row['after'], row['delta'], *row['interval']]
                        writer.writerow([case, int(a[0, :, 0].sum()), src, 'directional', name,
                                         *[f'{x:.5f}' for x in values]])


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
