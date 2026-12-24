"""Trace same near/far pairs before and after lifting, with a fixed classifier.

Per-pair agreement at two stages does not by itself imply mediation.
The conditional image scores use the true depth bin only for measurement.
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
probe, s = audit.probe, audit.s
g, r = probe.g, probe.r
MASKS = ('all', 'both_xy', 'other_xy', 'both_xyz', 'in_patch', 'outside_patch',
         'both_correct', 'newly_correct', 'newly_wrong', 'both_wrong')


def support(seed, scene, cols, levels):
    """Where does this input ray's true bin land relative to its target voxel?"""
    pos = scene.position
    local = cols[pos] % ((s.NX+2)*(s.NY+2))
    target = torch.stack((local//(s.NY+2)-1, local%(s.NY+2)-1, levels[pos]), -1)
    rng = torch.Generator().manual_seed(843105 + seed)
    offset = .4*torch.rand(2, generator=rng) - .2
    origins = s.frustum()[0] + F.pad(offset, (0, 1))
    xyz = r.place_within_cell(origins, r.neighbor_offsets(scene.p))
    xyz = xyz.view(s.sim.D, -1, 3)[scene.depth, scene.cell]
    ijk = ((xyz-xyz.new_tensor([-28., 0., -1.]))/.4).floor().long()
    xy = (ijk[..., :2]-target[..., :2]).abs().amax(-1)
    valid = ((ijk >= 0) & (ijk < ijk.new_tensor([s.NX, s.NY, s.NZ]))).all(-1)
    exact = ((xy == 0) & valid).all(1)
    same = ((ijk == target).all(-1) & valid).all(1)
    patch = ((xy <= 1) & valid).all(1)
    return torch.stack((torch.ones_like(exact), exact, ~exact, same, patch, ~patch), 1)


@torch.no_grad()
def measure(nets, case, scenes, mode):
    hits = []
    def read(x, side):
        hits.append(x)
        return g.bench.read('balanced', x, side)
    data = s.prepare(probe.TEST, 'subcell-balanced-lean', 'yaw' if case == 'yaw' else 'clean',
                     perturbed=True, dense=True, volume=True, layout=g.bend,
                     split_override=lambda _, p, q: probe.split(p, q, mode), surface_reader=read)
    rows = torch.cat([x.position+int(i) for x, i in zip(scenes, np.cumsum([0, *data.counts[:-1]]))])
    truth = torch.cat([x.label for x in scenes])
    if not torch.equal(data.target[rows, 1], truth):
        raise ValueError('Wrong alignment')
    matched = torch.stack([net(data, rows.flatten()).argmax(-1).view_as(truth) for net in nets])
    actual = (matched == truth).all(-1)
    image = (torch.cat([audit.conditional(x, mode) for x in scenes]) == truth).all(-1)
    pos = data.col[rows]
    mass = g.samples(torch.cat(hits).argmax(1), pos)
    raw = (mass == truth).all(-1)
    plus, minus = data.features[pos][..., 2:].chunk(2, -1)
    balanced = ((plus+minus).argmax(-1) == truth).all(-1)
    masks = torch.cat([support(seed, x, col, z) for seed, x, col, z in zip(
        probe.TEST, scenes, data.col.split(data.counts), data.target[:, 0].split(data.counts))])
    return (image, raw, balanced, actual), masks


def run(folder):
    train = probe.dataset(probe.TRAIN, 'bend', 'directional')
    nets = g.road.fit(train)
    del train
    for case in audit.CASES:
        scenes = [audit.examples(seed, case) for seed in probe.TEST]
        old, geometry = measure(nets, case, scenes, 'ordered')
        new, check = measure(nets, case, scenes, 'directional')
        assert torch.equal(geometry, check)
        a, b = old[0], new[0]
        masks = torch.cat([geometry, torch.stack((a & b, ~a & b, a & ~b, ~a & ~b), 1)], 1)
        lengths = [len(x.cell) for x in scenes]
        def counts(x, y):
            x, y = [v.expand(len(nets), -1) for v in (x, y)]
            columns = torch.stack([torch.ones_like(x), x, y, ~x & y, x & ~y], -1)
            return np.stack([np.einsum('nm,snk->smk', flag.numpy().astype(np.int64), v.numpy())
                             for flag, v in zip(masks.split(lengths), columns.split(lengths, dim=1))], 1)
        result = {name: counts(x, y) for name, x, y in
                  zip(('conditional', 'column', 'balanced', 'voxel'), old, new)}
        np.savez_compressed(folder/f'transfer_{case}.npz', **result)


def summarize(folder, output):
    with output.open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['case', 'group', 'stage', 'pairs', 'before', 'after', 'delta',
                         'low95', 'high95', 'gained', 'lost'])
        for case in audit.CASES:
            with np.load(folder/f'transfer_{case}.npz', allow_pickle=False) as data:
                for i, group in enumerate(MASKS):
                    for name in data.files:
                        counts = data[name][:, :, i]
                        if not counts[..., 0].sum():
                            continue
                        v = g.bench.paired_rate(counts[..., :2], counts[..., [0, 2]])
                        total = counts.sum(1).mean(0)
                        assert abs(total[2]-total[1]-total[3]+total[4]) < 1e-6
                        row = [v['before'], v['after'], v['delta'], *v['interval'], *total[3:]]
                        writer.writerow([case, group, name, int(total[0]), *[f'{x:.5f}' for x in row]])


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
