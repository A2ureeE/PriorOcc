"""Test ground supervision inside the original 18-way readout, with no test-time teacher."""
import argparse
from pathlib import Path
import runpy
from types import SimpleNamespace

import torch
from torch.nn import functional as F


r = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name('probe_ground_refit.py'))))
p, g, s, m = r.p, r.g, r.s, r.m
TEST = range(351000, 351064)
MODES = ('base', 'whole', 'local', 'full_local', 'guided', 'permuted')


def redistribute(values, groups):
    """Normalize weights separately for each scene and true ground class."""
    mass = values.new_zeros(2*len(r.FIT)).scatter_add_(0, groups, values)
    count = torch.bincount(groups, minlength=len(mass))
    mean = mass[groups]/count[groups]
    return torch.where(mean > 1.e-6, values/mean.clamp_min(1.e-6), 1.)


def priority(data, guidance, level, seed):
    gt = data.target[:, 1]
    mask = (gt[level] == 11) | (gt[level] == 13)
    selection = level[mask]
    target = gt[selection] == 13
    loc = data.col[selection]
    plane = (s.NX+2)*(s.NY+2)
    cell = loc % plane
    xy = torch.stack([cell//(s.NY+2)-1, cell%(s.NY+2)-1], 1)
    scene = loc//plane
    groups = 2*scene+target.long()
    boundary = torch.zeros_like(target, dtype=torch.float)
    for i in range(len(r.FIT)):
        take = scene == i
        boundary[take] = 1-p.local_fraction(xy[take], target[take], (s.NY, s.NX))
    # Favor locations where the teacher actually supports the ground truth.
    signed = guidance[mask]*torch.where(target, 1., -1.)
    evidence = (signed*.5).tanh().relu()
    local = redistribute(boundary, groups)
    guided = redistribute(boundary*evidence, groups)
    shuffled = guided.clone()
    generator = torch.Generator().manual_seed(9135+seed)
    for i in range(2*len(r.FIT)):
        rows = torch.where(groups == i)[0]
        shuffled[rows] = guided[rows[torch.randperm(len(rows), generator=generator)]]
    def expand(w):
        delta = torch.zeros_like(gt, dtype=torch.float)
        delta[selection] = w-1.
        return delta
    return dict(local=expand(local), guided=expand(guided), permuted=expand(shuffled))


def objective(data, mode, changes):
    def training_loss(base, scores, rows):
        labels = data.target[rows, 1]
        if mode == 'whole':
            error = F.cross_entropy(scores, labels, reduction='none')
        else:
            error = F.softplus((scores[:, 13]-scores[:, 11])*torch.where(labels == 13, -1., 1.))
        key = 'local' if mode in ('whole', 'full_local') else mode
        alpha = 1. if mode == 'full_local' else .5
        return base+alpha*(changes[key][rows]*error).mean()
    return training_loss


def train():
    data = m.dataset(r.FIT, 'cross_train', 'baseline')
    train_set = p.training()
    ids = torch.where(data.target[:, 0] == r.LEVEL)[0]
    nets = []
    for seed, teacher_seed in enumerate(p.SEEDS):
        teacher = p.fit(train_set, teacher_seed, 'exchange')
        changes = priority(data, r.teacher(teacher, data, ids), ids, seed)
        row = {}
        for mode in MODES:
            callback = None if mode == 'base' else objective(data, mode, changes)
            row[mode] = s.fit(data, seed, g.road.bench.STEPS, grouped=True,
                              stratified=True, training_loss=callback)
        nets.append(row)
        print('Fit', seed, flush=True)
    return nets


@torch.no_grad()
def score(data, case, nets, ids):
    labels = data.target[:, 1]
    ground = (labels == 11) | (labels == 13)
    scene = data.col//((s.NX+2)*(s.NY+2))
    names = 'median' if case == 'transverse' else case
    group = g.groups(ids, data, names) % 6
    result = {}
    for name, net in nets.items():
        pred = torch.cat([net(data, rows).argmax(1) for rows in torch.arange(len(labels)).split(16384)])
        hist = g.histograms(data, pred, len(ids))
        result[name] = r.summary(hist, pred[ground], labels[ground], group, scene[ground], len(ids))
    return result, (labels[ground], scene[ground], group, data.col[ground])


def run(output):
    r.report(output, TEST, [(row,) for row in train()], score)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('output', type=Path)
    args = ap.parse_args()
    torch.set_num_threads(1)
    run(args.output)
