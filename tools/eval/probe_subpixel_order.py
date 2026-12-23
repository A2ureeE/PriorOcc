"""CPU information test. Extra subpixel positions are unavailable in the current model."""
import argparse
import csv
from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np
import torch


probe = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name('probe_pixel_links.py'))))
study, sim = probe.study, probe.sim
TRAIN, TEST = range(150000, 150036), range(152000, 152048)


def relative_order(depth, labels, classes):
    """Signed probability that a draw of class c is farther than a non-c draw."""
    count = torch.zeros(len(labels), classes).scatter_add_(1, labels, torch.ones_like(depth))
    votes = (depth[:, :, None] - depth[:, None, :]).sign().sum(2)
    total = torch.zeros_like(count).scatter_add_(1, labels, votes)
    # Within-class comparisons cancel. Single-class cells carry no order.
    return total / (count * (depth.size(1) - count)).clamp_min(1)


def spatial_order(seed, noise, rotate=False, resolution=8, soft=False):
    """Keep 20 depth and 20 semantic samples disjoint. Never use the 24 test rays."""
    z, y = sim.render(seed, varied=noise == 'yaw')
    dep, sem, _ = sim.pixel_split(seed)
    def ids(mask):
        return mask.reshape(sim.H, 8, sim.W, 8).transpose(1, 2).reshape(-1, 64).nonzero()[:, 1].reshape(-1, 20)
    def sample(value, idx):
        cells = value.reshape(sim.H, 8, sim.W, 8).transpose(1, 2).reshape(-1, 64)
        return cells.gather(1, idx)
    i, j = ids(dep), ids(sem)
    if soft:
        # Stream only two sets of histograms at the coarser resolution.
        size = 8 // resolution
        bins = ((sample(z, i) - 1.) / .5).floor().long()
        def histogram(idx, values, dim):
            pos = (idx // 8 // size) * resolution + (idx % 8 // size)
            h = torch.zeros(len(idx), resolution**2 * dim)
            return h.scatter_add_(1, pos*dim + values, torch.ones_like(values).float()).view(
                len(idx), resolution**2, dim)
        p, q = histogram(i, bins, sim.D), histogram(j, sample(y, j), sim.C)
        order = sim.ray.subcell_preference(p, q)
        return order.T.reshape(1, sim.C, sim.H, sim.W)
    xy = torch.stack((torch.arange(64) % 8, torch.arange(64) // 8), 1).float()
    xy = (xy / (8 // resolution)).floor()
    dist = (xy[:, None] - xy[None]).square().sum(2)[j[:, :, None], i[:, None, :]]
    nearest = (dist == dist.amin(2, keepdim=True)).float()
    bins = ((sample(z, i) - 1.) / .5).floor()
    d = (nearest * bins[:, None, :]).sum(2) / nearest.sum(2)
    if rotate:
        d = d.roll(10, 1)
    order = relative_order(d, sample(y, j), sim.C)
    return order.T.reshape(1, sim.C, sim.H, sim.W)


def supervision(seed):
    """Use paired classes and ranges only on the 24 training labels."""
    s, p, q, _ = probe.encode(seed, 'clean')
    ix = s.cell.argsort(stable=True).view(-1, 24)
    y, depth = s.y[ix], s.d[ix].float()
    order = relative_order(depth, y, sim.C)
    freq = torch.zeros_like(order).scatter_add_(1, y, torch.ones_like(depth)) / 24.
    def feature(a):
        return a.T.reshape(1, sim.C, sim.H, sim.W)
    return p, q, feature(freq), feature(order)


def adapt(rows, mode, seed):
    """Adjust the same early logits. Never pass spatial samples to inference."""
    torch.manual_seed(271 + seed)
    net = torch.nn.Conv2d(17, 17, 3, padding=1, bias=False)
    torch.nn.init.zeros_(net.weight)
    moments = [(torch.zeros_like(w), torch.zeros_like(w)) for w in net.parameters()]
    for step in range(1, 241):
        ids = torch.randint(len(TRAIN), (3,))
        p, q, freq, target = [v[ids] for v in rows]
        logq = (q.log() + net(q)).log_softmax(1)
        loss = -(freq * logq).sum(1).mean()
        if mode == 'transfer':
            valid = (freq > 0) & (freq < 1)
            order = sim.ray.local_order(p, logq.exp())
            loss = loss + (order[valid] - target[valid]).square().mean()
        probe.update(net, moments, loss, .018, step)
    return net.eval()


def transfer(mode, directory):
    rows = [torch.cat(vals) for vals in zip(*(supervision(i) for i in TRAIN))]
    results = {n: [] for n in probe.NOISE}
    for seed in range(probe.SEEDS):
        prior = adapt(rows, mode, seed)
        def dataset(ids, noise):
            return study.prepare(ids, 'subcell-balanced-lean', noise, perturbed=True, dense=True,
                                 volume=True, prior_filter=prior)
        net = study.fit(dataset(TRAIN, 'clean'), seed, probe.STEPS, grouped=True, stratified=True)
        for noise in probe.NOISE:
            hist = study.evaluate(net, dataset(TEST, noise))
            print(mode, seed, noise, study.metrics(hist.sum(0))['miou'], flush=True)
            results[noise].append(hist)
    np.savez_compressed(directory/(mode+'.npz'), **results)


def run(mode, directory):
    resolution = int(mode[-1]) if mode.startswith(('tiles', 'soft')) else 8
    def dataset(ids, noise, rotate=False):
        def pairing(seed, condition):
            return spatial_order(seed, condition, rotate, resolution, soft=mode.startswith('soft'))
        return study.prepare(ids, 'subcell-balanced-lean', noise, perturbed=True, dense=True,
                             volume=True, within_cell=None if mode == 'local' else pairing)
    train = dataset(TRAIN, 'clean')
    nets = [study.fit(train, seed, probe.STEPS, grouped=True, stratified=True)
            for seed in range(probe.SEEDS)]
    result = {}
    for noise in probe.NOISE:
        for rotate in ([False, True] if mode == 'pixel' else [False]):
            key = noise + ('_rotated' if rotate else '')
            val = dataset(TEST, noise, rotate)
            result[key] = np.stack([study.evaluate(net, val) for net in nets])
            print(mode, key, study.metrics(result[key].sum(1))['miou'], flush=True)
    np.savez_compressed(directory/(mode+'.npz'), **result)


def summarize(directory, output):
    with output.open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['condition', 'base', 'candidate', 'metric', 'before', 'after', 'delta',
                         'low95', 'high95', *[f'delta_seed{i}' for i in range(probe.SEEDS)]])
        for left, right in (('local', 'pixel'), ('local', 'tiles2'), ('local', 'tiles4'),
                            ('local', 'soft2'), ('local', 'soft4'), ('semantic', 'transfer')):
            with np.load(directory/(left+'.npz')) as a, np.load(directory/(right+'.npz')) as b:
                for noise in probe.NOISE:
                    probe.write_comparison(writer, noise, left, right, study.paired_metrics(a[noise], b[noise]))
                    if right == 'pixel':
                        scores = study.paired_metrics(b[noise+'_rotated'], b[noise])
                        probe.write_comparison(writer, noise, 'rotated', right, scores)


if __name__ == '__main__':
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--mode', choices=('local', 'pixel', 'tiles2', 'tiles4', 'soft2', 'soft4',
                                           'semantic', 'transfer'))
    parser.add_argument('--summary', type=Path)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    if args.mode:
        (transfer if args.mode in ('semantic', 'transfer') else run)(args.mode, args.directory)
    if args.summary:
        summarize(args.directory, args.summary)
    if not args.mode and not args.summary:
        parser.error('Choose --mode or --summary')
