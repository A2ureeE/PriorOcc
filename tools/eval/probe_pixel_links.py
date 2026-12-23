"""CPU test of pixel correspondence supervision. No camera backbone or 4D metrics."""
import argparse
import csv
from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F


study = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name('probe_occ_readout.py'))))
sim = study.sim
prior = SimpleNamespace(**runpy.run_path(str(study.PLUGIN / 'models/model_utils/prior_supervision.py')))
MODES = ('pairs', 'boost', 'focal', 'balanced', 'links', 'shuffle')
TRAIN, TEST = range(140000, 140036), range(142000, 142048)
SEEDS, STEPS = 3, 900
NOISE = ('clean', 'yaw')


def encode(seed, noise):
    s = sim.scene(seed, varied=noise == 'yaw')
    p, q, offset = study.perturb(s.p[None], s.q[None], seed)
    p = .9*p + .05*p.mean((-2, -1), keepdim=True) + .05/sim.D
    q = .95*q + .05/17
    return s, p, q, offset


def measured(seed):
    """Keep only observed points agreeing with the analytic XYZ label."""
    s, p, q, offset = encode(seed, 'clean')
    x, y, d = sim.X[s.test_pixels], sim.Y[s.test_pixels], s.test_depth
    i = ((d*x + 28 + offset[0])/.4).floor().long()
    j = ((d + offset[1])/.4).floor().long()
    k = ((1.6-d*y)/.4 + 2.5).floor().long()
    ids, classes = study.volume_targets(seed, offset)
    voxel = (i*study.NY+j)*study.NZ+k
    loc = torch.searchsorted(ids, voxel).clamp_max(len(ids)-1)
    valid = (k >= 0) & (k < study.NZ) & (j >= 0) & (j < study.NY)
    valid &= (ids[loc] == voxel) & (classes[loc] == s.y)
    key = 50*s.cell[valid].double() + d[valid]
    rows = torch.where(valid)[0][key.argsort()]
    return p, q, s.cell[rows], s.d[rows], s.y[rows], loc[rows], len(ids)


def training(mode):
    rows = [measured(seed) for seed in TRAIN]
    ps, qs, cells, depths, labels, voxels, sizes = zip(*rows)
    n = sim.H*sim.W
    cell = torch.cat([c + i*n for i, c in enumerate(cells)])
    d, y = torch.cat(depths), torch.cat(labels)
    row = torch.cat([x + int(o) for x, o in zip(voxels, np.cumsum([0, *sizes[:-1]]))])
    count = torch.bincount(cell, minlength=len(TRAIN)*n)
    start = (count.cumsum(0)-count)[cell]
    index = torch.arange(len(cell))
    if mode in ('pairs', 'boost'):
        # First return and first different category at a farther depth.
        eligible = (d > d[start]) & (y != y[start])
        first = torch.full_like(count, len(cell))
        first.scatter_reduce_(0, cell[eligible], index[eligible], reduce='amin')
        keep = (index == start) | (index == first[cell])
        cell, d, y, row = [x[keep] for x in (cell, d, y, row)]
    if mode == 'shuffle':
        # Permute only the depth tags. Leave voxel indices and classes untouched.
        d = d[start + (index-start + count[cell]//2) % count[cell]]
    patches = len(TRAIN)*n
    if mode in ('links', 'shuffle'):
        weights = prior.correspondence_weights(cell, d, y, patches, sim.D)
    elif mode == 'balanced':
        freq = torch.bincount(cell*sim.C+y)[cell*sim.C+y].float()
        inv = freq.reciprocal()
        weights = inv / torch.zeros(patches).scatter_add_(0, cell, inv)[cell]
    else:
        weights = 1. / torch.bincount(cell)[cell]
    return SimpleNamespace(p=torch.cat(ps), q=torch.cat(qs), cell=cell, d=d, y=y, row=row,
                           weight=weights, mode=mode)


def predict(net, p, q):
    q = (q.log()+net(q)).softmax(1)
    rank, tilt = sim.ray.subcell_split(p, q)[0]
    return q, rank, tilt


def conditional(prediction, cell, d, y):
    q, rank, tilt = (a.permute(0, 2, 3, 1).reshape(-1, a.size(1)) for a in prediction)
    score = q[cell, y] * (1 + rank[cell, d]*tilt[cell, y])
    return -score.clamp(1e-8, 1.).log()


def update(net, moments, loss, rate, step):
    net.zero_grad()
    loss.backward()
    with torch.no_grad():
        for w, (m, v) in zip(net.parameters(), moments):
            m.lerp_(w.grad, .1)
            v.lerp_(w.grad.square(), .001)
            lr = rate * (1-.999**step)**.5 / (1-.9**step)
            w.addcdiv_(m, v.sqrt()+1e-8, value=-lr)


def fit_prior(data, seed):
    # Stand-in for adapting image logits. This convolution exists only in this test.
    torch.manual_seed(271 + seed)
    net = torch.nn.Conv2d(17, 17, 3, padding=1, bias=False)
    torch.nn.init.zeros_(net.weight)
    moments = [(torch.zeros_like(w), torch.zeros_like(w)) for w in net.parameters()]
    n = sim.H * sim.W
    image = data.cell // n
    slices = [torch.where(image == i)[0] for i in range(len(TRAIN))]
    for step in range(1, 241):
        ids = torch.randint(len(TRAIN), (3,))
        rows = [slices[i] for i in ids]
        loc = torch.cat([data.cell[x]%n + j*n for j, x in enumerate(rows)])
        ix = torch.cat(rows)
        pred = predict(net, data.p[ids], data.q[ids])
        loss = conditional(pred, loc, data.d[ix], data.y[ix])
        if data.mode not in ('pairs', 'boost'):
            loss = prior.focus_nll(loss)
        w = data.weight[ix]
        update(net, moments, (w*loss).sum()/w.sum(), .018, step)
    return net.eval()


def fit_volume(train, data, net2d, seed):
    """Keep volume sampling fixed and use separate RNG for sparse observations."""
    torch.manual_seed(seed)
    net = study.Readout(height=False, width=train.features.size(1), grouped=True)
    moments = [(torch.zeros_like(w), torch.zeros_like(w)) for w in net.parameters()]
    sizes = torch.bincount(train.target[:, 1], minlength=18)
    pool = train.target[:, 1].argsort()
    start = sizes.cumsum(0)-sizes
    assert torch.equal(train.target[data.row, 1], data.y)
    with torch.no_grad():
        im = conditional(predict(net2d, data.p, data.q), data.cell, data.d, data.y)
        # Sample a class uniformly, then a site in that class by its training weight.
        w = data.weight if data.mode not in ('pairs', 'boost') else torch.ones_like(data.weight)
        mass = torch.zeros(17).scatter_add_(0, data.y, w)
        rng = torch.Generator().manual_seed(17900 + seed)
        aux = torch.multinomial(w/mass[data.y], STEPS*128, True, generator=rng).view(STEPS, -1)
    for step in range(1, STEPS+1):
        cls = torch.multinomial(sizes.float().sqrt(), 1024, replacement=True)
        rows = pool[start[cls]+(torch.rand(1024)*sizes[cls]).long().minimum(sizes[cls]-1)]
        weights = torch.ones(18)
        if data.mode == 'boost' and step > STEPS//2:
            weights[[6, 7]] = 2.
        ix = aux[step-1]
        score = net(train, torch.cat((rows, data.row[ix])))
        ce = F.cross_entropy(score[:1024], cls, weight=weights)
        vol = F.cross_entropy(score[1024:], data.y[ix], reduction='none')
        joint = torch.logaddexp(im[ix], vol)-np.log(2)
        if data.mode not in ('pairs', 'boost'):
            joint = prior.focus_nll(joint)
        update(net, moments, ce + .1*joint.mean(), .004, step)
    return net.eval()


@torch.no_grad()
def patch_report(net, noise):
    counts = []
    for seed in TEST:
        s, p, q, _ = encode(seed, noise)
        q, r, t = (a[0].flatten(1) for a in predict(net, p, q))
        score = q[:, s.cell] * (1 + t[:, s.cell] * r[s.d, s.cell])
        hit = score.argmax(0) == s.y
        key = s.cell*sim.C + s.y
        count = torch.bincount(key)[key]
        w = s.mixed.float()/count
        rare = w*(count <= 6)
        counts.append([w.sum(), (w*hit).sum(), rare.sum(), (rare*hit).sum()])
    return np.asarray(counts, dtype=float)


def run(mode, directory):
    data = training(mode)
    result = {key: [] for noise in NOISE for key in (noise, noise+'_patch')}
    for seed in range(SEEDS):
        net = fit_prior(data, seed)
        def subset(ids, noise):
            return study.prepare(ids, 'subcell-balanced-lean', noise, perturbed=True,
                                 dense=True, volume=True, prior_filter=net)
        vol = fit_volume(subset(TRAIN, 'clean'), data, net, seed)
        for noise in NOISE:
            hist = study.evaluate(vol, subset(TEST, noise))
            result[noise].append(hist)
            patch = patch_report(net, noise)
            result[noise+'_patch'].append(patch)
            metrics = study.metrics(hist.sum(0))
            print(mode, seed, noise, [round(float(metrics[k]), 2)
                  for k in ('miou', 'pedestrian', 'motorcycle', 'car', 'truck')],
                  'minority', round(100*patch[:, 3].sum()/patch[:, 2].sum(), 2), flush=True)
    np.savez_compressed(directory/(mode + '.npz'), **result)


def curve(output):
    def dataset(start, n):
        return study.prepare(range(start, start+n), 'subcell-balanced-lean', 'clean',
                             perturbed=True, dense=True, volume=True)
    train, val = dataset(130000, 36), dataset(131000, 32)
    keys = ('miou', *study.NAMES, 'ped_precision', 'ped_recall')
    with output.open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['seed', 'step', *keys])
        def monitor(net, step):
            if step in (200, 400, 800, 1200, 1600, 2400):
                row = study.metrics(study.evaluate(net, val).sum(0))
                writer.writerow([seed, step, *[f'{row[k]:.5f}' for k in keys]])
        for seed in range(SEEDS):
            study.fit(train, seed, 2400, grouped=True, stratified=True, monitor=monitor)


def patch_metrics(a, b, draws=2048):
    if a.shape != b.shape or not np.allclose(a[..., ::2], b[..., ::2]):
        raise ValueError('Mismatched patch supports')
    n = a.shape[1]
    weights = np.random.default_rng(9381).multinomial(n, np.full(n, 1./n), size=draws)
    weights = np.vstack((np.ones(n), weights))
    result = {}
    for i, name in ((0, 'mixed'), (2, 'minority')):
        support = weights @ a[:, :, i].T
        x, y = (100 * (weights @ r[:, :, i+1].T) / support for r in (a, b))
        diff = y - x
        result[name] = dict(before=x[0].mean(), after=y[0].mean(), delta=diff[0].mean(),
                            seeds=diff[0], interval=np.quantile(diff[1:].mean(1), [.025, .975]))
    return result


def audit(mode, directory):
    """Change only the order at inference. Also refit one joint side control."""
    data = training(mode)
    results = {noise+'_'+name: [] for noise in NOISE
               for name in ('normal', 'independent', 'reversed', 'joint')}
    for seed in range(SEEDS):
        net = fit_prior(data, seed)

        def subset(ids, noise, sign=1., joint=False):
            return study.prepare(ids, 'subcell-balanced-lean', noise, perturbed=True, dense=True,
                                 volume=True, prior_filter=net, order_sign=sign, joint_sides=joint)
        vol = fit_volume(subset(TRAIN, 'clean'), data, net, seed)
        joint = fit_volume(subset(TRAIN, 'clean', joint=True), data, net, seed)
        for noise in NOISE:
            for name, sign in (('normal', 1.), ('independent', 0.), ('reversed', -1.), ('joint', 1.)):
                test = subset(TEST, noise, sign, name == 'joint')
                hist = study.evaluate(joint if name == 'joint' else vol, test)
                results[noise+'_'+name].append(hist)
                print(mode, seed, noise, name, 'mIoU', round(study.metrics(hist.sum(0))['miou'], 3),
                      flush=True)
    np.savez_compressed(directory/(mode+'_audit.npz'), **results)


def write_comparison(writer, noise, left, right, scores):
    for metric, row in scores.items():
        if row['interval'] is not None:
            values = [row['before'], row['after'], row['delta'], *row['interval'], *row['seeds']]
            writer.writerow([noise, left, right, metric, *[f'{v:.5f}' for v in values]])
    dropped = [name for name in study.NAMES if scores[name]['delta'] < 0]
    print(noise, left, right, 'mIoU delta', round(scores['miou']['delta'], 3), 'drops', dropped)


def summarize(directory, output, audit_modes=()):
    data = {}
    for mode in audit_modes or MODES:
        with np.load(directory/(mode+('_audit.npz' if audit_modes else '.npz')), allow_pickle=False) as archive:
            data[mode] = dict(archive)
    comparisons = [(m, 'links') for m in MODES if m != 'links'] + [('pairs', 'boost')]
    with output.open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['condition', 'base', 'candidate', 'metric', 'before', 'after', 'delta',
                         'low95', 'high95', *[f'delta_seed{i}' for i in range(SEEDS)]])
        for noise in NOISE:
            if audit_modes:
                for mode in audit_modes:
                    base = data[mode][noise+'_normal']
                    for name in ('independent', 'reversed', 'joint'):
                        scores = study.paired_metrics(base, data[mode][noise+'_'+name])
                        write_comparison(writer, noise, mode, name, scores)
                continue
            for left, right in comparisons:
                a, b = data[left], data[right]
                scores = study.paired_metrics(a[noise], b[noise])
                scores.update(patch_metrics(a[noise+'_patch'], b[noise+'_patch']))
                write_comparison(writer, noise, left, right, scores)


if __name__ == '__main__':
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('modes', nargs='*', help=', '.join(MODES))
    parser.add_argument('--summary', type=Path, help='Compare all completed runs and write a CSV')
    parser.add_argument('--curve', type=Path, help='Record the original 3D readout learning curve')
    parser.add_argument('--audit', action='store_true', help='Test ordering and joint surface sides')
    args = parser.parse_args()
    if set(args.modes) - set(MODES) or not (args.modes or args.summary or args.curve):
        parser.error('Specify modes from ' + ', '.join(MODES) + ' or --summary OUTPUT.csv')
    args.directory.mkdir(parents=True, exist_ok=True)
    for mode in args.modes:
        (audit if args.audit else run)(mode, args.directory)
    if args.summary:
        summarize(args.directory, args.summary, (args.modes or ['pairs', 'links', 'focal']) if args.audit else ())
    if args.curve:
        curve(args.curve)
