"""Matched CPU training after semantic lifting, including measured free space.

This controlled simulation uses a small BEV readout and disjoint pixel samples.
It is not a full Next training run or a nuScenes result.
"""
import argparse
import csv
import json
from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[2]
PLUGIN = ROOT / 'projects/mmdet3d_plugin'
sim = SimpleNamespace(**runpy.run_path(str(ROOT / 'tools/eval/probe_local_order.py')))
vox = SimpleNamespace(**runpy.run_path(str(PLUGIN / 'models/model_utils/voxel_contrast.py')))
pool = runpy.run_path(str(PLUGIN / 'ops/bev_pool_v2/bev_pool_cpu.py'))['bev_pool_v2_cpu']
NAMES = ('barrier', 'car', 'motorcycle', 'pedestrian', 'truck', 'road', 'sidewalk', 'wall', 'vegetation')
LABELS = (1, 4, 6, 7, 10, 11, 13, 15, 16)
NX, NY, NZ = 140, 100, 16
GRID = dict(x=[-28., 28., .4], y=[0., 40., .4], z=[-1., 5.4, 6.4])
NFEAT = 19


def visible_targets(s, offset=(0., 0.)):
    """Nearest visible surfaces and samples in front. Never label behind a hit."""
    x, y, d = sim.X[s.test_pixels], sim.Y[s.test_pixels], s.test_depth
    def project(z):
        i = ((z*x + offset[0] + 28.)/.4).floor().long()
        j = ((z + offset[1])/.4).floor().long()
        k = ((2.6 - z*y)/.4).floor().long()
        valid = (z > 0) & (i >= 0) & (i < NX) & (j >= 0) & (j < NY) & (k >= 0) & (k < NZ)
        return (((i*NY + j)*NZ + k).masked_fill(~valid, -1))
    hits, inv = project(d).unique(return_inverse=True)
    count = torch.bincount(17*inv+s.y, minlength=len(hits)*17).view(-1, 17)
    top = count.topk(2, 1)
    target = torch.full((NX*NY*NZ,), 255, dtype=torch.long)
    free = project(d - d.new_tensor([[.8], [1.6], [3.2], [6.4]]))
    target[free[free >= 0]] = 17
    # If a voxel also received a surface hit, it cannot be a free target.
    target[hits[hits >= 0]] = 255
    good = (hits >= 0) & (top.values[:, 0] > top.values[:, 1])
    target[hits[good]] = top.indices[good, 0]
    ids = torch.where(target != 255)[0]
    return ids, target[ids]


def frustum():
    v, u = torch.meshgrid(torch.arange(sim.H), torch.arange(sim.W), indexing='ij')
    z = 1.25 + .5 * torch.arange(sim.D)[:, None, None]
    y = (16*v + 7.5 - 81.5)/530
    xyz = torch.stack((z*((16*u+7.5-351.5)/530), z.expand(-1, sim.H, sim.W), 1.6-z*y), -1)
    return xyz[None, None], torch.stack((torch.ones_like(y), y))[None]


def lift(points, p, q, context, association, raw=False):
    """Two separable terms using the repository's CPU BEVPoolv2 operator."""
    xyz = points.view(-1, 3)
    ijk = ((xyz - xyz.new_tensor([-28., 0., -1.])) /
           xyz.new_tensor([.4, .4, 6.4])).floor().long()
    x, y, z = ijk.unbind(1)
    live = torch.where((x >= 0) & (x < NX) & (y >= 0) & (y < NY) & (z == 0) & (p.flatten() > 0))[0]
    bev = y[live]*NX + x[live]
    def reduce(depth, feat):
        return pool(depth, feat.permute(0, 2, 3, 1), live, live % (sim.H*sim.W), bev,
                    (1, 1, NY, NX, feat.size(1)), None, None).squeeze(2)
    base = reduce(p, torch.cat((context, q), 1))
    column = base[:, 2:]
    if association is not None:
        column = (column + reduce(p*association.rank, q*association.tilt)).clamp_min(0)
    semantic = column if raw else column / column.sum(1, keepdim=True).clamp_min(1.)
    feat = torch.cat((base[:, :2], semantic), 1)
    return feat, column


def evidence_at(evidence, ids):
    index, values = evidence
    pos = torch.searchsorted(index, ids).clamp_max(len(index)-1)
    return values[pos] * (index[pos] == ids)[:, None]


def joint_height_evidence(*inputs):
    """Experimental height correction, isolated from production inference."""
    ids, pooled = vox.sparse_height_mass(*inputs)
    _, group = torch.unique_consecutive(ids // NZ, return_inverse=True)
    col_mass = pooled.new_zeros(pooled.shape).index_add_(0, group, pooled)
    ratio = torch.log1p(NZ * pooled) - torch.log1p(col_mass[group])
    return ids, ratio * (pooled.sum(1, keepdim=True) > 0)


def perturb(p, q, seed):
    """Vary camera-to-grid phase, depth error and semantic blur in all fits."""
    rng = torch.Generator().manual_seed(843105 + seed)
    offset = .4 * torch.rand(2, generator=rng) - .2
    bias = torch.randint(-1, 2, (1, 1, sim.H, sim.W), generator=rng)
    index = torch.arange(sim.D)[None, :, None, None] + bias
    blurred = torch.zeros_like(p)
    for delta, weight in ((-1, .25), (0, .5), (1, .25)):
        blurred.scatter_add_(1, (index + delta).clamp(0, sim.D-1), p * weight)
    q = .5 * q + .5 * F.avg_pool2d(q, 3, 1, 1, count_include_pad=False)
    return blurred, q, offset


def distort(q, seed, kind):
    """Independent evaluation corruptions. The estimator never sees these offsets."""
    if kind not in ('drift', 'local', 'bias', 'jitter', 'warp'):
        return q
    rng = torch.Generator().manual_seed(62039 + seed)
    if kind == 'bias':
        # Miscalibrated class odds and an anisotropic, horizontal-only blur.
        q = .65*q + .35*F.avg_pool2d(q, (1, 3), 1, (0, 1), count_include_pad=False)
        gain = torch.randn((1, q.size(1), 1, 1), generator=rng).mul(.5).exp()
        return F.normalize(q*gain, p=1, dim=1)
    h, w = q.shape[-2:]
    v, u = torch.meshgrid(torch.arange(h), torch.arange(w), indexing='ij')
    delta = torch.rand(2, generator=rng)*2-1
    if kind == 'jitter':
        # Discrete horizontal, vertical or diagonal shifts of either sign.
        lag = int(torch.randint(8, (), generator=rng))
        lag += int(lag >= 4)
        delta = torch.tensor([lag % 3 - 1., lag // 3 - 1.])
    amount = 1. if kind != 'local' else torch.where(u < w//2, 1., -1.)
    if kind == 'warp':
        # A smooth, spatially varying displacement, independent in both axes.
        field = 2*torch.rand((1, 2, 2, 3), generator=rng) - 1
        delta = F.interpolate(field, (h, w), mode='bilinear', align_corners=True)[0]
    grid = torch.stack(((u+amount*delta[0]+.5)*2/w-1, (v+amount*delta[1]+.5)*2/h-1), -1)
    return F.grid_sample(q, grid[None], align_corners=False, padding_mode='border')


def train_order(seeds, perturbed):
    """Use the existing supervised convolutional control on training scenes only."""
    scenes = []
    for seed in seeds:
        s = sim.scene(seed)
        if perturbed:
            p, q, _ = perturb(s.p[None], s.q[None], seed)
            s.p, s.q = p[0], q[0]
        scenes.append(s)
    return sim.train(scenes, steps=300)[-1].eval()


@torch.no_grad()
def prepare(seeds, mode, noise, perturbed=False, order_net=None):
    """Cache only immutable observations. Every fit starts with fresh weights."""
    points, context = frustum()
    features, columns, targets, heights = [], [], [], []
    joint = mode.endswith('-joint')
    for j, seed in enumerate(seeds):
        s = sim.scene(seed)
        p, q = sim.inputs([s], noise)
        origin = points
        offset = (0., 0.)
        if perturbed:
            p, q, offset = perturb(p, q, seed)
            origin = points + F.pad(offset, (0, 1))
        ids, labels = visible_targets(s, offset)
        if noise == 'shared':
            # Shared calibration error is invisible to a relative alignment.
            p, q = (distort(x, seed, 'drift') for x in (p, q))
        else:
            q = distort(q, seed, noise)
        if 'anonymous' in mode or noise == 'anonymous':
            # Preserve the class histogram while destroying spatial alignment.
            q = q.mean((-1, -2), keepdim=True).expand_as(q).contiguous()
        registration = mode.split('-')[1] if '-' in mode else ''
        if registration in ('register', 'regional', 'spatial', 'adaptive', 'sharpen', 'align'):
            q = sim.ray.register_semantics(p, q, registration)
        assoc, offsets = sim.ray.subcell_split(p, q)
        if 'opposite' in mode:
            offsets = tuple(-value for value in offsets)
        if 'learned' in mode:
            assoc = sim.ray.ordered_split(p, q, order_net(torch.cat((p, q), dim=1)))
        xyz = sim.ray.place_within_cell(origin, offsets) if mode.startswith('subcell') else origin
        if 'independent' in mode:
            assoc = None
        feat, column = lift(xyz, p, q, context, assoc, raw='raw' in mode)
        if not mode.endswith('-lean'):
            project = joint_height_evidence if joint else vox.height_contrast
            evidence = project(xyz, p, q, column, GRID, NZ, assoc)
            heights.append(evidence_at(evidence, ids))
        features.append(F.pad(feat[0], (1, 1, 1, 1)).permute(2, 1, 0).contiguous())
        # Flatten padded XY with the batch dimension for sparse 3x3 reads.
        xy = ids // NZ
        columns.append((j*(NX+2) + xy//NY + 1)*(NY+2) + xy%NY + 1)
        targets.append(torch.stack((ids % NZ, labels), 1))
    return SimpleNamespace(features=torch.cat(features).view(-1, NFEAT), col=torch.cat(columns),
                           target=torch.cat(targets), height=torch.cat(heights) if heights else None, joint=joint,
                           counts=[len(x) for x in columns])


class Readout(nn.Module):
    """Sparse evaluation of a reduced-width BEVOCCHead2D-style predictor."""
    def __init__(self, height=True):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(NFEAT*9, 32), nn.ReLU(),
                                    nn.Linear(32, 64), nn.Softplus(), nn.Linear(64, NZ*18))
        self.gain = nn.Parameter(torch.zeros(17)) if height else None
        self.register_buffer('offsets', torch.tensor([i*(NY+2)+j for i in (-1, 0, 1)
                                                     for j in (-1, 0, 1)]))

    def forward(self, data, rows, disable_height=False):
        loc = data.col[rows]
        unique, inverse = loc.unique(return_inverse=True)
        patch = data.features[unique[:, None] + self.offsets].flatten(1)
        score = self.layers(patch).view(-1, NZ, 18)[inverse, data.target[rows, 0]]
        if disable_height or self.gain is None:
            return score
        if data.joint:
            correction = data.height[rows] * self.gain.tanh()
            return torch.cat((score[:, :17] + correction, score[:, 17:]), 1)
        evidence = torch.arange(len(rows)), data.height[rows]
        return vox.reclassify(score, evidence, self.gain)


def fit(data, seed, steps):
    torch.manual_seed(seed)
    net = Readout(height=data.height is not None)
    # Use core tensor operations so CPU-only installs need no optimizer extras.
    params = list(net.parameters())
    moments = [(torch.zeros_like(w), torch.zeros_like(w)) for w in params]
    counts = torch.bincount(data.target[:, 1], minlength=18).float()
    weights = (counts.max() / counts.clamp_min(1)).sqrt()
    for step in range(1, steps+1):
        rows = torch.randint(len(data.col), (1024,))
        score = net(data, rows)
        loss = F.cross_entropy(score, data.target[rows, 1], weight=weights)
        net.zero_grad()
        loss.backward()
        with torch.no_grad():
            for w, (m, v) in zip(params, moments):
                m.lerp_(w.grad, .1)
                v.lerp_(w.grad.square(), .001)
                lr = (.02 if w is net.gain else .004) * (1 - .999**step)**.5/(1-.9**step)
                w.addcdiv_(m, v.sqrt()+1e-8, value=-lr)
    return net.eval()


@torch.no_grad()
def evaluate(net, data, disable_height=False):
    pred = torch.cat([net(data, rows, disable_height).argmax(1)
                      for rows in torch.arange(len(data.col)).split(16384)])
    pairs = data.target[:, 1]*18 + pred
    return np.stack([torch.bincount(v, minlength=324).view(18, 18).numpy()
                     for v in pairs.split(data.counts)])


def metrics(hist):
    tp = hist.diagonal(axis1=-2, axis2=-1)
    union = hist.sum(-2)+hist.sum(-1)-tp
    iou = 100*tp[..., LABELS]/np.maximum(union[..., LABELS], 1)
    hit = hist[..., :17, :17].sum((-2, -1))
    miss = hist[..., :17, 17].sum(-1)
    false = hist[..., 17, :17].sum(-1)
    return dict(miou=iou.mean(-1), geometry=100*hit/np.maximum(hit+miss+false, 1),
                recall=100*hit/np.maximum(hit+miss, 1), precision=100*hit/np.maximum(hit+false, 1),
                missed=miss, false_fill=false, wrong_class=hit-tp[..., :17].sum(-1),
                **dict(zip(NAMES, np.moveaxis(iou, -1, 0))))


def paired_metrics(base, candidate, draws=2048):
    """Resample whole scenes with identical weights across fits and variants."""
    if (base.ndim != 4 or base.shape != candidate.shape or
            not np.array_equal(base.sum(-1), candidate.sum(-1))):
        raise ValueError('Mismatched evaluation scenes or target counts')
    n = base.shape[1]
    rng = np.random.default_rng(9381)
    counts = rng.multinomial(n, np.full(n, 1./n), size=draws)
    def collect(h):
        # Per-class support, predicted counts, TP and the occupied 2x2 table.
        active = list(LABELS)
        tp = h.diagonal(axis1=-2, axis2=-1)[..., active]
        hit = h[..., :17, :17].sum((-2, -1))
        union = h.sum(-2)[..., active] + h.sum(-1)[..., active] - tp
        occupied = hit + h[..., :17, 17].sum(-1) + h[..., 17, :17].sum(-1)
        num = counts @ np.concatenate([tp, hit[..., None]], axis=-1).astype(float)
        den = counts @ np.concatenate([union, occupied[..., None]], axis=-1).astype(float)
        sample = (100*num/np.maximum(den, 1)).mean(axis=0)
        return metrics(h.sum(1)), np.column_stack((sample[:, :-1].mean(1), sample[:, -1], sample[:, :-1]))
    a, xs = collect(base)
    b, ys = collect(candidate)
    bounds = np.quantile(ys-xs, [.025, .975], axis=0)
    interval = dict(zip(('miou', 'geometry', *NAMES), bounds.T.tolist()))
    return {k: dict(before=float(a[k].mean()), after=float(b[k].mean()),
                    delta=float((b[k]-a[k]).mean()), seeds=(b[k]-a[k]).tolist(),
                    interval=interval.get(k))
            for k in a}


def summarize(paths, output):
    results = {}
    protocol = None
    for path in paths:
        with np.load(path, allow_pickle=False) as archive:
            spec = json.loads(str(archive['args']))
            keys = tuple(spec[k] for k in ('train', 'test', 'steps', 'seeds', 'start')) + (
                spec.get('train_start', 0), spec.get('perturbed', False))
            if protocol is not None and keys != protocol:
                raise ValueError('Incompatible training or evaluation protocol')
            protocol = keys
            for name in archive.files:
                if name == 'args':
                    continue
                if name in results:
                    raise ValueError('Duplicate result ' + name)
                results[name] = archive[name]
    output.parent.mkdir(parents=True, exist_ok=True)
    comparisons = [('center', 'subcell'), ('subcell-independent', 'subcell'),
                   ('center-independent', 'center'), ('center-independent', 'subcell'),
                   ('center-independent', 'subcell-independent'), ('subcell', 'subcell-joint'),
                   ('subcell-joint:off', 'subcell-joint'), ('subcell:off', 'subcell'),
                   ('subcell', 'subcell-lean'), ('center-lean', 'subcell-lean'),
                   ('subcell-independent-lean', 'subcell-lean'), ('center', 'subcell-lean'),
                   ('subcell-lean', 'subcell-raw-lean'), ('center-lean', 'subcell-raw-lean'),
                   ('center-raw-lean', 'subcell-raw-lean'),
                   ('subcell-anonymous-lean', 'subcell-lean'),
                   ('subcell-independent-raw-lean', 'subcell-raw-lean'),
                   ('center-learned-lean', 'subcell-learned-lean'),
                   ('center-learned-lean', 'subcell-lean'),
                   ('subcell-learned-lean', 'subcell-lean'),
                   ('subcell-opposite-lean', 'subcell-lean')]
    for suffix in ('', '-lean'):
        for ref, candidate in (('', 'register'), ('', 'sharpen'), ('', 'align'),
                               ('sharpen', 'register'), ('align', 'register'),
                               ('', 'regional'), ('register', 'regional'), ('sharpen', 'regional'),
                               ('', 'spatial'), ('align', 'spatial'), ('spatial', 'regional'),
                               ('', 'adaptive'), ('regional', 'adaptive'), ('sharpen', 'adaptive'),
                               ('register', 'adaptive'), ('spatial', 'adaptive')):
            comparisons.append(('subcell' + ('-' + ref if ref else '') + suffix,
                                'subcell-' + candidate + suffix))
    with output.open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['noise', 'base', 'candidate', 'metric', 'before', 'after', 'delta',
                         'scene_ci025', 'scene_ci975', *['delta_seed_'+str(i) for i in range(protocol[3])]])
        for noise in sorted({key.split('/')[1] for key in results}):
            for ref, candidate in comparisons:
                left = ref.split(':')[0] + '/' + noise + ('/off' if ':' in ref else '/on')
                right = candidate + '/' + noise + '/on'
                if left not in results or right not in results:
                    continue
                stats = paired_metrics(results[left], results[right])
                for key, row in stats.items():
                    ci = row['interval'] or ['', '']
                    writer.writerow([noise, ref, candidate, key, row['before'], row['after'],
                                     row['delta'], *ci, *row['seeds']])
                print(noise, ref, '->', candidate,
                      [round(stats[k]['delta'], 3) for k in ('miou','geometry','pedestrian','motorcycle')],
                      'mIoU CI', np.round(stats['miou']['interval'], 3))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--modes', nargs='+', default=['center', 'subcell', 'subcell-joint'],
                    choices=['center', 'center-joint', 'subcell', 'subcell-joint', 'center-independent',
                             'center-lean', 'subcell-lean', 'subcell-independent-lean',
                             'subcell-independent', 'subcell-independent-joint',
                             'subcell-raw-lean', 'center-raw-lean', 'subcell-independent-raw-lean',
                             'subcell-anonymous-lean', 'center-learned-lean',
                             'subcell-learned-lean', 'subcell-opposite-lean',
                             'subcell-register-lean', 'subcell-align-lean', 'subcell-sharpen-lean',
                             'subcell-register', 'subcell-align', 'subcell-sharpen',
                             'subcell-regional', 'subcell-regional-lean', 'subcell-spatial',
                             'subcell-adaptive'])
    ap.add_argument('--train', type=int, default=48)
    ap.add_argument('--train-start', type=int, default=0)
    ap.add_argument('--perturbed', action='store_true',
                    help='Perturb depth, semantics and camera translation at train and test time')
    ap.add_argument('--test', type=int, default=64)
    ap.add_argument('--start', type=int, default=5000)
    ap.add_argument('--steps', type=int, default=400)
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--noise', choices=['clean', 'blur', 'shift', 'anonymous', 'jitter', 'drift',
                                        'local', 'bias', 'warp', 'shared'], nargs='+', default=['clean'])
    ap.add_argument('--output', type=Path)
    ap.add_argument('--summarize', type=Path, nargs='+', help='Make paired CSV from compatible result archives')
    args = ap.parse_args()
    if args.summarize:
        if args.output is None or args.output.suffix != '.csv':
            ap.error('--summarize requires --output PATH.csv')
        summarize(args.summarize, args.output)
        return
    if (min(args.train, args.test, args.steps, args.seeds) < 1 or args.train_start < 0 or
            args.start < args.train_start + args.train):
        ap.error('Require positive counts and disjoint training/validation scenes')
    torch.set_num_threads(1)
    results = {}
    train_ids = range(args.train_start, args.train_start+args.train)
    order_net = train_order(train_ids, args.perturbed) if any('learned' in m for m in args.modes) else None
    for mode in args.modes:
        train = prepare(train_ids, mode, 'clean', args.perturbed, order_net)
        nets = [fit(train, seed, args.steps) for seed in range(args.seeds)]
        del train
        for noise in args.noise:
            test = prepare(range(args.start, args.start+args.test), mode, noise, args.perturbed, order_net)
            for disable in ((False, True) if test.height is not None else (False,)):
                key = f'{mode}/{noise}/' + ('off' if disable else 'on')
                data = np.stack([evaluate(net, test, disable) for net in nets])
                results[key] = data
                values = metrics(data.sum(1))
                print(key, 'mIoU', values['miou'].round(3), 'mean',
                      {k: round(float(v.mean()), 3) for k, v in values.items()}, flush=True)
            del test
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.output, args=json.dumps(vars(args), default=str), **results)


if __name__ == '__main__':
    main()
