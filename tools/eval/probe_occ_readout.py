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
PASSAGE = ('repeat', 'distance', 'marginal', 'passage', 'unbounded', 'behind', 'radial',
           'histogram', 'two', 'signed', 'unsigned', 'direction', 'extent', 'rootsigned', 'rootdirection',
           'masssigned', 'massdirection', 'balanced', 'surface', 'fixed', 'balancedgeo')
PASSAGE_MODES = ['subcell-' + kind + '-lean' for kind in PASSAGE]


def visible_targets(s, offset=(0., 0.), sample_seed=None):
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
    distances = d.new_tensor([[.8], [1.6], [3.2], [6.4]])
    if sample_seed is not None:
        # Sample independently within four continuous distance bands.
        edges = d.new_tensor([.45, 1.15, 2.4, 4.8, 9.6])[:, None]
        rng = torch.Generator().manual_seed(473029 + sample_seed)
        distances = edges[:-1] + (edges[1:] - edges[:-1])*torch.rand(4, len(d), generator=rng)
    free = project(d - distances)
    target[free[free >= 0]] = 17
    # If a voxel also received a surface hit, it cannot be a free target.
    target[hits[hits >= 0]] = 255
    good = (hits >= 0) & (top.values[:, 0] > top.values[:, 1])
    target[hits[good]] = top.indices[good, 0]
    ids = torch.where(target != 255)[0]
    return ids, target[ids]


def volume_targets(seed, offset, varied=False, instances=False, layout=None):
    """Score all voxel centres inside the view, including occluded interiors.

    No held-out ray depths, predicted estimates or distance samples define
    this mask. The ground lies at z=0. Resolve overlapping solids front-first.
    """
    x = .4*(torch.arange(NX)+.5)-28-offset[0]
    y = .4*(torch.arange(NY)+.5)-offset[1]
    z = .4*(torch.arange(NZ)-2)
    x, y, z = torch.meshgrid(x, y, z, indexing='ij')
    mask = ((z >= 0) & (y >= 4.) & (y < 39.2) & (x.abs()*530 < 352*y) &
            ((1.6-z)*530 >= -82*y) & ((1.6-z)*530 < 174*y))
    ids = torch.where(mask.flatten())[0]
    x, y, z = x[mask], y[mask], z[mask]
    target = torch.full_like(ids, 17)
    owner = torch.zeros_like(ids) if instances else None
    road = x[z == 0].abs() < 5 if layout is None else layout(seed, x[z == 0], y[z == 0])
    target[z == 0] = torch.where(road, 11, 13)
    target[y >= 38.8] = 15
    boxes = sorted(sim.oriented_objects(seed, varied), key=lambda b: -b[4])
    for i, (label, w, h, length, front, centre, c, s) in enumerate(boxes, 1):
        u, v = c*(x-centre)+s*(y-front), c*(y-front)-s*(x-centre)
        inside = (u.abs() <= .5*w) & (v >= 0) & (v < length) & (z <= h)
        target[inside] = label
        if instances:
            owner[inside] = i if label == 7 else 0
    if instances:
        return ids, target, owner
    return ids, target


def frustum():
    v, u = torch.meshgrid(torch.arange(sim.H), torch.arange(sim.W), indexing='ij')
    z = 1.25 + .5 * torch.arange(sim.D)[:, None, None]
    y = (16*v + 7.5 - 81.5)/530
    xyz = torch.stack((z*((16*u+7.5-351.5)/530), z.expand(-1, sim.H, sim.W), 1.6-z*y), -1)
    return xyz[None, None], torch.stack((torch.ones_like(y), y))[None]


def radial_mass(column, offset):
    """Control using only the already pooled hit map and camera origin."""
    y, x = torch.meshgrid(torch.arange(NY), torch.arange(NX), indexing='ij')
    x, y = .4*(x+.5)-28, .4*(y+.5)
    dy = .5 * torch.arange(1, 5)[:, None, None]
    # Account for the change of horizontal cell width across depths.
    ratio = 1 + dy / (y-offset[1]).clamp_min(.2)
    source = offset[0] + (x-offset[0])*ratio
    grid = torch.stack((source/28, (y+dy)/20-1), -1)
    samples = F.grid_sample(column.expand(4, -1, -1, -1), grid, align_corners=False)
    return (samples*ratio[:, None]).sum(0, keepdim=True)


def lift(points, p, q, context, association, raw=False, passage=None, offset=(0., 0.),
         joint_sides=False, surface_reader=None, select_points=None):
    """Two separable terms using the repository's CPU BEVPoolv2 operator."""
    xyz = points.view(-1, 3)
    ijk = ((xyz - xyz.new_tensor([-28., 0., -1.])) /
           xyz.new_tensor([.4, .4, 6.4])).floor().long()
    x, y, z = ijk.unbind(1)
    valid = (x >= 0) & (x < NX) & (y >= 0) & (y < NY) & (z == 0)
    # Vacant bins can have zero hit probability and nonzero through mass.
    if select_points is not None:
        mask = select_points(p, q, association, valid.reshape_as(p))
        valid = valid & mask.flatten()
    live = torch.where(valid if passage else valid & (p.flatten() > 0))[0]
    bev = y[live]*NX + x[live]
    def reduce(depth, feat):
        return pool(depth, feat.permute(0, 2, 3, 1), live, live % (sim.H*sim.W), bev,
                    (1, 1, NY, NX, feat.size(1)), None, None).squeeze(2)
    base = reduce(p, torch.cat((context, q), 1))
    column = base[:, 2:]
    if association is not None and passage != 'two':
        column = (column + reduce(p*association.rank, q*association.tilt)).clamp_min(0)
    semantic = column if raw else column / column.sum(1, keepdim=True).clamp_min(1.)
    if passage is not None:
        if passage not in PASSAGE or association is None:
            raise ValueError('Expected a passage control and a coupled distribution')
        def window(x):
            if passage == 'behind':
                return sim.ray.next_surface(x.flip(1)).flip(1)
            return sim.ray.next_surface(x, sim.D if passage == 'unbounded' else 4)
        if surface_reader is not None:
            if passage != 'balanced' or joint_sides or raw:
                raise ValueError('Custom surface readout expects the normalized balanced projection')
            sides = reduce(sim.ray.surface_sides(p), q)
            pair = surface_reader(semantic, sim.ray.passage_code(sides))
            return torch.cat((base[:, :2], pair), 1), column
        if passage == 'repeat':
            code = torch.zeros_like(semantic)
        elif passage == 'radial':
            code = sim.ray.passage_code(radial_mass(column, offset))
        elif passage in ('balanced', 'surface', 'fixed', 'balancedgeo'):
            semantic = 2 * semantic if passage == 'fixed' else sim.ray.class_surface(semantic)
            if passage == 'surface':
                code = torch.zeros_like(semantic)
            else:
                sides = reduce(sim.ray.surface_sides(p), q)
                if joint_sides:
                    # Apply the same linear signed window to J(d,c) as to p(d).
                    sides = sides + reduce(sim.ray.surface_sides(p * association.rank),
                                           q * association.tilt)
                code = sim.ray.passage_code(sides, passage == 'balancedgeo')
        elif passage in ('signed', 'unsigned', 'direction', 'extent', 'rootsigned', 'rootdirection',
                         'masssigned', 'massdirection'):
            # An occluded bin carries context only. No occupied/free label
            # is assigned by this transformation.
            contrast = (window(p) + window(p.flip(1)).flip(1) if passage == 'unsigned'
                        else sim.ray.surface_sides(p))
            if passage == 'extent':
                # Weak class agreement across a silhouette is evidence
                # against carrying that class far behind the first return.
                adjacent = F.avg_pool2d(q, (1, 5), 1, (0, 2), count_include_pad=False)
                support = (q*adjacent).sum(1, keepdim=True)
                contrast = window(p) - support * window(p.flip(1)).flip(1)
            if passage.startswith('root'):
                semantic = sim.ray.surface_amplitude(semantic)
            if passage.startswith('mass'):
                semantic = sim.ray.surface_amplitude(semantic * semantic.sum(1, keepdim=True))
            code = sim.ray.passage_code(reduce(contrast, q), passage.endswith('direction'))
        else:
            mass = reduce(window(p), q)
            if passage == 'histogram':
                mass = mass.sum(1, keepdim=True)*q.mean((-2, -1), keepdim=True)
            elif passage not in ('marginal', 'two'):
                mass = mass + reduce(window(p*association.rank), q*association.tilt)
            code = sim.ray.passage_code(mass.clamp_min(0), passage == 'distance')
        semantic = torch.cat((semantic + code, semantic - code), 1)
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
def prepare(seeds, mode, noise, perturbed=False, order_net=None, random_free=False, volume=False,
            dense=False, depth_filter=None, prior_filter=None, order_sign=1., joint_sides=False,
            within_cell=None, surface_reader=None, input_transform=None, select_points=None,
            layout=None, split_override=None, clean_measurement=None, lift_override=None):
    """Cache only immutable observations. Every fit starts with fresh weights."""
    if clean_measurement is not None and (not perturbed or clean_measurement not in ('depth', 'semantic', 'both')):
        raise ValueError('Expected a perturbation to remove')
    points, context = frustum()
    features, columns, targets, heights = [], [], [], []
    joint = mode.endswith('-joint')
    for j, seed in enumerate(seeds):
        s = sim.scene(seed, varied=noise == 'yaw', layout=layout)
        p, q = sim.inputs([s], noise)
        if input_transform is not None:
            p, q = input_transform(p, q)
        origin = points
        offset = (0., 0.)
        if perturbed:
            sampled_p, sampled_q = p, q
            p, q, offset = perturb(p, q, seed)
            if clean_measurement in ('depth', 'both'):
                p = sampled_p
            if clean_measurement in ('semantic', 'both'):
                q = sampled_q
            origin = points + F.pad(offset, (0, 1))
        if volume:
            if random_free:
                raise ValueError('Volume labels do not use free sampling')
            ids, labels = volume_targets(seed, offset, noise == 'yaw', layout=layout)
        else:
            ids, labels = visible_targets(s, offset, seed if random_free else None)
        if noise == 'shared':
            # Shared calibration error is invisible to a relative alignment.
            p, q = (distort(x, seed, 'drift') for x in (p, q))
        else:
            q = distort(q, seed, noise)
        if noise == 'yaw' or dense:
            # Match non-zero probability tails during training if requested.
            p = .9*p + .05*p.mean((-2, -1), keepdim=True) + .05/sim.D
            q = .95*q + .05/17
        if 'anonymous' in mode or noise == 'anonymous':
            # Preserve the class histogram while destroying spatial alignment.
            q = q.mean((-1, -2), keepdim=True).expand_as(q).contiguous()
        if depth_filter is not None:
            p = depth_filter(p, q)
        if prior_filter is not None:
            q = (q.log() + prior_filter(q)).softmax(1)
        registration = mode.split('-')[1] if '-' in mode else ''
        if registration in ('register', 'regional', 'spatial', 'adaptive', 'sharpen', 'align'):
            q = sim.ray.register_semantics(p, q, registration)
        if split_override is None:
            assoc, offsets = sim.ray.subcell_split(p, q, sign=order_sign)
        else:
            if within_cell is not None or order_net is not None or order_sign != 1.:
                raise ValueError('Cannot combine independent ray assignment overrides')
            assoc, offsets = split_override(seed, p, q)
        if within_cell is not None:
            assoc = sim.ray._split(p, q, within_cell(seed, noise))
        if 'opposite' in mode:
            offsets = tuple(-value for value in offsets)
        if 'learned' in mode:
            assoc = sim.ray.ordered_split(p, q, order_net(torch.cat((p, q), dim=1)))
        if lift_override is not None:
            if mode != 'subcell-balanced-lean' or split_override is None or any((
                    surface_reader, select_points, joint_sides)):
                raise ValueError('Separate angular sites require the balanced sparse readout')
            feat, column = lift_override(origin, p, q, context, assoc, offsets)
        else:
            xyz = sim.ray.place_within_cell(origin, offsets) if mode.startswith('subcell') else origin
            if 'independent' in mode:
                assoc = None
            passage = registration if mode in PASSAGE_MODES else None
            feat, column = lift(xyz, p, q, context, assoc, raw='raw' in mode, passage=passage,
                                offset=offset, joint_sides=joint_sides, surface_reader=surface_reader,
                                select_points=select_points)
        if mode == 'subcell-root-lean':
            feat[:, 2:] = sim.ray.surface_amplitude(feat[:, 2:])
        if not mode.endswith('-lean'):
            project = joint_height_evidence if joint else vox.height_contrast
            evidence = project(xyz, p, q, column, GRID, NZ, assoc)
            heights.append(evidence_at(evidence, ids))
        features.append(F.pad(feat[0], (1, 1, 1, 1)).permute(2, 1, 0).contiguous())
        # Flatten padded XY with the batch dimension for sparse 3x3 reads.
        xy = ids // NZ
        columns.append((j*(NX+2) + xy//NY + 1)*(NY+2) + xy%NY + 1)
        targets.append(torch.stack((ids % NZ, labels), 1))
    return SimpleNamespace(features=torch.cat(features).flatten(0, 1), col=torch.cat(columns),
                           target=torch.cat(targets), height=torch.cat(heights) if heights else None, joint=joint,
                           counts=[len(x) for x in columns])


class Readout(nn.Module):
    """Sparse evaluation of a reduced-width BEVOCCHead2D-style predictor."""
    def __init__(self, height=True, width=NFEAT, grouped=False):
        super().__init__()
        self.grouped = grouped and width == NFEAT + 17
        self.layers = nn.Sequential(nn.Linear((NFEAT if self.grouped else width)*9, 32), nn.ReLU(),
                                    nn.Linear(32, 64), nn.Softplus(), nn.Linear(64, NZ*18))
        self.gain = nn.Parameter(torch.zeros(17)) if height else None
        self.register_buffer('offsets', torch.tensor([i*(NY+2)+j for i in (-1, 0, 1)
                                                     for j in (-1, 0, 1)]))

    def forward(self, data, rows, disable_height=False):
        loc = data.col[rows]
        unique, inverse = loc.unique(return_inverse=True)
        patch = data.features[unique[:, None] + self.offsets]
        if self.grouped:
            # Each neuron sees both image features but only one 17-vector.
            # With repeated hits the two halves implement the original head.
            layer = self.layers[0]
            halves = (patch[..., :NFEAT], torch.cat((patch[..., :2], patch[..., NFEAT:]), -1))
            x = torch.cat([F.linear(chunk.flatten(1), w, b) for chunk, w, b in
                           zip(halves, layer.weight.chunk(2), layer.bias.chunk(2))], 1)
            x = self.layers[1:](x)
        else:
            x = self.layers(patch.flatten(1))
        score = x.view(-1, NZ, 18)[inverse, data.target[rows, 0]]
        if disable_height or self.gain is None:
            return score
        if data.joint:
            correction = data.height[rows] * self.gain.tanh()
            return torch.cat((score[:, :17] + correction, score[:, 17:]), 1)
        evidence = torch.arange(len(rows)), data.height[rows]
        return vox.reclassify(score, evidence, self.gain)


def fit(data, seed, steps, grouped=False, stratified=False, monitor=None, training_loss=None):
    torch.manual_seed(seed)
    net = Readout(height=data.height is not None, width=data.features.size(-1), grouped=grouped)
    # Use core tensor operations so CPU-only installs need no optimizer extras.
    params = list(net.parameters())
    moments = [(torch.zeros_like(w), torch.zeros_like(w)) for w in params]
    sizes = torch.bincount(data.target[:, 1], minlength=18)
    counts = sizes.float()
    weights = (counts.max() / counts.clamp_min(1)).sqrt()
    if stratified:
        # Sampling class c with probability proportional to sqrt(n_c),
        # then a uniform row, targets the same full-data weighted mean.
        pool = data.target[:, 1].argsort()
        start = sizes.cumsum(0) - sizes
        weights = None
    for step in range(1, steps+1):
        if stratified:
            cls = torch.multinomial(counts.sqrt(), 1024, replacement=True)
            rows = pool[start[cls] + (torch.rand(1024)*counts[cls]).long().minimum(sizes[cls]-1)]
        else:
            rows = torch.randint(len(data.col), (1024,))
        score = net(data, rows)
        loss = F.cross_entropy(score, data.target[rows, 1], weight=weights)
        if training_loss is not None:
            loss = training_loss(loss, score, rows)
        net.zero_grad()
        loss.backward()
        with torch.no_grad():
            for w, (m, v) in zip(params, moments):
                m.lerp_(w.grad, .1)
                v.lerp_(w.grad.square(), .001)
                lr = (.02 if w is net.gain else .004) * (1 - .999**step)**.5/(1-.9**step)
                w.addcdiv_(m, v.sqrt()+1e-8, value=-lr)
            if monitor is not None:
                monitor(net, step)
    return net.eval()


@torch.no_grad()
def evaluate(net, data, disable_height=False, range_reports=None, pedestrian_rows=None):
    pred = torch.cat([net(data, rows, disable_height).argmax(1)
                      for rows in torch.arange(len(data.col)).split(16384)])
    pairs = data.target[:, 1]*18 + pred
    if pedestrian_rows is not None:
        pedestrian_rows.append((pred[data.target[:, 1] == 7] == 7).numpy())
    if range_reports is not None:
        forward = data.col % (NY+2) - 1
        band = (forward >= 50).long() + (forward >= 75).long()
        by_range = np.stack([torch.bincount(x, minlength=3*324).view(3, 18, 18).numpy()
                             for x in (band*324 + pairs).split(data.counts)])
        range_reports.append(by_range)
        return by_range.sum(1)
    return np.stack([torch.bincount(v, minlength=324).view(18, 18).numpy()
                     for v in pairs.split(data.counts)])


def erase_side_classes(data):
    """In-place intervention on the signed pair, preserving total and hit map."""
    if data.features.size(1) != NFEAT + 17:
        raise ValueError('Expected an encoded semantic pair')
    plus, minus = data.features[:, 2:].chunk(2, dim=1)
    hit = .5 * (plus[:, 1:] + minus[:, 1:])
    plus[:, 1:].copy_(hit)
    minus[:, 1:].copy_(hit)


def metrics(hist):
    tp = hist.diagonal(axis1=-2, axis2=-1)
    union = hist.sum(-2)+hist.sum(-1)-tp
    iou = 100*tp[..., LABELS]/np.maximum(union[..., LABELS], 1)
    hit = hist[..., :17, :17].sum((-2, -1))
    miss = hist[..., :17, 17].sum(-1)
    false = hist[..., 17, :17].sum(-1)
    ped = tp[..., 7]
    predicted = hist[..., :, 7].sum(-1)
    support = hist[..., 7, :].sum(-1)
    return dict(miou=iou.mean(-1), geometry=100*hit/np.maximum(hit+miss+false, 1),
                ped_precision=100*ped/np.maximum(predicted, 1), ped_recall=100*ped/np.maximum(support, 1),
                ped_tp=ped, ped_fp=predicted-ped, ped_fn=support-ped,
                ped_from_free=hist[..., 17, 7], ped_to_free=hist[..., 7, 17],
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
        ped = h[..., 7, 7]
        num = counts @ np.concatenate([tp, np.stack((hit, ped, ped), -1)], axis=-1).astype(float)
        den = counts @ np.concatenate([union, np.stack((occupied, h[..., :, 7].sum(-1),
                                                       h[..., 7, :].sum(-1)), -1)], axis=-1).astype(float)
        sample = (100*num/np.maximum(den, 1)).mean(axis=0)
        return metrics(h.sum(1)), np.column_stack((sample[:, :len(NAMES)].mean(1), sample))
    a, xs = collect(base)
    b, ys = collect(candidate)
    bounds = np.quantile(ys-xs, [.025, .975], axis=0)
    interval = dict(zip(('miou', *NAMES, 'geometry', 'ped_precision', 'ped_recall'), bounds.T.tolist()))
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
                spec.get('train_start', 0), spec.get('perturbed', False), spec.get('random_free', False),
                spec.get('grouped', False), spec.get('volume', False), spec.get('dense', False),
                spec.get('stratified', False))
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
    for other in PASSAGE_MODES:
        if other != 'subcell-passage-lean':
            comparisons.append((other, 'subcell-passage-lean'))
    comparisons.extend([('subcell-repeat-lean', 'subcell-distance-lean'),
                        ('subcell-lean', 'subcell-repeat-lean'), ('subcell-lean', 'subcell-passage-lean'),
                        ('subcell-register', 'subcell-passage-lean')])
    for mode in ('lean', 'distance-lean', 'two-lean', 'histogram-lean', 'radial-lean'):
        comparisons.append(('subcell-' + mode, 'subcell-marginal-lean'))
    for mode in ('lean', 'marginal-lean', 'direction-lean', 'unsigned-lean', 'distance-lean', 'behind-lean'):
        comparisons.append(('subcell-' + mode, 'subcell-signed-lean'))
    for mode in ('lean', 'marginal-lean'):
        comparisons.append(('subcell-' + mode, 'subcell-behind-lean'))
        comparisons.append(('subcell-' + mode, 'subcell-unsigned-lean'))
    comparisons.append(('subcell-signed-lean:geometry', 'subcell-signed-lean'))
    for label in ('extent', 'rootsigned'):
        for mode in ('lean', 'signed-lean', 'root-lean'):
            comparisons.append(('subcell-' + mode, 'subcell-' + label + '-lean'))
    comparisons.append(('subcell-lean', 'subcell-root-lean'))
    comparisons.extend([('subcell-rootdirection-lean', 'subcell-rootsigned-lean'),
                        ('subcell-rootsigned-lean:geometry', 'subcell-rootsigned-lean')])
    for mode in ('lean', 'root-lean', 'signed-lean', 'rootsigned-lean', 'surface-lean',
                 'balancedgeo-lean', 'fixed-lean'):
        comparisons.append(('subcell-' + mode, 'subcell-balanced-lean'))
    for mode in ('lean', 'signed-lean', 'rootsigned-lean', 'massdirection-lean', 'masssigned-lean:geometry'):
        comparisons.append(('subcell-' + mode, 'subcell-masssigned-lean'))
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
                left = ref.split(':')[0] + '/' + noise + '/' + (ref.partition(':')[2] or 'on')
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
                             'subcell-adaptive', 'subcell-root-lean', *PASSAGE_MODES])
    ap.add_argument('--random-free', action='store_true',
                    help='Sample continuous distances ahead of each held-out surface in train and test')
    ap.add_argument('--grouped', action='store_true',
                    help='Keep exactly the original 19 input features per neuron in all passage controls')
    ap.add_argument('--volume', action='store_true',
                    help='Train and score all in-frustum voxel centres with analytic solid labels')
    ap.add_argument('--dense', action='store_true',
                    help='Train and test with non-zero depth and semantic tails, also in clean scenes')
    ap.add_argument('--stratified', action='store_true',
                    help='Reduce minibatch count noise by sampling from the weighted training distribution')
    ap.add_argument('--ranges', action='store_true',
                    help='Report <20m, 20-30m and >=30m by forward grid coordinate')
    ap.add_argument('--side-audit', action='store_true',
                    help='Also evaluate trained signed weights with only side class identity removed')
    ap.add_argument('--train', type=int, default=48)
    ap.add_argument('--train-start', type=int, default=0)
    ap.add_argument('--perturbed', action='store_true',
                    help='Perturb depth, semantics and camera translation at train and test time')
    ap.add_argument('--test', type=int, default=64)
    ap.add_argument('--start', type=int, default=5000)
    ap.add_argument('--steps', type=int, default=400)
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--noise', choices=['clean', 'blur', 'shift', 'anonymous', 'jitter', 'drift',
                                        'local', 'bias', 'warp', 'shared', 'yaw'], nargs='+', default=['clean'])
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
        train = prepare(train_ids, mode, 'clean', args.perturbed, order_net, args.random_free,
                        args.volume, args.dense)
        nets = [fit(train, seed, args.steps, args.grouped, args.stratified) for seed in range(args.seeds)]
        del train
        for noise in args.noise:
            test = prepare(range(args.start, args.start+args.test), mode, noise, args.perturbed, order_net,
                           args.random_free, args.volume, args.dense)
            for disable in ((False, True) if test.height is not None else (False,)):
                key = f'{mode}/{noise}/' + ('off' if disable else 'on')
                bands = [] if args.ranges else None
                data = np.stack([evaluate(net, test, disable, bands) for net in nets])
                if bands is not None:
                    for suffix, hist in zip(('near', 'middle', 'far'), np.stack(bands).transpose(2, 0, 1, 3, 4)):
                        results[key.replace('/'+noise+'/', '/'+noise+'_'+suffix+'/')] = hist
                results[key] = data
                values = metrics(data.sum(1))
                print(key, 'mIoU', values['miou'].round(3), 'mean',
                      {k: round(float(v.mean()), 3) for k, v in values.items()}, flush=True)
            if args.side_audit and mode in ('subcell-signed-lean', 'subcell-rootsigned-lean', 'subcell-masssigned-lean'):
                erase_side_classes(test)
                key = f'{mode}/{noise}/geometry'
                results[key] = np.stack([evaluate(net, test) for net in nets])
                print(key, 'mIoU', metrics(results[key].sum(1))['miou'].round(3), flush=True)
            del test
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.output, args=json.dumps(vars(args), default=str), **results)


if __name__ == '__main__':
    main()
