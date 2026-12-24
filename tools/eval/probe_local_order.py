"""Recover depth/class correspondence without supplying the ordering.

CPU pinhole simulation. Depth, semantic and validation pixels are disjoint.
The marginals use simulated measurements, not an image network. No Occ3D
benchmark scores. Only the small comparison heads are trained.
"""
import argparse
import json
from pathlib import Path
import runpy
from types import SimpleNamespace

import torch
import torch.nn.functional as F


ray = SimpleNamespace(**runpy.run_path(str(Path(__file__).resolve().parents[2] /
                                          'projects/mmdet3d_plugin/models/model_utils/ray_coupling.py')))
H, W, D, C = 16, 44, 88, 17
U, V = torch.meshgrid(torch.arange(W * 8), torch.arange(H * 8), indexing='xy')
X = (2 * U + .5 - 351.5) / 530
Y = (2 * V + .5 - 81.5) / 530
X = torch.where(X == 0, 1e-7, X)
Y = torch.where(Y == 0, 1e-7, Y)
CELL = (V // 8) * W + U // 8


def objects(seed):
    """Scene description, independent of camera sampling."""
    import random
    rng = random.Random(seed)
    sizes = [(4, 1.9, 1.6, 4.), (7, .55, 1.8, .55), (10, 2.5, 3.4, 7.),
             (1, 2.4, .85, .55), (16, 3., 5., 3.), (6, .8, 1.4, 1.8)]
    for _ in range(19):
        cls, w, h, length = rng.choice(sizes)
        front = rng.uniform(5, 37)
        center = rng.uniform(-.64, .64) * front
        yield cls, w, h, length, front, center


def oriented_objects(seed, varied):
    import random
    from math import sin, cos
    shape_rng = random.Random(seed + 238107)
    for cls, w, h, length, front, center in objects(seed):
        yaw = 0.
        if varied:
            w *= shape_rng.uniform(.72, 1.3)
            h *= shape_rng.uniform(.75, 1.3)
            length *= shape_rng.uniform(.7, 1.35)
            yaw = shape_rng.uniform(-1.1, 1.1)
        yield cls, w, h, length, front, center, cos(yaw), sin(yaw)


def render(seed, reverse=False, varied=False, instances=False, boxes=None, layout=None,
           camera_height=1.6, wall=39.):
    """First visible surface of boxes, road and distant wall."""
    ground = camera_height / Y
    mask = (ground > 0) & (ground < wall)
    z = torch.where(mask, ground, float(wall))
    road = (X*z).abs() < 5 if layout is None else layout(seed, X*z, z)
    label = torch.where(mask, torch.where(road, 11, 13), 15)
    boxes = list(oriented_objects(seed, varied) if boxes is None else boxes)
    if instances:
        # Match volume_targets' far-to-near box IDs without changing z-buffer ties.
        order = sorted(range(len(boxes)), key=lambda j: -boxes[j][4])
        ids = {j: i for i, j in enumerate(order, 1)}
        owner = torch.zeros_like(label)
    for j, (cls, w, h, length, front, center, c, s) in enumerate(boxes):
        if varied:
            # Rotate the box about its front centre. Solve linear slab
            # inequalities in camera depth, preserving the original ray.
            def slab(u, a, low, high):
                u = torch.where(u.abs() < 1e-7, 1e-7, u)
                t, v = (a+low)/u, (a+high)/u
                return torch.minimum(t, v), torch.maximum(t, v)
            u0, u1 = slab(c*X+s, c*center+s*front, -.5*w, .5*w)
            v0, v1 = slab(c-s*X, c*front-s*center, 0., length)
            y0, y1 = slab(Y, camera_height, -h, 0.)
            entry = torch.maximum(torch.maximum(u0, v0), y0)
            exit_z = torch.minimum(torch.minimum(u1, v1), y1)
            hit = (entry < z) & (entry < exit_z) & (entry > 1.)
            z[hit], label[hit] = entry[hit], cls
            if instances:
                owner[hit] = ids[j]
            continue
        x1, x2 = (center - .5*w) / X, (center + .5*w) / X
        y1, y2 = (camera_height - h) / Y, camera_height / Y
        entry = torch.maximum(torch.minimum(x1, x2), torch.minimum(y1, y2)).clamp_min(front)
        exit_z = torch.minimum(torch.maximum(x1, x2), torch.maximum(y1, y2)).clamp_max(front + length)
        hit = (entry < z) & (entry < exit_z)
        z[hit], label[hit] = entry[hit], cls
        if instances:
            owner[hit] = ids[j]
    if reverse:
        # Exchange class identities while keeping the complete geometry fixed.
        label = C - 1 - label
    return (z, label, owner) if instances else (z, label)


def histogram(cell, value, bins):
    count = torch.bincount(cell * bins + value, minlength=H*W*bins).view(H*W, bins)
    return count.T.reshape(bins, H, W).float()


def voxels(x, y, z):
    xyz = torch.stack((z*x + 40, z + 40, 2.6 - z*y), -1)
    i, j, k = (xyz / .4).floor().long().unbind(-1)
    good = (i >= 0) & (i < 200) & (j >= 0) & (j < 200) & (k >= 0) & (k < 16)
    return ((i * 200 + j) * 16 + k).masked_fill(~good, -1)


def pixel_split(seed):
    rng = torch.Generator().manual_seed(seed + 99173)
    # Stratify by feature cell. No pixel contributes to two streams.
    perm = torch.rand(H, W, 64, generator=rng).argsort(-1)
    part = perm.view(H, W, 8, 8).transpose(1, 2).reshape_as(CELL)
    return part < 20, (part >= 20) & (part < 40), part >= 40


def scene(seed, reverse=False, varied=False, layout=None):
    z, label = render(seed, reverse, varied, layout=layout)
    bins = ((z - 1.) / .5).floor().long()
    dep, sem, test = pixel_split(seed)
    p = histogram(CELL[dep], bins[dep], D) / 20
    q = histogram(CELL[sem], label[sem], C) / 20
    c, d, y = CELL[test], bins[test], label[test]
    mixed = (histogram(c, y, C).gt(0).sum(0) > 1) & (histogram(c, d, D).gt(0).sum(0) > 1)
    ids = voxels(X[test], Y[test], z[test])
    return SimpleNamespace(p=p, q=q, cell=c, d=d, y=y, mixed=mixed.flatten()[c], ids=ids,
                           test_pixels=test, test_depth=z[test])


def inputs(batch, noise):
    p, q = (torch.stack([getattr(s, key) for s in batch]) for key in ('p', 'q'))
    if noise == 'blur':
        p, q = (.5 * x + .5 * F.avg_pool2d(x, 3, 1, 1, count_include_pad=False)
                for x in (p, q))
    if noise == 'shift':
        q = torch.cat((q[..., :1], q[..., :-1]), -1)
    return p, q


def train(scenes, steps=200):
    """Linear and nonlinear predictors trained on identical marginal maps."""
    torch.manual_seed(7)
    heads = [torch.nn.Conv2d(D+C, C, k, padding=k//2) for k in (1, 3)]
    for net in heads:
        torch.nn.init.zeros_(net.weight)
        torch.nn.init.zeros_(net.bias)
    heads.append(torch.nn.Sequential(torch.nn.Conv2d(D+C, 24, 3, padding=1),
                                     torch.nn.ReLU(), torch.nn.Conv2d(24, C, 1)))
    # Adam with no optimizer dependencies beyond core torch.
    moments = [(torch.zeros_like(x), torch.zeros_like(x)) for x in heads[-1].parameters()]
    for step in range(steps):
        batch = [scenes[i] for i in torch.randint(len(scenes), (4,))]
        p, q = inputs(batch, 'clean')
        # Training labels only, from the reserved pixels of the training scenes.
        i = torch.arange(len(batch))[:, None]
        c, d, y, mixed = [torch.stack([getattr(s, k) for s in batch])
                          for k in ('cell', 'd', 'y', 'mixed')]
        for net in heads:
            score = net(torch.cat((p, q), 1))
            r, t = ray.ordered_split(p, q, score)
            factor = 1 + r.flatten(2)[i, d, c] * t.flatten(2)[i, y, c]
            # q is fixed. Unsupported labels contribute no identifiable order.
            valid = mixed & (q.flatten(2)[i, y, c] > 0) & (p.flatten(2)[i, d, c] > 0)
            loss = -factor[valid].clamp_min(1e-6).log().mean()
            net.zero_grad()
            loss.backward()
            with torch.no_grad():
                if net is heads[-1]:
                    for param, (m, v) in zip(net.parameters(), moments):
                        m.lerp_(param.grad, .1)
                        v.lerp_(param.grad.square(), .001)
                        lr = .003 * (1 - .999**(step+1))**.5 / (1 - .9**(step+1))
                        param.addcdiv_(m, v.sqrt() + 1e-8, value=-lr)
                else:
                    for param in net.parameters():
                        param.add_(param.grad, alpha=-1.)
    return heads


def projection(p, s, offsets=None):
    """Project exactly the nonzero depth bins for either placement rule."""
    d, v, u = torch.where(p > 0)
    x, y = u, v
    if offsets is not None:
        dx, dy = offsets
        x, y = u + dx[d, v, u], v + dy[d, v, u]
    ids = voxels((16*x + 7.5 - 351.5)/530, (16*y + 7.5 - 81.5)/530, 1.25 + .5*d)
    # One class per held-out voxel. Exclude ties and off-grid labels.
    unique, index = torch.unique(s.ids, return_inverse=True)
    counts = torch.bincount(index * C + s.y, minlength=len(unique)*C).view(-1, C)
    top = counts.topk(2, 1)
    good = (unique >= 0) & (top.values[:, 0] > top.values[:, 1])
    pos = torch.searchsorted(unique, ids).clamp_max(len(unique)-1)
    hit = (unique[pos] == ids) & good[pos]
    return d[hit], v[hit], u[hit], pos[hit], top.indices[:, 0], good.sum(), ids[ids >= 0].unique().numel()


def score(p, q, s, projected, assignment):
    r, t = assignment
    loc, depth = s.cell, s.d
    posterior = q.flatten(1)[:, loc] * (1 + t.flatten(1)[:, loc] * r.flatten(1)[depth, loc])
    correct = posterior.argmax(0) == s.y
    d, v, u, pos, truth, total, predicted = projected
    values = p[d, v, u] * q[:, v, u] * (1 + r[d, v, u] * t[:, v, u])
    grid = values.new_zeros(len(truth), C).index_add_(0, pos, values.T)
    unique = pos.unique()
    right = grid[unique].argmax(1) == truth[unique]
    return [len(correct), int(correct.sum()), int(s.mixed.sum()), int(correct[s.mixed].sum()),
            int(total), len(unique), int(right.sum()), predicted]


@torch.no_grad()
def evaluate(scenes, heads, noise, placement=False):
    p, q = inputs(scenes, noise)
    x = torch.cat((p, q), 1)
    modes = {'independent': ray.couple(p, q, q*0),
             'point': ray.ordered_split(p, q, heads[0](x)),
             'context': ray.ordered_split(p, q, heads[1](x)),
             'nonlinear': ray.ordered_split(p, q, heads[2](x)),
             'local': ray.local_split(p, q),
             'inverse': ray.local_split(p, q, -1)}
    if placement:
        assoc, offsets = ray.subcell_split(p, q)
        modes.update(subcell=assoc, moved_only=modes['independent'],
                     moved_net=modes['nonlinear'], opposite=assoc)
    results = {name: [] for name in modes}
    for i, s in enumerate(scenes):
        proj = projection(p[i], s)
        projections = {}
        if placement:
            move = projection(p[i], s, [a[i] for a in offsets])
            projections = dict.fromkeys(('subcell', 'moved_only', 'moved_net'), move)
            projections['opposite'] = projection(p[i], s, [-a[i] for a in offsets])
        for name, (r, t) in modes.items():
            results[name].append(score(p[i], q[i], s, projections.get(name, proj), (r[i], t[i])))
    return {name: torch.tensor(rows, dtype=torch.float64) for name, rows in results.items()}


def paired(rows, base, draws=4096, placement=False):
    """Resample whole matched scenes, keeping count denominators in each draw."""
    matched = [0, 2, 4] if placement else [0, 2, 4, 5]
    if not torch.equal(rows[:, matched], base[:, matched]):
        raise ValueError('Expected identical evaluated pixels and voxel support')
    rng = torch.Generator().manual_seed(813)
    ix = torch.randint(len(rows), (draws, len(rows)), generator=rng)
    results = {}
    metrics = [('mixed', 3, 2), ('covered', 6, 5), ('all_voxels', 6, 4)]
    if placement:
        metrics += [('coverage', 5, 4), ('correct_over_union', 6, None)]
    for metric, num, den in metrics:
        def estimate(x):
            counts = x[:, den] if den is not None else x[:, 4] + x[:, 7] - x[:, 5]
            values = x[:, num]
            return values.sum()/counts.sum(), values[ix].sum(1)/counts[ix].sum(1)
        value, boot = estimate(rows)
        old, reference = estimate(base)
        ratio = 100 * (boot - reference)
        lo, hi = torch.quantile(ratio, ratio.new_tensor([.025, .975])).tolist()
        results[metric] = [float(100 * (value - old)), lo, hi]
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scenes', type=int, default=64)
    parser.add_argument('--steps', type=int, default=200)
    parser.add_argument('--start', type=int, default=2000)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--placement', action='store_true', help='Compare cell-centred and within-cell geometry')
    args = parser.parse_args()
    torch.set_num_threads(1)
    if not 1 <= args.scenes <= 1000 or args.steps <= 0 or args.start < 64:
        parser.error('Require 1..1000 scenes, positive steps and --start >= 64')
    heads = train([scene(i) for i in range(64)], args.steps)
    seeds = range(args.start, args.start + args.scenes)
    test = [scene(i) for i in seeds]
    reference = 'subcell' if args.placement else 'local'
    report = dict(steps=args.steps, seeds=list(seeds), reference=reference,
                  columns=['pixels', 'pixel_correct', 'mixed', 'mixed_correct', 'target_voxels',
                           'covered', 'correct', 'projected_voxels'], results={})
    for key in ('clean', 'blur', 'shift', 'permuted'):
        batch = test if key != 'permuted' else [scene(i, True) for i in seeds]
        chunks = [evaluate(batch[i:i+16], heads, key, args.placement) for i in range(0, len(batch), 16)]
        result = {k: torch.cat([chunk[k] for chunk in chunks]) for k in chunks[0]}
        report['results'][key] = {}
        print(key, 'pixels / mixed / coverage / accuracy on hits / correct among all / correct over union (%)')
        for name, rows in result.items():
            n, a, m, b, count, hit, right, predicted = rows.sum(0)
            stats = paired(result[reference], rows, placement=args.placement)
            report['results'][key][name] = dict(rows=rows.int().tolist(), delta_pp=stats)
            print(f'{name:12}', ' '.join(f'{100*x:7.3f}' for x in
                                        (a/n, b/m, hit/count, right/hit, right/count, right/(count+predicted-hit))),
                  reference, 'minus row on all voxels, 95% CI:', [round(v, 3) for v in stats['all_voxels']])
    if args.output:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_text(json.dumps(report, allow_nan=False))


if __name__ == '__main__':
    main()
