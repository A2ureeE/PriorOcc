"""Causal three-frame ground queries on synthetic coarse 2D priors and depth."""
import argparse
import csv
from pathlib import Path
import random
import runpy
from types import SimpleNamespace

import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[2]


def module(path):
    return SimpleNamespace(**runpy.run_path(str(ROOT/path)))


a = module('tools/eval/probe_ground_margin.py')
cam = module('projects/mmdet3d_plugin/models/model_utils/ground_history.py')
m, g, s = a.m, a.g, a.s
sim = m.sim
TRAIN = range(341000, 341128)
TEST = range(342000, 342064)
SEEDS = (51, 52, 53)


def past(seed, layout, step, travel, dynamic=True, return_pixels=False, all_classes=False):
    """Observe the same world from an earlier pose. Move foreground boxes separately."""
    rng = random.Random(32457+seed)
    boxes = []
    for cls, w, h, length, front, x, c, sn in sim.oriented_objects(seed, False):
        if dynamic and cls in (4, 6, 7, 10):
            x -= rng.uniform(-1., 1.)*step
            front -= rng.uniform(-1., 1.)*step
        boxes.append((cls, w, h, length, front+travel, x, c, sn))
    depth, label = sim.render(seed, boxes=boxes, wall=39.+travel,
                              layout=lambda key, x, y: layout(key, x, y-travel))
    sample = seed+step*49791
    dep, sem, _ = sim.pixel_split(sample)
    q = sim.histogram(sim.CELL[sem], label[sem], sim.C)[None]/20
    bins = ((depth[dep]-1.)/.5).floor().long()
    valid = (bins >= 0) & (bins < sim.D)
    p = sim.histogram(sim.CELL[dep][valid], bins[valid], sim.D)[None]/20
    p, q, _ = s.perturb(p, q, sample)
    p = .9*p+.05*p.mean((-2, -1), keepdim=True)+.05/sim.D
    q = .95*q+.05/17
    if return_pixels:
        return p, q, label.masked_fill(~sem, 255)[None]
    return p, q if all_classes else q[:, 11:14:2]


def speed(seed):
    return random.Random(28068+seed).uniform(.5, 5.)


def sequence(seed, layout, p, q, stride):
    frames = [(p, q[:, 11:14:2])]+[past(seed, layout, i, stride*i) for i in (1, 2)]
    return tuple(torch.cat(fields) for fields in zip(*frames))


def viewpoints(grid, stride, collapse=False):
    """Map ground points to older cameras with an optional cell-centre control."""
    xy, z = grid.reshape(1, -1, 3).split((2, 1), -1)
    if collapse:
        size = grid.new_tensor((sim.W, sim.H))
        xy = (((xy+1)*size/2).floor()+.5)*2/size-1
        # Back-project the centre of the current image patch to the same plane.
        slope = (xy[..., 1:]+1)*128-82
        height = (z*22+23)*((grid.reshape(1, -1, 3)[..., 1:2]+1)*128-82)/530
        z = (530*height/slope.clamp_min(1.)-23)/22
    z = 22*z+23
    centre = xy.new_tensor([0., 82./128-1.])
    t = xy.new_tensor([0., stride, 2*stride]).view(3, 1, 1)
    uv = centre+(xy-centre)*z/(z+t).clamp_min(.05)
    return torch.cat([uv, (z+t-23)/22], -1)


def local_fraction(xy, target, size, radius=6):
    """Fraction of ground neighbours sharing the training point's class."""
    ny, nx = size
    ground = torch.zeros(1, 2, ny, nx, device=target.device)
    x, y = xy.unbind(-1)
    index = (target.long()*ny+y)*nx+x
    ground.view(-1).scatter_add_(0, index, torch.ones_like(x, dtype=ground.dtype))
    mass = F.avg_pool2d(ground, 2*radius+1, 1, radius)[0, :, y, x]
    return mass.gather(0, target.long()[None])[0]/mass.sum(0).clamp_min(1.e-8)


def projected_fraction(index, target):
    """Training-only proportion sharing the class among voxel centres in the same cell."""
    n = torch.bincount(index)
    by_label = torch.bincount(2*index+target.long())
    return by_label[2*index+target.long()].float()/n[index].clamp_min(1)


def training(ids=TRAIN, compare=False):
    data = []
    for seed in ids:
        layout = m.training_cross
        item = sim.scene(seed, layout=layout)
        p, q, bda = s.perturb(item.p[None], item.q[None], seed)
        p = .9*p+.05*p.mean((-2, -1), keepdim=True)+.05/sim.D
        q = .95*q+.05/17
        stride = speed(seed)
        _, pair = sequence(seed, layout, p, q, stride)
        grid = m.grid(seed, a.height(p, q))
        ids3, gt = s.volume_targets(seed, bda, layout=layout)
        sel = (gt == 11) | (gt == 13)
        col = ids3[sel]//s.NZ
        x, y = col//s.NY, col%s.NY
        rays = viewpoints(grid[:, y, x], stride)
        index = cam.cell_indices(rays[..., :2], pair.shape[-2:])
        target = gt[sel] == 13
        fraction = local_fraction(torch.stack((x, y), 1), target, (s.NY, s.NX))
        row = (cam.patches(pair, index), target, fraction)
        if compare:
            cell = cam.cell_indices(grid[:, y, x, :2], q.shape[-2:])[0]
            row += (projected_fraction(cell, target),)
        data.append(row)
    return tuple(torch.cat(x) for x in zip(*data))


def groups(target, fraction, balanced):
    rare = fraction < .5
    if balanced:
        return [torch.where(z)[0] for z in (~target & ~rare, ~target & rare, target & ~rare, target & rare)]
    return [torch.where(z)[0] for z in (~target, target)]


def fit(data, seed, mode='history', steps=1600, width=24):
    features, pos, fraction = data
    if mode == 'single':
        features = features[:, :18].repeat(1, 3)
    torch.manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(54, width), torch.nn.ReLU(), torch.nn.Linear(width, 1))
    params = list(net.parameters())
    moments = [(torch.zeros_like(x), torch.zeros_like(x)) for x in params]
    pools = groups(pos, fraction, mode != 'regular')
    if not all(len(pool) for pool in pools):
        raise ValueError('Missing ground supervision group')
    for step in range(1, steps+1):
        idx = torch.cat([pool[torch.randint(len(pool), (512//len(pools),))] for pool in pools])
        x, label = features[idx], pos[idx]
        if mode in ('exchange', 'confusion'):
            # Invert both class channels in every view and the corresponding
            # 3D label. The local fraction is invariant under this exchange.
            swap = torch.rand(len(idx)) < .5
            x[swap] = x[swap].reshape(-1, 3, 2, 9).flip(2).flatten(1)
            label = label ^ swap
        if mode == 'confusion':
            # Draw one signed probability transfer per training site. Keep
            # the same transfer for all neighbour cells and history frames.
            z = x.reshape(-1, 3, 2, 9)
            beta = .8*torch.rand(len(idx), 1, 1)-.4
            shift = beta.relu()*z[:, :, 1]-(-beta).relu()*z[:, :, 0]
            z[:, :, 0] += shift
            z[:, :, 1] -= shift
        logits = net(x).flatten()
        loss = F.binary_cross_entropy_with_logits(logits, label.float())
        net.zero_grad()
        loss.backward()
        with torch.no_grad():
            for param, (mu, var) in zip(params, moments):
                mu.lerp_(param.grad, .1)
                var.lerp_(param.grad.square(), .001)
                lr = .004*(1-.999**step)**.5/(1-.9**step)
                param.addcdiv_(mu, var.sqrt()+1e-8, value=-lr)
    return net.eval()



MODES = ('aligned', 'single', 'regular', 'collapsed', 'ignore_pose', 'all', 'current_depth',
         'offset', 'misaligned', 'static', 'erased', 'blank')


REPEAT = ('aligned', 'cell', 'single', 'current_depth', 'all', 'mean_depth', 'cell_current_depth',
          'cell_squared', 'cell_mean_depth', 'cell_collapsed', 'cell_single', 'cell_all')


def estimate(models, pair, uv, valid):
    index = cam.cell_indices(uv[..., :2], pair.shape[-2:])
    return torch.stack([cam.evidence(pair, index, net) for net in models])*valid


def observe(seed, p, q, layout, models):
    height = a.height(p, q)
    grid = m.grid(seed, height)
    stride = speed(seed)
    depth, pair = sequence(seed, layout, p, q, stride)
    rays = viewpoints(grid, stride)
    visible = cam.depth_support(depth, rays)
    weight = visible.max(0).values
    usable = ((rays.abs() < 1).all(-1)).any(0)
    def query(frames, coords, mode='history'):
        return estimate(models[mode], frames, coords, usable)
    raw = query(pair, rays)
    current = rays[:1].expand_as(rays)
    single = query(pair[:1].expand_as(pair), current, 'single')
    if 'cell' in models:
        cell = query(pair, rays, 'cell')
        cell_single = query(pair[:1].expand_as(pair), current, 'cell_single')
        cell_flat = query(pair, viewpoints(grid, stride, collapse=True), 'cell')
        # Require multiple agreeing depths, or only any one.
        by_view = visible.mean(0)
        scores = [raw*weight, cell*weight, single*weight, raw*visible[0], raw,
                  raw*by_view, cell*visible[0], cell*weight.square(), cell*by_view,
                  cell_flat*weight, cell_single*weight, cell]
        return torch.stack(scores).reshape(len(REPEAT), len(models['history']), s.NY, s.NX), height
    regular = query(pair, rays, 'regular')
    collapsed = query(pair, viewpoints(grid, stride, collapse=True))
    ignored = query(pair, current)
    high = viewpoints(m.grid(seed, height+.1), stride)
    wrong = viewpoints(grid, stride+1.)
    stationary, repeated = sequence(seed, layout, p, q, 0.)
    static = query(repeated, current)*cam.depth_support(stationary, current).max(0).values
    leak = pair.clone()
    leak[:, 0] += leak[:, 1]
    leak[:, 1] = 0.
    scores = [raw*weight, single*weight, regular*weight, collapsed*weight, ignored*weight,
              raw, raw*visible[0], query(pair, high)*cam.depth_support(depth, high).max(0).values,
              query(pair, wrong)*cam.depth_support(depth, wrong).max(0).values, static,
              query(leak, rays)*weight, query(pair*0, rays)*weight]
    return torch.stack(scores).reshape(len(MODES), len(models['history']), s.NY, s.NX), height


def predict(record, name, gain=4., modes=MODES):
    old = torch.from_numpy(record['labels'])
    gap = torch.from_numpy(record['gap'])
    raw = torch.from_numpy(record['evidence'][:, modes.index(name)]).T
    return cam.classify(old, gap, raw, gain).numpy()


def run(output, replicate=False):
    modes = REPEAT if replicate else MODES
    ids = range(343000, 343064) if replicate else TEST
    data = training(compare=replicate)
    models = {mode: [fit(data[:3], seed, mode) for seed in SEEDS]
              for mode in ('history', 'single')}
    if replicate:
        alt = (data[0], data[1], data[3])
        models['cell'] = [fit(alt, seed) for seed in SEEDS]
        models['cell_single'] = [fit(alt, seed, 'single') for seed in SEEDS]
        del alt
    else:
        models['regular'] = [fit(data, seed, 'regular') for seed in SEEDS]
    del data
    nets = g.road.fit(m.dataset(m.TRAIN, 'train', 'baseline'))
    assert len(nets) == len(SEEDS)
    print('Trained', flush=True)
    test = {}
    def read(*args):
        return observe(*args, models)
    for case in a.CASES:
        test[case] = a.collect(nets, ids, case, observe=read)
        print(case, flush=True)
    with output.open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['mode', 'gain', 'case', 'metric', 'before', 'after', 'delta', 'low95', 'high95',
                    'seed0', 'seed1', 'seed2'])
        for name in modes:
            for gain in ((2., 4., 8.) if name in ('aligned', 'cell') else (4.,)):
                base = predict(test['bend'], name, gain, modes)
                for case, record in test.items():
                    new = predict(record, name, gain, modes)
                    for tag, row in a.comparison(test, case, base, new):
                        w.writerow([name, gain, case, tag, *[f'{x:.5f}' for x in row]])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('output', type=Path)
    ap.add_argument('--replicate', action='store_true', help='New scenes with image cell supervision controls')
    args = ap.parse_args()
    torch.set_num_threads(1)
    run(args.output, args.replicate)
