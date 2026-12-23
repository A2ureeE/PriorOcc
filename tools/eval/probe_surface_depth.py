"""Compare training targets with identical noisy inputs and a held-out 3D readout.

Synthetic CPU study only. The small relative-depth predictor stands in for
the image network. It is not part of PriorOcc. No test targets enter it.
"""
import argparse
import json
from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


study = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name('probe_occ_readout.py'))))
sim = study.sim
targets = SimpleNamespace(**runpy.run_path(str(study.PLUGIN / 'datasets/pipelines/surface_targets.py')))
BOUNDS = (1., 45., .5)


def observations(scene, seed, samples):
    """Select labelled pixels disjoint from both simulated input streams."""
    pick = torch.ones_like(scene.y, dtype=torch.bool)
    if samples < 24:
        rng = torch.Generator().manual_seed(41791 + seed)
        order = torch.rand(len(pick), generator=rng)
        # Stable grouping by cell preserves random order inside each patch.
        shuffle = order.argsort()
        idx = shuffle[scene.cell[shuffle].argsort(stable=True)].reshape(-1, 24)
        pick.zero_()
        pick[idx[:, :samples]] = True
    u, v = (2 * x[scene.test_pixels][pick] for x in (sim.U, sim.V))
    z, y = scene.test_depth[pick], scene.y[pick]
    size = (16*sim.H, 16*sim.W)
    points = torch.stack((u, v, z), 1)
    ids = torch.arange(len(z))
    _, first = targets.nearest_surface(points, y, size, 16, BOUNDS, ids)
    pairs = targets.surface_pairs(points, y, ids, first, size, 16, BOUNDS)
    image = z.new_zeros(size)
    image[v, u] = z
    counts = sim.ray.patch_depth_counts(image[None, None], 16, BOUNDS, sim.D)
    return counts, pairs


def features(p, q):
    """Shared depth support and semantic agreement along the two image axes."""
    q = F.normalize(q, dim=1)
    parts = [p]
    for axis in (-1, -2):
        def edge(x):
            return x.narrow(axis, 0, x.size(axis)-1), x.narrow(axis, 1, x.size(axis)-1)
        a, b = edge(p)
        left, right = edge(q)
        sim_score = (left * right).sum(1, True)
        pad = (0, 0) if axis == -2 else ()
        def both(l, r):
            return .5 * (F.pad(l, pad+(0, 1)) + F.pad(r, pad+(1, 0)))
        parts.extend([both(b, a), both(b*sim_score, a*sim_score)])
    x = torch.stack(parts, -1).permute(0, 2, 3, 4, 1).reshape(-1, 5, sim.D)
    return (x*100).log1p()


def inputs(scene, seed, noise='clean'):
    p, q, _ = study.perturb(*sim.inputs([scene], noise), seed)
    return .9*p + .05*p.mean((-2, -1), keepdim=True) + .05/sim.D, .95*q + .05/sim.C


def training(seeds, samples):
    rows = []
    for seed in seeds:
        scene = sim.scene(seed)
        p, q = inputs(scene, seed)
        counts, pairs = observations(scene, seed, samples)
        rows.append((features(p, q), p[0].flatten(1).T, counts, pairs.reshape(-1, 4)))
    return tuple(torch.cat(values) for values in zip(*rows))


def fit(data, mode, seed, steps):
    x, p, counts, pairs = data
    y = sim.ray.surface_depth_targets(counts, pairs, mode)
    torch.manual_seed(seed + 180)
    net = nn.Sequential(nn.Conv1d(5, 8, 3, padding=1), nn.ReLU(), nn.Conv1d(8, 1, 1))
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)
    params = list(net.parameters())
    moments = [(torch.zeros_like(w), torch.zeros_like(w)) for w in params]
    for step in range(1, steps+1):
        idx = torch.randint(len(y), (192,))
        pred = (p[idx].log() + net(x[idx])[:, 0]).softmax(1)
        loss = F.binary_cross_entropy(pred, y[idx], reduction='sum') / len(idx)
        net.zero_grad()
        loss.backward()
        with torch.no_grad():
            for w, (a, b) in zip(params, moments):
                a.lerp_(w.grad, .1)
                b.lerp_(w.grad.square(), .001)
                rate = .01 * (1-.999**step)**.5 / (1-.9**step)
                w.addcdiv_(a, b.sqrt()+1e-8, value=-rate)
    net.eval()

    def predict(p, q):
        z = net(features(p, q)).reshape(len(p), sim.H, sim.W, sim.D).permute(0, 3, 1, 2)
        return (p.log() + z).softmax(1)
    return predict


@torch.no_grad()
def attribution(predictor, scene, p, q):
    """Give each visible class in a mixed patch one vote, irrespective of area."""
    p = predictor(p, q)
    assignment, _ = sim.ray.subcell_split(p, q)
    cell, d, label = scene.cell, scene.d, scene.y
    rank = assignment.rank[0].flatten(1)[d, cell]
    tilt = assignment.tilt[0].flatten(1)[label, cell]
    # Fixed marginals imply P(d|class) = p_d (1 + rank_d tilt_class).
    prob = p[0].flatten(1)[d, cell] * (1 + rank * tilt)
    key = cell * sim.C + label
    count = torch.bincount(key)[key]
    weight = scene.mixed.float() / count
    rare = weight * (count <= 6)
    nll = -prob.clamp_min(1e-10).log()
    # Reverse the question: can the patch identify the class at the true depth?
    t = assignment.tilt[0].flatten(1)[:, cell]
    posterior = q[0].flatten(1)[:, cell] * (1 + rank * t)
    correct = (posterior.argmax(0) == label).float() * 100
    return torch.stack([weight.sum(), (nll*weight).sum(), rare.sum(), (nll*rare).sum(),
                        weight.sum(), (correct*weight).sum(), rare.sum(), (correct*rare).sum()]).numpy()


def summarize(paths, output):
    """Re-fit only the tiny predictors for depth diagnostics on existing 3D runs."""
    import csv
    groups = {}
    for path in paths:
        with np.load(path, allow_pickle=False) as archive:
            spec = json.loads(str(archive['args']))
            mode = spec.pop('mode')
            spec.pop('output')
            key = json.dumps(spec, sort_keys=True)
            group = groups.setdefault(key, {})
            if mode in group:
                raise ValueError('Duplicate depth supervision run')
            group[mode] = {n: archive[n] for n in spec['noise']}
    with output.open('w', newline='') as handle:
        writer = csv.writer(handle, lineterminator='\n')
        writer.writerow(['samples', 'noise', 'baseline', 'candidate', 'metric', 'before',
                         'after', 'delta', 'scene_ci025', 'scene_ci975'])
        for key, group in groups.items():
            args = SimpleNamespace(**json.loads(key))
            if set(group) != {'pairs', 'regions', 'returns'}:
                raise ValueError('Need the three matched target policies per protocol')
            data = training(range(args.train_start, args.train_start + args.train), args.samples)
            ids = range(args.start, args.start + args.test)
            nets = {mode: [fit(data, mode, s, args.depth_steps) for s in range(args.seeds)]
                    for mode in group}
            for noise in args.noise:
                diagnostics = {mode: [] for mode in group}
                for seed in ids:
                    scene = sim.scene(seed, varied=noise == 'yaw')
                    p, q = inputs(scene, seed, noise)
                    for mode in group:
                        results = [attribution(net, scene, p, q) for net in nets[mode]]
                        diagnostics[mode].append(np.mean(results, axis=0))
                for old, new in [('pairs', 'regions'), ('pairs', 'returns'), ('returns', 'regions')]:
                    stats = study.paired_metrics(group[old][noise], group[new][noise])
                    ref, alt = np.array(diagnostics[old]), np.array(diagnostics[new])
                    weights = np.random.default_rng(9381).multinomial(
                        args.test, np.full(args.test, 1./args.test), size=2048)
                    for i, metric in [(0, 'mixed_depth_nll'), (2, 'minority_depth_nll'),
                                      (4, 'mixed_class_acc'), (6, 'minority_class_acc')]:
                        assert np.array_equal(ref[:, i], alt[:, i])
                        delta = alt[:, i+1] - ref[:, i+1]
                        count = ref[:, i].sum()
                        ci = np.quantile((weights @ delta)/(weights @ ref[:, i]), [.025, .975])
                        stats[metric] = dict(before=ref[:, i+1].sum()/count,
                                             after=alt[:, i+1].sum()/count,
                                             delta=delta.sum()/count, interval=ci)
                    for name, row in stats.items():
                        if row['interval'] is not None:
                            writer.writerow([args.samples, noise, old, new, name,
                                             row['before'], row['after'], row['delta'], *row['interval']])
                    print(args.samples, noise, old, new,
                          {k: round(float(stats[k]['delta']), 4) for k in
                           ('miou', 'minority_depth_nll', 'mixed_class_acc', 'minority_class_acc')})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument('--mode', choices=['pairs', 'returns', 'regions'])
    source.add_argument('--summarize', nargs='+', type=Path)
    ap.add_argument('--samples', type=int, choices=range(1, 25), default=6)
    ap.add_argument('--train', type=int, default=36)
    ap.add_argument('--test', type=int, default=48)
    ap.add_argument('--train-start', type=int, default=124000)
    ap.add_argument('--start', type=int, default=125000)
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--steps', type=int, default=800)
    ap.add_argument('--depth-steps', type=int, default=400)
    ap.add_argument('--noise', nargs='+', choices=['clean', 'yaw', 'shift'], default=['clean', 'yaw'])
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    if min(args.train, args.test, args.steps, args.seeds, args.depth_steps) < 1 or (
            args.start < args.train_start + args.train):
        ap.error('Require disjoint scene sets and positive counts')
    torch.set_num_threads(1)
    if args.summarize:
        return summarize(args.summarize, args.output)
    del args.summarize
    training_ids = range(args.train_start, args.train_start + args.train)
    test_ids = range(args.start, args.start + args.test)
    data = training(training_ids, args.samples)
    hist = {noise: [] for noise in args.noise}
    for seed in range(args.seeds):
        predictor = fit(data, args.mode, seed, args.depth_steps)
        def prepare(ids, noise):
            return study.prepare(ids, 'subcell-balanced-lean', noise, perturbed=True,
                                 volume=True, dense=True, depth_filter=predictor)
        train = prepare(training_ids, 'clean')
        net = study.fit(train, seed, args.steps, grouped=True, stratified=True)
        del train
        for noise in args.noise:
            result = study.evaluate(net, prepare(test_ids, noise))
            hist[noise].append(result)
            metrics = study.metrics(result.sum(0))
            print(args.mode, args.samples, seed, noise,
                  {k: round(float(metrics[k]), 2) for k in ('miou', 'geometry', 'pedestrian')}, flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, args=json.dumps(vars(args), default=str), **hist)


if __name__ == '__main__':
    main()
