"""Controlled CPU motion experiment. No nuScenes scores or production timings."""
import argparse
import importlib
import sys
import types
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

# Load standalone math without importing the CUDA/MMCV plugin.
pkg = types.ModuleType('_prior_probe')
pkg.__path__ = [str(Path(__file__).resolve().parents[2] /
                    'projects/mmdet3d_plugin/models/model_utils')]
sys.modules[pkg.__name__] = pkg
Predictor = importlib.import_module('_prior_probe.ego_residual').EgoResidualPredictor


def geometry():
    rng = np.random.default_rng(5)
    u = rng.uniform(-.5, 703.5, 200000)
    v = rng.uniform(-.5, 255.5, len(u))
    d = rng.uniform(5, 45, len(u))

    def xyz(i, j, z):
        return np.stack([(i - 351.5) * z / 550, (j - 127.5) * z / 550, z], 1)

    for centered in (False, True):
        i, j, z = (u + .5) // 16, (v + .5) // 16, d * 2 // 1 / 2
        if centered:
            mapped = xyz(i * 16 + 7.5, j * 16 + 7.5, z + .25)
        else:
            mapped = xyz(i * 703 / 43, j * 255 / 15, z)
        err = np.linalg.norm(mapped - xyz(u, v, d), axis=1)
        print('Synthetic ray error in m, centered', centered,
              'mean / >30m mean / p90', np.round([err.mean(), err[d > 30].mean(),
                                                   np.percentile(err, 90)], 4))


def scene(seed, batch, regime='mixed', times=(1, 2, 3), vru=False):
    # Pure translation in a stationary ego frame. Two known heights and 18
    # labels. The model only receives t, t-.5 and t-1; perturbed historical
    # mass maps simulate lifting errors. No instance IDs passed to the model.
    gen = torch.Generator().manual_seed(seed)
    h, w = 40, 64
    y, x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing='ij')
    xy = torch.stack([x, y], dim=-1)
    origin = torch.rand(batch, 3, 2, generator=gen) * torch.tensor([12., 10.])
    origin += torch.tensor([[21., 6.], [29., 19.], [18., 17.]])
    speed = torch.rand(batch, 3, 2, generator=gen) * 2 - 1
    speed *= torch.tensor([[10., 2.], [3., 2.], [12., 2.]] if vru
                          else [[6., 2.], [3., 2.], [4., 2.]])
    if regime == 'slow':
        speed = F.normalize(speed, dim=-1)  # exactly one 40 cm cell per second
    if regime == 'stopped':
        speed.zero_()
    elif regime == 'crowded':
        # Three different classes within a small area. Keep the same
        # velocity distribution as the mixed test.
        origin = torch.tensor([28., 16.]) + .4 * (origin - torch.tensor([18., 6.]))
    bend = torch.randn(batch, 3, 2, generator=gen) * .35
    if regime == 'brake':
        bend = -speed / 6  # velocity decays to zero at 3s
    elif regime == 'reverse':
        bend = -speed / 3  # U-turn along the same line, back to origin at 3s
    elif regime == 'stopped':
        bend.zero_()
    if regime == 'slow':
        bend.zero_()
    classes = [2, 7, 6] if vru else [4, 7, 2]
    width = torch.tensor([.85, .6, .9] if vru else [1.7, 1.15, 1.25])[None, :, None, None]

    def density(t, jitter=0.):
        position = origin + speed * t + bend * max(t, 0)**2
        position += jitter * torch.randn(position.shape, generator=gen)
        dist = (xy - position[:, :, None, None]).square().sum(-1)
        return torch.exp(-.5 * dist / width.square())

    def labels(t):
        peak, idx = density(t).max(1)
        obj = torch.where(peak > .35, torch.tensor(classes)[idx], 17)
        road = torch.where(x[None].expand_as(obj) < 32, 11, 13)
        return torch.stack((road, obj), dim=-1).transpose(1, 2)

    priors = []
    for t in (0., -.5, -1.):
        p = torch.zeros(batch, 17, h, w)
        p[:, classes] = density(t, .3 if t else .15)
        if regime == 'occluded' and t == -.5:
            p.zero_()
        priors.append(p)
    # Same frozen current estimates / proxy BEV features on both sides.
    current = 5. * F.one_hot(labels(0.), 18).float()
    bev = torch.cat([p[:, classes] for p in priors], dim=1)
    pose = torch.eye(4).repeat(batch, 1, 1)
    return (bev, current, priors, pose, pose, pose[:, :3, :3]), [labels(t) for t in times]


def run(steps, seed, eval_seed, damped):
    torch.manual_seed(seed)
    models = [Predictor(channels=9, output_channels=36, hidden=16, rank=8,
                        track_gain=float(v), damped=damped) for v in (0, 1)]
    models[1].load_state_dict(models[0].state_dict(), strict=True)
    momentum = [[torch.zeros_like(p) for p in m.parameters()] for m in models]
    weight = torch.ones(18)
    weight[[2, 4, 7]] = 12
    for i in range(steps):
        # Both optimizations see exactly the same stationary, weak-history
        # and changing-speed examples. Reversal is held out as a stress test.
        regime = ('mixed', 'stopped', 'mixed', 'brake', 'occluded')[i % 5]
        args, targets = scene(100000 * seed + i, 4, regime)
        for model, buffers in zip(models, momentum):
            model.zero_grad()
            loss = sum(F.cross_entropy(out.reshape(-1, 18), gt.reshape(-1), weight)
                       for out, gt in zip(model(*args), targets))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            # Plain momentum SGD. No CUDA or compiler/optimizer dependencies.
            with torch.no_grad():
                for p, v in zip(model.parameters(), buffers):
                    v.mul_(.9).add_(p.grad)
                    p.add_(v, alpha=-.00001)

    print('Toy held-out IoU (%) averaged over car, pedestrian, bicycle, 1/2/3s')
    import copy
    disabled = copy.deepcopy(models[1])
    disabled.track_gain = 0.
    models.append(disabled)
    anonymous = copy.deepcopy(models[1])
    anonymous.class_history = False
    models.append(anonymous)
    for tag in ('mixed', 'stopped', 'brake', 'occluded', 'reverse', 'crowded'):
        sums = torch.zeros(len(models), 3, 3, 2)
        with torch.no_grad():
            for j in range(16):
                args, target = scene(eval_seed + j, 4, tag)
                for i, model in enumerate(models):
                    for k, out in enumerate(model.eval()(*args)):
                        pred = out.argmax(-1)
                        for c, label in enumerate((4, 7, 2)):
                            a, b = pred == label, target[k] == label
                            sums[i, k, c, 0] += (a & b).sum()
                            sums[i, k, c, 1] += (a | b).sum()
        score = (100 * sums[..., 0] / sums[..., 1].clamp_min(1)).mean(-1).numpy()
        print(tag, 'baseline', score[0].round(2), 'track', score[1].round(2),
              'delta', (score[1] - score[0]).round(2),
              'same_weights_off', score[2].round(2), 'no_history_labels', score[3].round(2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--steps', type=int, default=100)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--eval-seed', type=int, default=90000000)
    parser.add_argument('--damped', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    geometry()
    run(args.steps, args.seed, args.eval_seed, args.damped)
