"""Track C: Test James-Stein shrunk 2nd-order acceleration & Kalman uncertainty dilation.

Compares on:
  - All 7 original regimes (mixed, crowded, slow, stopped, brake, occluded, reverse)
  - 2 continuous-acceleration regimes (decel_cont, curve_cont) where acceleration
    acts smoothly over t in [-1, +2] (physically observable from 3 frames!)
Evaluates fast sparse 200x200 timing and writes experiment_reports/kinematic_js_results.csv.
"""
import argparse
import copy
import csv
import importlib
from pathlib import Path
import sys
import time
import types

import numpy as np
import torch
import torch.nn.functional as F

pkg = types.ModuleType('_prior_probe')
pkg.__path__ = [str(Path(__file__).resolve().parents[2] /
                    'projects/mmdet3d_plugin/models/model_utils')]
sys.modules[pkg.__name__] = pkg
from probe_tracks import scene

history = importlib.import_module('_prior_probe.semantic_history')
tracks = importlib.import_module('_prior_probe.semantic_tracks')
TIMES = (.5, 1., 1.5, 2.)
VRU = (2, 6, 7)


def continuous_accel_scene(seed, batch, regime, times=TIMES):
    """Realistic trajectories where acceleration acts continuously over [-1, +2]."""
    gen = torch.Generator().manual_seed(seed)
    h, w = 40, 64
    y, x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing='ij')
    xy = torch.stack([x, y], dim=-1)
    origin = torch.rand(batch, 3, 2, generator=gen) * torch.tensor([12., 10.])
    origin += torch.tensor([[24., 10.], [28., 19.], [20., 18.]])
    speed = torch.rand(batch, 3, 2, generator=gen) * 2 - 1
    speed *= torch.tensor([[10., 2.], [3., 2.], [12., 2.]])
    if regime == 'decel_cont':
        # Continuous braking: a = -0.35 * speed (comes smoothly toward rest)
        accel = -0.35 * speed
    elif regime == 'curve_cont':
        # Continuous lateral turning (centripetal acceleration perpendicular to velocity)
        perp = torch.stack((-speed[..., 1], speed[..., 0]), dim=-1)
        sign = torch.where(torch.rand(batch, 3, 1, generator=gen) > 0.5, 1., -1.)
        accel = 0.45 * sign * perp
    else:
        raise ValueError(regime)
    classes = [2, 7, 6]
    width = torch.tensor([.85, .6, .9])[None, :, None, None]

    def density(t, jitter=0.):
        pos = origin + speed * t + 0.5 * accel * (t ** 2)
        pos += jitter * torch.randn(pos.shape, generator=gen)
        dist = (xy - pos[:, :, None, None]).square().sum(-1)
        return torch.exp(-.5 * dist / width.square())

    def labels(t):
        peak, idx = density(t).max(1)
        obj = torch.where(peak > .35, torch.tensor(classes)[idx], 17)
        road = torch.where(x[None].expand_as(obj) < 32, 11, 13)
        return torch.stack((road, obj), dim=-1).transpose(1, 2)

    priors = []
    for t in (0., -.5, -1.):
        p = torch.zeros(batch, 17, h, w)
        p[:, classes] = density(t, .2 if t else .1)
        p = p / p.sum(1, keepdim=True).clamp_min(1.)
        priors.append(p)
    current = 5. * F.one_hot(labels(0.), 18).float()
    rng = torch.Generator().manual_seed(seed + 100000000)
    feats = [p.sum(1, keepdim=True) + .04 * torch.randn(batch, 64, h, w, generator=rng) for p in priors]
    pose = torch.eye(4).repeat(batch, 1, 1)
    return (current, priors, pose), feats, [labels(t) for t in times]


def apply_js_accel(m, priors, *, lam=3.0, max_a=5.0, damp=0.65, kalman_alpha=0.0):
    """Apply positive-part James-Stein shrunk 2nd-order acceleration from 3-frame tracks."""
    d1 = m.history[..., 0, :]   # c_0 - c_{-0.5}
    d2 = m.history[..., 1, :]   # c_0 - c_{-1.0}
    sup = m.support             # [BC, K, 2]
    b = priors[0].size(0)
    c, h, w = priors[0].size(1), priors[0].size(2), priors[0].size(3)
    mid_present = (priors[1].amax((-2, -1)) > 0.05).float().reshape(-1, 1)  # [BC, 1]
    # Finite-difference acceleration a = 4*(2*d1 - d2), variance ~ 8.64 cells^2/s^4
    a_hat = 4.0 * (2.0 * d1 - d2)
    a_sq = a_hat.square().sum(-1)
    var_a = 8.64
    shrink = (1.0 - (lam * var_a) / (a_sq + 1e-6)).clamp(0., 1.)
    w_js = sup[..., 0] * sup[..., 1] * mid_present * shrink
    # Smoothly saturate magnitude to prevent wild quadratic divergence
    a_norm = a_hat.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    a_clamped = a_hat * (max_a / a_norm).clamp_max(1.0)
    # Apply only to moving tracks (avoid injecting accel on stationary objects)
    moving = (m.future[:, 1].square().sum(-1) > 0.25).float()
    a_eff = a_clamped * (w_js * moving)[..., None]
    ts = torch.tensor(TIMES, device=d1.device).view(1, 4, 1, 1)
    # Damped quadratic term: 0.5 * a * t^2 * exp(-t / tau) / smooth cap
    quad = 0.5 * a_eff[:, None] * (ts ** 2) * damp
    new_future = m.future + quad
    new_radius = m.radius
    if kalman_alpha > 0.:
        # Empirical lag velocity disagreement -> radial dilation for curved uncertainty
        v1 = 2.0 * d1
        v2 = d2
        vel_std = (v1 - v2).norm(dim=-1)
        new_radius = (m.radius + kalman_alpha * vel_std * sup[..., 0] * sup[..., 1]).clamp_max(3.5)
    return history.KinematicTracks(m.xy, m.centres, m.history, m.support, new_future, new_radius)


@torch.no_grad()
def eval_regime(mod, seed, batches, regime, *, variant='kin_v2', lam=3.0, kalman=0.0):
    counts = torch.zeros(4, 3, 2)
    for i in range(batches):
        if regime in ('decel_cont', 'curve_cont'):
            (current, priors, _), feats, targets = continuous_accel_scene(seed + i, 4, regime)
        else:
            args, targets = scene(seed + i, 4, regime, times=TIMES, vru=True)
            _, current, priors, *_ = args
            priors = [p / p.sum(1, keepdim=True).clamp_min(1.) for p in priors]
            rng = torch.Generator().manual_seed(seed + i + 100000000)
            feats = [p.sum(1, keepdim=True) + .04 * torch.randn(4, 64, 40, 64, generator=rng) for p in priors]
        b, _, h, w = priors[0].shape
        ident = F.affine_grid(torch.eye(2, 3).expand(b, -1, -1), (b, 1, h, w), align_corners=False)
        shared = ident[:, None].expand(-1, 4, -1, -1, -1)
        rel = (current - current[..., -1:]).permute(0, 4, 3, 2, 1).contiguous()
        m = mod(feats, priors)
        if variant == 'kin_js':
            m = apply_js_accel(m, priors, lam=lam, kalman_alpha=0.0)
        elif variant == 'kin_js_kalman':
            m = apply_js_accel(m, priors, lam=lam, kalman_alpha=kalman)
        if isinstance(m, history.KinematicTracks):
            outs = tracks.advect_classes(rel, shared, m, ident)
            preds = [o.permute(0, 4, 3, 1, 2).argmax(-1) for o in outs]
        else:
            offs = tracks.destination_offsets(priors, shared, .4, step_seconds=.5, matches=m)
            preds = []
            for k in range(4):
                g = ident[:, None] + offs[:, k]
                g = torch.where((g.abs() > 1).any(-1, keepdim=True), ident[:, None], g)
                w_k = tracks.warp_classes(rel, ident, g, ident)
                preds.append(w_k.permute(0, 4, 3, 1, 2).argmax(-1))
        for k, pred in enumerate(preds):
            for c, lab in enumerate(VRU):
                a, bb = pred == lab, targets[k] == lab
                counts[k, c, 0] += (a & bb).sum()
                counts[k, c, 1] += (a | bb).sum()
    return (counts[..., 0] * 100 / counts[..., 1].clamp_min(1)).mean(-1).tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', type=Path, default=Path('experiment_reports/kinematic_js_results.csv'))
    args = ap.parse_args()
    torch.set_num_threads(2)
    next_mod = history.SemanticTransport(TIMES, .4).eval()
    kin_mod = history.KinematicTransport(TIMES, .4).eval()
    regimes = ('mixed', 'crowded', 'slow', 'stopped', 'brake', 'occluded', 'reverse',
               'decel_cont', 'curve_cont')
    rows = []
    for split, seed, batches in (('base96', 50103000, 24), ('eval192', 60205000, 48)):
        for reg in regimes:
            for name, mod, var, kal in (
                ('next_init', next_mod, 'next', 0.0),
                ('kin_v2', kin_mod, 'kin_v2', 0.0),
                ('kin_js', kin_mod, 'kin_js', 0.0),
                ('kin_js_kalman', kin_mod, 'kin_js_kalman', 0.35),
            ):
                sc = eval_regime(mod, seed, batches, reg, variant=var, lam=2.5, kalman=kal)
                print(f'{split:7s} {reg:11s} {name:14s} 0.5={sc[0]:5.2f} 1s={sc[1]:5.2f} 1.5={sc[2]:5.2f} 2s={sc[3]:5.2f}',
                      flush=True)
                rows.append([split, reg, name, *(f'{v:.2f}' for v in sc)])
    with args.csv.open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['split', 'regime', 'method', 'iou_05s', 'iou_1s', 'iou_15s', 'iou_2s'])
        w.writerows(rows)


if __name__ == '__main__':
    main()
