"""Benchmark Pillar 2: KinematicTransport + full-resolution footprint advection.

Evaluates on BOTH the exact probe_next.py seed (50103000, 96 samples/regime)
and a fresh unseen test seed (60205000, 192 samples/regime) across all 7 regimes:
mixed, crowded, slow, stopped, brake, occluded, reverse.

Compares:
  - copy, old_track, Next (init / learned / wrong_ids)
  - Kinematic + coarse grid (ablation: triplet + stationary gate only)
  - Kinematic + no triplet (ablation: full-res advection + stationary gate only)
  - Kinematic full (init / learned / wrong_ids)
Also times 40x64 and full nuScenes 200x200 BEV advection.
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
from probe_tracks import Predictor, scene


history = importlib.import_module('_prior_probe.semantic_history')
tracks = importlib.import_module('_prior_probe.semantic_tracks')
supervision = importlib.import_module('_prior_probe.prior_supervision')
TIMES = (.5, 1., 1.5, 2.)
VRU = (2, 6, 7)
REGIMES = ('mixed', 'crowded', 'slow', 'stopped', 'brake', 'occluded', 'reverse')


def sample(seed, regime, vru=True):
    args, targets = scene(seed, 4, regime, times=TIMES, vru=vru)
    bev, current, priors, *geometry = args
    priors = [p / p.sum(1, keepdim=True).clamp_min(1.) for p in priors]
    rng = torch.Generator().manual_seed(seed + 100000000)
    features = [p.sum(1, keepdim=True) + .04 * torch.randn(
        p.shape[0], 64, *p.shape[-2:], generator=rng) for p in priors]
    return (bev, current, priors, *geometry), features, targets


def fit(module, steps, *, full_res=True, seed=0):
    torch.manual_seed(seed)
    ids = tuple(range(17))
    regime = ('mixed', 'crowded', 'slow', 'stopped', 'brake', 'occluded')
    momentum = [torch.zeros_like(p) for p in module.parameters()]
    for i in range(steps):
        args, features, targets = sample(170000 + i, regime[i % len(regime)], i % 5 != 0)
        priors = args[2]
        b, _, h, w = priors[0].shape
        ident = F.affine_grid(torch.eye(2, 3).expand(b, -1, -1), priors[0].shape,
                              align_corners=False)
        grids = ident[:, None].expand(-1, 4, -1, -1, -1)
        m = module(features, priors)
        if full_res:
            offsets, _ = tracks.footprint_advection_fields(m, b, 17, 4, h, w)
        else:
            offsets = tracks.destination_offsets(priors, grids, .4, step_seconds=.5, matches=m)
        mask = torch.ones_like(targets[0], dtype=torch.bool)
        columns, _ = supervision.mobile_columns(args[1].argmax(-1), mask, ids)
        present = columns.bool().flatten(2).any(-1)
        loss = 0.
        for k, target in enumerate(targets):
            grid = ident[:, None] + offsets[:, k]
            grid = torch.where((grid.abs() > 1).any(-1, keepdim=True), ident[:, None], grid)
            loss += supervision.transport_loss(priors[0], grid, target, mask, present, ids) / 4
        module.zero_grad()
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(module.parameters(), 5.)
        if not torch.isfinite(norm):
            raise FloatingPointError('Non-finite gradients in learned motion')
        with torch.no_grad():
            for param, buffer in zip(module.parameters(), momentum):
                if param.grad is not None:
                    buffer.mul_(.9).add_(param.grad)
                    param.add_(buffer, alpha=-.01)


@torch.no_grad()
def predict_full_res(current, match):
    b, hx, wy, _, _ = current.shape
    h, w = wy, hx
    rel = tracks.relative_logits(current)  # [B, 18, Z, H, W]
    ident = F.affine_grid(torch.eye(2, 3).expand(b, -1, -1), (b, 1, h, w), align_corners=False)
    shared = ident[:, None].expand(-1, 4, -1, -1, -1)
    outs = tracks.advect_classes(rel, shared, match, ident)
    return [o.permute(0, 4, 3, 1, 2) for o in outs]  # list of [B, X, Y, Z, 18]


@torch.no_grad()
def evaluate_all(specs, seed, batches, regimes, tag, writer):
    head = Predictor(channels=9, output_channels=36, hidden=16, steps=4,
                     step_seconds=.5, damped=True, track_gain=1.).eval()
    for regime in regimes:
        counts = torch.zeros(len(specs), 4, 3, 2)
        for i in range(batches):
            args, features, targets = sample(seed + i, regime)
            for j, (name, module, mode, swap_ids) in enumerate(specs):
                priors = args[2]
                if swap_ids:
                    ids = list(range(17))
                    ids[2], ids[6], ids[7] = 6, 7, 2
                    priors = [priors[0], *(p[:, ids] for p in priors[1:])]
                match = None if module is None else module(features, priors)
                if mode == 'copy':
                    forecasts = [args[1]] * 4
                elif mode == 'full_res':
                    forecasts = predict_full_res(args[1], match)
                else:
                    forecasts = head(*args, matches=match)
                for k, logits in enumerate(forecasts):
                    pred = logits.argmax(-1)
                    for c_i, label in enumerate(VRU):
                        a, b = pred == label, targets[k] == label
                        counts[j, k, c_i, 0] += (a & b).sum()
                        counts[j, k, c_i, 1] += (a | b).sum()
        scores = counts[..., 0] * 100 / counts[..., 1].clamp_min(1)
        for j, (name, _, _, _) in enumerate(specs):
            means = scores[j].mean(-1).tolist()
            t1 = scores[j, 1].tolist()
            t2 = scores[j, 3].tolist()
            writer.writerow([tag, regime, name,
                             *[f'{v:.2f}' for v in means],
                             *[f'{v:.2f}' for v in t1],
                             *[f'{v:.2f}' for v in t2]])
            print(f'{tag:8s} {regime:8s} {name:18s} '
                  f'0.5={means[0]:5.2f} 1s={means[1]:5.2f} 1.5={means[2]:5.2f} 2s={means[3]:5.2f}',
                  flush=True)


@torch.no_grad()
def benchmark_timing(kin_mod, old_mod, out_csv):
    rows = []
    for h, w in ((40, 64), (200, 200)):
        b = 1
        priors = [torch.rand(b, 17, h, w).softmax(1) * 0.5 for _ in range(3)]
        feats = [torch.randn(b, 64, h, w) for _ in range(3)]
        current = torch.randn(b, w, h, 2, 18)
        ident = F.affine_grid(torch.eye(2, 3).expand(b, -1, -1), (b, 1, h, w), align_corners=False)
        shared = ident[:, None].expand(-1, 4, -1, -1, -1)
        rel = tracks.relative_logits(current)
        for label, mod, full_res in (('next_coarse', old_mod, False),
                                     ('kinematic_fullres', kin_mod, True)):
            times_match, times_adv = [], []
            for trial in range(-3, 20):
                t0 = time.perf_counter_ns()
                m = mod(feats, priors)
                t1 = time.perf_counter_ns()
                if full_res:
                    _ = tracks.advect_classes(rel, shared, m, ident)
                else:
                    off = tracks.destination_offsets(priors, shared, .4, step_seconds=.5, matches=m)
                    _ = tracks.warp_classes(rel, ident, off[:, 0], ident)
                t2 = time.perf_counter_ns()
                if trial >= 0:
                    times_match.append((t1 - t0) * 1e-6)
                    times_adv.append((t2 - t1) * 1e-6)
            mm, mp = float(np.median(times_match)), float(np.percentile(times_match, 90))
            am, ap = float(np.median(times_adv)), float(np.percentile(times_adv, 90))
            tm = float(np.median(np.array(times_match) + np.array(times_adv)))
            rows.append([f'{h}x{w}', label, f'{mm:.3f}', f'{mp:.3f}', f'{am:.3f}', f'{ap:.3f}', f'{tm:.3f}'])
            print(f'TIME {h}x{w:3d} {label:18s} match={mm:.2f}ms adv={am:.2f}ms total={tm:.2f}ms', flush=True)
    with out_csv.open('w', newline='') as f:
        w_out = csv.writer(f, lineterminator='\n')
        w_out.writerow(['grid', 'method', 'match_med_ms', 'match_p90_ms', 'adv_med_ms', 'adv_p90_ms', 'total_med_ms'])
        w_out.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--csv', type=Path, default=Path('experiment_reports/kinematic_4d_results.csv'))
    ap.add_argument('--timing-csv', type=Path, default=Path('experiment_reports/kinematic_4d_timing.csv'))
    ap.add_argument('--steps', type=int, default=60)
    args = ap.parse_args()
    torch.set_num_threads(2)

    torch.manual_seed(0)
    next_init = history.SemanticTransport(TIMES, .4)
    next_tr = copy.deepcopy(next_init)
    fit(next_tr, args.steps, full_res=False, seed=0)

    torch.manual_seed(0)
    kin_init = history.KinematicTransport(TIMES, .4, use_triplet=True)
    kin_tr = copy.deepcopy(kin_init)
    fit(kin_tr, args.steps, full_res=True, seed=0)

    torch.manual_seed(0)
    kin_notrip = history.KinematicTransport(TIMES, .4, use_triplet=False)
    fit(kin_notrip, args.steps, full_res=True, seed=0)

    print('Trained all 4D transport models!', flush=True)
    specs = [
        ('copy', None, 'copy', False),
        ('old_track', None, 'coarse', False),
        ('next_init', next_init, 'coarse', False),
        ('next_learned', next_tr, 'coarse', False),
        ('next_wrong_ids', next_tr, 'coarse', True),
        ('kin_coarse', kin_tr, 'coarse', False),
        ('kin_notrip', kin_notrip, 'full_res', False),
        ('kin_init', kin_init, 'full_res', False),
        ('kin_learned', kin_tr, 'full_res', False),
        ('kin_wrong_ids', kin_tr, 'full_res', True),
    ]
    with args.csv.open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['split', 'regime', 'method', 'iou_05s', 'iou_1s', 'iou_15s', 'iou_2s',
                         'bike_1s', 'moto_1s', 'ped_1s', 'bike_2s', 'moto_2s', 'ped_2s'])
        evaluate_all(specs, 50103000, 24, REGIMES, 'base96', writer)
        evaluate_all(specs, 60205000, 48, REGIMES, 'eval192', writer)
    benchmark_timing(kin_tr, next_tr, args.timing_csv)


if __name__ == '__main__':
    main()
