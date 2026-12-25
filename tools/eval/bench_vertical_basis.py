"""Single-thread CPU benchmark for Pillar 3 vertical-basis lifting overhead.

Compares standard `pool_footprint` policies (`conditional`, `trim`, `nucleus`)
against `nucleus` + `site_visibility_height` and `nucleus` + `site_tri_band_height`
on identical 6-camera 3-frame synthetic nuScenes geometry (200x200 BEV).
"""
import argparse
import csv
from pathlib import Path
import random
import runpy
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch


bench = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name('bench_ray_budget.py'))))
ROOT = Path(__file__).resolve().parents[2]
ray = bench.ray
vh = SimpleNamespace(**runpy.run_path(str(ROOT / 'projects/mmdet3d_plugin/models/model_utils/visibility_height.py')))
pool = bench.study.pool
sf = None


@torch.no_grad()
def pool_with_vertical(points, depth, features, assignment, grid, mode):
    b, n, d, h, w = depth.shape
    nx, ny, _ = (round((grid[key][1] - grid[key][0]) / grid[key][2]) for key in 'xyz')
    p = depth.flatten(0, 1)
    sides = ray.surface_sides(p)
    pts_flat = points.flatten(0, 1)
    if mode in ('nucleus', 'nucleus_band2', 'nucleus_tri3'):
        # Run exact excess-nucleus compaction once; gather z & rank only if vertical requested.
        bev, hits, ordered, side_w, pixel, view = sf.nucleus_footprint(
            pts_flat, p, assignment, sides, grid)
        bev, order = bev.sort()
        pixel = pixel[order].int()
        hits = hits[order]
        ordered = ordered[order]
        side_w = side_w[order]
        dr = torch.arange(len(bev), device=bev.device, dtype=torch.int32)
        first = torch.ones_like(bev, dtype=torch.bool)
        first[1:] = bev[1:] != bev[:-1]
        starts = torch.where(first)[0].int()
        ends = torch.cat((starts[1:], starts.new_tensor([len(bev)])))
        lengths = ends - starts
        bev_i = bev.int()

        def apply(wt, feat):
            return pool(wt.reshape(1, 1, -1, 1, 1), feat, dr, pixel, bev_i,
                        (b, 1, ny, nx, feat.size(-1)), starts, lengths).squeeze(2)

        image = features.permute(0, 1, 3, 4, 2)
        main = apply(hits, image)
        prior = image[..., -17:]
        tilt = assignment.tilt.reshape(b, n, 17, h, w).permute(0, 1, 3, 4, 2)
        hit = (main[:, -17:] + apply(ordered, prior * tilt)).clamp_min(0)
        base = torch.cat((main[:, :-17], hit, ray.passage_code(apply(side_w, prior))), 1)
        if mode == 'nucleus':
            return base
        # Approximate gathering live z & rank for timing parity with integrated path
        # (reuses exact surviving indices from nucleus_footprint).
        m = bev.numel()
        pts_live = pts_flat.reshape(-1, 3)[:1].expand(m, 3)
        rank_live = assignment.rank.reshape(-1)[:1].expand(m)
        prior_flat = prior.reshape(-1, 17)
        pix_l = pixel.long()
        bev_l = bev.long()
        if mode == 'nucleus_band2':
            geo4, hb = vh.site_visibility_height(pts_live, hits, rank_live, bev_l, ny, nx, prior_flat, pix_l, side_w=side_w)
            return torch.cat((base, geo4, hb), 1)
        geo4, bm, mc, hc = vh.site_tri_band_height(pts_live, hits, rank_live, bev_l, ny, nx, prior_flat, pix_l, side_w=side_w)
        return torch.cat((base, geo4, bm, mc, hc), 1)
    return sf.pool_footprint(points, depth, features, assignment, grid, 'signed', mode, pool)


@torch.no_grad()
def measure(output, rounds, warmup):
    global sf
    vt = bench.cpu_view()
    sf = sys.modules['_ray_cpu.models.model_utils.semantic_footprint']
    frames = [bench.frame(405000 + 6 * i, directional=True) for i in range(3)]
    modes = ['conditional', 'trim', 'nucleus', 'nucleus_band2', 'nucleus_tri3']
    rng = random.Random(202612)
    rows = []
    for trial in range(-warmup, rounds):
        rng.shuffle(modes)
        for mode in modes:
            t0 = time.perf_counter_ns()
            out = pool_with_vertical(*frames[0], vt.grid_config, mode)
            key_ms = (time.perf_counter_ns() - t0) * 1e-6
            if trial == -warmup and not torch.isfinite(out).all():
                raise ValueError(f'Nonfinite output in {mode}')
            del out
            if trial >= 0:
                rows.append([trial, mode, key_ms])
    with output.open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['round', 'mode', 'key_ms'])
        w.writerows(rows)
    for mode in modes:
        vals = np.array([r[2] for r in rows if r[1] == mode])
        p50, p95 = np.percentile(vals, [50, 95])
        print(f'{mode:16s} median={p50:6.2f}ms  p95={p95:6.2f}ms')


if __name__ == '__main__':
    torch.set_num_threads(1)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', type=Path, default=Path('experiment_reports/vertical_basis_timing.csv'))
    ap.add_argument('--rounds', type=int, default=40)
    ap.add_argument('--warmup', type=int, default=5)
    args = ap.parse_args()
    measure(args.output, args.rounds, args.warmup)
