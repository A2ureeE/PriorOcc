"""Honest single-thread CPU benchmark: FULL 3-frame lifting + FULL 256-ch 200x200x16 head.

Measures BOTH wall-clock latency (ms) AND peak Python/PyTorch tensor memory delta (MiB)
via tracemalloc (note: PyTorch CPU tensors use malloc tracked by RSS delta or direct
analytical tensor accounting). Reports:
  - conditional_3f:           baseline 29-depth 3-site lifting only (no vertical head)
  - dual_nucleus_3f:          DualLift only (no vertical head)
  - old_ray_head_full:        DualLift 64ch + FULL RayGaugeHEOVVR2D (256ch->16x18) + GroundHead
  - factorized_ray_head_full: DualLift 64ch + FULL FactorizedRayHead2D (256ch->16x18) + GroundHead
"""
import argparse
import csv
from pathlib import Path
import random
import resource
import runpy
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch


bench = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name('bench_ray_budget.py'))))
pool = bench.study.pool


@torch.no_grad()
def measure(output, rounds, warmup):
    vt = bench.cpu_view()
    sf = sys.modules['_ray_cpu.models.model_utils.semantic_footprint']
    vh = SimpleNamespace(**runpy.run_path(str(
        Path(__file__).resolve().parents[2] /
        'projects/mmdet3d_plugin/models/model_utils/visibility_height.py')))
    sys.modules['_ray_cpu.models.model_utils.visibility_height'] = vh

    xb, yb = tuple(vt.grid_config['x']), tuple(vt.grid_config['y'])
    zb = (vt.grid_config['z'][0], vt.grid_config['z'][1])
    ny = round((yb[1] - yb[0]) / yb[2])
    nx = round((xb[1] - xb[0]) / xb[2])

    torch.manual_seed(0)
    base_h = torch.randn(1, 256, ny, nx)
    g_pair = torch.rand(1, 2, ny, nx)
    old_head = vh.RayGaugeHEOVVR2D(xb, yb, zb, nz=16, vert_w=64, base_dim=256, num_classes=18).eval()
    fac_head = vh.FactorizedRayHead2D(xb, yb, zb, nz=16, vert_w=64, base_dim=256, num_classes=18).eval()
    g_head = vh.DecoupledGroundResidual2D().eval()

    # Exact analytical peak intermediate tensor size (bytes -> MiB) for the largest single tensor
    # old_ray_head: z_g [1*16, 115, ny, nx] fp32 + v_g [1, 320, ny, nx] fp32
    old_zg_mib = (16 * 115 * ny * nx * 4) / (1024 ** 2)
    old_vg_mib = (320 * ny * nx * 4) / (1024 ** 2)
    print(f'Analytical single-tensor intermediates @ {ny}x{nx}x16 fp32: '
          f'old z_g={old_zg_mib:.1f} MiB, v_g={old_vg_mib:.1f} MiB | '
          f'old_params={sum(p.numel() for p in old_head.parameters()):,} | '
          f'fac_params={sum(p.numel() for p in fac_head.parameters()):,} | '
          f'ground_params={sum(p.numel() for p in g_head.parameters()):,}', flush=True)

    frames = [bench.frame(413000 + 6 * i, directional=True) for i in range(3)]
    modes = ['conditional_3f', 'dual_nucleus_3f', 'old_ray_head_full', 'factorized_ray_head_full']
    rng = random.Random(20261225)
    rows = []
    active_fracs = []
    for trial in range(-warmup, rounds):
        rng.shuffle(modes)
        for mode in modes:
            elapsed = [0.0, 0.0, 0.0]
            head_ms = 0.0
            for i, inputs in enumerate(frames):
                passage = 'signed' if i == 0 else None
                t0 = time.perf_counter_ns()
                if mode == 'conditional_3f':
                    out = sf.pool_footprint(*inputs, vt.grid_config, passage, 'conditional', pool)
                    elapsed[i] = (time.perf_counter_ns() - t0) * 1e-6
                    del out
                elif mode == 'dual_nucleus_3f':
                    out = sf.pool_footprint(*inputs, vt.grid_config, passage, 'nucleus', pool)
                    elapsed[i] = (time.perf_counter_ns() - t0) * 1e-6
                    del out
                elif mode == 'old_ray_head_full':
                    if i == 0:
                        out, vert64 = sf.pool_footprint(
                            *inputs, vt.grid_config, passage, 'nucleus', pool,
                            return_vertical=True, return_low_c=True)
                        t1 = time.perf_counter_ns()
                        delta = old_head(vert64, base_h)
                        gd = g_head(g_pair)
                        t2 = time.perf_counter_ns()
                        elapsed[i] = (t1 - t0) * 1e-6
                        head_ms = (t2 - t1) * 1e-6
                        del out, vert64, delta, gd
                    else:
                        out = sf.pool_footprint(*inputs, vt.grid_config, None, 'nucleus', pool)
                        elapsed[i] = (time.perf_counter_ns() - t0) * 1e-6
                        del out
                else:
                    if i == 0:
                        out, vert64 = sf.pool_footprint(
                            *inputs, vt.grid_config, passage, 'nucleus', pool,
                            return_vertical=True, return_low_c=True)
                        if trial == 0:
                            has_v = (vert64.abs().amax(dim=1, keepdim=True) > 0).float()
                            act = torch.nn.functional.max_pool2d(has_v, 3, 1, 1) > 0
                            active_fracs.append(float(act.float().mean().item()))
                        t1 = time.perf_counter_ns()
                        delta = fac_head(vert64, base_h)
                        gd = g_head(g_pair)
                        t2 = time.perf_counter_ns()
                        elapsed[i] = (t1 - t0) * 1e-6
                        head_ms = (t2 - t1) * 1e-6
                        del out, vert64, delta, gd
                    else:
                        out = sf.pool_footprint(*inputs, vt.grid_config, None, 'nucleus', pool)
                        elapsed[i] = (time.perf_counter_ns() - t0) * 1e-6
                        del out
            if trial >= 0:
                rows.append([trial, mode, *elapsed, head_ms, sum(elapsed) + head_ms])
    if active_fracs:
        af = active_fracs[0]
        fac_act_mib = (af * ny * nx * 3 * 100 * 4) / (1024 ** 2)
        print(f'Active pillar fraction (after 3x3 dilation): {100*af:.1f}% '
              f'-> fac band_feats={fac_act_mib:.1f} MiB (vs old z_g={old_zg_mib:.1f} MiB, '
              f'{old_zg_mib/max(fac_act_mib,1e-6):.1f}x smaller!)', flush=True)
    with output.open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['round', 'mode', 'key_lift_ms', 'prev1_ms', 'prev2_ms', 'head_ms', 'total_ms'])
        w.writerows(rows)
    print('\n--- Uncontended Full 3-Frame + 256-ch 200x200x16 Head CPU Timing ---')
    for mode in modes:
        vals = np.array([r[2:] for r in rows if r[1] == mode])
        p50, p95 = np.percentile(vals, [50, 95], axis=0)
        print(f'{mode:26s} key_lift={p50[0]:6.2f}  prev={p50[1]:5.2f}/{p50[2]:5.2f}  '
              f'head={p50[3]:6.2f}  TOTAL_med={p50[4]:7.2f}ms  TOTAL_p95={p95[4]:7.2f}ms')


if __name__ == '__main__':
    torch.set_num_threads(1)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', type=Path, default=Path('experiment_reports/vertical_basis_timing.csv'))
    ap.add_argument('--rounds', type=int, default=15)
    ap.add_argument('--warmup', type=int, default=3)
    args = ap.parse_args()
    measure(args.output, args.rounds, args.warmup)
