"""Single-thread CPU benchmark of the FULL 3-frame lifting window (key + 2 history frames).

Compares:
  - conditional_3f:  fixed 29-depth 3-site footprint on all 3 frames
  - dual_nucleus_3f: dual-budget h10 nucleus (key w/ 17ch sides, 2 history frames hit-only)
  - dual_vis6_47ch:  dual-budget h10 + 47-ch site_tri_band_vis6 on key frame ONLY + hit-only history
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
pool = bench.study.pool


@torch.no_grad()
def measure(output, rounds, warmup):
    vt = bench.cpu_view()
    sf = sys.modules['_ray_cpu.models.model_utils.semantic_footprint']
    sys.modules['_ray_cpu.models.model_utils.visibility_height'] = SimpleNamespace(
        **runpy.run_path(str(Path(__file__).resolve().parents[2] /
                             'projects/mmdet3d_plugin/models/model_utils/visibility_height.py')))
    frames = [bench.frame(413000 + 6 * i, directional=True) for i in range(3)]
    modes = ['conditional_3f', 'dual_nucleus_3f', 'dual_vis6_47ch', 'dual_vis64_ray_he']
    rng = random.Random(20261225)
    rows = []
    vh_mod = sys.modules['_ray_cpu.models.model_utils.visibility_height']
    xb, yb = tuple(vt.grid_config['x']), tuple(vt.grid_config['y'])
    for trial in range(-warmup, rounds):
        rng.shuffle(modes)
        for mode in modes:
            elapsed = []
            for i, inputs in enumerate(frames):
                passage = 'signed' if i == 0 else None
                t0 = time.perf_counter_ns()
                if mode == 'conditional_3f':
                    out = sf.pool_footprint(*inputs, vt.grid_config, passage, 'conditional', pool)
                elif mode == 'dual_nucleus_3f':
                    out = sf.pool_footprint(*inputs, vt.grid_config, passage, 'nucleus', pool)
                elif mode == 'dual_vis6_47ch':
                    if i == 0:
                        out, vert = sf.pool_footprint(*inputs, vt.grid_config, passage, 'nucleus', pool, return_vertical=True)
                        del vert
                    else:
                        out = sf.pool_footprint(*inputs, vt.grid_config, None, 'nucleus', pool)
                else:
                    if i == 0:
                        out, vert64 = sf.pool_footprint(*inputs, vt.grid_config, passage, 'nucleus', pool,
                                                        return_vertical=True, return_low_c=True)
                        vg = vh_mod.ego_radial_gauge_2d(vert64, xb, yb)
                        del vert64, vg
                    else:
                        out = sf.pool_footprint(*inputs, vt.grid_config, None, 'nucleus', pool)
                elapsed.append((time.perf_counter_ns() - t0) * 1e-6)
                if trial == -warmup and not torch.isfinite(out).all():
                    raise ValueError(f'Nonfinite output in {mode}')
                del out
            if trial >= 0:
                rows.append([trial, mode, *elapsed, sum(elapsed)])
    with output.open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['round', 'mode', 'key_ms', 'prev1_ms', 'prev2_ms', 'three_ms'])
        w.writerows(rows)
    for mode in modes:
        vals = np.array([r[2:] for r in rows if r[1] == mode])
        p50, p95 = np.percentile(vals, [50, 95], axis=0)
        print(f'{mode:16s} key={p50[0]:6.2f}ms  prev1={p50[1]:5.2f}ms  prev2={p50[2]:5.2f}ms  '
              f'three_med={p50[3]:6.2f}ms  three_p95={p95[3]:6.2f}ms')


if __name__ == '__main__':
    torch.set_num_threads(1)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', type=Path, default=Path('experiment_reports/vertical_basis_timing.csv'))
    ap.add_argument('--rounds', type=int, default=25)
    ap.add_argument('--warmup', type=int, default=4)
    args = ap.parse_args()
    measure(args.output, args.rounds, args.warmup)
