"""Check the camera-height estimator separately from full occupancy scoring."""
import argparse
import csv
from pathlib import Path
import random
import runpy
import time
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F


probe = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name('probe_ground_margin.py'))))
sim, g, k = probe.m.sim, probe.g, probe.k


def observation(seed, actual, bias=0):
    distance, label = sim.render(seed, layout=g.bend, camera_height=actual)
    dep, sem, _ = sim.pixel_split(seed)
    bins = ((distance-1.)/.5).floor().long()
    p = sim.histogram(sim.CELL[dep], (bins[dep]+bias).clamp(0, sim.D-1), sim.D)[None]/20
    q = sim.histogram(sim.CELL[sem], label[sem], sim.C)[None]/20
    p, q, _ = probe.s.perturb(p, q, seed)
    return .9*p+.05*p.mean((-2, -1), True)+.05/sim.D, .95*q+.05/17


def check(path):
    with path.open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['height_m', 'bias_bins', 'n', 'mean_m', 'mae_m', 'p90_error_m',
                         'fit_offset_mean_m', 'fit_offset_mae_m', 'fit_offset_p90_m'])
        for actual in (1.35, 1.6, 1.85):
            for bias in (0, -1, 1):
                heights = []
                for seed in range(323000, 323064):
                    p, q = observation(seed, actual, bias)
                    heights.append([probe.height(p, q, fit_offset=flag).item() for flag in (False, True)])
                values = []
                for h in np.array(heights).T:
                    err = abs(h-actual)
                    values.extend([h.mean(), err.mean(), np.percentile(err, 90)])
                writer.writerow([actual, bias, len(heights), *[f'{v:.6f}' for v in values]])


@torch.no_grad()
def bench(path, repeats=60):
    gen = torch.Generator().manual_seed(175)
    x = torch.randn(6, 256, 16, 44, generator=gen)
    w = torch.randn(17, 256, 1, 1, generator=gen)
    b = torch.randn(17, generator=gen)
    p, q = observation(324000, 1.6)
    row, _ = probe.m.observations(324000, g.bend, False)
    site = probe.m.grid(324000, 1.6)
    def full():
        h = probe.height(p, q)
        return k.query_ground(q, p, row, probe.m.grid(324000, h), saturate=False)
    ops = dict(pointwise=lambda: F.conv2d(x, w, b), grouped=lambda: k.grouped_logits(x, w, b),
               query=lambda: k.query_ground(q, p, row, site), estimate_grid_query=full)
    timing = {name: [] for name in ops}
    modes = list(ops)
    rng = random.Random(81)
    for i in range(repeats+10):
        rng.shuffle(modes)
        for name in modes:
            start = time.perf_counter()
            ops[name]()
            elapsed = (time.perf_counter()-start)*1000
            if i >= 10:
                timing[name].append(elapsed)
    with path.open('w', newline='') as f:
        wri = csv.writer(f, lineterminator='\n')
        wri.writerow(['round', *[name+'_ms' for name in ops]])
        for j, values in enumerate(zip(*timing.values())):
            wri.writerow([j, *[f'{t:.5f}' for t in values]])
    for name, values in timing.items():
        print(name, np.percentile(values, [50, 95]))


if __name__ == '__main__':
    torch.set_num_threads(1)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('folder', type=Path)
    args = ap.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    check(args.folder/'ground_height.csv')
    bench(args.folder/'ground_rows_timing.csv')
