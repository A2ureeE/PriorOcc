"""Paired timings for class ownership alone. No backbone, geometry or pooling."""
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
r = bench.ray


@torch.no_grad()
def measure(out, repeats=60):
    torch.set_num_threads(1)
    frames = []
    for i in range(3):
        _, depth, features, _ = bench.frame(291000+i*6)
        frames.append((depth[0], features[0, :, -17:]))
    modes = ['balanced', 'ordered', 'directional']
    times = {key: [] for key in modes}
    rng = random.Random(1387)
    for i in range(5+repeats):
        rng.shuffle(modes)
        for name in modes:
            start = time.perf_counter()
            for p, q in frames:
                if name == 'balanced':
                    r.subcell_split(p, q)
                else:
                    r.ownership_split(p, q, name)
            elapsed = 1000*(time.perf_counter()-start)
            if i >= 5:
                times[name].append(elapsed)
    with out.open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['round', 'balanced_ms', 'ordered_ms', 'directional_ms'])
        for i, (x, a, b) in enumerate(zip(times['balanced'], times['ordered'], times['directional'])):
            w.writerow([i, f'{x:.5f}', f'{a:.5f}', f'{b:.5f}'])
    for name, values in times.items():
        print(name, 'ms for 3 x 6 cameras, p50/p95', np.percentile(values, [50, 95]))


if __name__ == '__main__':
    measure(Path(sys.argv[1]))
