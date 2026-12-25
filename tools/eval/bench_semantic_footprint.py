"""Time the unchanged and triangular CUDA-free pooling paths on identical inputs."""
import argparse
import csv
from pathlib import Path
import random
import runpy
import time
from types import SimpleNamespace

import numpy as np
import torch


bench = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name('bench_ray_budget.py'))))


@torch.no_grad()
def measure(output, rounds, warmup):
    vt = bench.cpu_view()
    frames = [bench.frame(380000+6*i, directional=True) for i in range(3)]
    rng = random.Random(9314)
    modes = ['directional', 'compact', 'conditional', 'mass', 'trim', 'nucleus']
    rows = []
    for trial in range(-warmup, rounds):
        rng.shuffle(modes)
        for mode in modes:
            vt.ray_selection = 'compact' if mode == 'compact' else None
            vt.footprint = mode if mode in ('conditional', 'mass', 'trim', 'nucleus') else None
            elapsed = []
            for i, inputs in enumerate(frames):
                start = time.perf_counter_ns()
                x = vt.voxel_pooling_v2(*inputs, passage=None if i else 'signed')
                elapsed.append((time.perf_counter_ns()-start)*1e-6)
                if trial == -warmup and not torch.isfinite(x).all():
                    raise ValueError('Nonfinite estimates')
                del x
            if trial >= 0:
                rows.append([trial, mode, *elapsed, sum(elapsed)])
    with output.open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['round', 'mode', 'now_ms', 'previous_ms', 'earlier_ms', 'three_ms'])
        writer.writerows(rows)
    for name in sorted(modes):
        result = np.array([row[2:] for row in rows if row[1] == name])
        print(name, np.percentile(result, [50, 95], axis=0).round(2))


if __name__ == '__main__':
    torch.set_num_threads(1)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('output', type=Path)
    ap.add_argument('--rounds', type=int, default=25)
    ap.add_argument('--warmup', type=int, default=4)
    args = ap.parse_args()
    measure(args.output, args.rounds, args.warmup)
