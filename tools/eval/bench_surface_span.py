"""Single-threaded timing of 17-channel surface encoding. No backbone or 3D head."""
import csv
from pathlib import Path
import random
import runpy
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

span = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name('probe_surface_span.py'))))


@torch.no_grad()
def measure(out, repeats=60):
    torch.set_num_threads(1)
    gen = torch.Generator().manual_seed(345)
    p = torch.rand(1, 17, 200, 200, generator=gen).softmax(1)
    side = torch.rand(1, 17, 200, 200, generator=gen)-.5
    modes = ['directional', 'along', 'square', 'supported']
    timings = {k: [] for k in modes}
    rng = random.Random(52774)
    for i in range(10+repeats):
        rng.shuffle(modes)
        for key in modes:
            t = time.perf_counter()
            span.read(p, side, key, span.SUPPORT if key == 'supported' else span.LINE)
            if i >= 10:
                timings[key].append((time.perf_counter()-t)*1000)
    with out.open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['round', *(k+'_ms' for k in timings)])
        for j, values in enumerate(zip(*timings.values())):
            w.writerow([j, *[f'{x:.5f}' for x in values]])
    for mode in timings:
        print(mode, np.percentile(timings[mode], [50, 95]))


if __name__ == '__main__':
    measure(Path(sys.argv[1]))
