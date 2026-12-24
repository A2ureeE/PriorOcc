"""CPU cost of the optional ground comparison on one 200 x 200 x 16 volume.

Reuse the unmodified argmax, logits and forecast grids to isolate extra work.
This is not an end-to-end or a CUDA measurement.
"""
from pathlib import Path
import runpy
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F


@torch.no_grad()
def benchmark(repeats=30):
    ray = SimpleNamespace(**runpy.run_path(str(Path(__file__).resolve().parents[2] /
                           'projects/mmdet3d_plugin/models/model_utils/ray_coupling.py')))
    torch.set_num_threads(1)
    torch.manual_seed(54)
    pair = torch.rand(1, 17, 200, 200)[:, 11:14:2]
    scores = torch.randn(1, 200, 200, 16, 18)
    labels = scores.argmax(-1).to(torch.uint8)
    grid = F.affine_grid(torch.eye(2, 3)[None], pair.shape, align_corners=False)
    grids = [grid + grid.new_tensor([i*.025, 0.]) for i in range(1, 5)]
    samples = {1: [], 5: []}
    for i in range(5+repeats):
        for frames in ((1, 5) if i % 2 else (5, 1)):
            t = perf_counter()
            odds = ray.ground_context(pair, 'along')
            result = [ray.compare_ground(scores, labels, odds)]
            for source in grids[:frames-1]:
                result.append(ray.compare_ground(scores, labels, odds, source))
            elapsed = 1000*(perf_counter()-t)
            if i >= 5:
                samples[frames].append(elapsed)
            del result
    print('frames,repeats,extra_p50_ms,extra_p95_ms')
    for frames, timings in samples.items():
        p50, p95 = np.percentile(timings, (50, 95))
        print(f'{frames},{repeats},{p50:.4f},{p95:.4f}')


if __name__ == '__main__':
    benchmark()
