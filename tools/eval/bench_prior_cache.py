"""Measure six-view PNG input and packed histogram reads on the same train frames."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import runpy
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.eval.bench_local_segformer import source, samples, latency, bench

read = runpy.run_path(str(ROOT/'projects/mmdet3d_plugin/datasets/priorocc_student_window.py'))['load_segmentation']


def run(args):
    frames = samples(source.DATA_ROOT, args.frames, 301)
    cache = torch.load(args.cache, map_location='cpu', mmap=True, weights_only=True)
    raw, packed, nbytes = [], [], 0
    with ThreadPoolExecutor(max_workers=6) as pool:
        for j in range(-2, len(frames)):
            i, scene, files = frames[j]
            if cache['scenes'][i] != scene:
                raise ValueError('Cache differs from sensor metadata')
            paths = [p for _, p in files]
            tic = time.perf_counter()
            x = torch.from_numpy(np.stack(list(pool.map(read, paths))))
            out = bench.pv7.mapped_cityscapes(x)
            mid = time.perf_counter()
            y = cache['segs'][i]
            ref = bench.pv7.mapped_cityscapes(y)
            end = time.perf_counter()
            torch.testing.assert_close(x, y, rtol=0, atol=0, check_dtype=False)
            torch.testing.assert_close(ref, out, rtol=0, atol=0)
            if j >= 0:
                nbytes += sum(p.stat().st_size for p in paths)
                raw.append((mid-tic)*1000)
                packed.append((end-mid)*1000)
    report = dict(frames=args.frames, views_per_frame=6, split='train', fold=5,
                  input='PNG or memory mapped pooled histogram -> float32 with legacy 8,9 removed',
                  cache=str(args.cache), cpu_read_threads=6, warmup=2, matching=True,
                  pooled_bytes_per_frame=y.numel()*y.element_size(),
                  png_average_bytes_per_frame=nbytes/args.frames,
                  png_with_pooling=latency(raw), mmap=latency(packed))
    print(report)
    with args.out.open('x') as f:
        json.dump(report, f, indent=2)
        f.write('\n')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--cache', type=Path, default=Path('work_dirs/mini_aligned.pt'))
    cli.add_argument('--frames', type=int, default=36)
    cli.add_argument('--out', type=Path, required=True)
    run(cli.parse_args())
