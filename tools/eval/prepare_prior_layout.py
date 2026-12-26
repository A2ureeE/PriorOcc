"""Read only camera PNGs for spatial moments. Verify every histogram against the old cache."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import runpy
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.eval import eval_real_nuscenes_mini as source

read = runpy.run_path(str(ROOT/'projects/mmdet3d_plugin/datasets/priorocc_student_window.py'))['load_segmentation']


def one_view(cam):
    return read(cam['seg_path'], with_layout=True)


def run(args):
    pack = torch.load(args.cache, map_location='cpu', mmap=True, weights_only=True)
    records = source.build_index()
    if [r['gt_path'] for r in records] != pack['gt_paths']:
        raise ValueError('Incorrect frame order')
    if args.out.exists() or args.report.exists():
        raise FileExistsError('Choose fresh outputs')
    manifest = args.out.parent / 'v98_inputs.json'
    if manifest.exists() or args.cache.resolve().parent != args.out.resolve().parent:
        raise ValueError('Expected co-located caches and a fresh manifest')
    start = time.perf_counter()
    layout = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, frame in enumerate(records):
            q, delta = zip(*pool.map(one_view, frame['cams']))
            torch.testing.assert_close(torch.from_numpy(np.stack(q)), pack['segs'][i],
                                       rtol=0, atol=0, check_dtype=False)
            layout.append(torch.from_numpy(np.stack(delta)))
    offsets = torch.stack(layout)
    compute = time.perf_counter() - start
    data = dict(tokens=[r['token'] for r in records], offsets=offsets)
    with args.out.open('xb') as f:
        torch.save(data, f)
    with manifest.open('x') as f:
        json.dump(dict(cache=args.cache.name, layout=args.out.name), f)
        f.write('\n')
    result = dict(cache=str(args.cache), camera_views=len(records)*6, histogram_exact=True,
                  shape=list(offsets.shape), dtype=str(offsets.dtype), elapsed_sec=compute,
                  size=args.out.stat().st_size, workers=args.workers,
                  nonzero_cells=int(offsets.flatten(4).any(4).sum()),
                  sha256=hashlib.sha256(args.out.read_bytes()).hexdigest())
    print(result)
    with args.report.open('x') as f:
        json.dump(result, f, indent=2)
        f.write('\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache', type=Path, default=Path('work_dirs/mini_aligned.pt'))
    p.add_argument('--workers', type=int, default=3)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--report', type=Path, required=True)
    run(p.parse_args())
