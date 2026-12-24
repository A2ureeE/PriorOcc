"""Time the experimental early readout only. No detector or data loading."""
import argparse
import csv
from pathlib import Path
import random
import runpy
import time

import numpy as np
import torch
import torch.nn.functional as F


audit = runpy.run_path(str(Path(__file__).with_name('audit_ground_detail.py')))


early_score = audit['early_score']


@torch.no_grad()
def run(output):
    torch.set_num_threads(1)
    torch.manual_seed(1891)
    x = torch.randn(6, 256, 64, 176)
    late = torch.randn(6, 256, 16, 44)
    weight = torch.randn(256)/16
    ref = audit['features'](x, late)['early']
    ref = ref @ weight
    torch.testing.assert_close(early_score(x, weight), ref-ref.mean(-1, True), atol=1.e-5, rtol=1.e-5)

    def pool_first():
        pooled = F.avg_pool2d(x, (1, 4)).reshape(6, 256, 16, 4, 44)
        r = pooled.permute(0, 2, 4, 3, 1) @ weight
        return r-r.mean(-1, True)

    modes = dict(project_first=lambda: early_score(x, weight), pool_first=pool_first)
    samples = {k: [] for k in modes}
    rng = random.Random(1045)
    for i in range(70):
        for name in rng.sample(list(modes), len(modes)):
            start = time.perf_counter()
            modes[name]()
            if i >= 10:
                samples[name].append(1000*(time.perf_counter()-start))
    with output.open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['mode', 'views', 'repeats', 'median_ms', 'p90_ms'])
        for name, v in samples.items():
            w.writerow([name, len(x), len(v), *[f'{n:.5f}' for n in np.percentile(v, [50, 90])]])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('output', type=Path)
    run(ap.parse_args().output)
