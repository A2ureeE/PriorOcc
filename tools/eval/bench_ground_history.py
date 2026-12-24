"""Time the 54→24→1 readout alone on precomputed image indices, one CPU thread."""
import argparse
import csv
from pathlib import Path
import runpy
import time
from types import SimpleNamespace

import numpy as np
import torch


cam = SimpleNamespace(**runpy.run_path(str(Path(__file__).resolve().parents[2] /
                                            'projects/mmdet3d_plugin/models/model_utils/ground_history.py')))


@torch.no_grad()
def bench(n, repeats=80):
    torch.manual_seed(110)
    net = torch.nn.Sequential(torch.nn.Linear(54, 24), torch.nn.ReLU(), torch.nn.Linear(24, 1)).eval()
    pair = torch.rand(3, 2, 16, 44)
    index = torch.randint(16*44, (3, n))

    def explicit():
        return net(cam.patches(pair, index)).flatten()

    def folded():
        return cam.evidence(pair, index, net)

    torch.testing.assert_close(explicit(), folded())
    error = (explicit()-folded()).abs().max().item()
    elapsed = {'explicit': [], 'folded': []}
    methods = list(zip(elapsed, (explicit, folded)))
    for i in range(-10, repeats):
        for name, call in methods:
            start = time.perf_counter_ns()
            call()
            duration = (time.perf_counter_ns()-start)/1e6
            if i >= 0:
                elapsed[name].append(duration)
        methods.reverse()
    for name, values in elapsed.items():
        yield [n, name, repeats, *np.percentile(values, (50, 90)), error]


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('output', type=Path)
    args = ap.parse_args()
    torch.set_num_threads(1)
    with args.output.open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['sites', 'method', 'repeats', 'median_ms', 'p90_ms', 'max_abs_error'])
        for sites in (512, 2048, 14000, 40000):
            writer.writerows(bench(sites))
