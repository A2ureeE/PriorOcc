"""Incremental inference cost of the calibrated ground projection and optional final image classifier."""
import argparse
import csv
import random
import importlib
from pathlib import Path
import statistics
import sys
import time
import types

import torch

package = types.ModuleType('_benchmark_ground')
package.__path__ = [str(Path(__file__).resolve().parents[2]/'projects/mmdet3d_plugin/models/model_utils')]
sys.modules[package.__name__] = package
lift = importlib.import_module('_benchmark_ground.ground_lift')


@torch.no_grad()
def benchmark(device, repeats, include_head=False, thin=False, output=None):
    torch.manual_seed(29)
    torch.set_num_threads(1)
    angle = torch.arange(6, device=device)*torch.pi/3
    c, s = angle.cos(), angle.sin()
    sensor = torch.eye(4, device=device).repeat(1, 6, 1, 1)
    sensor[0, :, 0, 0], sensor[0, :, 1, 0] = c, s
    sensor[0, :, 0, 2], sensor[0, :, 1, 2] = -s, c
    sensor[0, :, 2, 1:3] = sensor.new_tensor([-1., 0.])
    sensor[..., 2, 3] = 1.6
    poses = torch.eye(4, device=device).repeat(1, 3, 1, 1, 1)
    poses[0, :, 0, 1, 3] = sensor.new_tensor([0., -2., -4.])
    intr = sensor.new_tensor([[530., 0., 351.5], [0., 530., 81.5], [0., 0., 1.]])
    rot = torch.eye(3, device=device)
    geometry = [[sensor, None, intr.expand(1, 6, 3, 3), rot.expand(1, 6, 3, 3),
                 sensor.new_zeros(1, 6, 3), rot[None]]]*3
    logits = torch.randn(3, 6, 17, 16, 44, device=device)
    depth = torch.randn(3, 6, 88, 16, 44, device=device).softmax(2)
    prior = torch.rand(1, 17, 200, 200, device=device)
    grid = dict(x=[-40., 40., .4], y=[-40., 40., .4], depth=[1., 45., .5])

    def sync():
        if device.type == 'cuda':
            torch.cuda.synchronize(device)

    contrast = torch.randn(3, 6, 4, 16, 44, device=device)
    contrast -= contrast.mean(2, keepdim=True)
    if include_head:
        kernel = importlib.import_module('_benchmark_ground.ground_rows')
        hidden = torch.randn(3, 6, 256, 16, 44, device=device)
        weight = torch.randn(17, 256, 1, 1, device=device)/16
        bias = torch.randn(17, device=device)
    modes = ['sharp', 'rows', 'partition', 'clipped', 'bregman', 'coherent'] if thin else ['absolute', 'relative', 'rows']
    records = {mode: [] for mode in modes}
    peaks = dict.fromkeys(modes, 0)
    rng = random.Random(251)
    for i in range(repeats+4):
        for mode in rng.sample(modes, len(modes)):
            subrows = mode in ('rows', 'partition', 'clipped', 'bregman', 'coherent')
            sync()
            if device.type == 'cuda':
                torch.cuda.reset_peak_memory_stats(device)
                start_memory = torch.cuda.memory_allocated(device)
            start = time.perf_counter()
            obs = []
            for t in range(3):
                q, detail = logits[t], contrast[t]
                if include_head:
                    if subrows:
                        q, margin = kernel.grouped_logits(hidden[t], weight, bias, rows=4)
                        detail = kernel.subrow_contrast(margin)
                    else:
                        q = torch.nn.functional.conv2d(hidden[t], weight, bias)
                item = (q.softmax(1)[:, 11:14:2].contiguous(), depth[t])
                obs.append((*item, detail) if subrows else item)
            result = prior.clone()
            result[:, 11:14:2] = lift.ground_maps(obs, geometry, poses, (256, 704), grid,
                                                   result.shape[-2:], mode)
            sync()
            if i >= 4:
                records[mode].append((time.perf_counter()-start)*1000)
            if device.type == 'cuda':
                peaks[mode] = max(peaks[mode], torch.cuda.max_memory_allocated(device)-start_memory)
            del result, obs, item, q, detail
            if include_head and subrows:
                del margin
    if output:
        with output.open('w', newline='') as f:
            writer = csv.writer(f, lineterminator='\n')
            writer.writerow(['device', 'include_head', 'trial', *[name+'_ms' for name in modes]])
            for i, tick in enumerate(zip(*records.values())):
                writer.writerow([device, int(include_head), i, *[f'{v:.5f}' for v in tick]])
    for mode, times in records.items():
        print(device, mode, f'median {statistics.median(times):.3f} ms',
              f'p90 {statistics.quantiles(times, n=10, method="inclusive")[8]:.3f} ms')
        if device.type == 'cuda':
            print('Peak extra allocated MiB', peaks[mode]/2**20)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--repeats', type=int, default=20)
    ap.add_argument('--include-head', action='store_true', help='Time the last 256-to-17 classifier as well')
    ap.add_argument('--thin', action='store_true', help='Compare sharp, rows, partition and clipped')
    ap.add_argument('--output', type=Path, help='CSV with paired per-trial times')
    args = ap.parse_args()
    if args.repeats < 2:
        ap.error('Need at least two timings per mode')
    benchmark(torch.device(args.device), args.repeats, args.include_head, args.thin, args.output)
