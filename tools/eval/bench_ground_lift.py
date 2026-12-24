"""Incremental inference cost of the calibrated ground projection and optional final image classifier."""
import argparse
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
def benchmark(device, repeats, include_head=False):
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
    for mode in ('absolute', 'relative', 'rows'):
        times = []
        for i in range(repeats+4):
            sync()
            if i == 0 and device.type == 'cuda':
                torch.cuda.reset_peak_memory_stats(device)
                start_memory = torch.cuda.memory_allocated(device)
            start = time.perf_counter()
            obs = []
            for t in range(3):
                q, detail = logits[t], contrast[t]
                if include_head:
                    if mode == 'rows':
                        q, margin = kernel.grouped_logits(hidden[t], weight, bias, rows=4)
                        detail = kernel.subrow_contrast(margin)
                    else:
                        q = torch.nn.functional.conv2d(hidden[t], weight, bias)
                item = (q.softmax(1)[:, 11:14:2].contiguous(), depth[t])
                obs.append((*item, detail) if mode == 'rows' else item)
            result = prior.clone()
            result[:, 11:14:2] = lift.ground_maps(obs, geometry, poses, (256, 704), grid,
                                                   result.shape[-2:], mode)
            sync()
            if i >= 4:
                times.append((time.perf_counter()-start)*1000)
            del result, obs
        print(device, mode, f'median {statistics.median(times):.3f} ms',
              f'p90 {statistics.quantiles(times, n=10, method="inclusive")[8]:.3f} ms')
        if device.type == 'cuda':
            print('Peak extra allocated MiB', (torch.cuda.max_memory_allocated(device)-start_memory)/2**20)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--repeats', type=int, default=20)
    ap.add_argument('--include-head', action='store_true', help='Time the last 256-to-17 classifier as well')
    args = ap.parse_args()
    benchmark(torch.device(args.device), args.repeats, args.include_head)
