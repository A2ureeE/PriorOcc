"""Single-thread CPU measurement of sorting and pooling, excluding the camera net.

The input dimensions follow Next balanced. The synthetic camera rig rotates
six simulated pinhole views around a shared origin. No nuScenes timings.
"""
import argparse
import ast
import csv
import math
from pathlib import Path
import random
import runpy
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

study = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name('probe_occ_readout.py'))))
sim, ray = study.sim, study.sim.ray
MODES = ('dense', 'compact', 'joint', 'bounded')


def cpu_view():
    # Load the actual two methods without mmcv, a compiled extension or detector registry.
    path = study.PLUGIN / 'models/necks/view_transformer.py'
    names = {'voxel_pooling_v2', 'voxel_pooling_prepare_v2'}
    methods = [n for n in ast.walk(ast.parse(path.read_text()))
               if isinstance(n, ast.FunctionDef) and n.name in names]
    sys.modules['_ray_cpu.models.model_utils.ray_coupling'] = ray
    from importlib.util import module_from_spec, spec_from_file_location
    key = '_ray_cpu.models.model_utils.semantic_footprint'
    spec = spec_from_file_location(key, study.PLUGIN/'models/model_utils/semantic_footprint.py')
    module = module_from_spec(spec)
    sys.modules[key] = module
    spec.loader.exec_module(module)
    vt_grid = dict(x=[-40., 40., .4], y=[-40., 40., .4], z=[-1., 5.4, 6.4])
    env = dict(torch=torch, bev_pool_v2=study.pool, __package__='_ray_cpu.models.necks')
    exec(compile(ast.Module(body=methods, type_ignores=[]), str(path), 'exec'), env)
    vt = type('CPUView', (), {name: env[name] for name in names})()
    vt.grid_config = vt_grid
    vt.grid_size = torch.tensor([200., 200., 1.])
    vt.grid_lower_bound = torch.tensor([-40., -40., -1.])
    vt.grid_interval = torch.tensor([.4, .4, 6.4])
    vt.collapse_z = vt.center_bins = True
    vt.training = False
    return vt


def frame(seed, directional=False):
    xyz, _ = study.frustum()
    points, depths, classes = [], [], []
    for cam in range(6):
        key = seed + cam
        p, q = sim.inputs([sim.scene(key)], 'clean')
        p, q, shift = study.perturb(p, q, key)
        depths.append(.9*p + .05*p.mean((-2, -1), keepdim=True) + .05/sim.D)
        classes.append(.95*q + .05/sim.C)
        angle = cam*math.pi/3
        c, s = math.cos(angle), math.sin(angle)
        rot = xyz.new_tensor([[c, s, 0], [-s, c, 0], [0, 0, 1]])
        points.append((xyz + F.pad(shift, (0, 1))) @ rot)
    p, q = torch.cat(depths), torch.cat(classes)
    assoc, offsets = (ray.directional_split if directional else ray.subcell_split)(p, q)
    xyz = ray.place_within_cell(torch.cat(points, dim=1), offsets)
    features = torch.randn(6, 64, sim.H, sim.W, generator=torch.Generator().manual_seed(seed))
    return xyz, p[None], torch.cat((features, q), dim=1)[None], assoc


@torch.no_grad()
def measure(rounds, warmup, output):
    vt = cpu_view()
    frames = [frame(230000 + 6*i) for i in range(3)]
    for i, inputs in enumerate(frames):
        vt.ray_selection = None
        ref = vt.voxel_pooling_v2(*inputs, passage='signed' if i == 0 else None)
        vt.ray_selection = 'compact'
        other = vt.voxel_pooling_v2(*inputs, passage='signed' if i == 0 else None)
        if not torch.equal(ref, other):
            raise ValueError('Changing rank preparation changed the projected features')
        del ref, other
    rng = random.Random(58471)
    modes = list(MODES)
    rows = []
    for trial in range(-warmup, rounds):
        rng.shuffle(modes)
        for mode in modes:
            vt.ray_selection = None if mode == 'dense' else mode
            timings = []
            for i, inputs in enumerate(frames):
                start = time.perf_counter_ns()
                out = vt.voxel_pooling_v2(*inputs, passage='signed' if i == 0 else None)
                timings.append((time.perf_counter_ns()-start)/1e6)
                if trial == -warmup and not torch.isfinite(out).all():
                    raise ValueError('Nonfinite output')
                del out
            if trial >= 0:
                rows.append((trial, mode, *timings, sum(timings)))
    with output.open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['trial', 'mode', 'current_ms', 'previous_ms', 'earlier_ms', 'total_ms'])
        writer.writerows(rows)
    for mode in MODES:
        samples = np.array([r[2:] for r in rows if r[1] == mode])
        print(mode, 'median, p95 (ms)', np.percentile(samples, [50, 95], axis=0).round(2))


if __name__ == '__main__':
    torch.set_num_threads(1)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('output', type=Path)
    ap.add_argument('--rounds', type=int, default=60)
    ap.add_argument('--warmup', type=int, default=3)
    args = ap.parse_args()
    if args.rounds < 1 or args.warmup < 1:
        ap.error('Both rounds and warmup must be positive')
    measure(args.rounds, args.warmup, args.output)
