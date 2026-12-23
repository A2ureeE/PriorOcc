"""Static-scene negative control using the real Next temporal matcher on CPU.

The two past observations differ only in their 2D semantic maps. No forecast
metrics, RGB backbone, ground-truth flow or learned temporal weights are used.
"""
import argparse
import csv
import importlib
from pathlib import Path
import runpy
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import torch


readout = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name('probe_occ_readout.py'))))
pkg = ModuleType('_registration_study')
pkg.__path__ = [str(readout.PLUGIN / 'models/model_utils')]
sys.modules[pkg.__name__] = pkg
Temporal = importlib.import_module('_registration_study.semantic_history').SemanticTransport


@torch.no_grad()
def probe(seed, matcher, modes, noises):
    s = readout.sim.scene(seed)
    p, q = readout.sim.inputs([s], 'clean')
    p, q, xy = readout.perturb(p, q, seed)
    origin, context = readout.frustum()
    origin = origin + torch.nn.functional.pad(xy, (0, 1))
    for mode in modes:
        def observation(prob):
            if mode != 'subcell':
                prob = readout.sim.ray.register_semantics(p, prob, mode)
            association, offsets = readout.sim.ray.subcell_split(p, prob)
            xyz = readout.sim.ray.place_within_cell(origin, offsets)
            feat, _ = readout.lift(xyz, p, prob, context, association)
            return feat[:, :2], feat[:, 2:]
        visual, current = observation(q)
        reference = matcher([visual]*3, [current]*3)
        # Query addresses never change inside this paired comparison. Weight
        # with unperturbed support so dropping a match cannot remove a query.
        weight = reference.confidence
        def mean_m(displacement):
            return float(.4 * (weight * displacement.norm(dim=-1)).sum() / weight.sum().clamp_min(1e-9))
        for kind in noises:
            past = [observation(readout.distort(q, seed*2+i, kind))[1] for i in range(2)]
            tracks = matcher([visual]*3, [current, *past])
            assert torch.equal(reference.xy, tracks.xy)
            yield dict(scene=seed, mode=mode, noise=kind,
                       history_delta_m=mean_m(tracks.history[:, :, 1] - reference.history[:, :, 1]),
                       proposal_delta_m=mean_m(tracks.future[:, -1] - reference.future[:, -1]),
                       proposed_m=mean_m(tracks.future[:, -1]),
                       reference_m=mean_m(reference.future[:, -1]),
                       reference_support=float(weight.sum()), support=float(tracks.confidence.sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scenes', type=int, default=64)
    parser.add_argument('--start', type=int, default=51000)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.scenes < 1:
        parser.error('Expected positive scene count')
    torch.set_num_threads(1)
    torch.manual_seed(0)
    matcher = Temporal([.5, 1., 1.5, 2.], .4).eval()
    modes = ['subcell', 'register', 'regional', 'spatial', 'adaptive']
    noises = ['clean', 'drift', 'local', 'jitter']
    rows = [row for seed in range(args.start, args.start+args.scenes)
            for row in probe(seed, matcher, modes, noises)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print('Means', list(rows[0])[3:])
    for kind in noises:
        for mode in modes:
            data = [list(row.values())[3:] for row in rows if row['mode'] == mode and row['noise'] == kind]
            print(kind, mode, np.mean(data, axis=0).round(5))


if __name__ == '__main__':
    main()
