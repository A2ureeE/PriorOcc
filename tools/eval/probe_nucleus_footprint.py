"""Evaluate pre-expansion adaptive nucleus compaction vs fixed 29-depth tri footprint."""
import argparse
import csv
from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np
import torch


fp = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name('probe_semantic_footprint.py'))))
s, r, foot, probe, suite, m = fp.s, fp.r, fp.foot, fp.probe, fp.suite, fp.m
TRAIN = range(397000, 397048)
TEST = range(398000, 398064)
CASES = ('bend', 'junction', 'transverse', 'yaw')


def lift_nucleus(points, d, q, context, assignment, offsets, eps=.10):
    xyz = r.place_within_cell(points, offsets).flatten(0, 1)
    bev, hits, ordered, side_w, pix, _ = foot.nucleus_footprint(
        xyz, d, assignment, r.surface_sides(d), s.GRID, eps=eps, triangle=True)
    dr = torch.arange(len(bev), device=bev.device, dtype=torch.int32)

    def reduce(weights, features):
        return s.pool(weights.reshape(1, 1, -1, 1, 1), features.permute(0, 2, 3, 1),
                      dr, pix, bev, (1, 1, s.NY, s.NX, features.size(1)), None, None).squeeze(2)

    base = reduce(hits, torch.cat((context, q), 1))
    column = (base[:, 2:] + reduce(ordered, q * assignment.tilt)).clamp_min(0)
    hit = r.class_surface(column / column.sum(1, True).clamp_min(1.))
    side = r.passage_code(reduce(side_w, q))
    return torch.cat((base[:, :2], hit + side, hit - side), 1), column


def dataset(ids, case, mode):
    layout = dict(train=m.training_cross, junction=probe.g.junction,
                  transverse=m.span.transverse).get(case, probe.g.bend)

    def angular(points, depth, semantic, context, assignment, offsets):
        if mode == 'tri':
            return fp.lift(points, depth, semantic, context, assignment, offsets, 'tri')
        if mode == 'nucleus':
            return lift_nucleus(points, depth, semantic, context, assignment, offsets, eps=.10)
        if mode == 'nucleus_05':
            return lift_nucleus(points, depth, semantic, context, assignment, offsets, eps=.05)
        raise ValueError(mode)

    return s.prepare(ids, 'subcell-balanced-lean', 'yaw' if case == 'yaw' else 'clean',
                     perturbed=True, dense=True, volume=True, layout=layout,
                     split_override=lambda seed, d, q: r.directional_split(d, q),
                     lift_override=angular)


def run(folder, out_csv):
    modes = ('tri', 'nucleus', 'nucleus_05')
    models = {k: probe.g.road.fit(dataset(TRAIN, 'train', k)) for k in modes}
    print('Fitted tri, nucleus, nucleus_05', flush=True)
    # Also measure average kept depth fraction on first 16 test bend scenes
    results = {k: {} for k in modes}
    anchors = {k: {} for k in modes}
    for case in CASES:
        for k in modes:
            d = dataset(TEST, case, k)
            results[k].update(suite.evaluate(models[k], d, TEST, case, anchors[k]))
            sc = s.metrics(results[k][case].sum(1))
            print(f'NUC {case:10s} {k:10s} miou={sc["miou"].mean():.3f} '
                  f'geo={sc["geometry"].mean():.2f} ped={sc["pedestrian"].mean():.2f} '
                  f'moto={sc["motorcycle"].mean():.2f} road={sc["road"].mean():.2f}', flush=True)
            del d
    with out_csv.open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['case', 'reference', 'candidate', 'metric', 'before', 'after', 'delta',
                    'low95', 'high95', 'seed0', 'seed1', 'seed2'])
        for case in CASES:
            for alt in ('nucleus', 'nucleus_05'):
                st = s.paired_metrics(results['tri'][case], results[alt][case])
                for metric in ('miou', 'geometry', 'road', 'sidewalk', 'pedestrian', 'motorcycle'):
                    v = st[metric]
                    w.writerow([case, 'tri', alt, metric,
                                f'{v["before"]:.5f}', f'{v["after"]:.5f}', f'{v["delta"]:.5f}',
                                f'{v["interval"][0]:.5f}', f'{v["interval"][1]:.5f}',
                                *[f'{x:.5f}' for x in v['seeds']]])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--csv', type=Path, default=Path('experiment_reports/nucleus_footprint_eval.csv'))
    args = ap.parse_args()
    torch.set_num_threads(1)
    run(None, args.csv)
