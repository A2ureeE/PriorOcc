"""Does triangular projection still help with the previous three-view ground readout?"""
import argparse
from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F


a = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name('probe_semantic_footprint.py'))))
probe, suite, s, m = a.probe, a.suite, a.s, a.m
TRAIN, TEST = range(381000, 381048), range(382000, 382064)
CASES = ('bend', 'junction', 'median', 'transverse')
MODES = ('base', 'tri', 'relative', 'tri_relative')


def ground(seed, d, q, layout, style):
    if style == 'relative':
        return suite.study.stress.rig(seed, d, q, layout, ['relative'], None, 0.)
    p = probe.p
    stride = p.speed(seed)
    depth, pair = p.sequence(seed, layout, d, q, stride)
    if style == 'mix':
        pair = .5*(pair+probe.lift.local_odds(pair))
    elif style == 'geo':
        local = F.avg_pool2d(pair, 3, 1, 1, count_include_pad=False).clamp_min(.005)
        weights = pair/local.sqrt()
        pair = weights*pair.sum(1, True)/weights.sum(1, True).clamp_min(1.e-8)
    elif style not in ('absolute', 'sharp'):
        raise ValueError(style)
    geometry, poses, grid = suite.study.stress.calibration(seed, stride)
    cameras = list(zip(pair.split(1), depth.split(1)))
    return probe.lift.ground_maps(cameras, geometry, poses, (256, 704), grid, (s.NY, s.NX),
                                  'sharp' if style == 'sharp' else 'absolute')


def samples(ids, case, tri, style):
    # Hold the previous two ground maps fixed when changing the main projection.
    maps = []
    layout = dict(train=m.training_cross, junction=probe.g.junction, median=probe.g.median,
                  transverse=m.span.transverse).get(case, probe.g.bend)

    def split(seed, d, q):
        maps.append(ground(seed, d, q, layout, style))
        return a.r.directional_split(d, q)

    def project(*args):
        return a.lift(*args, 'tri')

    data = s.prepare(ids, 'subcell-balanced-lean', 'clean', perturbed=True, dense=True,
                     volume=True, layout=layout, split_override=split,
                     lift_override=project if tri else None)
    return data, probe.feature(data, dict(relative=torch.cat(maps)), 'relative')


def run(folder, tri, style, train, test):
    names = ('tri', 'tri_'+style) if tri else ('base', style)
    both = style == 'relative'
    def choose(ids, case):
        result = samples(ids, case, tri, style)
        return result if both else result[1:]
    if not both:
        names = names[1:]
    nets = [probe.g.road.fit(data) for data in choose(train, 'train')]
    results = [dict(train=np.array(train), test=np.array(test)) for _ in names]
    anchors = [{}, {}]
    for case in CASES:
        for i, data in enumerate(choose(test, case)):
            results[i].update(suite.evaluate(nets[i], data, test, case, anchors[i]))
            metrics = s.metrics(results[i][case].sum(1))
            print(names[i], case, *(f'{k}={metrics[k].mean():.3f}' for k in
                                    ('miou', 'road', 'sidewalk', 'pedestrian')), flush=True)
            del data
    for name, output in zip(names, results):
        np.savez_compressed(folder/f'context_{name}.npz', **output)


if __name__ == '__main__':
    torch.set_num_threads(1)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('folder', type=Path)
    ap.add_argument('--mode', choices=('base', 'tri', 'sharp', 'tri_sharp', 'tri_mix', 'tri_absolute', 'tri_geo'))
    ap.add_argument('--summary', type=Path)
    ap.add_argument('--repeat', action='store_true')
    args = ap.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    modes = ('base', 'tri', 'tri_sharp')
    additional = [('relative', 'tri_relative'), ('tri', 'tri_relative'), ('relative', 'tri'),
                  ('tri', 'tri_sharp'), ('relative', 'tri_sharp'), ('tri_relative', 'tri_sharp')]
    if args.repeat:
        modes += ('sharp',)
        additional.append(('sharp', 'tri_sharp'))
        train, test = range(383000, 383048), range(384000, 384064)
    else:
        modes += ('tri_absolute', 'tri_mix', 'tri_geo')
        train, test = TRAIN, TEST
    if args.mode or not args.summary:
        for name in ([args.mode] if args.mode else modes):
            tri = name.startswith('tri')
            style = 'relative' if name in ('base', 'tri') else name.split('_')[-1]
            run(args.folder, tri, style, train, test)
    if args.summary:
        suite.summarize(args.folder, args.summary, (*MODES, *modes[2:]), prefix='context',
                        train=train, test=test, extra=additional, cases=CASES)
