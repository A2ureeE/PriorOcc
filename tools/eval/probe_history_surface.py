"""Do previous 2D class observations help current 3D classification under misses?

CPU study with a fixed camera and independently sampled moving scenes. No future
labels, real images, network motion features or external segmentation outputs.
"""
import argparse
from pathlib import Path
import random
import runpy
from types import SimpleNamespace

import torch
import torch.nn.functional as F


bench = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name('probe_surface_context.py'))))
study, ray = bench.study, bench.ray
sim = study.sim
TRAIN, TEST = range(180000, 180040), range(182000, 182064)
MODES = ('current', 'average', 'ungated', 'history', 'separate', 'confirm')
NOISE = ('clean', 'yaw', 'weak', 'missing', 'persistent', 'stale')
PAIRS = [('current', 'history'), ('current', 'average'), ('ungated', 'history'),
         ('average', 'history'), ('current', 'separate'), ('current', 'confirm'),
         ('separate', 'confirm'), ('average', 'confirm')]


def past_objects(seed, varied):
    """Move a subset of actors back by 0.5 s in camera coordinates."""
    rng = random.Random(seed + 918023)
    for cls, w, h, length, front, centre, c, s in sim.oriented_objects(seed, varied):
        if cls in (4, 6, 7, 10) and rng.random() < .7:
            speed = rng.uniform(.4, 1.8) if cls == 7 else rng.uniform(1., 7.)
            direction = rng.choice((-1, 1))
            if cls == 7:
                centre -= .5 * direction * speed
            else:
                front -= .5 * direction * speed
        yield cls, w, h, length, front, centre, c, s


@torch.no_grad()
def previous(seed, condition):
    varied = condition == 'yaw'
    # A deliberately unrelated set of boxes tests sensitivity to stale evidence.
    world = seed + 300000 if condition in ('stale', 'wrong') else seed
    z, y = sim.render(world, varied=varied, boxes=past_objects(world, varied))
    key = seed + 700000
    dep, sem, _ = sim.pixel_split(key)
    d = ((z[dep]-1.)/.5).floor().long().clamp(0, sim.D-1)
    p = sim.histogram(sim.CELL[dep], d, sim.D)[None]/20
    q = sim.histogram(sim.CELL[sem], y[sem], sim.C)[None]/20
    if condition == 'persistent':
        p, q = bench.corrupt(p, q, 'missing')
    p, q, _ = study.perturb(p, q, key)
    # The BEV lattice is shared. The image sampling and depth errors are not.
    offset = .4*torch.rand(2, generator=torch.Generator().manual_seed(843105+seed))-.2
    p = .9*p + .05*p.mean((-2, -1), keepdim=True) + .05/sim.D
    q = .95*q + .05/sim.C
    points, context = study.frustum()
    assoc, offsets = ray.subcell_split(p, q)
    xyz = ray.place_within_cell(points + F.pad(offset, (0, 1)), offsets)
    _, mass = study.lift(xyz, p, q, context, assoc)
    return mass / mass.sum(1, keepdim=True).clamp_min(1.)


def dataset(ids, mode, condition):
    source = iter(ids)
    def read(hit, sides):
        if mode == 'current':
            return bench.read('balanced', hit, sides)
        old = previous(next(source), condition)
        if mode == 'average':
            return bench.read('balanced', .5*(hit+old), sides)
        if mode == 'ungated':
            broad = F.avg_pool2d(old, 5, 1, 2, count_include_pad=False)
            return torch.cat((ray.class_surface(hit)+sides, ray.class_surface(hit+broad)-sides), 1)
        if mode == 'history':
            return ray.history_surface(hit, old, sides)
        if mode in ('separate', 'confirm'):
            if mode == 'confirm':
                old = old * hit.sum(1, keepdim=True).clamp(0., 1.)
            return torch.cat((ray.class_surface(hit)+sides, ray.class_surface(old)-sides), 1)
        raise ValueError(mode)
    loss = 'missing' if condition == 'persistent' else condition
    return study.prepare(ids, 'subcell-balanced-lean', condition, perturbed=True, dense=True,
                         volume=True, input_transform=lambda p, q: bench.corrupt(p, q, loss),
                         surface_reader=read)


if __name__ == '__main__':
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('modes', nargs='*')
    parser.add_argument('--summary', type=Path)
    args = parser.parse_args()
    if (not args.modes and not args.summary) or set(args.modes)-set(MODES):
        parser.error('Specify modes from ' + ', '.join(MODES))
    args.directory.mkdir(parents=True, exist_ok=True)
    for mode in args.modes:
        bench.run(mode, args.directory, prepare=dataset, train_ids=TRAIN,
                  test_ids=TEST, conditions=NOISE)
    if args.summary:
        bench.summarize(args.directory, args.summary, modes=MODES, pairs=PAIRS, train_ids=TRAIN,
                        test_ids=TEST, conditions=NOISE)
