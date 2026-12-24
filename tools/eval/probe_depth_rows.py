"""Where does row information help? Synthetic measurements and a coarse-only control."""
import argparse
from functools import partial
from pathlib import Path
import runpy
from types import SimpleNamespace

import torch


stress = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name('stress_ground_lift.py'))))
probe = stress.probe
p, s, m = probe.p, probe.s, probe.m
TRAIN, TEST = range(362000, 362048), range(363000, 363064)
FITS = ('base', 'relative', 'plain', 'rows')
CONTROLS = ('flat', 'flipped', 'shuffled', 'weak', 'coarse')


def observed(labels):
    """Read only the same sparse 20 semantic samples already used for q."""
    votes, count = m.kernel.row_targets(labels, (p.sim.H, p.sim.W), rows=4)
    mean = (votes*count).sum(1, True)/count.sum(1, True).clamp_min(1)
    row = torch.where(count > 0, votes, mean)
    return row-row.mean(1, True)


def measurements(seed, depth, q, layout):
    stride = p.speed(seed)
    _, label = p.sim.render(seed, layout=layout)
    sparse = label.masked_fill(~p.sim.pixel_split(seed)[1], 255)[None]
    frames = [(depth, q, sparse)]
    for i in (1, 2):
        frames.append(p.past(seed, layout, i, stride*i, return_pixels=True))
    return tuple(torch.cat(x) for x in zip(*frames))


def observe(seed, depth, q, layout, modes, alter, offset, *, estimator=None):
    if alter is not None or offset:
        raise ValueError('The measurement controls share one calibrated camera rig')
    d, semantic, pixels = measurements(seed, depth, q, layout)
    geometry, poses, grid = stress.calibration(seed, p.speed(seed))
    pair = semantic[:, 11:14:2]
    details = observed(pixels)
    maps = {}
    for name in modes:
        if name == 'flat' and 'plain' in maps:
            maps[name] = maps['plain']
            continue
        rows = details
        if name in ('flat', 'plain'):
            rows = torch.zeros_like(rows)
        elif name == 'weak':
            rows = .5*rows
        elif name == 'flipped':
            rows = rows.flip(1)
        elif name == 'shuffled':
            gen = torch.Generator().manual_seed(seed+12459)
            rows = rows.gather(1, torch.rand(rows.shape, generator=gen).argsort(1))
        elif name == 'coarse':
            approx = estimator(d, semantic).unflatten(1, (4, 2)).mean(2)
            rows = approx-approx.mean(1, True)
        elif name not in ('rows', 'relative'):
            raise ValueError(name)
        observations = list(zip(pair.split(1), d.split(1), rows.split(1)))
        maps[name] = probe.lift.ground_maps(observations, geometry, poses, (256, 704), grid,
                                            (s.NY, s.NX), 'relative' if name == 'relative' else 'rows')
    return torch.cat(list(maps.values()))


def train():
    data, maps = probe.dataset(TRAIN, 'train', FITS, observer=observe)
    models = {}
    for name in FITS:
        models[name] = probe.g.road.fit(probe.feature(data, maps, name))
        print('Fitted', name, flush=True)
    return models


def evaluate(models, ids, path):
    # The eight-row control uses only simulated coarse d and q at test time.
    # Its training IDs are disjoint from this study, including the pilots.
    estimator = m.fit_estimator(layout=m.training_cross)
    group = {**models, **{k: models['rows'] for k in CONTROLS}}
    probe.report(path, group, ids, p.a.CASES, ('base', 'relative', 'plain', *CONTROLS),
                 'rows', observer=partial(observe, estimator=estimator),
                 extra_metrics=partial(stress.errors, comparison=('rows', 'relative')))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('output', type=Path)
    ap.add_argument('--save', type=Path)
    ap.add_argument('--load', type=Path)
    args = ap.parse_args()
    torch.set_num_threads(1)
    if args.load:
        weights = torch.load(args.load, map_location='cpu', weights_only=True)
        models = {}
        for name in FITS:
            models[name] = []
            for state in weights[name]:
                net = s.Readout(height=False, width=36, grouped=True)
                net.load_state_dict(state)
                models[name].append(net.eval())
    else:
        models = train()
    if args.save:
        torch.save({k: [n.state_dict() for n in nets] for k, nets in models.items()}, args.save)
    evaluate(models, TEST, args.output)
