"""Shift only the coarse road/sidewalk probabilities in all paths, keeping depth fixed."""
import argparse
import csv
from pathlib import Path
import runpy
from types import SimpleNamespace

import torch


p = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name('probe_ground_parallax.py'))))
a, m, g, cam = p.a, p.m, p.g, p.cam
MODES = ('history', 'exchange', 'confusion', 'regular')
TEST = range(346000, 346048)
CHECK = range(347000, 347064)
CHECK_MODES = ('exchange', 'relative')


def transfer(pair, beta):
    """Positive beta transfers sidewalk probability into road."""
    if beta == 'left':
        # Only the left half of each image has this error. A global
        # correction cannot be expected to undo spatially varying noise.
        left, right = pair.chunk(2, -1)
        return torch.cat([transfer(left, -.2), right], -1)
    if abs(beta) > 1:
        raise ValueError('Probability transfer cannot exceed one')
    road, walk = pair.unbind(1)
    moved = beta*(walk if beta >= 0 else road)
    return torch.stack([road+moved, walk-moved], 1)


def collect(nets, models, beta, ids, modes):
    def change(d, q):
        q = q.clone()
        q[:, 11:14:2] = transfer(q[:, 11:14:2], beta)
        return d, q

    def observe(seed, d, q, layout):
        height = a.height(d, q)
        grid = m.grid(seed, height)
        stride = p.speed(seed)
        depth, pair = p.sequence(seed, layout, d, q, stride)
        # The simulated key input is altered before blur and uniform tails.
        # Transfer is linear. Apply it to history after subtracting the tails.
        pair[1:] = transfer(pair[1:]-.05/17, beta)+.05/17
        rays = p.viewpoints(grid, stride)
        weight = cam.depth_support(depth, rays).max(0).values
        values = [p.estimate(nets_, pair, rays, weight)+weight for nets_ in models.values()]
        if 'relative' in modes:
            normalized, valid = cam.relative_pair(pair)
            values.append((p.estimate(models['exchange'], normalized, rays, weight)+weight)*valid)
        return torch.stack(values).reshape(len(modes), len(p.SEEDS), p.s.NY, p.s.NX), height

    return {case: a.collect(nets, ids, case, observe=observe, input_transform=change)
            for case in ('bend', 'transverse')}


def run(path, check=False):
    ids, modes = (CHECK, CHECK_MODES) if check else (TEST, MODES)
    data = p.training()
    models = {k: [p.fit(data, seed, k) for seed in p.SEEDS] for k in modes if k != 'relative'}
    del data
    nets = g.road.fit(m.dataset(m.TRAIN, 'train', 'baseline'))
    with path.open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['transfer', 'mode', 'case', 'metric', 'before', 'after', 'delta',
                         'low95', 'high95', 'seed0', 'seed1', 'seed2'])
        rates = (0., .2, -.2, .5, 'left') if check else (0., .2, -.2, .5)
        for beta in rates:
            test = collect(nets, models, beta, ids, modes)
            # Freeze both gain and intercept at the exchange calibration.
            for name in modes:
                base = p.predict(test['bend'], name, 2., modes)
                for case, record in test.items():
                    new = p.predict(record, name, 2., modes)
                    for tag, row in a.comparison(test, case, base, new):
                        writer.writerow([beta, name, case, tag, *[f'{x:.5f}' for x in row]])
            print('Finished', beta, flush=True)
            del test


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('output', type=Path)
    ap.add_argument('--check', action='store_true', help='Test normalization on fresh camera clips')
    args = ap.parse_args()
    torch.set_num_threads(1)
    run(args.output, args.check)
