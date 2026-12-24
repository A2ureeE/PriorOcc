"""Spatial information budget with fixed 3D predictions and synthetic camera measurements."""
import argparse
import csv
from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F


a = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name('probe_ground_margin.py'))))
m, s, g = a.m, a.s, a.g
sim = m.sim
TEST = range(328000, 328064)
SIZES = dict(cell=(1, 1), vertical=(4, 1), horizontal=(1, 4), square=(2, 2), dense=(4, 4))
MODES = (*SIZES, 'detail', 'reverse', 'flat', 'weak', 'compressed', 'nodepth')


def pixels(seed, layout):
    # Only 20 sparse semantic measurements. The remaining labels are discarded.
    _, y = sim.render(seed, layout=layout)
    return y.masked_fill(~sim.pixel_split(seed)[1], 255)[None]


def tile(x, shape, scale):
    """Mean signed vote per tile. No-sample tiles fall back to their cell."""
    h, w = shape
    n, ih, iw = x.shape
    ry, rx = scale
    if ih % (h*ry) or iw % (w*rx):
        raise ValueError('Non-integral tile sizes')

    def count(z):
        return z.reshape(n, h, ry, ih//(h*ry), w, rx, iw//(w*rx)).sum((3, 6)).transpose(2, 3)

    total = count((x == 13).float()-(x == 11).float())
    votes = count(((x >= 0) & (x < 17)).float())
    mean = total.sum((-2, -1), True)/votes.sum((-2, -1), True).clamp_min(1.)
    return torch.where(votes > 0, total/votes.clamp_min(1.), mean)


def image(z):
    n, h, w, ry, rx = z.shape
    return z.transpose(2, 3).reshape(n, 1, h*ry, w*rx)


def pack(q, vertical):
    """Replace only the zero-mean part of the blurred classifier contrast."""
    base = (q[:, 13]-q[:, 11])[..., None, None]
    residual = vertical-vertical.mean((-2, -1), True)
    return base+residual


def query(p, q, grid, maps):
    if len(p) != 1 or len(maps) != len(MODES)-1:
        raise ValueError('Expected every tile control for one view')
    # All codes query exactly the same physical location. No new 3D samples.
    pair = F.grid_sample(q[:, 11:15:2], grid[..., :2], align_corners=False)
    mass = F.grid_sample(p[:, None], grid[:, None], align_corners=False)[:, 0]

    def project(z):
        score = F.grid_sample(image(z), grid[..., :2], align_corners=False).clamp(-1., 1.)
        return torch.cat((1-score, 1+score), 1)*.5

    signed = torch.cat([project(z) for z in maps])
    # Equal mean depth support across the valid queries, but no range discrimination.
    inside = (grid.abs() <= 1).all(-1)
    average = (mass*inside[:, None]).sum()/inside.sum().clamp_min(1)
    neutral = signed[len(SIZES):len(SIZES)+1]*average*inside[:, None]
    return torch.cat([signed*mass, neutral])*pair.sum(1, True)


def inferred_rows(p, q, estimator):
    """No subrow labels. The frozen predictor takes only two coarse tensors."""
    scores = estimator(p, q)
    n, _, h, w = scores.shape
    vertical = scores.reshape(n, 4, 2, h, w).mean(2).permute(0, 2, 3, 1).unsqueeze(-1)
    return pack(q, vertical)


def observe(seed, p, q, layout, estimator):
    learned = inferred_rows(p, q, estimator)
    x = pixels(seed, layout)
    maps = [tile(x, q.shape[-2:], scale) for scale in SIZES.values()]
    strong = pack(q, maps[1])
    flat = (q[:, 13]-q[:, 11])[..., None, None].expand_as(strong)
    maps += [strong, strong.flip(-2), flat, .5*(strong+flat), learned]
    height = a.height(p, q)
    obs = query(p, q, m.grid(seed, height), maps)
    return obs, height


def scores(record, name, gains, criterion):
    if criterion != 'difference':
        return a.labels(record, name, gains, MODES)
    # Remove the identical baseline vote. Only the change in log odds counts.

    def logits(mode):
        z = torch.from_numpy(record['evidence'][:, MODES.index(mode)])
        return torch.log1p(100*z)

    delta = logits(name)-logits('flat')
    gap = torch.from_numpy(record['gap'])+gains[0]*(delta[:, 0]-delta[:, 1])
    old = torch.from_numpy(record['labels'])
    mask = (old == 11) | (old == 13)
    return torch.where(mask, torch.where(gap >= 0, 11, 13).to(old), old).numpy()


def report(folder, output):
    # Tune on the original 24 calibration scenes. One new test split for every mode.
    def load(tag, ids):
        data = {}
        for case in a.CASES:
            path = folder/f'tile_{tag}_{case}.npz'
            with np.load(path, allow_pickle=False) as f:
                if not np.array_equal(f['seeds'], list(ids)) or tuple(f['modes']) != MODES:
                    raise ValueError('Wrong tile archive')
                data[case] = dict(f)
        return data

    def read(*args):
        return observe(*args, estimator)

    folder.mkdir(parents=True, exist_ok=True)
    nets = estimator = None
    for tag, ids in [('cal', a.CAL), ('test', TEST)]:
        for case in a.CASES:
            path = folder/f'tile_{tag}_{case}.npz'
            if path.exists():
                continue
            if nets is None:
                estimator = m.fit_estimator(m.training_cross)
                nets = g.road.fit(m.dataset(m.TRAIN, 'train', 'baseline'))
            record = a.collect(nets, ids, case, observe=read)
            np.savez(path, seeds=list(ids), modes=MODES, **record)
            print(tag, case, flush=True)
    cal = load('cal', a.CAL)
    locked = ('flat', 'reverse', 'weak')
    choices = {name: a.tune(cal, name, MODES)['protected'] for name in MODES if name not in locked}
    del cal
    print('cal', choices, flush=True)
    test = load('test', TEST)
    with output.open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['mode', 'criterion', 'road_gain', 'walk_gain', 'case', 'metric', 'before', 'after', 'delta',
                    'low95', 'high95', 'seed0', 'seed1', 'seed2'])
        for name in MODES:
            comparisons = dict(protected=choices.get(name, choices['detail']), equal=(4., 4.))
            if name in ('detail', 'reverse', 'flat', 'weak', 'compressed'):
                comparisons['difference'] = (4., 4.)
            for criterion, gains in comparisons.items():
                base = scores(test['bend'], name, gains, criterion)
                for case, record in test.items():
                    new = scores(record, name, gains, criterion)
                    for tag, vals in a.comparison(test, case, base, new):
                        w.writerow([name, criterion, *gains, case, tag, *[f'{x:.5f}' for x in vals]])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('folder', type=Path, help='Use an empty directory to refit from scratch.')
    ap.add_argument('output', type=Path)
    args = ap.parse_args()
    torch.set_num_threads(1)
    report(args.folder, args.output)
