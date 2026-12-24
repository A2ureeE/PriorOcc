"""Reproduce the road regression and intervene on one group of inputs at a time.

Dense and sparse inputs use identical camera observations and weights. Mixing
their feature channels is diagnostic only and does not speed up inference.
"""
import argparse
import csv
from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np
import torch


probe = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name('probe_ray_budget.py'))))
s, r, bench = probe.study, probe.ray, probe.bench
ROAD, WALK = 11, 13
SPLITS = {'original': (probe.TRAIN, probe.TEST),
          'repeat': (range(240000, 240048), range(242000, 242064))}


def inputs(ids, mode):
    def select(p, q, assignment, valid):
        return probe.select(p, assignment, valid, r.surface_sides(p), mode)
    data = s.prepare(ids, 'subcell-balanced-lean', 'clean', perturbed=True, dense=True,
                     volume=True, select_points=select,
                     surface_reader=lambda x, y: torch.cat((x, y), 1))
    # Padded data layout is [scene, X, Y, channel]. Use only the original
    # extent to compute class scales, as in the original readout.
    grid = data.features.view(len(ids), s.NX+2, s.NY+2, -1)
    context, hit, side = grid.split((2, 17, 17), -1)
    hit = hit.clone()
    original = hit[:, 1:-1, 1:-1].permute(0, 3, 2, 1).contiguous()
    gain = (.08 * torch.rsqrt(original.square().mean((-2, -1)) + 1e-4))[:, None, None]
    return data, (context.clone(), hit, side.clone(), gain)


def combine(dense, sparse, mode):
    c, x, side, gain = sparse
    dc, dx, ds, dg = dense
    if mode == 'dense':
        c, x, side, gain = dense
    elif mode == 'context':
        c = dc
    elif mode == 'sides':
        side = ds
    elif mode == 'gain':
        gain = dg
    elif mode == 'unscaled_hits':
        x = dx
    elif mode == 'hits':
        x, gain = dx, dg
    elif mode in ('road_hit', 'walk_hit', 'both_hits', 'non_ground', 'road_side', 'walk_side'):
        ids = {'road_hit': [ROAD], 'walk_hit': [WALK], 'both_hits': [ROAD, WALK],
               'non_ground': [i for i in range(17) if i not in (ROAD, WALK)],
               'road_side': [ROAD], 'walk_side': [WALK]}[mode]
        if mode.endswith('_side'):
            side = side.clone()
            side[..., ids] = ds[..., ids]
        else:
            x, gain = x.clone(), gain.clone()
            x[..., ids], gain[..., ids] = dx[..., ids], dg[..., ids]
    elif mode != 'bounded':
        raise ValueError(mode)
    h = x*gain
    return torch.cat((c, h+side, h-side), -1).reshape(-1, 36)


@torch.no_grad()
def audit(nets, data):
    result, roads = [], []
    for net in nets:
        pred = torch.cat([net(data, rows).argmax(1)
                          for rows in torch.arange(len(data.col)).split(16384)])
        pairs = data.target[:, 1]*18 + pred
        forward = data.col % (s.NY+2) - 1
        band = (forward >= 50).long() + (forward >= 75).long()
        result.append(np.stack([torch.bincount(x, minlength=3*324).view(3, 18, 18).numpy()
                                for x in (band*324 + pairs).split(data.counts)]))
        roads.append(pred[data.target[:, 1] == ROAD].byte().numpy())
    return np.stack(result), np.stack(roads)


def run(folder, split, modes):
    train, test = SPLITS[split]
    nets = fit(probe.dataset(train, 'clean', 'dense', []))
    data, dense = inputs(test, 'dense')
    other, sparse = inputs(test, 'bounded')
    assert torch.equal(data.col, other.col) and torch.equal(data.target, other.target)
    del other
    result = {}
    for mode in modes:
        data.features = combine(dense, sparse, mode)
        h, roads = audit(nets, data)
        result[mode] = h
        result[mode+'_roads'] = roads
        m = s.metrics(h.sum((1, 2)))
        print(split, mode, *(f'{k}={m[k].mean():.5f}' for k in ('road','sidewalk','miou')),
              'road_to_walk', h[...,ROAD,WALK].sum()/len(nets), flush=True)
        if mode in ('dense', 'bounded'):
            ref = (folder/'refit' if split == 'repeat' else folder)/(mode+'.npz')
            if ref.exists():
                with np.load(ref, allow_pickle=False) as archive:
                    if not np.array_equal(h, archive['clean']):
                        raise ValueError('Replayed counts changed for '+mode)
    np.savez_compressed(folder/('road_'+split+'.npz'), **result)


def blocked(x, y, boxes):
    """Does a box obstruct the ray from (0,0,1.6) to a ground cell centre?

    The clean split uses axis-aligned boxes. Parameter t spans the segment
    from the camera (0) to the cell (1). Road targets are outside every box.
    """
    occluded = torch.zeros_like(x, dtype=torch.bool)
    for _, width, height, length, front, centre in boxes:
        start = (front/y).clamp_min(max(0., 1.-height/1.6))
        stop = ((front+length)/y).clamp_max(1.)
        # The horizontal interval swept over the surviving segment must overlap.
        left, right = x*start, x*stop
        occluded |= ((start < stop) & (torch.minimum(left, right) < centre+width/2)
                     & (torch.maximum(left, right) > centre-width/2))
    return occluded


def ground(ids):
    groups = []
    for seed in ids:
        rng = torch.Generator().manual_seed(843105+seed)
        offset = .4*torch.rand(2, generator=rng) - .2
        ids3, gt = s.volume_targets(seed, offset)
        cols = ids3[gt == ROAD] // s.NZ
        x = .4*(cols//s.NY+.5)-28-offset[0]
        y = .4*(cols%s.NY+.5)-offset[1]
        assert (x.abs() < 5).all()
        groups.append(torch.stack((torch.full_like(cols, seed), cols % s.NY,
                                   (x.abs() >= 4).long(), blocked(x, y, s.sim.objects(seed)).long()), 1))
    return torch.cat(groups).numpy()


def depth_control(ids, mode, add_tail):
    # Replay the existing blur/shift before the simulated probability floor.
    # Recompute on the same seed to leave q and the BEV grid exactly unchanged.
    seeds = iter(ids)
    native = None
    counts = []

    def capture(p, q):
        nonlocal native
        native = s.perturb(p, q, next(seeds))[0]
        return p, q

    def choose(p, q):
        expected = .9*native + .05*native.mean((-2, -1), keepdim=True) + .05/s.sim.D
        if not torch.equal(p, expected):
            raise ValueError('The simulated depth distribution has changed')
        return p if add_tail else native

    def support(p, q, assoc, valid):
        keep = probe.select(p, assoc, valid, r.surface_sides(p), mode)
        deleted = valid & ~keep
        counts.append([int(valid.sum()), int(deleted.sum()), int((deleted & (native > 0)).sum()),
                       float(p[deleted].sum()), float(p[valid].sum())])
        return keep

    data = s.prepare(ids, 'subcell-balanced-lean', 'clean', perturbed=True, dense=True,
                     volume=True, select_points=support, input_transform=capture, depth_filter=choose)
    return data, np.array(counts)


def fit(data):
    return [s.fit(data, seed, bench.STEPS, grouped=True, stratified=True)
            for seed in range(bench.SEEDS)]


def run_control(folder, split):
    train, test = SPLITS[split]
    nets = fit(probe.dataset(train, 'clean', 'dense', []))
    retrained = fit(depth_control(train, 'dense', False)[0])
    result = {}
    for mode in ('dense', 'bounded'):
        if mode == 'bounded':
            _, counts = depth_control(test, mode, True)
            result['standard_counts'] = counts
            print(split, 'standard counts', counts.sum(0), flush=True)
        data, counts = depth_control(test, mode, False)
        result[mode+'_counts'] = counts
        for name, models in [('fixed', nets), ('refit', retrained)]:
            h, roads = audit(models, data)
            result[name+'_'+mode] = h
            result[name+'_'+mode+'_roads'] = roads
            scores = s.metrics(h.sum((1, 2)))
            print(split, name, mode, *(f'{k}={scores[k].mean():.5f}'
                  for k in ('road','sidewalk','miou')), counts.sum(0), flush=True)
    np.savez_compressed(folder/('road_control_'+split+'.npz'), **result)


MODES = ('dense', 'bounded', 'hits', 'context', 'sides', 'gain', 'unscaled_hits',
         'road_hit', 'walk_hit', 'both_hits', 'non_ground', 'road_side', 'walk_side')


def summarize(folder, output):
    with output.open('w', newline='') as stream:
        out = csv.writer(stream, lineterminator='\n')
        out.writerow(['split', 'mode', 'miou', 'road_iou', 'sidewalk_iou', 'road_precision',
                      'road_recall', 'road_to_walk', 'road_to_free', 'road_tp', 'road_fp',
                      'valid_points', 'removed_points', 'removed_native_nonzero', 'removed_depth_pct'])
        for split in SPLITS:
            with np.load(folder/f'road_{split}.npz', allow_pickle=False) as raw, \
                 np.load(folder/f'road_control_{split}.npz', allow_pickle=False) as ctl:
                for mode in (*MODES, 'fixed_dense', 'fixed_bounded', 'refit_dense', 'refit_bounded'):
                    regular = mode in MODES
                    h = (raw if regular else ctl)[mode].sum((1, 2))
                    tp = h[:, ROAD, ROAD]
                    pred, gt = h[:, :, ROAD].sum(1), h[:, ROAD].sum(1)
                    m = s.metrics(h)
                    measures = [m['miou'], m['road'], m['sidewalk'],
                                100*tp/np.maximum(pred, 1), 100*tp/gt, h[:, ROAD, WALK],
                                h[:, ROAD, 17], tp, pred-tp]
                    points = []
                    if mode == 'bounded' or not regular:
                        key = 'standard' if regular else mode.split('_')[1]
                        valid, deleted, observed, removed, total = ctl[key+'_counts'].sum(0)
                        points = [int(valid), int(deleted), int(observed), f'{100*removed/total:.5f}']
                    out.writerow([split, mode, *[f'{v.mean():.5f}' for v in measures],
                                  *(points or ['']*4)])

    with output.with_name(output.stem+'_visibility.csv').open('w', newline='') as stream:
        out = csv.writer(stream, lineterminator='\n')
        out.writerow(['split', 'group', 'road_voxels', 'recall_dense', 'recall_bounded',
                      'lost', 'regained', 'net_loss', 'net_loss_pct_of_all',
                      'road_to_walk', 'walk_to_road'])
        for split, (_, ids) in SPLITS.items():
            with np.load(folder/f'road_{split}.npz', allow_pickle=False) as raw:
                a, b = raw['dense_roads'], raw['bounded_roads']
                scene, y, edge, occ = ground(ids).T
                for name, gt in [('dense', a), ('bounded', b)]:
                    counts = np.array([np.bincount(18*(scene-ids.start)+v, minlength=18*len(ids))
                                       for v in gt]).reshape(len(gt), len(ids), 18)
                    if not np.array_equal(counts, raw[name][:, :, :, ROAD, :].sum(2)):
                        raise ValueError('Road rows disagree with scene counts')
                total = (a == ROAD).sum() - (b == ROAD).sum()
                near, hidden = y < 50, occ == 1
                for label, keep in [('all', scene >= 0), ('visible', ~hidden), ('hidden', hidden),
                                    ('near', near), ('mid', ~near & (y < 75)), ('far', y >= 75),
                                    ('near_visible', near & ~hidden), ('near_hidden', near & hidden),
                                    ('outer_metre', edge == 1), ('interior', edge == 0)]:
                    x, z = a[:, keep], b[:, keep]
                    lost = ((x == ROAD) & (z != ROAD)).sum()
                    new = ((x != ROAD) & (z == ROAD)).sum()
                    n = len(x)
                    diff = lost - new
                    values = [100*(x == ROAD).mean(), 100*(z == ROAD).mean(),
                              lost/n, new/n, diff/n, 100*diff/total if total else np.nan,
                              ((x == ROAD) & (z == WALK)).sum()/n,
                              ((x == WALK) & (z == ROAD)).sum()/n]
                    out.writerow([split, label, int(keep.sum()), *[f'{v:.5f}' for v in values]])


if __name__ == '__main__':
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--summary', type=Path)
    parser.add_argument('--split', choices=tuple(SPLITS), help='Run one split only')
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    if args.summary:
        summarize(args.directory, args.summary)
    else:
        for label in ([args.split] if args.split else SPLITS):
            run(args.directory, label, MODES)
            run_control(args.directory, label)
