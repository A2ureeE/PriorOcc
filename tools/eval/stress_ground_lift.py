"""Frozen-model tests of class confusion, blur and plane error in the CPU simulator."""
import argparse
import csv
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
from torch.nn import functional as F

probe = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name('probe_ground_lift.py'))))
TEST = range(356000, 356048)


def confusion(rate):
    """Transfer a fraction of one class to the other in all cameras."""
    def change(q):
        out = q.clone()
        pair = out if q.size(1) == 2 else out[:, 11:14:2]
        src = int(rate > 0)
        shift = abs(rate)*pair[:, src]
        pair[:, src] -= shift
        pair[:, 1-src] += shift
        return out
    return change


def blurred(q):
    return F.avg_pool2d(q, 3, 1, 1, count_include_pad=False)


def load(path):
    states = torch.load(path, map_location='cpu', weights_only=True)
    models = {'base': [], 'relative': []}
    for mode in models:
        for state in states[mode]:
            net = probe.s.Readout(height=False, width=36, grouped=True)
            net.load_state_dict(state)
            models[mode].append(net.eval())
    return models


def stress(weights, output):
    models = load(weights)
    cases = ('bend', 'junction', 'transverse')
    conditions = dict(clean={}, road20=dict(alter=confusion(.2)), walk20=dict(alter=confusion(-.2)),
                      blur=dict(alter=blurred), higher=dict(offset=.1), lower=dict(offset=-.1))
    with TemporaryDirectory() as work, output.open('w', newline='') as f:
        temp = Path(work)/'one.csv'
        writer = csv.writer(f, lineterminator='\n')
        for name, settings in conditions.items():
            print(name, flush=True)
            group = dict(models)
            refs = ['base']
            if name == 'clean':
                for alternative in ('neutral', 'absolute'):
                    group[alternative] = models['relative']
                    refs.append(alternative)
            probe.report(temp, group, TEST, cases, refs, **settings)
            with temp.open() as src:
                table = csv.reader(src)
                fields = next(table)
                if name == 'clean':
                    writer.writerow(['condition', *fields])
                for row in table:
                    writer.writerow([name, *row])
            f.flush()


def redistribute(pair):
    """Return the common mass of the two local estimates to the raw prior."""
    local = probe.lift.local_odds(pair)
    common = local.amin(1, keepdim=True)
    raw = pair/pair.sum(1, keepdim=True).clamp_min(1.e-8)
    return local-common+2*common*raw


def calibration(seed, stride):
    s = probe.s
    # Same phase as the simulator's camera extrinsics, no fitted height.
    rng = torch.Generator().manual_seed(843105+seed)
    sensor = torch.eye(4).reshape(1, 1, 4, 4)
    sensor[0, 0, :3, :3] = torch.tensor([[1., 0., 0.], [0., 0., 1.], [0., -1., 0.]])
    sensor[0, 0, :2, 3] = .4*torch.rand(2, generator=rng)-.2
    sensor[0, 0, 2, 3] = 1.6
    poses = torch.eye(4).repeat(1, 3, 1, 1, 1)
    poses[0, :, 0, 1, 3] = -stride*torch.arange(3)
    k = torch.tensor([[530., 0., 351.5], [0., 530., 81.5], [0., 0., 1.]])
    rot = torch.eye(3)
    geometry = [[sensor, None, k[None, None], rot[None, None], torch.zeros(1, 1, 3), rot[None]]]*3
    grid = dict(x=[-28., .4*s.NX-28, .4], y=[0., .4*s.NY, .4], depth=[1., 45., .5])
    return geometry, poses, grid


def rig(seed, depth, q, layout, modes, alter, offset):
    """Use the detector's actual camera/BEV projection, with nominal rig height."""
    assert set(modes) <= {'relative', 'absolute', 'restored'} and alter is None and offset == 0.
    p, s = probe.p, probe.s
    stride = p.speed(seed)
    d, pair = p.sequence(seed, layout, depth, q, stride)
    observations = list(zip(pair.split(1), d.split(1)))
    geometry, poses, grid = calibration(seed, stride)
    outputs = []
    for mode in modes:
        data = observations
        if mode == 'restored':
            data = list(zip(redistribute(pair).split(1), d.split(1)))
            mode = 'absolute'
        outputs.append(probe.lift.ground_maps(data, geometry, poses, (256, 704), grid,
                                               (s.NY, s.NX), mode))
    return torch.cat(outputs)


def errors(records, meta, count, comparison=None):
    """Use geometry of ground-truth labels only after the 18-way predictions."""
    truth, scene, group, col = meta
    visible = (group == 2) | (group == 4)
    assert (truth[visible] == 13).all()
    # Each XY has a one-cell pad. Match the proxy's X-major packing.
    road = torch.zeros(count, 1, probe.s.NX+2, probe.s.NY+2)
    road.view(-1)[col[truth == 11]] = 1.
    edge = F.max_pool2d(road, 5, 1, 2).flatten()[col].bool()
    subsets = [('visible_walk_to_road', visible, lambda y: y == 11),
               ('visible_walk_to_free', visible, lambda y: y == 17),
               ('visible_walk_to_other', visible, lambda y: (y != 11) & (y != 13) & (y != 17)),
               ('edge_walk_to_road', visible & edge, lambda y: y == 11),
               ('interior_walk_to_road', visible & ~edge, lambda y: y == 11),
               ('edge_walk_share', visible, lambda y: edge)]
    for metric, selected, accepts in subsets:
        total = torch.bincount(scene[selected], minlength=count)
        if not total.sum():
            continue

        def counts(key):
            hits = torch.stack([torch.bincount(scene[selected & accepts(row[key][-1])],
                                               minlength=count) for row in records])
            return torch.stack([total.expand_as(hits), hits], -1).numpy()

        target, control = ('restored', 'relative') if 'restored' in records[0] else ('relative', 'absolute')
        if comparison is not None:
            target, control = comparison
        for before in ('base', control):
            out = probe.g.bench.paired_rate(counts(before), counts(target))
            name = target if before == 'base' else target+'_vs_'+before
            yield name, metric, (out['before'], out['after'], out['delta'],
                                 *out['interval'], *out['seeds'])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('weights', type=Path)
    ap.add_argument('output', type=Path)
    variants = ap.add_mutually_exclusive_group()
    variants.add_argument('--restore', action='store_true', help='Restore ambiguous mass on fresh scenes')
    variants.add_argument('--rig', action='store_true', help='Run the model geometry on fresh scenes')
    args = ap.parse_args()
    torch.set_num_threads(1)
    if args.restore:
        models = load(args.weights)
        models['restored'] = models['relative']
        probe.report(args.output, models, range(360000, 360064), probe.p.a.CASES,
                     ('base', 'relative'), 'restored', extra_metrics=errors, observer=rig)
    elif args.rig:
        models = load(args.weights)
        models['absolute'] = models['relative']
        probe.report(args.output, models, range(359000, 359064), probe.p.a.CASES,
                     ('base', 'absolute'), extra_metrics=errors, observer=rig)
    else:
        stress(args.weights, args.output)
