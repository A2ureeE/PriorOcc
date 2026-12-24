"""Replace two semantic hit channels before the 3D classifier. CPU simulation only."""
import argparse
from copy import copy
import csv
import importlib
from pathlib import Path
import runpy
import sys
from types import ModuleType, SimpleNamespace

import torch
import torch.nn.functional as F


training = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name('probe_ground_training.py'))))
p, s, m, g, r = training.p, training.s, training.m, training.g, training.r
package = ModuleType('_probe_ground')
package.__path__ = [str(s.PLUGIN/'models/model_utils')]
sys.modules[package.__name__] = package
lift = importlib.import_module('_probe_ground.ground_lift')
TRAIN, TEST = range(354000, 354048), range(355000, 355064)
MODES = ('base', 'relative', 'absolute', 'neutral', 'current', 'iterated', 'unsupported')


AXES = ('vertical', 'horizontal', 'cross')
GROUPED = dict(dual=('absolute', 'relative'), reverse=('relative', 'absolute'),
               partial=('base', 'relative'))
SOURCES = {**GROUPED, 'cross': AXES[:2]}


def observe(seed, depth, q, layout, modes, alter=None, offset=0.):
    stride = p.speed(seed)
    d, pair = p.sequence(seed, layout, depth, q, stride)
    if alter is not None:
        pair[1:] = alter(pair[1:])
    rays = p.viewpoints(m.grid(seed, p.a.height(depth, q)+offset), stride)
    index = p.cam.cell_indices(rays[..., :2], pair.shape[-2:])
    v = p.cam.depth_support(d, rays)
    distance = 22*rays[..., 2]+23
    local = lift.local_odds(pair)
    outputs = []
    for name in modes:
        if name == 'base':
            continue
        values = local
        support = v
        if name in AXES[:2]:
            values = lift.local_odds(pair, name)
        elif name == 'absolute':
            values = pair
        elif name == 'neutral':
            values = pair.mean(1, keepdim=True).expand_as(pair)
        elif name == 'unsupported':
            support = (rays.abs() < 1).all(-1).float()
        n = 1 if name == 'current' else len(pair)
        field = lift.project(values[:n], index[:n], support[:n], distance[:n],
                             steps=4 if name == 'iterated' else 0)
        outputs.append(field.reshape(2, s.NY, s.NX))
    return torch.stack(outputs)


def dataset(ids, case, modes, alter=None, offset=0., observer=observe):
    layout = dict(train=m.training_cross, median=g.median, transverse=m.span.transverse,
                  junction=g.junction, bend=g.bend)[case]
    maps = []
    sources = tuple(dict.fromkeys(k for name in modes for k in SOURCES.get(name, (name,))
                                  if k != 'base'))
    if not sources or (observer is observe and not set(sources).issubset(MODES+AXES[:2])):
        raise ValueError('Include at least one recognized projection')

    def split(seed, depth, q):
        if alter is not None:
            q.copy_(alter(q))
        maps.append(observer(seed, depth, q, layout, sources, alter, offset))
        return m.span.probe.split(depth, q, 'directional')

    data = s.prepare(ids, 'subcell-balanced-lean', 'clean', perturbed=True, dense=True,
                     volume=True, layout=layout, split_override=split)
    return data, dict(zip(sources, torch.stack(maps).unbind(1)))


def feature(data, maps, mode):
    """The two signed passage channels and every other class stay as they were."""
    if mode == 'base':
        return data
    item = copy(data)
    item.features = data.features.clone()
    plus, minus = item.features[:, 2:].chunk(2, 1)
    loc = [11, 13]
    side = (plus[:, loc]-minus[:, loc])/2
    for source, group, sign in zip(SOURCES.get(mode, (mode, mode)), (plus, minus), (1, -1)):
        if source == 'base':
            continue
        hit = m.span.r.class_surface(maps[source])
        codes = F.pad(hit, (1, 1, 1, 1)).permute(0, 3, 2, 1).reshape(-1, 2)
        group[:, loc] = codes+sign*side
    return item


def fit(modes):
    data, maps = dataset(TRAIN, 'train', modes)
    models = {}
    for name in modes:
        models[name] = g.road.fit(feature(data, maps, name))
        print('Fitted', name, flush=True)
    return models


def compare(records, meta, anchor, reference, candidate):
    if reference == 'base':
        yield from r.rates(records, meta, anchor)
        return
    # Re-use the paired per-scene metric code with the selected reference.
    def select(row):
        return {'base': row[reference], candidate+'_vs_'+reference: row[candidate]}
    counts = [select(row) for row in records]
    control = (*anchor[:2], select(anchor[2])) if anchor is not None else None
    yield from r.rates(counts, meta, control)


def report(output, models, ids, cases, references, candidate='relative', extra_metrics=None, **conditions):
    with output.open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['mode', 'case', 'metric', 'before', 'after', 'delta', 'low95', 'high95',
                         'seed0', 'seed1', 'seed2'])
        for case in cases:
            data, maps = dataset(ids, case, tuple(models), **conditions)
            records = [{} for _ in p.SEEDS]
            for name, nets in models.items():
                sample = feature(data, maps, name)
                for net, record in zip(nets, records):
                    result, meta = training.score(sample, case, {name: net}, ids)
                    record.update(result)
                del sample
            if case == 'bend':
                anchor = meta[0], meta[-1], {k: torch.stack([row[k][-1] for row in records]) for k in models}
            pair = anchor if case in m.pair.CASES else None
            for ref in references:
                for name, metric, row in compare(records, meta, pair, ref, candidate):
                    writer.writerow([name, case, metric, *[f'{n:.5f}' for n in row]])
            if extra_metrics is not None:
                for name, metric, row in extra_metrics(records, meta, len(ids)):
                    writer.writerow([name, case, metric, *[f'{n:.5f}' for n in row]])
            print(case, flush=True)
            del data, maps


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('output', type=Path)
    ap.add_argument('--save', type=Path, help='Optional local weights for stress tests')
    variants = ap.add_mutually_exclusive_group()
    variants.add_argument('--axes', action='store_true', help='Separate vertical from horizontal support')
    variants.add_argument('--groups', action='store_true', help='Test complementary observations in existing groups')
    args = ap.parse_args()
    torch.set_num_threads(1)
    modes = ('base', 'relative', 'absolute', *GROUPED) if args.groups else MODES
    if args.axes:
        modes = ('base', 'relative', *AXES)
    models = fit(modes)
    if args.save:
        torch.save({k: [net.state_dict() for net in nets] for k, nets in models.items()}, args.save)
    if args.axes:
        report(args.output, models, range(358000, 358064), p.a.CASES,
               ('base', 'relative', 'horizontal', 'cross'), 'vertical')
    elif args.groups:
        report(args.output, models, range(357000, 357064), p.a.CASES,
               ('base', 'absolute', 'relative', 'reverse', 'partial'), 'dual')
    else:
        report(args.output, models, TEST, p.a.CASES, ('base', *MODES[2:]))
