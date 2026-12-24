"""Paired ground queries. Fine-row scores are measured, not network predictions."""
import argparse
import csv
from pathlib import Path
import random
import runpy
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[2]
pair = SimpleNamespace(**runpy.run_path(str(ROOT/'tools/eval/audit_strip_pairs.py')))
kernel = SimpleNamespace(**runpy.run_path(str(ROOT/'projects/mmdet3d_plugin/models/model_utils/ground_rows.py')))
span, sim, s, g = pair.span, pair.sim, pair.s, pair.g
TRAIN, TEST = range(318000, 318048), range(319000, 319064)
MODES = ('baseline', 'pooled', 'rows', 'blurred', 'no_depth', 'linear', 'learned', 'learned_flat',
         'baseline_cross', 'learned_cross', 'rows_cross')
CASES = ('bend', 'median', 'transverse', 'junction', 'yaw')
STRESS = ('reverse', 'low', 'high', 'erased')


def observations(seed, layout, varied):
    """A disjoint set of 20 simulated semantic pixels, with original row retained."""
    _, label = sim.render(seed, varied=varied, layout=layout)
    sem = sim.pixel_split(seed)[1]
    index = sim.CELL[sem]*8 + sim.V[sem] % 8
    val = (label[sem] == 13).float()-(label[sem] == 11).float()
    def ordered(v):
        return v.reshape(1, sim.H, sim.W, 8).permute(0, 3, 1, 2)
    n = sim.H*sim.W*8
    count = ordered(torch.bincount(index, minlength=n))
    total = ordered(torch.bincount(index, val, minlength=n))
    coarse = total.sum(1, keepdim=True)/20
    return torch.where(count > 0, total/count.clamp_min(1), coarse), coarse


def grid(seed, height):
    """Only the nominal plane and pinhole calibration are used at test time."""
    rng = torch.Generator().manual_seed(843105+seed)
    offset = .4*torch.rand(2, generator=rng)-.2
    y, x = torch.meshgrid(.4*(torch.arange(s.NY)+.5)-offset[1],
                          .4*(torch.arange(s.NX)+.5)-28-offset[0], indexing='ij')
    y = y.clamp_min(.2)
    return torch.stack((2*(530*x/y+352)/704-1, 2*(530*height/y+82)/256-1, 2*(y-1)/44-1), -1)[None]


def training_cross(seed, x, y):
    """Only edit the ground class; camera, depth samples and boxes are unchanged."""
    road = span.varied(seed, x, y)
    if seed % 2 == 0:
        return road
    rng = random.Random(77617+seed)
    distance = (y-rng.uniform(9., 35.)-rng.uniform(-.6, .6)*x).abs()
    return road & (distance >= rng.uniform(.45, 1.4))


def fit_estimator(layout=span.varied):
    """Learn the row contrast from coarse simulated camera inputs, with no test labels.

    This proxy replaces the image features by the available D+C probabilities.
    Its auxiliary 2D training labels are the same 20 semantic samples per cell.
    """
    torch.manual_seed(9418)
    patches, labels, valid, frequency = [], [], [], []
    for seed in TRAIN:
        scene = sim.scene(seed, layout=layout)
        p, q, _ = s.perturb(scene.p[None], scene.q[None], seed)
        p = .9*p+.05*p.mean((-2, -1), keepdim=True)+.05/sim.D
        q = .95*q+.05/17
        patches.append(F.unfold(torch.cat((p, q), 1), 3, padding=1)[0].T)
        _, image = sim.render(seed, layout=layout)
        mask = sim.pixel_split(seed)[1]
        target, count = kernel.row_targets(image.masked_fill(~mask, 255)[None], (sim.H, sim.W))
        labels.append(target[0].flatten(1).T)
        valid.append(count[0].flatten(1).T)
        frequency.append(scene.q.flatten(1).T)
    patches, labels, valid, frequency = map(torch.cat, (patches, labels, valid, frequency))
    hidden = torch.nn.Conv2d(sim.D+17, 64, 3, padding=1)
    head = torch.nn.Conv2d(64, 17, 1)
    params = list(hidden.parameters()) + list(head.parameters())
    moments = [(torch.zeros_like(p), torch.zeros_like(p)) for p in params]
    for step in range(1, 801):
        idx = torch.randint(len(patches), (256,))
        feats = F.linear(patches[idx], hidden.weight.flatten(1), hidden.bias).relu()
        logits, margin = kernel.grouped_logits(feats[:, :, None, None], head.weight, head.bias)
        coarse = -(frequency[idx]*logits[:, :, 0, 0].log_softmax(1)).sum(1).mean()
        loss = F.binary_cross_entropy_with_logits(margin[:, :, 0, 0], (labels[idx]+1)*.5,
                                                   reduction='none')
        total = coarse + (loss*valid[idx]).sum()/valid[idx].sum()
        for p in params:
            p.grad = None
        total.backward()
        with torch.no_grad():
            for param, (m, v) in zip(params, moments):
                m.lerp_(param.grad, .1)
                v.lerp_(param.grad.square(), .001)
                lr = .004*(1-.999**step)**.5/(1-.9**step)
                param.addcdiv_(m, v.sqrt()+1e-8, value=-lr)

    @torch.no_grad()
    def estimate(p, q):
        feats = hidden(torch.cat((p, q), 1)).relu()
        _, margin = kernel.grouped_logits(feats, head.weight, head.bias)
        return (.5*margin).tanh()
    return estimate


def dataset(ids, case, mode, stress=None, estimator=None):
    layout = dict(train=span.varied, cross_train=training_cross, median=g.median, transverse=span.transverse,
                  junction=g.junction).get(case, g.bend)
    if mode == 'baseline':
        if case == 'cross_train':
            return s.prepare(ids, 'subcell-balanced-lean', 'clean', perturbed=True,
                             dense=True, volume=True, layout=layout,
                             split_override=lambda _, p, q: span.probe.split(p, q, 'directional'))
        return span.dataset(ids, case, 'directional', span.LINE)
    if mode not in MODES or (stress is not None and stress not in STRESS):
        raise ValueError('Unknown readout or intervention')
    projected = None

    def split(seed, p, q):
        nonlocal projected
        if mode in ('learned', 'learned_flat'):
            rows = estimator(p, q)
            if mode == 'learned_flat':
                rows = rows.mean(1, True).expand_as(rows)
        else:
            rows, coarse = observations(seed, layout, case == 'yaw')
        if mode == 'pooled':
            rows = rows.mean(1, True).expand_as(rows)
        elif mode == 'blurred':
            rows = .475*(rows+F.avg_pool2d(coarse, 3, 1, 1, count_include_pad=False))
        if stress == 'reverse':
            rows = rows.flip(1)
        if stress == 'erased':
            rows = rows.mean(1, True).expand_as(rows)
        height = dict(low=1.5, high=1.7).get(stress, 1.6)
        projected = kernel.query_ground(q, p, rows, grid(seed, height),
                                        use_depth=mode != 'no_depth', saturate=mode != 'linear')
        return span.probe.split(p, q, 'directional')

    def read(x, side):
        # Replace only the four ground channels. The signed passage map,
        # non-ground evidence, projection geometry and classifier are shared.
        hit = span.r.class_surface(torch.cat((x[:, :11], projected, x[:, 15:]), 1))
        return torch.cat((hit+side, hit-side), 1)

    return s.prepare(ids, 'subcell-balanced-lean', 'yaw' if case == 'yaw' else 'clean',
                     perturbed=True, dense=True, volume=True, layout=layout,
                     split_override=split, surface_reader=read)


def evaluate(result, nets, mode, stress=None, estimator=None):
    prefix = '' if not stress else stress+'_'
    a = dataset(TEST, 'bend', mode, stress, estimator)
    for case in (CASES if stress is None else CASES[:3]):
        key = prefix+case
        data = a if case == 'bend' else dataset(TEST, case, mode, stress, estimator)
        subset = 'median' if case == 'transverse' else case
        groups = None if case == 'yaw' else g.groups(TEST, data, subset)
        rows, counts = zip(*(span.probe.score(net, data, groups) for net in nets))
        h = np.stack(rows)
        result[key] = h
        if groups is not None:
            result[key+'_counts'] = np.stack(counts)
        if case in pair.CASES:
            pos, group = pair.targets(a, data, case, TEST)
            t = np.stack([pair.score(net, a, data, pos, group) for net in nets])
            if not np.array_equal(t[..., [0, 7]], result[key+'_counts'][:, :, 4:]):
                raise ValueError('Paired rows and strip metrics disagree')
            result[key+'_pairs'] = t
        m = s.metrics(h.sum(1))
        print(mode, key, *(f'{k}={m[k].mean():.3f}' for k in
              ('miou', 'road', 'sidewalk', 'pedestrian', 'geometry')), flush=True)
        del data


def run(folder, mode):
    name = mode
    cross = name.endswith('_cross')
    mode = name[:-6] if cross else name
    estimator = (fit_estimator(training_cross if cross else span.varied)
                 if mode in ('learned', 'learned_flat') else None)
    train = dataset(TRAIN, 'cross_train' if cross else 'train', mode, estimator=estimator)
    nets = g.road.fit(train)
    del train
    result = dict(train=np.array(TRAIN), test=np.array(TEST))
    evaluate(result, nets, mode, estimator=estimator)
    if name == 'rows':
        for stress in STRESS:
            evaluate(result, nets, mode, stress, estimator)
    np.savez_compressed(folder/f'ground_{name}.npz', **result)


def summarize(folder, output):
    results = {}
    for mode in MODES:
        with np.load(folder/f'ground_{mode}.npz', allow_pickle=False) as data:
            if not np.array_equal(data['train'], TRAIN) or not np.array_equal(data['test'], TEST):
                raise ValueError('Incompatible split')
            results[mode] = dict(data)
    with output.open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['case', 'from', 'to', 'metric', 'before', 'after', 'delta',
                    'low95', 'high95', 'seed0', 'seed1', 'seed2'])
        for case in CASES:
            comparisons = [('baseline', name) for name in MODES[1:] if not name.endswith('_cross')]
            comparisons += [(name, 'rows') for name in MODES[1:] if name != 'rows' and not name.endswith('_cross')]
            comparisons += [(q, q+'_cross') for q in ('baseline', 'learned', 'rows')]
            comparisons += [('baseline_cross', q+'_cross') for q in ('learned', 'rows')]
            comparisons.append(('learned_flat', 'learned'))
            if case in CASES[:3]:
                comparisons += [('rows', name) for name in STRESS]
            for src, dst in comparisons:
                a, b = results[src], results[dst if dst in MODES else 'rows']
                v = case if dst in MODES else dst+'_'+case
                stats = s.paired_metrics(a[case], b[v])
                fields = ['miou', *s.NAMES, 'geometry', 'ped_precision', 'ped_recall',
                          'missed', 'false_fill', 'wrong_class']
                if case != 'yaw':
                    names = ['visible_road', 'hidden_road', 'visible_walk', 'hidden_walk']
                    if case in pair.CASES:
                        names.extend(('visible_strip', 'hidden_strip'))
                    for i, name in enumerate(names):
                        stats[name] = g.bench.paired_rate(a[case+'_counts'][:, :, i],
                                                         b[v+'_counts'][:, :, i])
                    fields.extend(names)
                if case in pair.CASES:
                    for j, mask in enumerate(('visible', 'hidden')):
                        for field in ('both', 'road_before', 'always_walk', 'always_road'):
                            name = mask+'_'+field
                            col = [0, pair.FIELDS.index(field)]
                            x = a[case+'_pairs'][:, :, j][..., col]
                            y = b[v+'_pairs'][:, :, j][..., col]
                            stats[name] = g.bench.paired_rate(x, y)
                            fields.append(name)
                for key in fields:
                    row = stats[key]
                    ci = row['interval'] if row['interval'] is not None else ['', '']
                    values = [row['before'], row['after'], row['delta'], *ci, *row['seeds']]
                    w.writerow([case, src, dst, key, *['' if x == '' else f'{x:.5f}' for x in values]])


if __name__ == '__main__':
    torch.set_num_threads(1)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('folder', type=Path)
    ap.add_argument('modes', nargs='*')
    ap.add_argument('--summary', type=Path)
    args = ap.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    if set(args.modes) - set(MODES):
        ap.error('Unknown mode')
    if args.modes or not args.summary:
        for name in args.modes or MODES:
            run(args.folder, name)
    if args.summary:
        summarize(args.folder, args.summary)
