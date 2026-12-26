"""Independent six- versus three-epoch audit from paired v150 counts.

This script uses only NumPy and saved JSON / CSV records. Each comparison
pools counts within a seed and horizon before any class removal or averaging.
"""
from argparse import ArgumentParser
from collections import Counter
import csv
import gzip
import hashlib
import itertools
import json
import os
from pathlib import Path
import resource

import numpy as np


ROOT = Path('experiment_reports')
RUNS = dict(open='v131/open', winner='v143/winner', longer='v150/longer', reflect='v150/reflect')
EPOCHS = dict(open=3, winner=3, longer=6, reflect=6)
CASES = {'scene-0103': range(39, 79), 'scene-0553': range(79, 120),
         'scene-0796': range(202, 242), 'scene-0916': range(242, 283)}
SCENES = tuple(CASES)
SEEDS = (0, 1)
TAGS = ('current', 'future', 'two_s')
IDS = tuple((s, i, i+k, k) for s, span in CASES.items() for i in span
            for k in range(5 if i-2 in span and i+4 in span else 1))
ACTIVE = {i for _, i, _, k in IDS if k == 1}
LABELS = ('others', 'barrier', 'bicycle', 'bus', 'car', 'construction_vehicle', 'motorcycle',
          'pedestrian', 'traffic_cone', 'trailer', 'truck', 'driveable_surface', 'other_flat',
          'sidewalk', 'terrain', 'manmade', 'vegetation')
DYNAMIC = (2, 3, 4, 5, 6, 7, 9, 10)
FIELDS = dict(ped=7, car=4, truck=10, road=11, walk=13)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def save(path, rows):
    with path.open('x', newline='') as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def read_counts(path):
    with gzip.open(path, 'rt') as f:
        it = csv.reader(f)
        head = ['seed', 'scene', 'anchor', 'target', 'method', 'step']
        check(next(it) == head+[f'gt{i}_pred{j}' for i in range(18) for j in range(18)], 'Columns')
        cm = np.empty((2, len(IDS), 18, 18), np.int64)
        for z in SEEDS:
            for j, (s, a, t, k) in enumerate(IDS):
                r = next(it, [])
                check(r[:6] == [str(z), s, str(a), str(t), 'fixed_flux', str(k)], 'Score index drift')
                cm[z, j] = np.array(r[6:], np.int64).reshape(18, 18)
        check(next(it, None) is None, 'Duplicate or trailing rows')
    return cm


def pool(cm, hist=None):
    check(cm.shape == (2, len(IDS), 18, 18) and cm.dtype.kind in 'iu' and cm.min() >= 0,
          'Invalid integer confusion matrices')
    mass = cm.sum(-1)
    check((mass[0] == mass[1]).all() and (mass.sum(-1) > 0).all() and
          (mass.sum(-1) <= 640000).all(), 'Seed or support mismatch')
    if hist is not None:
        check(np.array_equal(mass[0], hist), 'Ground-truth rows differ across arms')
    target = {i: mass[0, j] for j, (_, i, _, k) in enumerate(IDS) if k == 0}
    grouped = np.zeros((2, 4, 6, 18, 18), np.int64)
    for j, (s, a, t, k) in enumerate(IDS):
        check(np.array_equal(target[t], mass[0, j]), 'Forecast target uses wrong supervision')
        idx = SCENES.index(s)
        grouped[:, idx, k] += cm[:, j]
        if k == 0 and a in ACTIVE:
            grouped[:, idx, 5] += cm[:, j]
    return grouped, mass[0]


def fields(cm):
    """Trailing dimensions 18x18, GT first. Occupancy is a separate binary metric."""
    gt, pred = cm.sum(-1), cm.sum(-2)
    hit = cm.diagonal(axis1=-2, axis2=-1)
    iou = (100.*hit/np.maximum(1, gt+pred-hit))[..., :17]
    occ = cm[..., :17, :17].sum((-2, -1))
    metrics = dict(miou17=iou.mean(-1), no_truck=np.delete(iou, 10, axis=-1).mean(-1),
                   dynamic8=iou[..., DYNAMIC].mean(-1), dynamic7=iou[..., DYNAMIC[:-1]].mean(-1),
                   geo=100.*occ/np.maximum(1, gt.sum(-1)-hit[..., 17]),
                   precision=100.*occ/np.maximum(1, pred[..., :17].sum(-1)),
                   recall=100.*occ/np.maximum(1, gt[..., :17].sum(-1)),
                   matched=100.*hit[..., :17].sum(-1)/np.maximum(1, occ),
                   small4=iou[..., [2, 6, 7, 8]].mean(-1))
    metrics.update({key: iou[..., i] for key, i in FIELDS.items()})
    return metrics, iou


def origin(folder, name, seed, seen):
    meta = json.loads((folder/f'Real_v96_both_{seed}.json').read_text())
    curve = meta['training']
    keys = ('backbone_origin', 'spatial_origin', 'route_origin', 'train_scenes', 'windows', 'initial_lr')
    shared = {k: meta[k] for k in keys}
    check(shared == seen.setdefault(seed, shared), 'Different initialization or data')
    check(meta['mode'] == name and meta['seed'] == seed and meta['fold'] == 5
          and meta['model'] == 'Real_v96_both' and meta['ego'] == 'acceleration'
          and meta['teacher'] is None and meta['samples'] == 4096 and meta['batch'] == 4
          and meta['train_anchors'] == 206 and len(set(meta['train_scenes'])) == 6
          and not set(meta['train_scenes']) & set(SCENES) and meta.get('use_history', True)
          and meta['epochs'] == len(curve) == EPOCHS[name], 'Mismatched model protocol')
    check(all(r['epoch'] == e+1 and r['batches'] == 52 and r['actual_samples'] == 206
              and np.isfinite(r['loss']) for e, r in enumerate(curve)), 'Training log mismatch')
    return dict(mode=name, seed=seed, model=meta['sha256'], spatial=meta['spatial_origin'],
                route=meta['route_origin'], encoder=meta['backbone_origin'], windows=meta['windows'],
                epochs=len(curve), updates=sum(r['batches'] for r in curve), seen=len(curve)*206,
                training_s=sum(r['seconds'] for r in curve), first_loss=curve[0]['loss'],
                last_loss=curve[-1]['loss'], objective=meta.get('temporal_objective', 'unrecorded'),
                training_code=meta['training_code'], core_code=meta['core_code'])


def audit_export(folder, grouped, meta):
    expected = {}
    for s in ['all', *SCENES]:
        keep = list(range(4)) if s == 'all' else [SCENES.index(s)]
        n = sum(len(CASES[SCENES[i]]) for i in keep)
        for z in SEEDS:
            m, _ = fields(grouped[z, keep].sum(0))
            for k in range(6):
                label = s if k else ('full_3d' if s == 'all' else 'full_3d/'+s)
                expected[z, label, (k % 5)*.5] = (n if not k else n-6*len(keep), m, k)
    gaps = []
    with (folder/'metrics.csv').open() as f:
        for r in csv.DictReader(f):
            z = int(r['seed'])
            key = z, r['scene'], float(r['seconds'])
            check(key in expected and r['method'] == 'fixed_flux' and
                  r['checkpoint_sha256'] == meta[z]['model'], 'Duplicate or incompatible export')
            count, m, k = expected.pop(key)
            check(int(r['anchors']) == count, 'Wrong frame denominator')
            for field in ('miou17', 'geo', 'dynamic8', 'precision', 'recall', *FIELDS):
                gaps.append(abs(float(r[field])-m[field][k]))
    check(not expected and np.isfinite(gaps).all() and max(gaps) < 1.e-9, 'Metric export mismatch')
    return gaps


def groups():
    yield 'all', list(range(4))
    for j, s in enumerate(SCENES):
        yield s, [j]
        yield 'without_'+s, [i for i in range(4) if i != j]


def seeds(values):
    return (('mean', values.mean(0)), ('0', values[0]), ('1', values[1]))


def endpoints(values):
    """Seed, horizon, ... -> seed, current / 4D / 2s, ..."""
    return np.stack([values[:, 0], values[:, 1:5].mean(1), values[:, 4]], 1)


def stats(group):
    values, iou = fields(group)
    out = {f'{k}_{tag}': endpoints(v)[:, j] for k, v in values.items() for j, tag in enumerate(TAGS)}
    out.update({f'f{k}': values['miou17'][:, k] for k in range(1, 5)})
    out['anchors3d'] = values['miou17'][:, 5]
    return out, endpoints(iou)


def drop_each(delta):
    """Keep original unions. Only exclude that class from the fixed macro mean."""
    check(delta.shape[-1] == 17, 'Need all 17 classes')
    return (delta.sum(-1, keepdims=True)-delta)/16


def effects(bank):
    scores, contrasts, classes, removals = [], [], [], []
    for subset, keep in groups():
        result = {name: stats(cm[:, keep].sum(1)) for name, cm in bank.items()}
        keys = list(result['open'][0])
        data = {}
        for name, (m, _) in result.items():
            data[name] = np.stack([m[k] for k in keys], -1)
            for seed, vals in seeds(data[name]):
                scores.append(dict(mode=name, seed=seed, subset=subset, **dict(zip(keys, vals))))
        for ref, mode in itertools.combinations(bank, 2):
            pair = mode+'-'+ref
            delta = result[mode][1]-result[ref][1]
            ranked = np.argsort(-delta.mean(0), axis=-1, kind='stable')
            after3 = np.take_along_axis(delta, ranked[None], axis=-1)[..., 3:].mean(-1)
            for (seed, vals), (_, by_class), (_, rest) in zip(
                    seeds(data[mode]-data[ref]), seeds(delta), seeds(after3)):
                record = dict(comparison=pair, seed=seed, subset=subset)
                extra = {'without_top3_'+tag: rest[j] for j, tag in enumerate(TAGS)}
                contrasts.append(dict(**record, **dict(zip(keys, vals)), **extra,
                                      top3='|'.join(','.join(map(str, row[:3])) for row in ranked)))
                dropped = drop_each(by_class)
                for c, label in enumerate(LABELS):
                    classes.append(dict(**record, class_id=c, name=label, **dict(zip(TAGS, by_class[:, c]))))
                    if subset == 'all' or subset.startswith('without_'):
                        removals.append(dict(**record, class_id=c, name=label, **dict(zip(TAGS, dropped[:, c]))))
    return dict(scores=scores, contrasts=contrasts, classes=classes, removals=removals)


def stress(tables):
    rows = []
    for pair, seed in sorted({(r['comparison'], r['seed']) for r in tables['contrasts']}):
        take = lambda table: [r for r in tables[table] if r['comparison'] == pair and r['seed'] == seed]
        comparisons, removals = take('contrasts'), take('removals')
        scenes = [r for r in comparisons if r['subset'].startswith('without_')]
        full = next(r for r in comparisons if r['subset'] == 'all')
        for tag in TAGS:
            masks = dict(one_class=[r for r in removals if r['subset'] == 'all'],
                         one_scene=scenes, truck_and_scene=[r for r in removals if
                           r['class_id'] == 10 and r['subset'] != 'all'],
                         any_class_and_scene=[r for r in removals if r['subset'] != 'all'])
            for kind, group in masks.items():
                field = 'miou17_'+tag if kind == 'one_scene' else tag
                low = min(group, key=lambda r: r[field])
                rows.append(dict(comparison=pair, seed=seed, endpoint=tag, removed=kind,
                                 original=full['miou17_'+tag], n=len(group),
                                 positive=sum(r[field] > 0 for r in group),
                                 minimum=low[field], maximum=max(r[field] for r in group),
                                 worst_scene=low['subset'].replace('without_', '') if low['subset'] != 'all' else '',
                                 worst_class=low.get('name', '')))
    return rows


def errors_for_bank(bank):
    """Concrete binary and class error counts per seed and horizon, including free confusions."""
    for name, group in bank.items():
        for subset, keep in groups():
            if subset.startswith('without_'):
                continue
            for z in SEEDS:
                pooled = group[z, keep].sum(0)
                for k, cm in enumerate(pooled[:5]):
                    gt, pred = cm.sum(1), cm.sum(0)
                    occupied = cm[:17, :17].sum()
                    meta = dict(mode=name, seed=z, subset=subset, step=k)
                    yield dict(**meta, class_id=-1, name='occupied', gt=gt[:17].sum(),
                               tp=occupied, fp=cm[17, :17].sum(), fn=cm[:17, 17].sum(),
                               from_free=cm[17, :17].sum(), to_free=cm[:17, 17].sum())
                    for c, label in enumerate(LABELS):
                        hit = cm[c, c]
                        yield dict(**meta, class_id=c, name=label, gt=gt[c], tp=hit,
                                   fp=pred[c]-hit, fn=gt[c]-hit, from_free=cm[17, c], to_free=cm[c, 17])


def confusion_details(bank):
    """Rows and columns of the truck and other-flat confusion subproblems."""
    for name, group in bank.items():
        for subset, keep in groups():
            if subset.startswith('without_'):
                continue
            for z in SEEDS:
                for k, cm in enumerate(group[z, keep].sum(0)[:5]):
                    for c in (10, 12):
                        for side, vector in (('gt', cm[c]), ('prediction', cm[:, c])):
                            yield dict(mode=name, seed=z, subset=subset, step=k, fixed=side,
                                       class_id=c, **dict(zip((*LABELS, 'free'), vector)))


def swaps(bank):
    """Cluster descriptive swaps by scene. Do not split the seeds or horizons."""
    for ref, mode in itertools.combinations(bank, 2):
        results = []
        for flags in itertools.product((0, 1), repeat=4):
            mask = np.array(flags)[None, :, None, None, None]
            a = np.where(mask, bank[ref], bank[mode]).sum(1)
            b = np.where(mask, bank[mode], bank[ref]).sum(1)
            x, y = fields(a)[0], fields(b)[0]
            change = {f'{field}_{tag}': v for field in ('miou17', 'no_truck', 'geo', 'dynamic8')
                      for tag, v in zip(TAGS, endpoints(x[field]-y[field]).mean(0))}
            results.append(dict(comparison=mode+'-'+ref, swapped=''.join(map(str, flags)), **change))
        counts = {'ge_'+k: sum(row[k] >= results[0][k]-1.e-12 for row in results) for k in change}
        for r in results:
            yield dict(**r, **counts)


def load(controls=False):
    bank, sources, errors, seen = {}, [], [], {}
    hist = None
    for name, directory in RUNS.items():
        if controls and name not in ('open', 'winner'):
            continue
        folder = ROOT/directory
        meta = [origin(folder, name, seed, seen) for seed in SEEDS]
        path = folder/'counts.csv.gz'
        grouped, hist = pool(read_counts(path), hist)
        errors.extend(audit_export(folder, grouped, meta))
        archive = hashlib.sha256(path.read_bytes()).hexdigest()
        sources.extend(dict(**r, counts=archive) for r in meta)
        bank[name] = grouped
    return bank, sources, errors


def run(out, controls=False):
    check(os.getenv('CUDA_VISIBLE_DEVICES') == '-1', 'CPU only')
    bank, sources, errors = load(controls)
    check(len(ACTIVE) == 138 and Counter(k for _, _, _, k in IDS) ==
          {0: 162, 1: 138, 2: 138, 3: 138, 4: 138}, 'Panel size')
    tables = effects(bank)
    tables.update(stress=stress(tables), swaps=list(swaps(bank)), origins=sources,
                  errors=list(errors_for_bank(bank)), confusions=list(confusion_details(bank)))
    result = dict(runs=list(bank), matrices=len(IDS)*len(bank)*2,
                  visible_per_seed=bank['open'][0, :, :5].sum((0, 2, 3)).tolist(),
                  checked_fields=len(errors), max_abs_error=float(max(errors)),
                  peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    print(result)
    for row in tables['contrasts']:
        if row['seed'] == 'mean' and row['subset'] == 'all':
            print(row['comparison'], *[round(row[n+'_'+k], 5) for n in
                  ('miou17', 'no_truck', 'geo', 'dynamic8') for k in TAGS])
    if controls:
        return
    out.mkdir(exist_ok=False, parents=True)
    for name, rows in tables.items():
        save(out/(name+'.csv'), rows)
    (out/'checks.json').write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT/'v161')
    parser.add_argument('--controls-only', action='store_true', help='Verify open and winner only, no output files')
    args = parser.parse_args()
    run(args.out, args.controls_only)
