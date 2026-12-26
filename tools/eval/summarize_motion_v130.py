"""Audit and pool half-second outer-fold evidence. Uses only saved sufficient statistics."""
import argparse
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import motion_outer_v130 as m

MODES = m.MODES
CONSTANTS = {'gt', 'frames', 'tracks', 'instances', 'voxels', 'current', 'track_frames', 'pillars'}
VELOCITY = ('speed_mps', 'pred_speed_mps', 'epe_mps', 'reverse_epe_mps', 'static_epe_mps',
            'forward_vs_reverse_pct', 'move_pct', 'zero_pct')


def read_csv(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', newline='') as f:
        return list(csv.DictReader(f))


def by(rows, fields):
    table = {}
    for r in rows:
        key = tuple(r[f] for f in fields)
        if key in table:
            raise ValueError(('Duplicate result', key))
        table[key] = r
    return table


def average(tables, fields):
    """One result per seed and identical scenes/GT, including missed detections."""
    tables = [by(rows, fields) for rows in tables]
    if not tables or not tables[0] or any(set(t) != set(tables[0]) for t in tables):
        raise ValueError('Unequal seed coverage')
    for key in sorted(tables[0]):
        group = [t[key] for t in tables]
        out = {}
        for field in group[0]:
            values = [r[field] for r in group]
            if field in fields or field in CONSTANTS:
                if any(value != values[0] for value in values):
                    raise ValueError(('Unequal seed support', key, field, values))
                out[field] = values[0]
            else:
                out[field] = float(np.mean(values)) if None not in values else None
        yield out


def metrics(hist, frames, edits):
    rows = list(m.report(hist, frames, edits))
    scenes = np.array([f['scene'] for f in frames])
    for name in sorted(set(scenes)):
        keep = scenes != name
        if not keep.any():
            continue
        others = [dict(scene='pool', fold='pool', ego='pool') for _ in range(keep.sum())]
        for r in m.report(hist[keep], others, edits[keep]):
            if r['scope'] == 'all':
                rows.append(dict(r, scope='without-'+name))
    ref = {(r['scope'], r['category']):r for r in rows if r['mode'] == MODES[0]}
    for r in rows:
        base = ref[r['scope'], r['category']]
        delta = {'delta_'+k:r[k]-base[k] for k in ('tp', 'fp', 'predicted', 'iou_pct', 'miou17', 'geo')}
        yield dict(r, **delta)


def pct(n, d):
    return 100.*n/d if d else None


def regions(rows):
    groups = defaultdict(list)
    scenes = sorted({r['scene'] for r in rows})
    for r in rows:
        scope = ('all', r['scene'], 'fold-'+r['fold'], 'ego-'+r['ego'], 'speed-'+r['speed'],
                 'path-'+r['turn'], r['scene']+'/speed-'+r['speed'], 'fold-'+r['fold']+'/speed-'+r['speed'],
                 'path-'+r['turn']+'/speed-'+r['speed'], 'ego-'+r['ego']+'/speed-'+r['speed'])
        minus = tuple('without-'+name for name in scenes if r['scene'] != name)
        for name in scope + minus:
            groups[name, int(r['category']), r['status'], r['region']].append(r)
    for (scope, c, status, region), group in sorted(groups.items()):
        tot = {field:sum(int(r[field]) for r in group) for field in
               ('voxels', 'current', 'active', 'shifted', 'better', 'worse', *MODES)}
        epe = {}
        for field in ('true_m', 'epe_m', 'reverse_m'):
            weighted = sum(int(r['active'])*float(r[field]) for r in group if int(r['active']))
            epe[field] = weighted/tot['active'] if tot['active'] else None
        rates = {k+'_pct':pct(tot[k], tot['voxels']) for k in MODES}
        yield dict(scope=scope, category=c, status=status, region=region,
                   tracks=len({r['track'] for r in group}), instances=len(group), **tot,
                   frames_with_selected=sum(bool(int(r['active'])) for r in group),
                   selected_pct=pct(tot['active'], tot['current']),
                   shifted_pct=pct(tot['shifted'], tot['active']),
                   direction_pct=pct(tot['better'], tot['better']+tot['worse']),
                   **epe, **rates, delta_base=pct(tot['forward']-tot[MODES[0]], tot['voxels']),
                   delta_reverse=pct(tot['forward']-tot['reverse'], tot['voxels']),
                   delta_unsigned=pct(tot['forward']-tot['unsigned'], tot['voxels']))


def velocity(rows):
    groups = defaultdict(list)
    for row in rows:
        if row['scene'] == 'all':
            continue
        for scope in ('all', row['scene'], 'fold-'+m.SCENES[row['scene']]):
            groups[scope, row['subset'], int(row['category']), row['status']].append(row)
    for (scope, subset, c, status), group in sorted(groups.items()):
        support = {k:sum(int(r[k]) for r in group) for k in ('tracks','track_frames','pillars')}
        weights = [int(r['track_frames']) for r in group]
        values = {k:float(np.average([float(r[k]) for r in group], weights=weights)) for k in VELOCITY}
        yield dict(scope=scope, subset=subset, category=c, status=status, **support, **values)


def criterion(occ, reg):
    entered = {r['scope']:r for r in reg if r['category']==4 and r['status']=='moving' and r['region']=='entered'}
    car = next(r for r in occ if (r['scope'], r['category'], r['mode']) == ('all', 4, 'forward'))
    pooled = entered['all']
    fold = [entered['fold-'+key] for key in m.FOLDS]
    checks = dict(entered_pooled=all(pooled[k] > 0 for k in ('delta_base','delta_reverse','delta_unsigned')),
                  entered_scenes=sum(entered[scene]['delta_base'] > 0 for scene in m.SCENES),
                  reverse_folds=sum(r['delta_reverse'] > 0 for r in fold),
                  unsigned_folds=sum(r['delta_unsigned'] > 0 for r in fold),
                  delta_tp=car['delta_tp'], delta_fp=car['delta_fp'])
    checks['passed'] = bool(checks['entered_pooled'] and checks['entered_scenes'] >= 4
                            and min(checks['reverse_folds'], checks['unsigned_folds']) == 3
                            and checks['delta_tp'] >= 0 and checks['delta_fp'] <= 0)
    return checks


def audit_updates(protocol, updates, reference_frames):
    """Reconstruct both fit domains from the earlier independent frame inventory."""
    fold = protocol['fold']
    train = set(m.SCENES)-set(m.FOLDS[fold])
    ids, anchors = [[int(r['anchor']) for r in reference_frames
                     if r['scene'] in train and r['step']==step] for step in ('0','1')]
    n = len(ids)
    if (not n or len(set(ids)) != n or ids != protocol['train'] or anchors != protocol['train_anchors']
            or protocol['epochs'] != 6 or len(updates) != n*6
            or any(sorted(updates[e*n:(e+1)*n]) != sorted(ids) for e in range(6))):
        raise ValueError('Each epoch must contain only and exactly all four fit scenes')
    return dict(fold=fold, training_frames=n, route_anchors=len(anchors),
                updates=len(updates), verified_epochs=6)


def load_seed(root, kind, seed, reference_root=None):
    paths = ([root/f'v130_frozen_{seed}'] if kind == 'frozen' else
             [root/f'v130_spatial_{fold}_{seed}' for fold in m.FOLDS])
    reference = (reference_root or root)/f'v119_transport_{seed}'
    previous = read_csv(reference/'frames.csv')
    frames, counts, edits, traces, velocities, stats = [], [], [], [], [], []
    fitting = []
    for path in paths:
        protocol = json.loads((path/'protocol.json').read_text())
        summary = json.loads((path/'checks.json').read_text())
        heads = json.loads((path/'heads.json').read_text())
        local = read_csv(path/'frames.csv')
        folds = {r['fold'] for r in local}
        if (protocol['seed'] != seed or protocol['steps'] != [1] or protocol['modes'] != list(MODES)
                or protocol['student'] != m.probe.MODEL or protocol['device'] != 'cpu'
                or protocol['threads'] != 1 or set(heads) != folds or summary['anchors'] != len(local)):
            raise ValueError(('Unexpected fit identity', path))
        for fold, params in heads.items():
            if set(params['test']) != set(m.FOLDS[fold]) or set(params['train']) != set(m.SCENES)-set(m.FOLDS[fold]):
                raise ValueError('Wrong held scenes for the velocity fit')
        if kind == 'spatial':
            fold = protocol['fold']
            if (folds != {fold} or set(protocol['train_scenes']) != set(heads[fold]['train'])
                    or set(protocol['test_scenes']) != set(m.FOLDS[fold]) or protocol['epochs'] != 6
                    or protocol['route_epochs'] != 8 or protocol['route_samples'] != 2048):
                raise ValueError('Wrong outer fit')
            completion = read_csv(path/'training.csv')
            if len(completion) != 6 or int(completion[-1]['updates']) != 6*len(protocol['train']):
                raise ValueError('Incomplete spatial fit')
            updates = json.loads((path/'training.json').read_text())['updates']
            fitting.append(audit_updates(protocol, updates, previous))
        with np.load(path/'counts.npz', allow_pickle=False) as results:
            hist, delta = results['hist'], results['transitions']
        if (hist.shape != (len(local), 4, 18, 18) or delta.shape != (len(local), 2, 4, 4)
                or np.any(hist < 0) or np.any(delta < 0) or hist[:,0].sum() != summary['visible']
                or np.any(hist.sum(3) != hist[:,:1].sum(3))):
            raise ValueError('Invalid contingency tables')
        stats.append(summary)
        frames.extend(local)
        counts.append(hist)
        edits.append(delta)
        traces.extend(read_csv(path/'tracks.csv.gz'))
        velocities.extend(read_csv(path/'velocity.csv'))
    hist, changes = np.concatenate(counts), np.concatenate(edits)
    anchors = {(r['scene'], r['anchor'], r['target']):j for j,r in enumerate(previous) if r['step']=='1'}
    action = [(r['scene'], r['anchor'], r['target']) for r in frames]
    if (len(action) != 206 or len(anchors) != 206 or set(action) != set(anchors)
            or any(r['fold'] != m.SCENES[r['scene']] for r in frames)):
        raise ValueError('Anchor support differs from the original half-second probe')
    with np.load(reference/'counts.npz', allow_pickle=False) as archive:
        old = archive['counts'][[anchors[item] for item in action], 0]
    if not np.array_equal(old.sum(2), hist[:, 0].sum(2)):
        raise ValueError('Different GT across trials')
    if kind == 'frozen' and not np.array_equal(old, hist[:, 0]):
        raise ValueError('Frozen reference drift')
    audit = dict(seed=seed, anchors=len(action), visible=int(hist[:,0].sum()), identical_gt=True,
                 identical_v119_reference=bool(np.array_equal(old, hist[:, 0])),
                 parity_sites=sum(r['reference_sites'] for r in stats),
                 max_mass_gap=max(r['max_mass_gap'] for r in stats),
                 input_directories=list(map(str, paths)))
    if fitting:
        audit['spatial_fits'] = fitting
    return (list(metrics(hist, frames, changes)), list(regions(traces)), list(velocity(velocities))), audit


def run(root, kind, seeds, out, reference_root=None):
    if len(set(seeds)) != len(seeds):
        raise ValueError('Repeated seed')
    m.initialize(0)
    tables, checks = [], []
    for seed in seeds:
        table, audit = load_seed(root, kind, seed, reference_root)
        tests = criterion(table[0], table[1])
        checks.append(dict(audit, criteria=tests))
        tables.append(table)
    combined = []
    for j, keys in enumerate([('scope','category','mode'), ('scope','category','status','region'),
                              ('scope','subset','category','status')]):
        combined.append(list(average([t[j] for t in tables], keys)))
    result = criterion(*combined[:2])
    out.mkdir(parents=True, exist_ok=False)
    for name, rows in zip(('metrics', 'regions', 'velocity'), combined):
        m.probe.write_csv(out/(name+'.csv'), rows)
    record = dict(kind=kind, seeds=seeds, checks=checks, mean_criteria=result, argv=sys.argv)
    # Convert exact NumPy integer counts in per-seed checks without rounding.
    serial = json.loads(json.dumps(record, default=lambda x: x.item(), allow_nan=False))
    m.probe.write_json(out/'verification.json', serial)
    print(serial, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('experiment_reports'))
    parser.add_argument('--reference-root', type=Path, help='Directory containing archived v119_transport runs')
    parser.add_argument('--kind', choices=('frozen', 'spatial'), required=True)
    parser.add_argument('--seeds', nargs='+', type=int, choices=(0, 1), required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    run(args.root, args.kind, args.seeds, args.out, args.reference_root)
