"""Audit the v13.3 held-out RGB decisions before and after two explicit safeguards.

A first pass fixes hashes for all outputs without opening teacher or projection
data. A second pass measures the same decisions on original and denser rays.
The latter are a scoring proxy only. Blank FP fields mean no reference label.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import learn_groups_v133 as v

t = v.base
ARMS = (*v.ARMS, *('fold_'+a for a in v.FOLD_SOURCES), *('lock_'+a for a in v.LOCK_SOURCES),
        *('mass_'+a for a in v.LOCK_SOURCES))
NO_TRUTH = ('all_cells', 'unprojected', 'unresolved')
OFFSETS = (-.375, -.125, .125, .375)
FOCUS = {'ped': 7, 'bus': 3, 'car': 4, 'truck': 10}
DEFAULT = Path('experiment_reports/v133_audit')


@torch.inference_mode()
def dense_extra(points, gt, valid, grid, request):
    """Subsample at sixteen regular centers in originally unsupported cells."""
    n, _, h, w, _ = points.shape
    if request.shape != (n, h, w) or request.dtype != torch.bool or gt.ndim != 3:
        raise ValueError('Expected a single frame and aligned cell mask')
    result = points.new_zeros((n, h, w, 17))
    cam, row, col = torch.where(request)
    if not len(cam):
        return result
    p = points.permute(0, 2, 3, 1, 4)[cam, row, col]
    dx = (points[:, :, 0, 1] - points[:, :, 0, 0])[cam]
    dy = (points[:, :, 1, 0] - points[:, :, 0, 0])[cam]
    count = result.new_zeros((len(cam), 17))
    for du in OFFSETS:
        for dv in OFFSETS:
            sub = (p+du*dx+dv*dy)[:, :, None, None, :]
            _, label = t.b.surface.first_hit(sub, gt, valid, grid)
            count.scatter_add_(1, label.clamp_min(0)[:, None], (label >= 0).float()[:, None])
    result[request] = count/count.sum(1, keepdim=True).clamp_min(1.)
    return result


def strata(y, extra, mapped):
    """Teacher conflicts use the mapped top Cityscapes class, ignoring unknowns."""
    live = y.sum(1) > 0
    dense = extra.sum(1) > 0
    if (live & dense).any() or extra.shape != y.shape or mapped.shape != live.shape:
        raise ValueError('Misaligned or overlapping targets')
    k = mapped.clip(0, 16)
    conflict = live & (k == mapped) & (y[np.arange(len(y)), k] == 0)
    return dict(all_cells=np.ones_like(live), visible=live, mixed=((y > 0).sum(1) > 1),
                teacher_conflict=conflict,
                vehicle_conflict=conflict & np.isin(mapped, v.VEHICLE) & (y[:, v.VEHICLE].sum(1) > 0),
                vru_conflict=conflict & np.isin(mapped, v.VRU) & (y[:, v.VRU].sum(1) == 0),
                ped_conflict=conflict & (mapped == 7), unprojected=~live, dense_proxy=dense,
                unresolved=~live & ~dense)


def transitions(before, after, y):
    """Changes relative to a matched coarse head on the same set of cells."""
    if (before.shape != after.shape or before.ndim != 1 or
            (y is not None and (y.shape != (len(before), 17) or
                                not np.allclose(y.sum(1), 1., atol=2e-6, rtol=0.)))):
        raise ValueError('Expected decisions and optional supported targets')
    diff = before != after
    orig, new = np.isin(before, v.SHARED), np.isin(after, v.SHARED)
    old_dyn, new_dyn = np.isin(before, t.cs.DYNAMIC), np.isin(after, t.cs.DYNAMIC)
    row = dict(cells=len(before), changed=diff.sum(), shared_flips=(orig != new).sum(),
               dynamic_flips=(old_dyn != new_dyn).sum(), old_nonshared_flips=(diff & ~orig).sum(),
               vehicle_flips=(diff & np.isin(before, v.VEHICLE) & np.isin(after, v.VEHICLE)).sum(),
               other_flips=(diff & ~np.isin(before, v.VRU) & ~np.isin(after, v.VRU)).sum())
    def total(a):
        return a.sum(dtype=np.float64)
    for name, k in (*FOCUS.items(), ('dynamic', None)):
        old, now = (old_dyn, new_dyn) if k is None else (before == k, after == k)
        add, remove = ~old & now, old & ~now
        row.update({name+'_pred': now.sum(), name+'_added': add.sum(), name+'_removed': remove.sum()})
        metrics = dict.fromkeys(('mass', 'tp', 'fp', 'fp_veg', 'fp_added', 'fp_removed'))
        if y is not None:
            mass = y[:, t.cs.DYNAMIC].sum(1) if k is None else y[:, k]
            metrics.update(mass=total(mass), tp=total(mass[now]), fp=now.sum()-total(mass[now]),
                           fp_veg=total(y[now, 16]), fp_added=add.sum()-total(mass[add]),
                           fp_removed=remove.sum()-total(mass[remove]))
        row.update({name+'_'+key: val for key, val in metrics.items()})
    for name, k in (('car', 4), ('truck', 10), ('ped', 7)):
        row['bus_tp_to_'+name] = None if y is None else total(y[(before == 3) & (after == k), 3])
    for name, k in (('car', 4), ('vegetation', 16), ('manmade', 15)):
        row['ped_tp_from_'+name] = None if y is None else total(y[(before == k) & (after == 7), 7])
    return row


def visible_scores(y, pred, p):
    """Same projected first-hit TP accounting as v12.2. AP on six mapped movable classes."""
    n = len(y)
    mass = y.sum(0, dtype=np.float64)
    count = np.bincount(pred, minlength=17)
    hit = np.bincount(pred, weights=y[np.arange(n), pred], minlength=17)
    veg = np.bincount(pred, weights=y[:, 16], minlength=17)
    veg[16] = 0.
    if p is not None:
        pos = (y*(1.-p)**2).sum(0, dtype=np.float64)
        neg = ((1.-y)*p**2).sum(0, dtype=np.float64)
    rows = []
    for k in range(17):
        tp, m, num = hit[k], mass[k], count[k]
        union = m+num-tp
        rows.append(dict(cells=n, mass=m, pred=num, tp=tp, fp=num-tp, fn=m-tp,
                         fp_from_vegetation=veg[k], iou=tp/union if union else None,
                         precision=tp/num if num else None, recall=tp/m if m else None,
                         brier=None if p is None else (pos[k]+neg[k])/n,
                         ap=t.average_precision(y[:, k], p[:, k])
                         if p is not None and k in v.SHARED else None))
    return rows


def ious(total, omit=None):
    """Subtract a scene before taking ratios. Undefined classes count as zero."""
    def counts(rows):
        return np.array([(r['tp'], r['mass']+r['fp']) for r in rows], dtype=np.float64).T
    tp, union = counts(total) - (0. if omit is None else counts(omit))
    return np.divide(tp, union, out=np.zeros_like(tp), where=union > 1.e-9)


def summary(scores):
    ratios = ious(scores)
    brier = None if scores[0]['brier'] is None else sum(r['brier'] for r in scores)
    result = dict(macro17=ratios.mean(), all_brier=brier, vegetation_iou=ratios[16])
    for name, k in FOCUS.items():
        for field in ('tp', 'fp', 'fp_from_vegetation', 'iou', 'ap', 'brier'):
            result[name+'_'+field] = scores[k][field]
    return result


def sensitivity(all_scores, seeds, scenes, arms):
    """Pooled IoU difference per seed versus coarse, with one scene deleted in turn."""
    for drop in (None, *scenes):
        for arm in arms:
            paired = []
            for s in seeds:
                def ratio(a):
                    return ious(all_scores[s, a, 'all'], all_scores[s, a, drop] if drop else None)
                d = ratio(arm)-ratio('coarse')
                paired.append([d.mean(), *(d[k] for k in FOCUS.values()), d[16]])
            for metric, values in zip(('macro17', *FOCUS, 'vegetation'), np.array(paired).T):
                yield dict(arm=arm, omitted=drop or 'none', metric=metric, delta=values.mean(),
                           minimum=values.min(), maximum=values.max(), positive=(values > 1e-12).sum(),
                           negative=(values < -1e-12).sum(), seeds=len(seeds))


def transfer_mass(coarse, folded):
    """Redistribute only coarse mass of the six shared classes using folded odds."""
    scale = folded[:, v.SHARED].sum(1, keepdims=True, dtype=np.float64)
    if not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError('Missing folded group probability')
    result = coarse.copy()
    mass = coarse[:, v.SHARED].sum(1, keepdims=True, dtype=np.float64)
    result[:, v.SHARED] = folded[:, v.SHARED]*(mass/scale)
    return result


def drift(base, candidate, y, live):
    """Binary movable scores and changes of total probability on all cells."""
    outside = [k for k in range(17) if k not in v.SHARED]
    def group(p, ids):
        return p[:, ids].sum(1, dtype=np.float64)
    a, b = group(base, t.cs.DYNAMIC), group(candidate, t.cs.DYNAMIC)
    shared_diff = abs(group(base, v.SHARED)-group(candidate, v.SHARED))
    target = group(y[live], t.cs.DYNAMIC)
    brier = target*(1.-b[live])**2 + (1.-target)*b[live]**2
    return dict(dynamic_mean=abs(a-b).mean(), dynamic_max=abs(a-b).max(),
                shared_mean=shared_diff.mean(), shared_max=shared_diff.max(),
                outside_max=abs(base[:, outside]-candidate[:, outside]).max(),
                binary_flips=((a > .5) != (b > .5)).sum(), dynamic_brier=brier.mean())


def predict(weights, features):
    """Forward one fold using only linear weights and RGB feature tensors."""
    if not set(v.ARMS).issubset(weights):
        raise ValueError('Incomplete head archive')
    matrices = dict(weights)
    coarse = matrices['coarse']
    for a in v.FOLD_SOURCES:
        folded = v.fold_head(coarse, matrices[a])
        if not torch.equal(folded[list(v.OTHER)], coarse[list(v.OTHER)]):
            raise ValueError('Non-VRU row changed')
        matrices['fold_'+a] = folded
    result = {a: v.probabilities(w, features).numpy() for a, w in matrices.items()}
    before = result['coarse'].argmax(1)
    for a in v.LOCK_SOURCES:
        result['lock_'+a] = v.lock_decisions(before, result['fold_'+a].argmax(1)).astype('uint8')
        result['mass_'+a] = transfer_mass(result['coarse'], result['fold_'+a])
    return result


def inputs(folder, meta, pairs=None):
    if t.digest(t.RGB) != meta['sha256'][str(t.RGB)] or tuple(meta['arms']) != v.ARMS:
        raise ValueError('Changed RGB cache or training arms')
    archives = [(folder, meta['outputs'], tuple(meta['arms']))]
    if pairs:
        addon = json.loads((pairs/'manifest.json').read_text())
        if (addon['base_sha256'] != t.digest(folder/'manifest.json') or
                any(addon[k] != meta[k] for k in ('folds', 'seeds', 'targets', 'epochs')) or
                set(addon['arms']) & set(ARMS) or not all(a.startswith('pair_') for a in addon['arms'])):
            raise ValueError('Mismatched vehicle intervention experiment')
        archives.append((pairs, addon['outputs'], addon['arms']))
        meta['runs'].update(addon['runs'])
        meta['arms'].extend(addon['arms'])
    pack = t.b.input_cache(t.RGB, mmap=True)
    ids, dev = t.b.scene_split(pack['scenes'], 5)
    scenes = sorted({pack['scenes'][i] for i in ids})
    if (len(ids) != 242 or len(dev) != 162 or set(ids) & set(dev) or len(scenes) != 6 or
            sorted(meta['folds']) != scenes or {'teacher', 'layout', 'segs', 'subcell_labels'} & set(pack)):
        raise ValueError('Expected the six RGB training scenes')
    frames, weights = {}, {}
    for scene in scenes:
        train, test = t.split(ids, pack['scenes'], scene)
        if meta['folds'][scene] != dict(train=train, test=test):
            raise ValueError('Fold membership changed')
        frames[scene] = [t.features(pack['feats'][i]) for i in test]
        for seed in meta['seeds']:
            weights[seed, scene] = {}
            for root, digests, arms in archives:
                path = root/f'{scene}_{seed}.npz'
                if t.digest(path) != digests[path.name]:
                    raise ValueError('Trained weights changed')
                with np.load(path, allow_pickle=False) as archive:
                    if set(archive.files) != set(arms):
                        raise ValueError('Incomplete head archive')
                    weights[seed, scene].update({a: torch.from_numpy(archive[a]) for a in arms})
    return pack, ids, frames, weights


def replay(meta, frames, weights):
    """Freeze every prediction hash before opening teacher or target files."""
    hashes = {}
    for seed in meta['seeds']:
        for scene, x in frames.items():
            for arm, p in predict(weights[seed, scene], x).items():
                key = f'{scene}_{seed}_{arm}'
                hashes[key] = hashlib.sha256(memoryview(p)).hexdigest()
                if arm in meta['arms'] and hashes[key] != meta['runs'][key]['prediction_sha256']:
                    raise ValueError('Held-out prediction changed for '+key)
    expected = len(meta['arms']) + len(ARMS) - len(v.ARMS)
    if len(hashes) != len(meta['seeds'])*len(frames)*expected:
        raise ValueError('Incomplete replay')
    return hashes


def support(pack, ids, meta):
    city, sha = t.cs.load(t.TEACHER, ids, pack['gt_paths'])
    targets = {row[0]: row[1:] for row in meta['targets']}
    if sha != meta['sha256'][str(t.TEACHER)] or set(targets) != set(ids):
        raise ValueError('Changed scoring data')
    labels, proxy, teacher, slices = [], [], [], {}
    lookup = np.array([t.cs.TABLE[j] for j in range(19)])
    offset = 0
    for scene, fold in meta['folds'].items():
        start = offset
        for i in fold['test']:
            path = Path(pack['gt_paths'][i])
            if targets[i] != [scene, path.parent.name, t.digest(path)] or path.parent.parent.name != scene:
                raise ValueError('Changed reference targets')
            pts = t.b.make_frustum_ego(pack['s2e'][i], pack['K'][i], 'cpu')
            with np.load(path, allow_pickle=False) as gt:
                sem = torch.from_numpy(gt['semantics'])
                vis = torch.from_numpy(gt['mask_camera'].astype(bool))
            y, _ = t.b.surface.surface_targets(pts, sem, vis, t.b.GRID_CFG)
            extra = dense_extra(pts, sem, vis, t.b.GRID_CFG, y.sum(1) == 0)
            labels.append(y.movedim(1, -1).reshape(-1, 17).numpy())
            proxy.append(extra.reshape(-1, 17).numpy())
            teacher.append(lookup[t.cs.distribution(city[i][1]).argmax(1).reshape(-1).numpy()])
            offset += len(labels[-1])
        slices[scene] = slice(start, offset)
        print('Scored rays for', scene, 'cells', offset-start, flush=True)
    y, extra = np.concatenate(labels), np.concatenate(proxy)
    masks = strata(y, extra, np.concatenate(teacher))
    if len(y) != 242*6*16*44 or masks['visible'].sum() != 743353:
        raise ValueError('Changed grid or scoring support')
    return y+extra, masks, slices


def write(path, rows):
    it = iter(rows)
    first = next(it)
    with path.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(first), lineterminator='\n')
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(it)


def verify_changes(stats):
    """Check paired additive identities without turning missing labels into zeros."""
    lookup = {(r['seed'], r['arm'], r['scene'], r['stratum']): r for r in stats}
    if len(lookup) != len(stats):
        raise ValueError('Repeated stratum')
    for (seed, arm, scene, name), row in lookup.items():
        base = lookup[seed, 'coarse', scene, name]
        for tag in (*FOCUS, 'dynamic'):
            if row[tag+'_pred']-base[tag+'_pred'] != row[tag+'_added']-row[tag+'_removed']:
                raise ValueError('Prediction transitions do not reconcile')
            if name in NO_TRUTH:
                if any(row[tag+k] is not None for k in ('_fp', '_tp', '_mass')):
                    raise ValueError('Unsupported cells were given a reference label')
            elif abs(row[tag+'_fp']-base[tag+'_fp']-row[tag+'_fp_added']+row[tag+'_fp_removed']) > 1.e-6:
                raise ValueError('False-positive transitions do not reconcile')
        for parent, parts in (('all_cells', ('visible', 'unprojected')),
                              ('unprojected', ('dense_proxy', 'unresolved'))):
            if name == parent:
                for field in ('cells', 'changed', 'dynamic_flips', *(k+'_pred' for k in FOCUS)):
                    if row[field] != sum(lookup[seed, arm, scene, p][field] for p in parts):
                        raise ValueError('Inconsistent support partition')


def audit_seed(seed, frames, weights, hashes, support_data, scores, stats, shifts):
    y, masks, slices = support_data
    outputs = {}
    for scene, part in slices.items():
        for arm, p in predict(weights[seed, scene], frames[scene]).items():
            key = f'{scene}_{seed}_{arm}'
            if hashlib.sha256(memoryview(p)).hexdigest() != hashes[key]:
                raise ValueError('Changed prediction after loading held-out support')
            if arm not in outputs:
                outputs[arm] = np.empty((len(y), *p.shape[1:]), dtype=p.dtype)
            outputs[arm][part] = p
    baseline = outputs['coarse']
    before = baseline.argmax(1).astype('uint8')
    for arm in tuple(outputs):
        p = outputs.pop(arm)
        hard = p.ndim == 1
        after = p if hard else p.argmax(1).astype('uint8')
        if not hard:
            changes = drift(baseline, p, y, masks['visible'])
            if arm.startswith('mass_') and (changes['dynamic_max'] > 1.e-7 or changes['outside_max']):
                raise ValueError('Mass transfer moved probability outside the shared group')
            shifts.append(dict(seed=seed, arm=arm, **changes))
        for scene, part in {**slices, 'all': slice(None)}.items():
            live = masks['visible'][part]
            key = seed, arm, scene
            scores[key] = visible_scores(y[part][live], after[part][live], None if hard else p[part][live])
            for name, mask in masks.items():
                take = mask[part]
                reference = None if name in NO_TRUTH else y[part][take]
                row = transitions(before[part][take], after[part][take], reference)
                if arm.startswith(('fold_', 'lock_')) and row['other_flips']:
                    raise ValueError('Changed top decision between two untouched rows')
                if hard and (row['shared_flips'] or row['dynamic_flips'] or row['old_nonshared_flips']):
                    raise ValueError('Invalid lock')
                if name == 'visible':
                    for tag, k in FOCUS.items():
                        if abs(row[tag+'_fp'] - scores[key][k]['fp']) > 1.e-6:
                            raise ValueError('Visible false-positive accounting mismatch')
                stats.append(dict(seed=seed, arm=arm, scene=scene, stratum=name, **row))
        result = summary(scores[seed, arm, 'all'])
        print(seed, arm, 'macro/ped/bus', *(round(result[k]*100, 3)
              for k in ('macro17', 'ped_iou', 'bus_iou')), flush=True)


def run(folder, out, verify, pairs=None):
    v.setup()
    started = datetime.now(timezone.utc).isoformat()
    train_path = folder/'manifest.json'
    train = json.loads(train_path.read_text())
    pack, ids, frames, weights = inputs(folder, train, pairs)
    arms = (*train['arms'], *ARMS[len(v.ARMS):])
    pairs_hash = t.digest(pairs/'manifest.json') if pairs else None
    hashes = replay(train, frames, weights)
    print(len(hashes), 'RGB-only outputs,', len(train['runs']), 'matched fitted predictions', flush=True)
    if verify:
        previous = json.loads((out/'manifest.json').read_text())
        if (hashes != previous['prediction_sha256'] or t.digest(train_path) != previous['train_sha256']
                or pairs_hash != previous['pairs_sha256']
                or any(t.digest(out/name) != sha for name, sha in previous['outputs'].items())):
            raise ValueError('Audit fingerprint mismatch')
        print('All RGB-only fingerprints and CSVs matched the completed audit')
        return
    out.mkdir()
    data = support(pack, ids, train)
    scores, stats, shifts = {}, [], []
    for seed in train['seeds']:
        audit_seed(seed, frames, weights, hashes, data, scores, stats, shifts)
    verify_changes(stats)
    write(out/'scores.csv', (dict(seed=s, arm=a, scene=c, group=t.NAMES[k], **row)
                             for (s, a, c), rows in scores.items() for k, row in enumerate(rows)))
    write(out/'summary.csv', (dict(seed=s, arm=a, scene=c, **summary(rows))
                              for (s, a, c), rows in scores.items()))
    write(out/'strata.csv', stats)
    write(out/'drift.csv', shifts)
    write(out/'sensitivity.csv', sensitivity(scores, train['seeds'], frames, arms))
    sources = [Path(__file__), Path(v.__file__), Path(t.__file__), Path(t.b.__file__),
               Path(t.b.surface.__file__), Path(t.cs.__file__), Path('tools/generate_2d_seg_labels.py'),
               Path('tools/eval/decompose_priorocc_iou.py'), Path('tests/test_audit_groups_v133.py'),
               Path('experiment_reports/v133_mass_plan.md')]
    meta = dict(started=started, ended=datetime.now(timezone.utc).isoformat(),
                python=sys.version, torch=torch.__version__, numpy=np.__version__, argv=sys.argv,
                device='cpu', threads=torch.get_num_threads(), seeds=train['seeds'], arms=arms,
                pairs_sha256=pairs_hash,
                offsets=OFFSETS, train_sha256=t.digest(train_path), prediction_sha256=hashes,
                sha256={str(f.resolve().relative_to(Path.cwd())): t.digest(f) for f in sources},
                fields_without_truth=NO_TRUTH, counts={k: int(m.sum()) for k, m in data[1].items()},
                outputs={f.name: t.digest(f) for f in sorted(out.glob('*.csv'))})
    (out/'manifest.json').write_text(json.dumps(meta, indent=2)+'\n')
    print(meta['counts'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path, default=v.ROOT)
    parser.add_argument('--pairs', type=Path, help='Include the additional protected pair arms')
    parser.add_argument('--out', type=Path, default=DEFAULT)
    parser.add_argument('--verify-only', action='store_true', help='Reuse saved CSVs, read no teacher or labels')
    args = parser.parse_args()
    run(args.weights, args.out, args.verify_only, args.pairs)
