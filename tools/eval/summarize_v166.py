"""Recompute the v166 2 x 2 assignment study directly from matched RGB confusion counts."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import check_v161 as audit, decompose_priorocc_iou as decomp


# Columns ordered as separate + pair, mean + pair, separate only, mean only.
ARMS = ('reflect', 'raymean', 'nopair', 'mean_nopair')
WEIGHTS = dict(assign_given_pair=(1, -1, 0, 0), assign_without_pair=(0, 0, 1, -1),
               pair_given_assign=(1, 0, -1, 0), pair_given_mean=(0, 1, 0, -1),
               assign_main=(.5, -.5, .5, -.5), pair_main=(.5, .5, -.5, -.5),
               interaction=(1, -1, -1, 1), both_minus_neither=(1, 0, 0, -1))
DIRECT = dict(assign_given_pair=(1, 0), assign_without_pair=(3, 2),
              pair_given_assign=(2, 0), pair_given_mean=(3, 1), both_minus_neither=(3, 0))
TIMES = ('current', 'future', '0.5s', '1s', '1.5s', '2s')
ERRORS = ('fewer_misses', 'fewer_class_fn', 'fewer_free_fp', 'fewer_class_fp')


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def verify(meta, name, seed, shared):
    idx = ARMS.index(name)
    original = not idx
    recipe = meta['details']
    files = recipe['files']
    train = meta['training']
    audit.check(meta['mode'] == name and meta['seed'] == seed and meta['fold'] == 5
                and recipe['experiment'] == ('v150' if original else 'v166')
                and meta['epochs'] == len(train) == 6 and meta['model'] == 'Real_v96_both'
                and meta['batch'] == 4 and meta['samples'] == 4096 and meta['train_anchors'] == 206
                and meta['train_scenes'] == ['scene-'+s for s in ('0061','0655','0757','1077','1094','1100')]
                and meta['use_history'] and meta['ego'] == 'acceleration' and meta['teacher'] is None
                and meta['temporal_objective'] == 'independent', 'Unmatched experiment')
    audit.check(all(r['epoch'] == i and r['batches'] == 52 and r['actual_samples'] == 206
                    and np.isfinite(r['loss']) and np.isfinite(r['loss_depth'])
                    and r['loss_visible'] > 0 and r['loss_temporal'] > 0
                    and ('loss_pair' in r) == (idx < 2)
                    and (idx >= 2 or r['loss_pair'] > 0)
                    and (original or r['v166_mean'] == idx % 2)
                    for i, r in enumerate(train, 1)), 'Incorrect loss, lift or budget record')
    common = [meta[k] for k in ('windows', 'backbone_origin', 'route_origin', 'spatial_origin',
                                 'initial_lr', 'core_code')]
    common += [files[f] for f in ('protocol_v150.py', 'priorocc_camera_core.py', 'eval_real_nuscenes_v7.py',
                                  'priorocc_student_inputs.py', 'rgb_archive.py')]
    audit.check(shared.setdefault(seed, common) == common, 'Different initialization, data or common code')
    if not original:
        audit.check(shared.setdefault('v166', recipe) == recipe, 'Implementation changed among v166 runs')
    return dict(mode=name, seed=seed, model=meta['sha256'], runner=recipe['runner'],
                training_code=meta['training_code'], core_code=meta['core_code'],
                encoder=meta['backbone_origin'], spatial=meta['spatial_origin'], route=meta['route_origin'],
                training_s=sum(r['seconds'] for r in train), peak_mib=max(r['peak_mib'] for r in train))


def load(root, controls_only=False):
    bank, origins, errors, shared = {}, [], [], {}
    hist = None
    for name in ARMS[:1] if controls_only else ARMS:
        folder = root/('v150' if name == 'reflect' else 'v166')/name
        paths = [folder/f'Real_v96_both_{seed}.json' for seed in (0, 1)]
        meta = [verify(json.loads(p.read_text()), name, seed, shared) for seed, p in enumerate(paths)]
        counts = folder/'counts.csv.gz'
        grouped, hist = audit.pool(audit.read_counts(counts), hist)
        errors.extend(audit.audit_export(folder, grouped, meta))
        bank[name] = grouped[:, :, :5]
        origins.extend(dict(**r, counts=digest(counts), metadata=digest(p)) for p, r in zip(paths, meta))
    return bank, origins, errors


def horizons(values):
    """Seed x time x ... -> seed x [current, mean future, four future steps] x ..."""
    audit.check(values.shape[:2] == (2, 5), 'Need both seeds and five horizons')
    return np.concatenate([values[:, :1], values[:, 1:].mean(1, keepdims=True), values[:, 1:]], 1)


def measurements(cm):
    fields, classes = audit.fields(cm)
    head = ('miou17', 'no_truck', 'dynamic8', 'small4', 'geo', 'precision', 'recall', 'matched')
    raw = np.concatenate([np.stack([fields[k] for k in head], axis=-1), classes], axis=-1)
    return (*head, *audit.LABELS), horizons(raw)


def contrasts(measured):
    """Apply signs after each arm has independently pooled and scored its counts."""
    audit.check(set(measured) == set(ARMS), 'Need all four study cells')
    effects = {effect: sum(w*measured[k] for w, k in zip(weights, ARMS))
               for effect, weights in WEIGHTS.items()}
    np.testing.assert_allclose(effects['assign_main']+effects['pair_main'],
                               effects['both_minus_neither'], atol=1.e-10, rtol=0.)
    np.testing.assert_allclose(effects['pair_given_assign']-effects['pair_given_mean'],
                               effects['interaction'], atol=1.e-10, rtol=0.)
    return effects


def rows(measured, cols, subset):
    for key, array in measured.items():
        for seed, data in audit.seeds(array):
            for time, scores in zip(TIMES, data):
                yield dict(name=key, seed=seed, subset=subset, time=time, **dict(zip(cols, scores)))


def contributions(cms, effects):
    """Direct contrasts only. Nonlinear TP/union decompositions are path-dependent."""
    for effect, (base, candidate) in DIRECT.items():
        terms = np.empty((2, 5, 17, len(ERRORS)))
        for z, k in np.ndindex(2, 5):
            split = decomp.split(cms[ARMS[base]][z, k], cms[ARMS[candidate]][z, k])
            terms[z, k] = np.stack([split[e] for e in ERRORS], -1)
        for seed, data in audit.seeds(horizons(terms)):
            reference = dict(audit.seeds(effects[effect]))[seed]
            np.testing.assert_allclose(data.sum(-1), reference[:, -17:], atol=1.e-10, rtol=0.)
            for time, classes in zip(TIMES, data):
                for label, vals in zip((*audit.LABELS, 'miou17'), [*classes, classes.mean(0)]):
                    yield dict(name=effect, seed=seed, time=time, label=label,
                               delta=vals.sum(), **dict(zip(ERRORS, vals)))


def stability(effects):
    for effect in WEIGHTS:
        for seed in ('mean', '0', '1'):
            selected = [r for r in effects if r['name'] == effect and r['seed'] == seed]
            for time in TIMES:
                keep = [r for r in selected if r['time'] == time]
                full, = [r for r in keep if r['subset'] == 'all']
                loo = [r for r in keep if r['subset'].startswith('without_')]
                audit.check(len(loo) == 4, 'Missing scene removal')
                cells = audit.drop_each(np.array([[r[k] for k in audit.LABELS] for r in loo]))
                scene = np.array([r['miou17'] for r in loo])
                idx, cls = np.unravel_index(cells.argmin(), cells.shape)
                yield dict(name=effect, seed=seed, time=time, original=full['miou17'],
                           omit_scene_min=scene.min(), omit_scene_max=scene.max(),
                           omit_scene_positive=int((scene > 0).sum()),
                           joint_min=cells.min(), joint_max=cells.max(),
                           joint_positive=int((cells > 0).sum()), joint_total=cells.size,
                           min_scene=loo[idx]['subset'][8:], min_class=audit.LABELS[cls])


def tables(bank):
    out = dict(scores=[], effects=[])
    for group, ids in audit.groups():
        cm = {key: values[:, ids].sum(1) for key, values in bank.items()}
        vals = {}
        for name, matrix in cm.items():
            fields, vals[name] = measurements(matrix)
        effects = contrasts(vals)
        out['scores'].extend(rows(vals, fields, group))
        out['effects'].extend(rows(effects, fields, group))
        if group == 'all':
            out['contributions'] = list(contributions(cm, effects))
    out['stability'] = list(stability(out['effects']))
    return out


def run(root, destination, controls_only):
    bank, origins, errors = load(root, controls_only)
    info = dict(arms=list(bank), signs=WEIGHTS, checked_fields=len(errors),
                max_abs_error=float(max(errors)), matrices=2*len(audit.IDS)*len(bank))
    print(info)
    if controls_only:
        print('Reference check only', measurements(bank['reflect'].sum(1))[1].mean(0)[:, 0])
        return
    out = tables(bank)
    out['origins'] = origins
    destination.mkdir(exist_ok=False, parents=True)
    for key, data in out.items():
        audit.save(destination/(key+'.csv'), data)
    info['sha256'] = {p.name: digest(p) for p in (Path(__file__), Path(audit.__file__), Path(decomp.__file__),
                                                *sorted(destination.glob('*.csv')))}
    (destination/'checks.json').write_text(json.dumps(info, indent=2, allow_nan=False)+'\n')
    for row in out['effects']:
        if row['subset'] == 'all' and row['seed'] == 'mean' and row['time'] in ('current', 'future', '2s'):
            print(row['name'], row['time'], round(row['miou17'], 5))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('experiment_reports'))
    parser.add_argument('--out', type=Path, default=Path('experiment_reports/v166_cross'))
    parser.add_argument('--controls-only', action='store_true', help='Check v150/reflect without writing files')
    args = parser.parse_args()
    run(args.root, args.out, args.controls_only)
