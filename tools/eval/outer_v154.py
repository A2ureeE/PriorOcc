"""Recompute the entire v147 held-out panel from integer counts and raw GT.

The scoring implementation has no dependency on the original reporter, fold
mapper, or training code. Analyze the two seeds as matched replications.
"""
from argparse import ArgumentParser
from collections import Counter
import csv
import itertools
import json
import os
from pathlib import Path
import resource
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import sources_v154 as src

ARMS = ('before', 'locked', 'open')
PAIRS = (('open', 'locked'), ('open', 'before'), ('locked', 'before'))
SEEDS = (0, 1)
HEAD_GROUPS = (0, 0, 2, 1, 1, 1, 2, 2, 0, 1, 1, 0, 0, 0, 0, 0, 0, 3)
OFFICIAL = ('miou', 'geo', 'ped', 'ped_recall', 'ped_precision', 'car', 'truck', 'dynamic', 'no_truck')
TAG = ('3d', '4d', '2s')
GROUPS = dict(miou=tuple(range(17)), no_truck=tuple(c for c in range(17) if c != 10),
              dynamic=(2, 3, 4, 5, 6, 7, 9, 10), small4=(2, 6, 7, 8),
              no_ground_or_large=(0, 1, 2, 5, 6, 7, 8, 9, 15, 16),
              no_ground=(*range(11), 15, 16), objects=tuple(range(11)), ground=(11, 12, 13, 14))
LOG_FILES = (Path(__file__).with_name('outer_camera_v147.py'),
             Path(__file__).with_name('train_camera_mini.py'), Path(__file__).with_name('rgb_archive.py'),
             Path('projects/mmdet3d_plugin/models/model_utils/priorocc_camera_core.py'),
             Path(__file__).with_name('eval_real_nuscenes_v7.py'),
             src.ROOT/'v131_inputs.json', src.BASE/'student_backbone.npz')


def signature(value):
    array = value.detach().numpy() if torch.is_tensor(value) else np.asarray(value)
    src.check(np.isfinite(array).all(), 'Invalid state')
    return array.shape, array.dtype.str, src.digest(array)


def tensor_signatures(path):
    values = src.load(path)
    keys = {k: signature(x) for k, x in values.items()}
    bn = {k: int(x) for k, x in values.items() if k.endswith('.num_batches_tracked')}
    return keys, bn


def expected_state(origin, encoder, weights):
    spatial, stats = tensor_signatures(origin/'student.pth')
    state = dict(encoder)
    state['weights'] = signature(weights)
    state.update({'spatial.'+k: v for k, v in spatial.items()})
    head = src.read(origin/'routes.json')
    for name, prefix in (('semantic', 'head.'), ('occupancy', 'head.occupancy.')):
        for k in ('routes', 'bias', 'direction', 'agreement'):
            value = head[name].get(k, np.zeros((5, 2, 4)))
            state[prefix+k] = signature(np.array(value, np.float32))
        state[prefix+'groups'] = signature(np.array(HEAD_GROUPS, np.int64))
    return state, stats


def verify_student(path, meta, arm, baseline, n, seed, fold):
    """One memory-mapped student at a time, with signatures for its parents."""
    initial, parents = baseline
    check, training = src.check, meta['training']
    check(meta['sha256'] == src.sha(path), 'Student digest '+path.name)
    local = src.read(path.with_suffix('.json'))
    check({k: meta[k] for k in ('identity', 'training', 'sha256')} == local, 'Replay metadata')
    values, counters = tensor_signatures(path)
    check(set(initial) == set(values), 'Inconsistent architecture')
    change = {k for k in initial if initial[k] != values[k]}
    check('weights' not in change, 'Wrong class weights')
    check(not any(k.startswith('encoder.') and k.endswith(('running_mean', 'running_var',
          'num_batches_tracked')) for k in change), 'Encoder running statistics changed')
    count = lambda prefix: sum(k.startswith(prefix+'.') for k in change)
    check((count('encoder') > 0) == (arm == 'open'), 'Encoder state')
    b = (n+3)//4
    epochs = 0 if arm == 'before' else 3
    check(len(training) == epochs and bool(change) == bool(epochs), 'Unexpected fit')
    for j, rec in enumerate(training):
        check(rec['epoch'] == j+1 and rec['actual_samples'] == n and rec['batches'] == b,
              'Wrong update budget')
        check(('loss_foreground' not in rec) and ((rec['first_norms'][0] > 0) == (arm == 'open'))
              and np.isfinite(rec['loss']), 'Unexpected teacher or encoder gradient')
    updates = epochs*b
    check(len(parents) > 0 and all(counters['spatial.'+k] == v+updates for k, v in parents.items()),
          'Spatial BN counters disagree with logged steps')
    return dict(fold=fold, seed=seed, mode=arm, variant=path.stem, sha256=meta['sha256'],
                archive=meta['counts'], updates=updates, windows=n*epochs,
                temporal_draws=n*epochs*5*4096, changed_encoder=count('encoder'),
                changed_spatial=count('spatial'), changed_head=count('head'),
                spatial_bn_layers=len(parents), seconds=sum(r['seconds'] for r in training),
                peak_mib=max([r['peak_mib'] for r in training] or [0]))


def verify_index(rows, cm, expected, hist):
    src.check(rows.dtype.kind in 'iu' and np.array_equal(rows, expected), 'Wrong frame or horizon')
    src.check(cm.dtype.kind in 'iu' and cm.shape == (len(expected), 18, 18) and cm.min() >= 0,
              'Invalid confusion tensor')
    src.check(np.array_equal(cm.sum(-1), hist[expected[:, 1]]), 'Raw target histogram mismatch')


def scores(cm):
    """Input [..., 18, 18]. Ignore free only in macro averages."""
    gt = cm.sum(-1)
    pred = cm.sum(-2)
    hit = cm.diagonal(axis1=-2, axis2=-1)
    union = gt+pred-hit
    iou = 100.*hit/np.maximum(1, union)
    occupied = cm[..., :17, :17].sum((-2, -1))
    occupied_union = gt.sum(-1)-hit[..., 17]
    scalar = dict(geo=100.*occupied/np.maximum(1, occupied_union), ped=iou[..., 7],
                  ped_recall=100.*hit[..., 7]/np.maximum(1, gt[..., 7]),
                  ped_precision=100.*hit[..., 7]/np.maximum(1, pred[..., 7]),
                  car=iou[..., 4], truck=iou[..., 10])
    scalar.update({k: iou[..., list(group)].mean(-1) for k, group in GROUPS.items()})
    return scalar, iou[..., :17]


def endpoints(values):
    """Input shape [seed, step, ...]. Equal means across the four forecasts."""
    return np.stack((values[:, 0], values[:, 1:].mean(1), values[:, 4]), axis=1)


def subsets():
    yield 'all', tuple(range(6))
    for k, pair in src.PAIRS.items():
        yield k, tuple(src.SIX.index(s) for s in pair)
    for j, name in enumerate(src.SIX):
        yield name, (j,)
    for k, pair in src.PAIRS.items():
        yield 'without_'+k, tuple(i for i, s in enumerate(src.SIX) if s not in pair)
    for j, name in enumerate(src.SIX):
        yield 'without_'+name, tuple(i for i in range(6) if i != j)


def seeds(x):
    return (('mean', x.mean(0)), ('0', x[0]), ('1', x[1]))


def stats_for(bank, keep):
    result, labels = {}, {}
    for arm, arrays in bank.items():
        metrics, iou = scores(arrays[:, keep].sum(1))
        labels[arm] = endpoints(iou)
        for k, step_values in metrics.items():
            for j, end in enumerate(TAG):
                result[arm, f'{k}_{end}'] = endpoints(step_values)[:, j]
            if k == 'miou':
                for step in range(1, 5):
                    result[arm, f'miou_f{step}'] = step_values[:, step]
    return result, labels


def report_rows(bank):
    summary, contrasts, categories = [], [], []
    for subset, keep in subsets():
        stats, labels = stats_for(bank, keep)
        keys = [key for arm, key in stats if arm == 'before']
        for arm in ARMS:
            data = np.stack([stats[arm, k] for k in keys], -1)
            for seed, values in seeds(data):
                summary.append(dict(subset=subset, seed=seed, mode=arm, **dict(zip(keys, values))))
        for a, b in PAIRS:
            data = np.stack([stats[a, k]-stats[b, k] for k in keys], -1)
            d = labels[a]-labels[b]
            rank = np.argsort(-d.mean(0), axis=-1, kind='stable')
            adversarial = np.take_along_axis(d, rank[None], axis=-1)[..., 3:].mean(-1)
            for (seed, values), (_, dropped) in zip(seeds(data), seeds(adversarial)):
                contrasts.append(dict(subset=subset, seed=seed, comparison=a+'-'+b,
                                      **dict(zip(keys, values)),
                                      **{'without_top3_'+end: dropped[i] for i, end in enumerate(TAG)},
                                      excluded='|'.join(','.join(map(str, row[:3])) for row in rank)))
            if a == 'open' and b == 'locked':
                for seed, values in seeds(d):
                    for c in range(17):
                        categories.append(dict(subset=subset, seed=seed, class_id=c, name=src.LABELS[c],
                                               **{tag: values[j, c] for j, tag in enumerate(TAG)}))
    return summary, contrasts, categories


def validate_official(root, recomputed):
    refs = {(r['mode'], r['subset'], r['seed']): r for r in recomputed if not r['subset'].startswith('without_')}
    seen, gaps = set(), []
    for csv_name in ('summary.csv', 'by_seed.csv'):
        with (root/csv_name).open() as f:
            for r in csv.DictReader(f):
                key = r['mode'], r['subset'], r.get('seed', 'mean')
                src.check(key not in seen and key in refs, 'Repeated or invalid aggregate')
                seen.add(key)
                for metric, end in itertools.product(OFFICIAL, TAG):
                    field = metric+'_'+end
                    gaps.append(abs(float(r[field])-refs[key][field]))
    src.check(seen == set(refs) and np.isfinite(gaps).all(), 'Incomplete official table')
    return dict(rows=len(seen), fields=len(gaps), max_abs_error=float(max(gaps)),
                mismatches=int((np.asarray(gaps) > 1.e-8).sum()))


def swaps(bank):
    """Whole held-pair swaps only. The training sets of the three fits overlap."""
    result = []
    for a, b in PAIRS:
        deltas = []
        for flip in itertools.product((0, 1), repeat=3):
            flags = {s: v for v, pair in zip(flip, src.PAIRS.values()) for s in pair}
            mask = np.array([flags[s] for s in src.SIX])[None, :, None, None, None]
            x = np.where(mask, bank[b], bank[a]).sum(1)
            y = np.where(mask, bank[a], bank[b]).sum(1)
            d = endpoints(scores(x)[0]['miou']-scores(y)[0]['miou']).mean(0)
            deltas.append(d)
            result.append(dict(comparison=a+'-'+b, swapped=''.join(map(str, flip)),
                               **dict(zip(TAG, d))))
        ge = (np.asarray(deltas) >= deltas[0]-1.e-12).sum(0)
        for r in result[-8:]:
            r.update({'ge_'+tag: n for tag, n in zip(TAG, ge)})
    return result


def verify_identity(identity, expected):
    src.check(all(identity[k] == v for k, v in expected.items()), 'Fold, source or parameter mismatch')
    train, held = set(identity['train_frames']), set(identity['held'])
    src.check(not (train & held) and all(set(range(i-2, i+5)) <= train for i in identity['anchors']),
              'Held-out history or targets in training')


def read_held(folder, path, expected, hist, grid, baseline, binding):
    record = src.read(folder/(path.stem+'.json'))
    verify_identity(record['identity'], expected)
    src.check(record['identity']['code'] == binding, 'Source signature changes between arms')
    outfile = folder/(path.stem+'.npz')
    src.check(record['counts'] == src.sha(outfile), 'Mismatched count checksum')
    with np.load(outfile, allow_pickle=False) as d:
        src.check(set(d.files) == {'index', 'counts'}, 'Unexpected score file')
        rows, cm = d['index'], d['counts']
    verify_index(rows, cm, grid, hist)
    check = verify_student(path, record, expected['mode'], baseline, len(expected['anchors']),
                           expected['seed'], expected['fold'])
    return cm, check


def compare_old(fold, seed, parent, grid, cm):
    new = cm[grid[:, 2] == 1]
    with np.load(parent/'counts.npz', allow_pickle=False) as data:
        old = data['hist'][:, 0]
    with (parent/'frames.csv').open() as f:
        old_index = [[int(r['anchor']), int(r['target'])] for r in csv.DictReader(f)]
    src.check(np.array_equal(old_index, grid[grid[:, 2] == 1, :2]) and
              np.array_equal(old.sum(-1), new.sum(-1)), 'Unmatched 0.5s sources')
    difference = np.abs(old-new).sum((1, 2))
    old_score = float(scores(old.sum(0))[0]['miou'])
    new_score = float(scores(new.sum(0))[0]['miou'])
    return dict(fold=fold, seed=seed, rows=len(old), visible=int(new.sum()),
                changed_rows=int((difference != 0).sum()), lower_bound=int(difference.sum()//2),
                v130=old_score, v147=new_score, delta=new_score-old_score)


def load_bank(root, work, source):
    names, tokens, anchors = src.chronology(src.RAW)
    hist, checks = src.target_bank(src.RAW, names, tokens)
    with (source/'origins.csv').open() as f:
        origins = {(r['fold'], int(r['seed'])): r for r in csv.DictReader(f)}
    with (source/'frames.csv').open() as f:
        manifest = list(csv.DictReader(f))
    src.check(len(manifest) == 242*3, 'Wrong preflight evidence')
    for r in manifest:
        i = int(r['frame'])
        src.check((r['token'], r['label_sha'], r['mask_sha']) == (tokens[i], *checks[i]),
                  'Raw inputs changed after source audit')
    with np.load(src.BASE/'student_backbone.npz', allow_pickle=False) as data:
        encoder = {'encoder.'+k: signature(data[k]) for k in data if k not in ('depth_w', 'depth_b')}
    binding = src.read(root/'A_0_before.json')['identity']['code']
    live = {file.name: src.sha(file) for file in LOG_FILES}
    src.check(set(live) == set(binding) and all(live[k] == binding[k] for k in (
              'v131_inputs.json', 'student_backbone.npz')), 'Archive or encoder changed')
    verified = [dict(name=k, recorded=v, now=live[k], match=live[k] == v) for k, v in binding.items()]
    bank = {arm: np.zeros((2, 6, 5, 18, 18), np.int64) for arm in ARMS}
    students, ledger, coverage, drift = [], [], [], []
    for fold in src.PAIRS:
        train, windows, held, test = src.partition(names, anchors, fold)
        idx = src.expected_index(held, test)
        weight = src.occupied_weights(hist[train])
        scene_index = np.array([src.SIX.index(names[a]) for a, _, _ in idx])
        for a, t, k in idx:
            coverage.append((a, t, k))
            ledger.append(dict(fold=fold, scene=names[a], anchor=a, target=t, step=k,
                               visible=hist[t].sum(), **dict(zip(src.LABELS, hist[t]))))
        for z in SEEDS:
            parent = src.ROOT/f'v130_spatial_{fold}_{z}'
            src.check(origins[fold, z]['spatial'] == src.sha(parent/'student.pth') and
                      origins[fold, z]['routes'] == src.sha(parent/'routes.json'), 'Parent changed')
            initial = expected_state(parent, encoder, weight)
            for arm in ARMS:
                expected = dict(fold=fold, mode=arm, seed=z, train_frames=train, anchors=windows,
                                training=sorted({names[i] for i in train}), held=held,
                                spatial=origins[fold, z]['spatial'], routes=origins[fold, z]['routes'],
                                teacher_during_finetune=False, weights=weight.tolist(),
                                initial_student='Real_v109_both', variant='Real_v96_both',
                                batch=4, samples=4096)
                path = work/f'{fold}_{z}_{arm}.pt'
                cm, rec = read_held(root, path, expected, hist, idx, initial, binding)
                np.add.at(bank[arm][z], (scene_index, idx[:, 2]), cm)
                students.append(rec)
                if arm == 'before':
                    drift.append(compare_old(fold, z, parent, idx, cm))
    src.check(len(set(coverage)) == len(coverage) == 1066, 'Duplicate or missing held sample')
    src.check(Counter(k for _, _, k in coverage) == {0: 242, 1: 206, 2: 206, 3: 206, 4: 206},
              'Unequal horizon count')
    return bank, students, ledger, verified, drift


def run(out, root, work, source):
    src.check(os.getenv('CUDA_VISIBLE_DEVICES') == '-1', 'Use CPU only')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    bank, students, ledger, verified, drift = load_bank(root, work, source)
    summary, contrasts, categories = report_rows(bank)
    check = validate_official(root, summary)
    support = np.asarray([bank['before'][0].sum((0, 2, 3))]).ravel().tolist()
    result = dict(official=check, unique_indices=len(ledger), all_matrices=len(ledger)*6,
                  visible_by_step=support, visible=sum(support), num_students=len(students),
                  peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    out.mkdir(parents=True, exist_ok=False)
    for name, rows in [('students', students), ('ledger', ledger), ('sources', verified),
                       ('baseline_drift', drift), ('scores', summary), ('contrasts', contrasts),
                       ('class_effects', categories), ('fold_swaps', swaps(bank))]:
        src.save(out/(name+'.csv'), rows)
    (out/'checks.json').write_text(json.dumps(result, indent=2)+'\n')
    print(result)
    src.check(not check['mismatches'], 'Published numbers disagree with independent count totals')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=src.ROOT/'v154_outer')
    parser.add_argument('--root', type=Path, default=src.ROOT/'v147')
    parser.add_argument('--work', type=Path, default=src.BASE/'v147_finetune')
    parser.add_argument('--source', type=Path, default=src.ROOT/'v154_sources')
    args = parser.parse_args()
    run(args.out, args.root, args.work, args.source)
