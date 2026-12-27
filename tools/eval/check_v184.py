"""Audit pooled probes, held driving logs and the two observed training snapshots.

No model, SegFormer, or frame in the development split is loaded here.
Published v170 reference counts are read only to contextualize fitting.
"""
from argparse import ArgumentParser
from collections import defaultdict
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import check_v161 as audit


ROOT = Path('experiment_reports/v184')
CACHE = Path('work_dirs/v184_probe')
REFERENCE = Path('experiment_reports/v170_reference')
MODES = ('before', 'reflect')
TEACHERS = ('student', 'row', 'half_row', 'neighbor', 'h8', 'v8', 'mean', 'compatible')
TAB = ('class_hit', 'class_prob', 'depth_hit', 'depth_1bin', 'depth_mae_m')


def digest(path):
    h = sha256()
    with path.open('rb') as file:
        for chunk in iter(lambda: file.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def data(path):
    with (gzip.open(path, 'rt') if path.suffix == '.gz' else path.open()) as stream:
        yield from csv.DictReader(stream)


def fits(root, mode, smoke):
    folder = root/mode
    info = json.loads((folder/'manifest.json').read_text())
    assert info['cache']['mode'] == mode and info['cache']['smoke'] == smoke
    if not info['training_only'] or info['inference'] or info['threads'] != 1:
        raise ValueError('Invalid source protocol')
    for name, identity in info['outputs'].items():
        if digest(folder/name) != identity:
            raise ValueError('Altered score report')
    logs = info['drive_logs']
    for scene, held in info['fits'].items():
        if (set(held['scene']) != set(logs)-{scene} or
                set(held['log']) != {s for s in logs if logs[s] != logs[scene]}):
            raise ValueError('Unexpected leave-out fit')
    return info


def anchor_risk(cache, info, seed):
    """Weight every valid quadrant equally to match v170, including dropped depths."""
    rows = []
    for file, identity in info['cache']['outputs'].items():
        path = cache/file
        if digest(path) != identity:
            raise ValueError('Changed feature cache')
        with np.load(path, allow_pickle=False) as z:
            cls, dep = z['hc'], z['hd']
            t, p, q = np.where(cls >= 0)
            truth = cls[t, p, q]
            d = dep[t, p, q].astype(np.int32)
            anchor = z['anchor'][:, seed]
            label = anchor.argmax(2)[t, p]
            prob = anchor[t, p, truth].astype(np.float64)
            pred = (88.*z['profile'][t, seed, p, -1]).round().astype(np.int32)
            delta = np.abs(pred-d)
            rows.append([len(t), (label == truth).sum(), prob.sum(), (delta == 0).sum(),
                         (delta <= 1).sum(), .5*delta.sum()])
    n, *parts = np.sum(rows, 0)
    if n != sum(v['hits'] for v in info['cache']['frames']):
        raise ValueError('Different projected labels')
    return int(n), np.array(parts)*[100., 100., 100., 100., 1.]/n


def contextualize(found):
    """Compare aggregate changes, never refit a probe or select hyperparameters."""
    ref = json.loads((REFERENCE/'manifest.json').read_text())
    if digest(REFERENCE/'hits.csv') != ref['outputs']['hits.csv']:
        raise ValueError('Unexpected archived development aggregate')
    hold = {(r['mode'], int(r['seed'])): r for r in data(REFERENCE/'hits.csv')
            if r['seed'] != 'mean' and r['scope'] == 'all' and r['scene'] == 'all'
            and r['label'] == 'all' and r['support'] == 'all'}
    for seed in (0, 1):
        train = [found[mode, seed] for mode in MODES]
        prior = [hold[mode, seed] for mode in MODES]
        if train[0][0] != train[1][0] or prior[0]['n'] != prior[1]['n']:
            raise ValueError('Training or published development support differs')
        values = np.array([r[1] for r in train])
        published = np.array([[float(r[k]) for k in TAB] for r in prior])
        for j, name in enumerate(TAB):
            a, b = values[:, j]
            c, d = published[:, j]
            yield dict(seed=seed, metric=name, train_n=train[0][0], development_n=prior[0]['n'],
                       train_before=a, train_reflect=b, train_change=b-a,
                       reference_before=c, reference_reflect=d, reference_change=d-c,
                       difference_of_changes=(b-a)-(d-c))


def check_parts(folder):
    units = {}
    for r in data(folder/'held.csv.gz'):
        if r['task'] in ('class17', 'group9') and r['group'] == 'all':
            key = tuple(r[k] for k in ('protocol', 'scene', 'seed', 'arm', 'task'))
            units[key] = float(r['brier'])
    parts = defaultdict(float)
    for r in data(folder/'class_parts.csv.gz'):
        key = tuple(r[k] for k in ('protocol', 'scene', 'seed', 'arm', 'task'))
        parts[key] += float(r['brier'])
    if set(units) != set(parts) or max(abs(v-parts[k]) for k, v in units.items()) > 1.e-8:
        raise ValueError('Per-class terms do not sum to the total Brier')
    return len(units)


def stability(folder, drives, mode):
    """Within each held log, weight observations first and average both seeds last."""
    book = defaultdict(lambda: np.zeros(3, np.float64))
    for row in data(folder/'held.csv.gz'):
        if (row['protocol'] != 'log' or row['scene'] == 'all' or row['seed'] == 'mean'
                or row['arm'] not in (*TEACHERS, 'aligned')):
            continue
        n = float(row['n'])
        for log in ('all', drives[row['scene']]):
            key = row['task'], row['group'], log, row['arm'], int(row['seed'])
            book[key] += n*np.array([1., float(row['brier']), float(row['accuracy'])])
    published = {(r['task'], r['group'], r['baseline']): r for r in data(folder/'paired.csv')
                 if r['protocol'] == 'log' and r['addition'] == 'aligned'}
    for task, group in sorted({key[:2] for key in book}):
        for before in TEACHERS:
            changes = []
            for drive in ('all', *sorted(set(drives.values()))):
                ab = np.array([[book[task, group, drive, k, z] for z in (0, 1)]
                               for k in (before, 'aligned')])
                denom = ab[0, :, 0]
                if not np.array_equal(denom, ab[1, :, 0]):
                    raise ValueError('Different teacher support')
                if (denom <= 0).any():
                    continue
                score = ab[:, :, 1:]/denom[None, :, None]
                delta = score[0]-score[1]
                lower, acc = delta.mean(0)
                if drive == 'all' and (task, group, before) in published:
                    record = published[task, group, before]
                    np.testing.assert_allclose(
                        [denom.mean(), lower, -acc],
                        [float(record[k]) for k in ('n', 'lower', 'accuracy_change')], atol=1.e-9, rtol=0.)
                changes.append(dict(mode=mode, task=task, group=group, baseline=before,
                                    holdout=drive, n=denom.mean(), lower=lower, seed0=delta[0, 0],
                                    seed1=delta[1, 0], accuracy_change=-acc))
            if not changes:
                continue
            if changes[0]['holdout'] != 'all':
                raise ValueError('Missing combined support')
            logs = [v['lower'] for v in changes[1:]]
            out = dict(logs=len(logs), positive=sum(v > 0 for v in logs),
                       equal_log_mean=float(np.mean(logs)) if logs else None,
                       worst=min(logs) if logs else None, best=max(logs) if logs else None)
            for r in changes:
                yield dict(**r, **out)


def run(args):
    if args.smoke and args.root == ROOT:
        raise ValueError('Use separate smoke output')
    info = {mode: fits(args.root, mode, args.smoke) for mode in MODES}
    for key in ('files', 'drive_logs', 'fits', 'teacher_sha', 'methods'):
        if info['before'][key] != info['reflect'][key]:
            raise ValueError('Different protocol across snapshots '+key)
    if (info['before']['cache']['frames'] != info['reflect']['cache']['frames'] or
            info['before']['outputs']['instances.csv'] != info['reflect']['outputs']['instances.csv']):
        raise ValueError('Different projected observations between checkpoints')
    class_counts = {mode: check_parts(args.root/mode) for mode in MODES}
    found = {(mode, seed): anchor_risk(args.cache/mode, meta, seed)
             for mode, meta in info.items() for seed in (0, 1)}
    rows = list(contextualize(found))
    changes = [r for mode in MODES
               for r in stability(args.root/mode, info[mode]['drive_logs'], mode)]
    print(class_counts, len(changes), 'log comparisons')
    if args.smoke:
        return
    out = args.root/'checks'
    out.mkdir(exist_ok=False)
    audit.save(out/'fit_gap.csv', rows)
    audit.save(out/'drive_rows.csv', [r for r in changes if r['group'] in ('all', 'same_vehicle')])
    audit.save(out/'stability.csv', [r for r in changes if r['holdout'] == 'all'])
    manifest = dict(scorer=digest(Path(__file__)), upstream=digest(REFERENCE/'manifest.json'),
                    manifests={m: digest(args.root/m/'manifest.json') for m in MODES},
                    class_sums_checked=class_counts, log_contrasts=len(changes),
                    outputs={s.name: digest(s) for s in sorted(out.iterdir())})
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, default=ROOT)
    ap.add_argument('--cache', type=Path, default=CACHE)
    ap.add_argument('--smoke', action='store_true')
    run(ap.parse_args())
