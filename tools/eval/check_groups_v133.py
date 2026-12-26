"""Cross-check all v13.3 runs without opening teacher or voxel targets."""
import argparse
import csv
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import rank_groups_v133 as r

a, v, t = r.a, r.v, r.t
REPORTS = Path('experiment_reports')


def records(path):
    with path.open(newline='') as stream:
        yield from csv.DictReader(stream)


def key(row):
    return row['seed'], row['arm'], row['scene'], row['group']


def close(left, right):
    if left == right == '':
        return
    if not left or not right or not abs(float(left)-float(right)) <= 1.e-8:
        raise ValueError(f'Score discrepancy between {left!r} and {right!r}')


def compare_scores(old, current, shared_ap_only):
    compared = 0
    for row in records(old):
        if key(row) not in current:
            continue
        candidate = current[key(row)]
        for field in candidate.keys()-{'seed', 'arm', 'scene', 'group'}:
            if field == 'ap' and shared_ap_only and t.NAMES.index(row['group']) not in v.SHARED:
                continue
            close(row[field], candidate[field])
        compared += 1
    return compared


def bounds(visible, proxy, missing, tag):
    """Per-class outer bounds under arbitrary unknown true fractions in [0, 1]."""
    add, remove = float(missing[tag+'_added']), float(missing[tag+'_removed'])
    limits = dict(unknown_added=add, unknown_removed=remove)
    for field in ('tp', 'fp'):
        label = tag+'_'+field
        difference = sum(float(new[label])-float(base[label]) for base, new in (visible, *proxy))
        limits.update({field+'_known_delta': difference, field+'_lower': difference-remove,
                       field+'_upper': difference+add})
    return limits


def all_bounds(audit):
    rows = {(q['seed'], q['arm'], q['stratum']): q for q in records(audit/'strata.csv')
            if q['scene'] == 'all'}
    for seed, arm, name in rows:
        if name != 'visible':
            continue
        def paired(tag):
            return rows[seed, 'coarse', tag], rows[seed, arm, tag]
        for gap, extra in [('unprojected', ()), ('unresolved', (paired('dense_proxy'),))]:
            for tag in (*a.FOCUS, 'dynamic'):
                limits = bounds(paired('visible'), extra, rows[seed, arm, gap], tag)
                yield dict(report=audit.name, seed=seed, arm=arm, group=tag, unknown=gap, **limits)


def overview(rows):
    """Pooled six-scene metrics, with each seed paired to its own coarse model."""
    index = {(int(q['seed']), q['arm']): q for q in rows if q['scene'] == 'all'}
    fields = [k for k in index[0, 'coarse'] if k not in ('arm', 'seed', 'scene')]
    for arm in sorted({key[1] for key in index}):
        for start, end in ((0, 4), (4, 6), (0, 6)):
            seeds = range(start, end)
            for field in fields:
                values = [index[s, arm][field] for s in seeds]
                if all(x == '' for x in values):
                    continue
                current = np.array(values, dtype=np.float64)
                base = np.array([index[s, 'coarse'][field] for s in seeds], dtype=np.float64)
                delta = current-base
                yield dict(arm=arm, seeds=f'{start}..{end-1}', metric=field, mean=current.mean(),
                           coarse_delta=delta.mean(), min_delta=delta.min(), max_delta=delta.max(),
                           higher=(delta > 1.e-12).sum(), lower=(delta < -1.e-12).sum())


def check_run(folder):
    meta = json.loads((folder/'manifest.json').read_text())
    for name, sha in meta['outputs'].items():
        if t.digest(folder/name) != sha:
            raise ValueError('Changed output '+str(folder/name))
    return meta


def refit(first, second):
    old, repeat = check_run(first), check_run(second)
    if (repeat['seeds'] != [0] or any(old[k] != repeat[k] for k in ('arms', 'targets', 'folds', 'epochs'))):
        raise ValueError('Different settings in the seed-0 refit')
    verified = 0
    for scene in old['folds']:
        name = f'{scene}_0.npz'
        with np.load(first/name, allow_pickle=False) as b, np.load(second/name, allow_pickle=False) as c:
            for arm in old['arms']:
                run = f'{scene}_0_{arm}'
                if (not np.array_equal(b[arm], c[arm]) or any(old['runs'][run][k] != repeat['runs'][run][k]
                        for k in ('curve', 'prediction_sha256'))):
                    raise ValueError('Changed refit '+run)
                verified += 1
    return verified


def blocked(*args, **kwargs):
    raise AssertionError('Teacher or projection data accessed during RGB replay')


def check(prefix):
    def path(name):
        return REPORTS/(prefix+'_'+name)
    v.setup()
    batches, rows, quick = [], {}, 0
    for tag in ('', 'confirm_'):
        head = path(tag+'heads')
        pairs = path('confirm_pairs' if tag else 'pairs_heads')
        audit = path(tag+'audit')
        meta = check_run(head)
        check_run(pairs)
        saved = check_run(audit)
        if (t.digest(head/'manifest.json') != saved['train_sha256'] or
                t.digest(pairs/'manifest.json') != saved['pairs_sha256']):
            raise ValueError('Audit used different models')
        _, _, frames, weights = a.inputs(head, meta, pairs)
        hashes = a.replay(meta, frames, weights)
        del frames, weights
        if hashes != saved['prediction_sha256']:
            raise ValueError('RGB-only replay failed')
        rows.update({key(row): row for row in records(audit/'scores.csv')})
        for root in (head, pairs):
            for row in records(root/'training.csv'):
                for stem, name in (('bus', 'bus'), ('ped', 'pedestrian')):
                    entry = rows[row['seed'], row['arm'], row['scene'], name]
                    for field in ('tp', 'fp'):
                        close(row[stem+'_'+field], entry[field])
                if row['ped_iou']:
                    close(row['ped_iou'], entry['iou'])
                quick += 1
        batches.append(len(hashes))
    print('Checked original and additional RGB predictions', batches, flush=True)
    old = sum(compare_scores(REPORTS/name/'scores.csv', rows, True)
              for name in ('v122_extended', 'v122_replicate'))
    rank = check_run(path('rank'))
    rank_rows = compare_scores(path('rank')/'scores.csv', rows, False)
    *_, ranked = r.load_inputs([path('heads'), path('confirm_heads')], [path('audit'), path('confirm_audit')])
    if ranked != rank['prediction_sha256']:
        raise ValueError('Rank replay failed')
    count = refit(path('heads'), path('recheck_heads'))
    if (old, rank_rows, quick, count) != (2380, 714, 720, 78):
        raise ValueError(f'Incomplete score checks {(old, rank_rows, quick, count)}')
    names = ('heads', 'pairs_heads', 'audit', 'confirm_heads', 'confirm_pairs', 'confirm_audit',
             'rank', 'recheck_heads')
    limits = REPORTS/(prefix+'_bounds.csv')
    summary = REPORTS/(prefix+'_overview.csv')
    runs = [path(k) for k in ('audit', 'confirm_audit', 'rank')]
    a.write(limits, (row for root in runs for row in all_bounds(root)))
    a.write(summary, overview(row for root in runs for row in records(root/'summary.csv')))
    result = dict(replayed_predictions=batches, replayed_rank_predictions_including_coarse=len(ranked),
                  disabled_inputs=['SegFormer cache', 'frustum', 'first-hit labels', 'surface targets'],
                  training_rows_checked=quick, v122_class_rows_checked=old, coarse_rank_rows_checked=rank_rows,
                  exact_seed0_refits_including_curves_and_weights=count, tolerance=1.e-8,
                  manifest_sha256={name: t.digest(path(name)/'manifest.json') for name in names},
                  script_sha256=t.digest(__file__), bounds_sha256=t.digest(limits),
                  overview_sha256=t.digest(summary))
    with (REPORTS/(prefix+'_verification.json')).open('x') as f:
        f.write(json.dumps(result, indent=2)+'\n')
    print(quick, 'training rows,', old, 'v12.2 rows,', rank_rows, 'coarse rows,', count, 'exact refits')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prefix', default='v133')
    with patch.object(t.cs, 'load', blocked), patch.object(t.b, 'make_frustum_ego', blocked), \
            patch.object(t.b.surface, 'first_hit', blocked), patch.object(t.b.surface, 'surface_targets', blocked):
        check(parser.parse_args().prefix)
