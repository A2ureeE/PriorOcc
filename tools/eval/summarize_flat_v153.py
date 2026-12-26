"""Check archived v15.3 targets and combine within-seed paired contrasts."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import score_flat_v153 as score

probe, fit = score.probe, score.fit
PAIRS = (('joint', 'flat'), ('joint', 'joint_test_flat'), ('flat', 'joint_test_flat'),
         ('flat_test_joint', 'flat'))


def arithmetic(rows):
    first = rows[0]
    return {k: float(np.mean([row[k] for row in rows])) for k in first}


def per_class(counts, idx):
    tp = int(counts[idx, idx])
    gt = int(counts[idx].sum())
    fp = int(counts[:, idx].sum())-tp
    miss = int(counts[idx, 17])
    extra = int(counts[17, idx])
    return dict(gt=gt, tp=tp, fp=fp, miss_as_free=miss, miss_as_other=gt-tp-miss,
                extra_on_free=extra, extra_on_other=fp-extra,
                iou=100.*tp/max(1, gt+fp))


def read(root):
    meta = score.load_json(root/'summary.json')
    for file, checksum in meta['outputs'].items():
        if probe.digest(root/file) != checksum:
            raise ValueError('Output changed after evaluation')
    with (root/'frames.csv').open() as f:
        rows = list(csv.DictReader(f))
    with np.load(root/'counts.npz', allow_pickle=False) as arrays:
        names = tuple(arrays['names'])
        hist = arrays['hist']
    if (names != score.ARMS or meta['cpu_threads'] != 1
            or not np.array_equal(hist[0].sum((1, 2)), [int(r['visible']) for r in rows])):
        raise ValueError('Wrong names, valuation site count or runtime')
    score.compare_original(rows, hist[0], Path(meta['reference']))
    with (root/'metrics.csv').open() as f:
        saved = list(csv.DictReader(f))
    check = list(score.summarize(hist, rows, names))
    if len(check) != len(saved) or any(str(value) != expected[k]
            for actual, expected in zip(check, saved) for k, value in actual.items()):
        raise ValueError('Could not reproduce a stored metric')
    return rows, hist, meta


def aggregate(runs):
    rows = runs[0][0]
    if (any(r[0] != rows for r in runs) or len({r[2]['fold'] for r in runs}) != 1
            or len({r[2]['seed'] for r in runs}) != len(runs)
            or any(not np.array_equal(r[1][0].sum(2), runs[0][1][0].sum(2)) for r in runs)):
        raise ValueError('Need independent seeds with identical support in one fold')
    details, metrics, contrasts = [], [], []
    by_seed = {meta['seed']: hist for _, hist, meta in runs}
    scenes, tiers = [np.array([r[k] for r in rows]) for k in ('scene', 'tier')]
    for scope in ['all', *sorted(set(scenes))]:
        take = scenes == scope if scope != 'all' else np.ones(len(rows), bool)
        per_seed = {}
        for seed, counts in by_seed.items():
            for i, model in enumerate(score.ARMS):
                values = {}
                for tier in score.TIERS:
                    cm = counts[i, take & (tiers == tier)].sum(0)
                    values[tier] = score.scores(cm)
                    if scope == 'all':
                        for idx, name in enumerate(score.CLASSES):
                            details.append(dict(seed=seed, model=model, horizon=tier, category=name,
                                                **per_class(cm, idx)))
                values['future'] = arithmetic([values[k] for k in score.TIERS[2:]])
                per_seed[seed, model] = values
        for tier in (*score.TIERS, 'future'):
            for seed in [*by_seed, 'average']:
                member = list(by_seed) if seed == 'average' else [seed]
                table = {model: arithmetic([per_seed[s, model][tier] for s in member])
                         for model in score.ARMS}
                common = dict(seed=seed, scene=scope, horizon=tier)
                metrics.extend(dict(**common, model=n, **v) for n, v in table.items())
                for left, right in PAIRS:
                    diff = {k: table[left][k]-table[right][k] for k in table[left]}
                    if not np.isclose(diff['miou17'], np.mean([diff[k] for k in score.CLASSES])):
                        raise ValueError('Category differences do not sum to the total')
                    contrasts.append(dict(**common, left=left, right=right, **diff))
    return metrics, contrasts, details


def matched_targets(run):
    """Use exactly the same target frame and its visible sites for all horizons."""
    rows, hist, meta = run
    by_time = {tier: {} for tier in score.TIERS}
    for j, r in enumerate(rows):
        frame = r['scene'], int(r['target'])
        table = by_time[r['tier']]
        if frame in table:
            raise ValueError('Repeated target at a single horizon')
        table[frame] = j
    common = sorted(set.intersection(*[set(table) for table in by_time.values()]))
    if {key[0] for key in common} != {r['scene'] for r in rows}:
        raise ValueError('At least one scene has no common targets')
    indices = np.array([[t[key] for t in by_time.values()] for key in common])
    support = hist[0, indices].sum(-1)
    if not np.array_equal(support, np.broadcast_to(support[:, :1], support.shape)):
        raise ValueError('Changed truth at a shared target frame')
    return [rows[j] for j in indices.ravel()], hist[:, indices.ravel()], meta


def run(inputs, out):
    runs = [read(d) for d in inputs]
    metrics, contrasts, details = aggregate(runs)
    common = [matched_targets(run) for run in runs]
    restricted, additions, _ = aggregate(common)
    out.mkdir(parents=True)
    for k, fields in [('metrics', metrics), ('contrasts', contrasts), ('counts', details),
                      ('matched_targets', restricted), ('matched_contrasts', additions)]:
        probe.write_csv(out/(k+'.csv'), fields)
    files = [Path(__file__), Path(score.__file__), Path(fit.__file__), Path('tests/test_flat_v153.py')]
    files.extend(d/'summary.json' for d in inputs)
    probe.write_json(out/'summary.json', dict(created=fit.now(), argv=sys.argv,
                     fold=runs[0][2]['fold'], seeds=[m['seed'] for _, _, m in runs],
                     matched_target_ids=[int(r['target']) for r in common[0][0] if r['tier']=='current'],
                     sha256={str(p): probe.digest(p) for p in files},
                     outputs={p.name: probe.digest(p) for p in sorted(out.iterdir())}))
    for row in contrasts:
        if (row['seed'] == 'average' and row['scene'] == 'all'
                and row['horizon'] in ('raw_half', 'current', 'future')):
            print(row['horizon'], row['left'], 'minus', row['right'], round(row['miou17'], 4))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs', type=Path, nargs='+')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    run(args.inputs, args.out)
