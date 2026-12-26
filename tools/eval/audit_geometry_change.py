"""Exact change in binary occupancy IoU from matched development counts.

Pass run/method paths, e.g. experiment_reports/v90_early/fixed_flux.
All deltas are candidate minus base. Counts are marginal differences, not
observed transitions at corresponding voxels. No models or datasets are read.
"""
import argparse
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval.decompose_priorocc_iou import NAMES
from tools.eval.report_priorocc_joint import bench, check_seeds, score_folder, write


def split(base, candidate):
    """Average the two orders of replacing FN and FP in (G - FN)/(G + FP).

    G is the fixed occupied GT count. Every non-free/non-free cell is a
    geometry TP, even when the semantic class is wrong. The two effects sum
    exactly to the IoU change, in percentage points, and reverse on swapping.
    """
    a, b = np.asarray(base), np.asarray(candidate)
    if any(m.shape != (18, 18) or m.dtype.kind not in 'iu' or np.any(m < 0) for m in (a, b)):
        raise ValueError('Expected two nonnegative integer 18x18 confusion matrices')
    a, b = a.astype(np.int64), b.astype(np.int64)
    if not np.array_equal(a.sum(1), b.sum(1)):
        raise ValueError('Visible ground truth differs')
    gt = a[:17].sum(1)
    fn0, fn1 = a[:17, 17], b[:17, 17]
    fp0, fp1 = a[17, :17], b[17, :17]
    tp0, tp1 = int(a[:17, :17].sum()), int(b[:17, :17].sum())
    u0 = max(1, int(gt.sum() + fp0.sum()))
    u1 = max(1, int(gt.sum() + fp1.sum()))
    fn_pp = -50. * (1. / u0 + 1. / u1) * (fn1 - fn0)
    fp_pp = -50. * (tp0 + tp1) / (u0 * u1) * (fp1 - fp0)
    by_class = dict(gt_occupied=gt, base_fn=fn0, candidate_fn=fn1, delta_fn=fn1 - fn0,
                    base_fp=fp0, candidate_fp=fp1, delta_fp=fp1 - fp0,
                    fn_pp=fn_pp, fp_pp=fp_pp, contribution_pp=fn_pp + fp_pp)
    summary = dict(base_geo=100. * tp0 / u0, candidate_geo=100. * tp1 / u1,
                   base_tp=tp0, candidate_tp=tp1, gt_free=int(a[17].sum()))
    summary.update({k: v.sum().item() for k, v in by_class.items() if k != 'contribution_pp'})
    summary['delta_geo_pp'] = summary['candidate_geo'] - summary['base_geo']
    np.testing.assert_allclose(summary['fn_pp'] + summary['fp_pp'], summary['delta_geo_pp'],
                               rtol=0., atol=1e-10)
    return summary, by_class


def load(paths, seeds):
    """Use score_folder's shared per-target GT check before pooling any scenes."""
    roots = defaultdict(set)
    for path in paths:
        if len(path.parts) < 2:
            raise ValueError('Specify the run directory followed by /method')
        roots[path.parent].add(path.name)
    if len({p.name for p in roots}) != len(roots):
        raise ValueError('Duplicate run directory name')
    reference, checked = {}, {}
    matrices = defaultdict(lambda: np.zeros((18, 18), dtype=np.int64))
    for root, methods in roots.items():
        scores = list(score_folder(root, reference, matrices=checked, seeds=seeds))
        if not methods <= {r['method'] for r in scores}:
            raise ValueError(f'Unknown method under {root}')
        with gzip.open(root / 'counts.csv.gz', 'rt', newline='') as f:
            rows = csv.reader(f)
            next(rows)
            for row in rows:
                seed, scene, _, _, method, k = row[:6]
                if method in methods:
                    key = (root.name, method), scene, int(seed), int(k)
                    matrices[key] += np.asarray(row[6:], dtype=np.int64).reshape(18, 18)
        for method in methods:
            run = (root.name, method)
            for seed in seeds:
                for step in range(5):
                    keys = [(run, scene, seed, step) for scene in bench.FULL_VAL_MINI]
                    if any(key not in matrices for key in keys):
                        raise ValueError('Missing per-scene counts')
                    overall = sum(matrices[key] for key in keys)
                    np.testing.assert_array_equal(overall, checked[root.name, method, seed, step])
                    matrices[run, 'all', seed, step] = overall
    return matrices


def average(rows):
    """Average the decomposed scores without pooling horizons or seeds."""
    if len(rows) == 1:
        return rows[0]
    return {k: np.mean([r[k] for r in rows], axis=0) for k in rows[0]}


def report(matrices, base, candidate, seeds, scenes):
    """Step 0 uses all frames. mean4d gives each of steps 1..4 equal weight."""
    seeds = check_seeds(seeds)
    for scene in scenes:
        pairs = {(s, k): split(matrices[base, scene, s, k], matrices[candidate, scene, s, k])
                 for s in seeds for k in range(5)}
        for seed in (*seeds, 'mean'):
            for step in (*range(5), 'mean4d'):
                entries = [pairs[s, k] for s in (seeds if seed == 'mean' else (seed,))
                           for k in (range(1, 5) if step == 'mean4d' else (step,))]
                summary, classes = (average(group) for group in zip(*entries))
                key = dict(base='/'.join(base), candidate='/'.join(candidate), scene=scene,
                           seed=seed, step=step, seconds='' if step == 'mean4d' else .5 * step,
                           seed_step_pairs=len(entries))
                rows = [dict(**key, category=i, label=label, **{k: v[i] for k, v in classes.items()})
                        for i, label in enumerate(NAMES)]
                yield dict(**key, **summary), rows


def run(base, candidates, out, seeds=(0, 1)):
    if out.exists():
        raise FileExistsError(out)
    seeds = check_seeds(seeds)
    paths = [base, *candidates]
    if len(paths) < 2 or len(set(paths)) != len(paths):
        raise ValueError('Specify distinct base and candidate paths')
    matrices = load(paths, seeds)
    summaries, classes = [], []
    for candidate in candidates:
        for item, rows in report(matrices, base.parts[-2:], candidate.parts[-2:], seeds,
                                 ('all', *bench.FULL_VAL_MINI)):
            summaries.append(item)
            classes.extend(rows)
            if item['scene'] == 'all' and item['seed'] == 'mean' and item['step'] in (0, 'mean4d'):
                print(item['candidate'], item['step'],
                      *(f'{k}={item[k]:+.5f}' for k in ('delta_geo_pp', 'fn_pp', 'fp_pp')))
    out.mkdir(parents=True, exist_ok=False)
    write(out / 'summary.csv', summaries)
    write(out / 'classes.csv', classes)
    protocol = dict(fold=5, seeds=seeds, scenes=bench.FULL_VAL_MINI,
                    step_zero='all 162 development frames', future='138 eligible anchors per step',
                    averages='pool scenes first, then average per-step scores and counts over named seeds/steps',
                    geometry='all nonfree x nonfree count as TP. Class 17 is free',
                    delta='candidate minus base. Changes in marginal counts cannot identify voxel transitions',
                    fn='GT class predicted as free', fp='free GT predicted as class',
                    attribution='average of FN-first and FP-first substitutions, positive pp improves IoU',
                    class_contribution='sum of class-specific fn_pp and fp_pp. Sum across 17 classes equals delta_geo_pp')
    (out / 'protocol.json').write_text(json.dumps(protocol, indent=2) + '\n')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('base', type=Path)
    cli.add_argument('candidates', nargs='+', type=Path)
    cli.add_argument('--out', required=True, type=Path)
    cli.add_argument('--seeds', type=int, nargs='+', default=(0, 1))
    args = cli.parse_args()
    run(args.base, args.candidates, args.out, args.seeds)
